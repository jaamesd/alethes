"""Alethes validation server.

Receives a bundle file by file, then checks it: structure and timing with the
reference verifier, the challenge pattern and motion in the pixels, and
off-the-shelf forgery detectors (advisory).

  ALETHES_BIN         path to the `alethes` verifier binary
  ALETHES_WITNESSES   comma-separated witness URLs to trust and query
  ALETHES_MIN_WITNESSES, ALETHES_MAX_WINDOW_MS, ALETHES_DATA
  ALETHES_FAST_BIN    verifier for revision-2 bundles (manifest version 2)
  ALETHES_NOTARIES (KEY@URL, or a URL that is asked for its key), ALETHES_MIN_NOTARIES, ALETHES_FAST_MAX_WINDOW_MS   the same for revision 2
"""
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import types
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

from shared import budget
from checks.noise import check as camnoise
from shared import picture
from shared import fast
from checks.matches import place
from checks.matches import view as matches
from checks.noise import confidence
from checks.turned import film as turned
from checks.noise import grain
import projected
import checks
import scene3d
from checks.detector import tamper
from shared.score import finite, score

BIN = os.environ.get("ALETHES_BIN")  # reads the first protocol, whose verifier is not in this repository
WITNESSES = [u for u in os.environ.get("ALETHES_WITNESSES", "http://127.0.0.1:8787").split(",") if u]
MIN_WITNESSES = os.environ.get("ALETHES_MIN_WITNESSES", "1")
MAX_WINDOW_MS = os.environ.get("ALETHES_MAX_WINDOW_MS", "5000")
# revision 2 (blocks): its own verifier and notaries
FAST_BIN = os.environ.get("ALETHES_FAST_BIN", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notary", "target", "release", "alethes"))
NOTARIES = [u for u in os.environ.get("ALETHES_NOTARIES", "http://127.0.0.1:8777,http://127.0.0.1:8778").split(",") if u]
MIN_NOTARIES = os.environ.get("ALETHES_MIN_NOTARIES", "2")
FAST_MAX_WINDOW_MS = os.environ.get("ALETHES_FAST_MAX_WINDOW_MS", "5000")
FAST_MAX_RECEIPT_AGE_MS = int(os.environ.get("ALETHES_FAST_MAX_RECEIPT_AGE_MS", "1000"))
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ALETHES_DATA", os.path.join(HERE, "work", "bundles"))
MAX_FILE = 512 * 1024 * 1024
MAX_TAR_BYTES = 4 * 1024 ** 3
MAX_TAR_FILES = 200_000

SID = re.compile(r"^[0-9a-f]{64}$")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")

app = FastAPI(title="Alethes validator")
pool = ThreadPoolExecutor(max_workers=1)
scenes = ThreadPoolExecutor(max_workers=1)
status = {}
lock = threading.Lock()


def bundle_dir(sid):
    if not SID.match(sid):
        raise HTTPException(400, "session id must be 64 lowercase hex characters")
    return os.path.join(DATA, sid)


async def store(request, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = 0
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_FILE:
                f.close()
                os.remove(tmp)
                raise HTTPException(413, "file too large")
            f.write(chunk)
    os.replace(tmp, path)
    return {"stored": os.path.basename(path), "bytes": size}


class Refused(Exception):
    def __init__(self, code, why):
        super().__init__(why)
        self.code, self.why = code, why


def bundle_path(name):
    """Where a tar member belongs in a bundle, as (leading folder or None, path
    components), or None when it is not a bundle file."""
    if name.startswith("/") or "\\" in name or "\x00" in name:
        return None
    parts = [c for c in name.split("/") if c not in ("", ".")]
    if ".." in parts:
        return None
    for lead in (0, 1):
        rest = parts[lead:]
        if rest in (["manifest.json"], ["capture.json"]) or (len(rest) == 2 and rest[0] == "parts" and NAME.match(rest[1])):
            if lead and not NAME.match(parts[0]):
                return None
            return (parts[0] if lead else None), rest
    return None


def unpack_tar(path, stage, max_bytes=MAX_TAR_BYTES, max_files=MAX_TAR_FILES):
    """Unpacks a bundle tar into the new folder `stage` and returns the number
    of files. Anything but plain bundle files refuses the whole archive."""
    os.makedirs(os.path.join(stage, "parts"))
    seen, total, lead = set(), 0, []
    try:
        with tarfile.open(path, "r:") as tar:
            for member in tar:
                if member.isdir():
                    # folders are implied by the files; an entry for one carries nothing
                    if member.name.startswith("/") or ".." in member.name.split("/"):
                        raise Refused(400, f"refused: path {member.name[:80]!r}")
                    continue
                if not member.isreg():
                    raise Refused(400, f"refused: {member.name[:80]!r} is not a regular file")
                where = bundle_path(member.name)
                if where is None:
                    raise Refused(400, f"refused: {member.name[:80]!r} is not manifest.json, capture.json or parts/<name>")
                lead.append(where[0])
                if lead[0] != where[0]:
                    raise Refused(400, "refused: files under more than one leading folder")
                rel = "/".join(where[1])
                if rel in seen:
                    raise Refused(400, f"refused: {rel!r} appears twice")
                seen.add(rel)
                total += member.size
                if len(seen) > max_files:
                    raise Refused(413, f"refused: more than {max_files} files")
                if total > max_bytes or member.size > MAX_FILE:
                    raise Refused(413, "refused: too large")
                src = tar.extractfile(member)
                with open(os.path.join(stage, *where[1]), "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                    if out.tell() != member.size:
                        raise Refused(400, f"refused: {rel!r} is cut short")
    except (tarfile.TarError, EOFError, OSError) as e:
        raise Refused(400, f"refused: not a readable tar ({str(e)[:120]})")
    if "manifest.json" not in seen:
        raise Refused(400, "refused: no manifest.json")
    return len(seen)


@app.put("/v1/bundle/{sid}/bundle.tar")
async def put_tar(sid: str, request: Request):
    """A whole bundle as one plain tar. It appears in place complete or not at all."""
    d = bundle_dir(sid)
    with lock:
        if status.get(sid) in ("queued", "running"):
            raise HTTPException(409, "this bundle is being examined")
    os.makedirs(DATA, exist_ok=True)
    # names no session id can take, so a listing never shows them
    tag = os.path.join(DATA, f".incoming-{sid[:16]}-{uuid.uuid4().hex[:12]}")
    tmp, stage, old = tag + ".tar", tag + ".stage", tag + ".old"
    try:
        size = 0
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_TAR_BYTES:
                    raise HTTPException(413, "tar too large")
                f.write(chunk)
        try:
            files = await run_in_threadpool(unpack_tar, tmp, stage)
        except Refused as e:
            raise HTTPException(e.code, e.why)
        if os.path.isdir(d):
            os.rename(d, old)
        os.rename(stage, d)
        with lock:
            status.pop(sid, None)
        return {"files": files}
    finally:
        for path in (tmp,):
            if os.path.exists(path):
                os.remove(path)
        for path in (stage, old):
            shutil.rmtree(path, ignore_errors=True)


@app.put("/v1/bundle/{sid}/parts/{name}")
async def put_part(sid: str, name: str, request: Request):
    if not NAME.match(name):
        raise HTTPException(400, "bad file name")
    return await store(request, os.path.join(bundle_dir(sid), "parts", name))


@app.put("/v1/bundle/{sid}/{name}")
async def put_file(sid: str, name: str, request: Request):
    if name not in ("manifest.json", "capture.json"):
        raise HTTPException(400, "only manifest.json and capture.json go here")
    return await store(request, os.path.join(bundle_dir(sid), name))


def structural(d):
    if not BIN:
        raise RuntimeError("this recording uses the first protocol, which needs its own verifier (ALETHES_BIN)")
    cmd = [BIN, "verify", d, "--json", "--online", "--min-witnesses", MIN_WITNESSES, "--max-window-ms", MAX_WINDOW_MS]
    for u in WITNESSES:
        cmd += ["--witness", u]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not r.stdout.strip():
        raise RuntimeError(f"verifier produced no report: {r.stderr.strip()[:300]}")
    return json.loads(r.stdout)


def structural_fast(d, manifest):
    opened = next((b["block"]["data"] for b in manifest["blocks"] if b["block"]["kind"] == "open"), {})
    # the newest receipt a slot can hold is a whole segment old, so long segments need more
    age = max(FAST_MAX_RECEIPT_AGE_MS, 2 * int(opened.get("segment_ms", 0)))
    asked = [x for u in NOTARIES for x in ("--notary", u)]
    # what the notaries would be asked for is kept with the recording, so that it can be checked without them from then on
    try:
        subprocess.run([FAST_BIN, "collect", d, *asked], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        pass
    cmd = [FAST_BIN, "verify", d, "--json", "--min-notaries", MIN_NOTARIES, "--max-window-ms", FAST_MAX_WINDOW_MS,
           "--max-receipt-age-ms", str(age), "--max-gap-ms", "3600000"]  # `pauses` decides what a gap is worth
    cmd += asked

    def verified(*more):
        r = subprocess.run([*cmd, *more], capture_output=True, text=True, timeout=300)
        if not r.stdout.strip():
            raise RuntimeError(f"verifier produced no report: {r.stderr.strip()[:300]}")
        return json.loads(r.stdout)

    s = verified()
    if s.get("evidence", {}).get("complete"):
        return s
    for wait in (15, 30, None):
        s = verified("--online")
        if wait is None or not unreached(s):
            return s
        time.sleep(wait)


GAP_MS, GAP_SHARE = 2500, 0.2


def pauses(s):
    """What notaries that went quiet for a while cost: (is it too much, a sentence), or None.

    In a gap the order of everything is still proven, and the whole of it lies between the signatures around it; only when
    in the gap each frame was made is not. A short one says nothing against a recording. Many, or a long one, leave room to forge."""
    gaps, at = s.get("gaps") or [], {q["index"]: q["t_ms"] for q in s["slots"]}
    if not gaps:
        return None
    signed = proven_span(s)  # by a notary's clock: the recorder's would let it choose how much a gap weighs
    known = [g["ms"] for g in gaps if g["ms"] is not None]
    if not signed or len(known) < len(gaps):
        return True, "Notaries were silent for a time that cannot be told, so when that part was made is not proven."
    span = signed[1] - signed[0]
    if max(known) > GAP_MS or sum(known) > GAP_SHARE * span:
        return True, f"Too few notaries signed for {min(sum(known), span) / 1000:.1f} of {span / 1000:.1f} seconds, so when that part was made is not proven closely enough."
    g, start = gaps[known.index(max(known))], min(at.values(), default=0)
    where = f"{(at.get(g['from_slot'], start) - start) / 1000:.1f} seconds in" + (f", and {len(gaps) - 1} more time{'s' if len(gaps) > 2 else ''}" if len(gaps) > 1 else "")
    return False, f"A notary paused {where}. The frames made then are proven to within {math.ceil(max(known) / 100 - 1e-9) / 10:.1f} seconds."


def proven_span(s):
    """How long was filmed, from a notary's time behind the first pattern to its signature under the last picture: one notary's clock for both ends, the one that saw most"""
    if s.get("spans"):
        return tuple(max(s["spans"].values(), key=lambda q: q[1] - q[0]))
    ticks = [q["tick_time_ms"] for q in s["slots"] if q.get("tick_time_ms")]
    signed = [q["recv_time_ms"] for q in s.get("segments") or [] if q.get("recv_time_ms") and any(p.get("rel") in ("video", "video2") for p in q.get("parts") or [{"rel": "video"}])]
    return (min(ticks), max(signed)) if ticks and signed else None


def unreached(s):
    """Did nothing fail but reaching a notary?"""
    return [c["name"] for c in s["checks"] if not c["ok"]] == ["online.reached"]


def run_detectors(video):
    try:
        from checks.detector import check as detectors
    except Exception as e:
        return {"status": "unavailable", "reason": str(e)[:200]}
    try:
        return {"status": "ok", **detectors.score_video(video)}
    except Exception as e:
        return {"status": "error", "reason": str(e)[:300]}


def read_capture(d):
    """The phone's capture.json: informational, so a missing or broken one is not an error."""
    try:
        with open(os.path.join(d, "capture.json")) as f:
            capture = json.load(f)
        return capture if isinstance(capture, dict) else None
    except (OSError, ValueError):
        return None


def restore_capture(d, manifest):
    """A recording that came without capture.json has a copy of it among its signed parts."""
    path = os.path.join(d, "capture.json")
    if os.path.exists(path):
        return
    for id_, name in sorted((manifest.get("files") or {}).items()):
        part = os.path.join(d, "parts", name)
        if "/" in name or ".." in name or not os.path.isfile(part):
            continue
        with open(part, "rb") as f:
            told = f.read() if f.read(4) == b"CAP1" else None
        if told is not None and hashlib.sha256(b"CAP1" + told).hexdigest() == id_:
            with open(path, "wb") as f:
                f.write(told)
            return


# marks a recording to be examined again although it has a result
AGAIN = "again"

# what the verdicts mean to a viewer; "not_enough_evidence" is neutral, not an accusation
VERDICTS = ("live", "not_enough_evidence", "suspect", "rejected", "timing_only")
# what can make a recording live
TIED = 20.0  # bits: a guess gets there once in a million
CHALLENGE_SIGNALS = ("qr", "screen_colour", "light_on_face")


def judge(ok, failed, content):
    """(verdict, reasons, notes) from the structural result and the content signals.
    A reason changed the verdict; a note is a caveat. One unclear signal never
    vetoes: rejected needs a structural failure or a clear contradiction of the
    challenge, suspect a clear contradiction of the phone's own motion or a face
    that is not a head, and live both a signal that only this session's challenge
    explains and one that a photo or a screen would fail: without the second, a
    photo held still would pass."""
    reasons = [f"structural check failed: {n}" for n in failed]
    notes = []
    sig = {s["name"]: s for s in content.get("signals", [])}
    said = lambda name: sig.get(name, {}).get("result")
    if content.get("status") not in (None, "ok") or not sig:
        if ok:
            reasons.append("The picture was not examined; only the timing of the recording is proven.")
        return ("timing_only" if ok else "rejected"), reasons, notes
    # another tint beside the right code is said, not held against the recording
    against = [n for n in ("qr", "light_on_face") if said(n) == "contradicts" and not (n == "light_on_face" and said("qr") == "supports")]
    doubts = [n for n in ("motion", "own_reflection", "solid_face", "camera_noise", "back_camera_noise") if said(n) == "contradicts"]
    # a face swapped in live moves, turns and is lit as the real one: only what the camera itself leaves in a picture tells it
    bare = [sig[n]["detail"] for n in ("camera_noise", "back_camera_noise") if said(n) == "not_enough_evidence"]
    support = [n for n in CHALLENGE_SIGNALS if said(n) == "supports"]
    for s in sig.values():
        if s["name"] in against or s["name"] in doubts:
            reasons.append(s["detail"])
        elif s["result"] != "supports":
            notes.append(s["detail"])
    share = content.get("time_share", {})
    if content.get("situation") == "mixed":
        notes.append(f"The phone faced the mirror for {round(100 * share.get('reflected', 0))}% of the footage and away from it for {round(100 * share.get('direct', 0))}%.")
    found = content.get("pattern", {})
    burnt = found.get("colour", {}).get("overexposed_fraction", 0)
    if burnt > 0.5:
        notes.append(f"The screen is overexposed in {round(100 * burnt)}% of the frames that show it, where its colour was not checked.")
    spill = found.get("spill")
    if said("qr") == "supports" and spill is not None and not spill.get("lit_by_screen"):
        notes.append("The screen's light is not seen on the scene, so a screen stamped onto the picture is not excluded by its light.")
    if content.get("mode") == 2 and content.get("situation") == "direct":
        read = content.get("frames_with_qr", 0)
        notes.append(f"Declared as a mirror recording, but the screen's code is {f'seen in only {read} frames' if read else 'never seen'}; checked as a recording without a mirror.")
    # one change of colour that looks wrong keeps the light from confirming; the many that were right still tie this face to this phone
    lit = sig.get("light_on_face", {}).get("on") == "face" and said("light_on_face") != "contradicts" and (said("light_on_face") == "supports" or ((sig.get("light_on_face") or {}).get("strength") or {}).get("bits", 0) >= TIED)
    # the LED is on the back, so it lights the face itself; bits are only given for light measured on a face
    by_led = not lit and said("led") == "supports" and "bits" in (sig["led"].get("strength") or {})
    lit = lit or by_led
    own_face = said("solid_face") == "supports" and not sig["solid_face"].get("photo_only")
    if not ok or against:
        verdict = "rejected"
    elif doubts:
        verdict = "suspect"
    elif support and said("light_on_face") == "contradicts":
        # the code in the mirror is this phone's; whose face is beside it is another question
        verdict = "not_enough_evidence"
        reasons.append("The phone in the mirror is this one, but the light on the face is not its light.")
    elif support and (own_face or said("own_reflection") == "supports" and lit):
        verdict = "live"
    elif support and said("own_reflection") == "supports":
        # the phone is real; a picture of a face could still be held beside it
        verdict = "not_enough_evidence"
        reasons.append(f"The phone in the mirror is this one, but nothing ties the face to it, so {'a video of a face' if said('solid_face') == 'supports' else 'a photo or a screen'} beside it could not be ruled out.")
    elif support:
        verdict = "not_enough_evidence"
        reasons.append(f"Recorded on time by this phone, but {'a video of a face on a screen' if said('solid_face') == 'supports' else 'a photo or a screen'} could not be ruled out.")
    else:
        verdict = "not_enough_evidence"
        reasons.append("Nothing in the picture could be matched to this recording's codes or colours, and nothing contradicts them.")
    if verdict == "live" and bare:
        verdict = "not_enough_evidence"
        reasons.append(f"{bare[0].rstrip('.')}, so a face put in while filming could not be ruled out.")
        notes = [n for n in notes if n != bare[0]]
    elif verdict == "live" and "supports" not in (said("camera_noise"), said("back_camera_noise")):
        notes.append("The camera's own noise could not be found on the face, so a face put in while filming is not excluded.")
    if verdict == "live" and by_led and said("solid_face") != "supports":
        notes.append("Only the LED's light ties the face to the phone, and it would light a printed photo too, so a photo is not excluded.")
    return verdict, reasons, notes


def unlit(s):
    """The randomness names a level for the LED whether the recorder used it or not. Where the opening says it did not, there is nothing to look for."""
    if s.get("emitters") is not None and not s["emitters"] & 4:
        for q in s["slots"]:
            q.pop("torch_level", None)


def validate(sid):
    d = bundle_dir(sid)
    work = os.path.join(d, "work")
    os.makedirs(work, exist_ok=True)
    started = time.time()
    report = {"session": sid, "started": int(started * 1000)}
    camnoise.revoke(sid)  # examined anew, it vouches for others anew or not at all
    try:
        with open(os.path.join(d, "manifest.json")) as f:
            manifest = json.load(f)
        is_fast = fast.is_fast(manifest)
        report["protocol"] = 2 if is_fast else 1
        if is_fast:
            restore_capture(d, manifest)
        s = structural_fast(d, manifest) if is_fast else structural(d)
        if s["session"] != sid:
            raise RuntimeError("manifest is for a different session than the upload path")
        unlit(s)
        report["structural"] = s
        failed = [c["name"] for c in s["checks"] if not c["ok"]]
        windows = [x["window_ms"] for x in s["slots"] if x.get("window_ms") is not None]
        report["timing"] = {
            "segments": len(s["segments"]),
            "slots": len(s["slots"]),
            "window_ms_min": min(windows) if windows else None,
            "window_ms_max": max(windows) if windows else None,
            "witnesses": len(s["witnesses"]),
        }
        parts_ok = "parts" not in failed
        if is_fast:
            # from here on the content checks see the same shape for either revision
            blocks, original = fast.index(manifest), manifest
            s["spans"] = fast.spans(s, blocks)
            manifest = fast.common(manifest, s, blocks)
        rig = s.get("mode") == projected.MODE
        content = (projected.content(d, s, read_capture(d)) if rig else picture.analyze(d, manifest, s, work, read_capture(d))) if parts_ok else {"status": "skipped", "reason": "media does not match its commitments"}
        report["content"] = content
        if is_fast and content.get("status") == "ok":
            # none measured is not the same as none
            latency = next((v for v in (content.get("newest", {}).get("appears_after_ms"), (content["pattern"].get("qr") or {}).get("latency_ms")) if v is not None), 0.0)
            report["frame_bounds"] = fast.frame_bounds(original, s, content["frames_at_ms"], latency, blocks, content.pop("newest_slot", None))
        examined = parts_ok and content.get("status") == "ok" and not rig
        video, rear = (picture.combined_video(d, manifest, work, kind) if examined else None for kind in (1, 2))
        lights = 7 if s.get("emitters") is None else s["emitters"]
        said = manifest["commits"]
        span = proven_span(s) or (said and (said[0]["body"]["t_start_ms"], said[-1]["body"]["t_end_ms"]))
        rec = types.SimpleNamespace(
            front=video, back=rear, films={"front": video, "back": rear}, slots=s["slots"], segments=s.get("segments"), emitters=lights, actions=s.get("actions"),
            stretches=content.get("stretches") or [], info=[p for _, p in picture.part_files(d, manifest, fast.PART_KIND["info"])] if video else [], span=span)
        running = checks.start(d, rec) if video else {}
        report["detectors"] = run_detectors(video) if video else {"status": "skipped"}
        if video and rear:
            report["detectors_back"] = run_detectors(rear)
        if rig and parts_ok and content.get("status") == "ok":
            report.update(projected.person(d, picture, manifest, s, work, content, run_detectors))
        if video:
            checks.finish(running, report, content["signals"])

        if s.get("closed") is False and content.get("signals"):
            content["signals"].append({"name": "whole", "result": "not_enough_evidence", "strength": None,
                                       "detail": "The recording has no signed end, so more may have followed that is not here."})

        report["verdict"], report["reasons"], report["notes"] = (projected.judge if rig else judge)(s["ok"] or unreached(s), [] if unreached(s) else failed, content)
        if s.get("capture") == "unsigned":
            report["notes"].append("What the recorder told about its cameras and screen is not signed in this recording, so it could have been changed since.")
        if content.get("capture_unusable"):
            report["notes"].append("A part of what the phone told about itself cannot be read and was not used.")
        # what the notaries left open costs the time its check, whatever else was found
        quiet = pauses(s)
        report["time_confirmed"] = not unreached(s) and not (quiet and quiet[0])
        for open_, why in ((unreached(s), "A notary did not answer, so its record of this recording is not confirmed."), (quiet and quiet[0], quiet and quiet[1])):
            if open_:
                # what speaks against a recording is said first
                report["reasons"].insert(len(report["reasons"]) if report["verdict"] in ("suspect", "rejected") else 0, why)
                report["verdict"] = "not_enough_evidence" if report["verdict"] in ("live", "timing_only") else report["verdict"]
        if quiet and not quiet[0]:
            report["notes"].insert(0, quiet[1])
        report["score"] = score(report)
        # its camera's noise may vouch for later recordings only if this phone's own screen was seen in it and nothing speaks against it
        if report["verdict"] == "live" or (s["ok"] and report["verdict"] == "not_enough_evidence" and any(q["name"] == "qr" and q["result"] == "supports" for q in content.get("signals", [])) and not any(q["result"] == "contradicts" for q in content.get("signals", []))):
            camnoise.accept(sid, started)
    except Exception as e:
        report["verdict"] = "error"
        report["reasons"] = [str(e)[:500]]
        report["trace"] = traceback.format_exc()[-1500:]
    report["seconds"] = round(time.time() - started, 2)
    path = os.path.join(d, "report.json")
    with open(path + ".part", "w") as f:
        json.dump(finite(report), f, indent=1)
    os.replace(path + ".part", path)
    if os.path.exists(os.path.join(d, AGAIN)):
        os.remove(os.path.join(d, AGAIN))
    with lock:
        status[sid] = "done"


def current(sid):
    d = bundle_dir(sid)
    path = os.path.join(d, "report.json")
    with lock:
        st = status.get(sid)
    if st in ("queued", "running"):
        return {"status": st, "report": None}
    if os.path.exists(path):
        with open(path) as f:
            report = finite(json.load(f))
        # reports from before there was a score get one too
        return {"status": "done", "report": report | {"score": score(report)}}
    if not os.path.exists(os.path.join(d, "manifest.json")):
        raise HTTPException(404, "unknown bundle")
    return {"status": "uploaded", "report": None}


@app.post("/v1/bundle/{sid}/validate")
def start(sid: str):
    d = bundle_dir(sid)
    if not os.path.exists(os.path.join(d, "manifest.json")):
        raise HTTPException(404, "upload manifest.json first")
    with lock:
        if status.get(sid) in ("queued", "running"):
            return {"status": status[sid], "report": None}
        status[sid] = "queued"
    report = os.path.join(d, "report.json")
    if os.path.exists(report):
        # the last result stands until the new one is written; the mark outlives a restart
        open(os.path.join(bundle_dir(sid), AGAIN), "w").close()
    queue(sid)
    return {"status": "queued", "report": None}


def complete(d):
    """Is the manifest whole and every file it names on disk?"""
    try:
        with open(os.path.join(d, "manifest.json")) as f:
            manifest = json.load(f)
        names = (manifest.get("files") if fast.is_fast(manifest) else manifest.get("parts")) or {}
        return all(NAME.match(n) and os.path.exists(os.path.join(d, "parts", n)) for n in names.values())
    except (OSError, ValueError, AttributeError):
        return False


def examining():
    with lock:
        return any(v in ("queued", "running") for v in status.values())


def extra(d, module, fits, venv):
    """Pictures for the page only, after the verdict: nothing depends on them."""
    python, work = os.path.join(HERE, venv, "bin", "python"), os.path.join(d, "work")
    if not os.path.exists(python) or not any(os.path.exists(os.path.join(work, n)) for n in ("video.mp4", "joined.mp4")) or fits(d):
        return
    try:
        with open(os.path.join(work, module.split(".")[-1] + ".log"), "w") as log:
            subprocess.run([python, "-m", module, d], stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=600, env=dict(os.environ, OMP_NUM_THREADS="2", PYTHONPATH=HERE))
    except (OSError, subprocess.TimeoutExpired):
        pass


def patiently(command, log):
    """Runs what takes much memory and many minutes: once there is room for it, and standing still while any recording is examined"""
    while examining() or not budget.wait_for_room():
        time.sleep(2)
    with open(log, "w") as out:
        p, still = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True, env=dict(os.environ, PYTHONPATH=HERE)), False
    while p.poll() is None:
        if examining() != still:
            still = not still
            try:
                os.killpg(p.pid, signal.SIGSTOP if still else signal.SIGCONT)
            except ProcessLookupError:
                pass
        time.sleep(0.5)


def build_scene(d):
    """The room and person in 3D, only for looking at: after the verdict, and standing still while any recording is examined."""
    extra(d, "checks.noise.grain", grain.current, ".venv-vitals")
    extra(d, "checks.noise.confidence", confidence.current, ".venv-vitals")
    extra(d, "checks.matches.place", place.current, ".venv")
    extra(d, "checks.matches.view", matches.current, ".venv-scene")
    extra(d, "checks.detector.tamper", tamper.current, ".venv")
    python = os.path.join(HERE, ".venv-scene", "bin", "python")
    if os.path.exists(python) and not turned.current(d):
        patiently([python, "-m", "checks.turned.film", d], os.path.join(d, "work", "turned.log"))
    if not os.path.exists(python) or not os.path.exists(os.path.join(d, "work", "video.mp4")) or (os.path.exists(os.path.join(d, "work", "scene.json")) and not scene3d.outdated(d, os.path.join(d, "work", "scene.json")) and not scene3d.older(os.path.join(d, "work", "scene.json"))):
        return
    if sys.platform != "darwin":  # metal-gauss draws with Metal; everything else runs without it
        with open(os.path.join(d, "work", "scene.log"), "w") as log:
            print("The 3D scene needs a Mac with Apple silicon.", file=log)
        return
    patiently([python, os.path.join(HERE, "scene3d.py"), d], os.path.join(d, "work", "scene.log"))


def queue(sid):
    def job():
        # queued until the machine can spare the memory, whoever is using it
        while not budget.wait_for_room():
            pass
        with lock:
            status[sid] = "running"
        validate(sid)
        with lock:
            idle = not any(v == "queued" for v in status.values())
        if idle and "checks.detector.check" in sys.modules:
            sys.modules["checks.detector.check"].unload()
        os.makedirs(os.path.join(DATA, sid, "work", "scene"), exist_ok=True)  # so that a restart finds it even if it never got its turn
        scenes.submit(build_scene, os.path.join(DATA, sid))

    with lock:
        status[sid] = "queued"
    pool.submit(job)


@app.on_event("startup")
def requeue():
    """A restart drops the queue: whatever is fully uploaded and has no report is examined again."""
    budget.guard()
    if not os.path.isdir(DATA):
        return
    waiting = [sid for sid in os.listdir(DATA) if SID.match(sid) and (not os.path.exists(os.path.join(DATA, sid, "report.json")) or os.path.exists(os.path.join(DATA, sid, AGAIN)))
               and complete(os.path.join(DATA, sid))]
    for sid in sorted(waiting, key=lambda sid: os.path.getmtime(os.path.join(DATA, sid, "manifest.json"))):
        queue(sid)
    # a scene cut short by the restart goes on from its last finished stage, and one made by earlier programs is made anew
    for sid in os.listdir(DATA):
        made = os.path.join(DATA, sid, "work", "scene.json")
        if SID.match(sid) and sid not in waiting and (os.path.isdir(os.path.join(DATA, sid, "work", "scene")) or (os.path.exists(made) and scene3d.older(made))):
            scenes.submit(build_scene, os.path.join(DATA, sid))
    scenes.submit(newest_views)


def newest_views(most=3):
    """The page's views for the newest recordings that were examined before there were such views, or by an earlier program"""
    done = [os.path.join(DATA, sid) for sid in os.listdir(DATA) if SID.match(sid) and all(os.path.exists(os.path.join(DATA, sid, n)) for n in ("manifest.json", "work/scene.json"))]
    for d in sorted(done, key=lambda d: os.path.getmtime(os.path.join(d, "manifest.json")))[-most:]:
        build_scene(d)


@app.get("/v1/bundle/{sid}/report")
def get_report(sid: str):
    return current(sid)


@app.get("/v1/bundles")
def bundles():
    out = []
    if os.path.isdir(DATA):
        for sid in sorted(os.listdir(DATA)):
            if not SID.match(sid):
                continue
            try:
                c = current(sid)
            except HTTPException:
                continue  # its first file is still on the way
            r = c["report"] or {}
            out.append({"session": sid, "status": c["status"], "verdict": r.get("verdict"), "started": r.get("started"), "score": score(r) if r else None})
    out.sort(key=lambda b: b["started"] or 0, reverse=True)
    return out


@app.get("/v1/info")
def info():
    return {"service": "alethes-validator", "witnesses": WITNESSES, "min_witnesses": int(MIN_WITNESSES), "max_window_ms": int(MAX_WINDOW_MS),
            "protocols": [1, 2], "notaries": [u.split("@")[-1] for u in NOTARIES], "min_notaries": int(MIN_NOTARIES), "fast_max_window_ms": int(FAST_MAX_WINDOW_MS),
            "verdicts": list(VERDICTS)}


@app.get("/", response_class=HTMLResponse)
def index():
    rows = "".join(
        f"<tr><td><a href='/v1/bundle/{b['session']}/report'>{b['session'][:16]}…</a></td><td>{b['status']}</td><td>{b['verdict'] or ''}</td></tr>"
        for b in bundles()
    )
    return f"<html><body style='font-family:system-ui'><h2>Alethes validator</h2><table cellpadding=6><tr><th>session</th><th>status</th><th>verdict</th></tr>{rows}</table></body></html>"
