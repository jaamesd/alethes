"""Recordings made by a rig of two cameras beside a projector (protocol mode 3): what the examiner and the viewer do differently for them.
The measuring itself is in projector/, in an environment of its own."""

import json
import os
import signal
import subprocess
import threading
import time

import cv2
import numpy as np

import checks

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = 3
PYTHON = os.environ.get("ALETHES_RIG_PY", os.path.join(HERE, ".venv-scene", "bin", "python"))
SHAPE = "shape.bin"
STILL = 180  # seconds without any work done before a job counts as stuck; one that shares the graphics processor may do very little for a while


def is_rig(report):
    return (report.get("structural") or {}).get("mode") == MODE


def worked(group):
    """Seconds of processor time that a job and what it started have used, or None when they are gone"""
    rows = [r.split() for r in subprocess.run(["ps", "-Ao", "pgid=,cputime="], capture_output=True, text=True).stdout.splitlines()]
    said = [r[1] for r in rows if len(r) == 2 and r[0] == str(group)]
    return sum(float(v) * 60**k for t in said for k, v in enumerate(reversed(t.split(":")))) if said else None


def watched(cmd, log, still=STILL, most=1800, tries=2):
    """Runs a job and starts it again if it stands still: now and then a Mac loses a command to its graphics processor, and whoever waits for it waits forever"""
    for left in reversed(range(tries)):
        job = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
        began = moved = time.monotonic()
        before = 0.0
        try:
            while True:
                try:
                    code = job.wait(timeout=min(5, still / 4))
                    if code >= 0 or not left:
                        return code
                    break  # killed from outside
                except subprocess.TimeoutExpired:
                    now, used = time.monotonic(), worked(job.pid)
                    if used is not None and used > before + 0.05:
                        before, moved = used, now
                    if now - began > most or now - moved > still:
                        break
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait()
        print("examination killed, stuck or too long: " + ("started again" if left else "given up"), file=log, flush=True)
    return -9


LEARN = 5  # recordings that a pair of cameras' lenses are learned from


class Lenses:
    """What earlier recordings by the same two cameras said of their lenses. One recording alone often cannot: with the lenses' middles far off
    and half the depth its dots fit as well. The recorder says which cameras it used, so nothing but the depth may ever rest on this"""

    def __init__(self, d, capture):
        self.path, self.session = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(d))), "lenses.json"), os.path.basename(os.path.abspath(d))
        cameras = (capture or {}).get("cameras")
        same = lambda c: [c.get(k) for k in ("id", "name", "size", "turn")]
        self.key = json.dumps([same(cameras[c]) for c in ("left", "right")]) if isinstance(cameras, dict) and all(isinstance(cameras.get(c), dict) for c in ("left", "right")) else None

    def all(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def others(self):
        return [v for k, v in self.all().get(self.key, {}).items() if k != self.session][-LEARN:] if self.key else []

    def job(self):
        seen = self.others()
        return {"lenses": np.median(seen, 0).tolist() if seen else None, "learn": len(seen) < LEARN}

    def learn(self, e):
        """Only from a recording in which everything else held together"""
        own = (e.get("lenses") or {}).get("own")
        good = {s["name"]: s["result"] for s in e.get("signals", [])}
        if not self.key or not own or any(good.get(n) != "supports" for n in ("projected_pattern", "one_shape")):
            return
        with LOCK:
            known = self.all()
            mine = known.setdefault(self.key, {})
            mine.pop(self.session, None)
            mine[self.session] = own
            while len(mine) > 4 * LEARN:
                mine.pop(next(iter(mine)))
            with open(self.path + ".new", "w") as f:
                json.dump(known, f)
            os.replace(self.path + ".new", self.path)


LOCK = threading.Lock()


def content(d, report, capture):
    """The place of picture.analyze()"""
    job, out, lenses = os.path.join(d, "work", "rig.json"), os.path.join(d, "work", "rig-found.json"), Lenses(d, capture)
    with open(job, "w") as f:
        json.dump({"bundle": d, "slots": report["slots"], "calibration": (capture or {}).get("calibration"), "out": out, "shape": os.path.join(d, "work", SHAPE)} | lenses.job(), f)
    if os.path.exists(out):
        os.remove(out)
    with open(os.path.join(d, "work", "rig.log"), "w") as log:
        code = watched([PYTHON, os.path.join(HERE, "projector", "examine.py"), job], log)
    if code or not os.path.exists(out):
        return {"status": "error", "reason": f"exit {code}, see rig.log", "mode": MODE, "situation": "projected"}
    with open(out) as f:
        e = json.load(f)
    lenses.learn(e)
    lag = [v for v in (e.get("lag_ms") or {}).values() if v is not None]
    return {"status": "ok", "mode": MODE, "situation": "projected", "signals": e.pop("signals"), "frames": (e.get("frames") or {}).get("left", 0), "frames_at_ms": e.pop("at_ms", []), "newest_slot": e.pop("newest", None),
            "pattern": {"qr": {"latency_ms": left if (left := (e.get("lag_ms") or {}).get("left")) is not None else float(np.mean(lag)) if lag else 0.0}}, "rig": e}


def person(d, picture, manifest, s, work, found, run_detectors):
    """What a phone's recording is also asked about whoever is in it, asked of both cameras' films: {"front": the left one, "back": the right one}, as the
    checks and the page know them. For looking at: none of it was calibrated for a face in the projector's light, so no verdict rests on it"""
    if (found.get("rig") or {}).get("face_share", 0) < 0.3:
        return {}  # nobody there
    films = {name: picture.combined_video(d, manifest, work, kind) for name, kind in (("front", 1), ("back", 2))}
    films = {k: v for k, v in films.items() if v}
    if not films:
        return {}
    # the checks of a head's shape need the lens, which the examiner found; they read it where a phone says it
    lens, there = (found.get("rig") or {}).get("lens"), os.path.join(work, "person")
    os.makedirs(os.path.join(there, "work"), exist_ok=True)
    with open(os.path.join(there, "capture.json"), "w") as f:
        json.dump({"cameras": [{"position": name, **lens[side]} for name, side in (("front", "left"), ("back", "right"))] if lens else []}, f)
    seen = [{"situation": "direct", "from_s": 0.0, "to_s": 1e6, "frames": 1}]
    jobs = {"face": checks.start_job(d, "solid", {"slots": s["slots"], "segments": s.get("segments"), "emitters": 0, "films": films, "stretches": seen}) if "front" in films else None}
    if lens:
        jobs["head"] = checks.start_job(there, "head", {"films": films})
        jobs["soft"] = checks.start_job(there, "skin", {"films": films})
    out = {key: run_detectors(films[name]) for key, name in (("detectors", "front"), ("detectors_back", "back")) if name in films}
    for key, job in jobs.items():
        if job:
            out[key] = checks.finish_job(job)
    if "soft" in out:
        # dots that flicker may look like skin that moves: until that is measured it is kept, not told
        out["soft"]["signals"] = []
    return out


def judge(ok, failed, found):
    """(verdict, reasons, notes): as server.judge(), for a rig"""
    reasons, notes = [f"structural check failed: {n}" for n in failed], []
    said = {s["name"]: s for s in found.get("signals", [])}
    if found.get("status") != "ok" or not said:
        return ("timing_only" if ok else "rejected"), reasons + ["The picture was not examined; only the timing of the recording is proven."] * ok, notes
    # what is said of a face is told, and decides nothing: a poster on the wall is flat, and the room it hangs in as real as any
    notes += [s["detail"] for s in said.values() if not s.get("counted", True) and s["result"] == "contradicts"]
    said = {n: s for n, s in said.items() if s.get("counted", True)}
    against = [s["detail"] for s in said.values() if s["result"] == "contradicts"]
    notes += [s["detail"] for s in said.values() if s["result"] == "not_enough_evidence"]
    if not ok or against:
        return "rejected", reasons + against, notes
    if all(s["result"] == "supports" for s in said.values()) and "solid_scene" in said:
        return "live", reasons, notes
    return "not_enough_evidence", reasons + [next((s["detail"] for s in said.values() if s["result"] == "not_enough_evidence"), "Not everything the recording should show could be confirmed.")], notes


def describe(capture, simulated):
    if (capture or {}).get("rig") != "projected":
        return None
    if simulated or capture.get("simulated"):
        return {"source": "simulated", "scenario": "rig", "title": "Simulated rig", "honest": None}
    return {"source": "phone", "scenario": None, "title": "Rig recording", "device": "Rig", "honest": None}


FILMS = 2  # bump when what films() makes changes


def films(d, manifest, picture, encoder, out_dir, side=960):
    """Both cameras for the page, on one clock. In the shape viewer.films() gives"""
    walls = [c["t_start_ms"] for c, _ in picture.part_files(d, manifest, 1)]
    if not walls:
        return None, [], None, []
    # every filmed frame, once: the page looks a frame's proven window up by its number
    n, ticks = len(walls), walls
    rate = 1000 * (n - 1) / max(walls[-1] - walls[0], 1) if n > 1 else 30.0
    size, own = {}, []
    for k, kind, init, name, times in ((1, 1, 0, "play.mp4", walls), (2, 2, 4, "play2.mp4", [c["t_start_ms"] for c, _ in picture.part_files(d, manifest, 2)])):
        enc, i, held, at, m = None, 0, None, None, -1
        steps = np.diff(times)
        gap = max(100.0, 4 * float(np.median(steps[steps > 0]))) if (steps > 0).any() else 100.0  # no picture for so long: the camera had stopped
        source = zip(times, (f for _, f in picture.iter_frames(d, manifest, out_dir, kind=kind, init_kind=init, name=f"whole{k}.mp4")))
        coming = next(source, None)
        for t in ticks:
            while coming is not None and (held is None or coming[0] <= t + 4):
                (at, held), coming, m = coming, next(source, None), m + 1
            if held is None:
                break
            if k == 2:  # which of its pictures it is, and none where this camera had stopped
                own.append(-1 if at - t > gap / 4 or t - at > (gap / 4 if coming is None or coming[0] - at > gap else 250) else m)
            if enc is None:
                h, w = held.shape[:2]
                scale = min(1.0, side / max(h, w))
                size[k] = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
                enc = encoder(os.path.join(out_dir, name), *size[k], rate)
            small = cv2.resize(held, size[k], interpolation=cv2.INTER_AREA)
            if k == 1 and i == min(20, n - 1):
                cv2.imwrite(os.path.join(out_dir, "poster.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            enc.stdin.write(small.tobytes())
            i += 1
        if enc is None:
            continue
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("could not encode the playback copy")
    frames = {"walls": list(ticks), "quad": [None] * n, "screen": [None] * n, "scene": [None] * n, "qr": [0] * n, "reads": [], "width": size[1][0], "height": size[1][1], "fps": rate}
    return frames, [], ({"width": size[2][0], "height": size[2][1], "offset_ms_median": 0, "own": own, "at": times} if 2 in size else None), []


def has_shape(d):
    return os.path.exists(os.path.join(d, "work", SHAPE))
