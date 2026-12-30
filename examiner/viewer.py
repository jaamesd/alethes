"""Web viewer for examined recordings.

Reads what server.py stored (manifest, media, report.json), adds the time
series behind the report's summary numbers, and serves the page in viewer/.
It never changes a bundle; everything it derives goes to its own cache.

  python viewer.py                 serve on 127.0.0.1:8791
  python viewer.py --build [sid]   prepare recordings ahead of a demo

The recordings show people's faces: keep it on loopback unless that is wanted.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import threading
import time

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from shared import align
from shared import picture
from shared import fast
from shared import films as pace_of
from checks.matches import view as matches
from checks.noise import confidence
from checks.turned import film as turned
from checks.noise import grain
from shared import made as made_
import projected
from shared import rigid
import scene3d
from checks.detector import tamper
from shared.score import finite, score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ALETHES_DATA", os.path.join(HERE, "work", "bundles"))
CACHE = os.environ.get("ALETHES_VIEWER_CACHE", os.path.join(HERE, "work", "viewer"))
RUNS = os.path.join(HERE, "work", "e2e")
# bump when the shape of the built data changes, so stale caches are rebuilt
BUILD = 31
# the playable copies and what is read off every frame: slow to make, and the same until the recording changes
FILMS = 8
SID = re.compile(r"^[0-9a-f]{64}$")
MAX_SIDE = 1280

SCENARIOS = {
    "honest": ("Honest recording", True),
    "wrong-pattern": ("Screen shows the wrong pattern", False),
    "tamper-media": ("Video altered after it was committed", False),
    "imu-mismatch": ("Motion data from another recording", False),
    "overlay": ("Pattern pasted onto other footage", False),
    "second-screen": ("Pattern shown on a second display", False),
    "second-screen-flipped": ("Second display, pre-mirrored", False),
}
ANCHOR = {2: "drand", 3: "NIST", 4: "Bitcoin"}

MODELS = {"iPhone17,3": "iPhone 16", "iPhone17,4": "iPhone 16 Plus", "iPhone17,1": "iPhone 16 Pro", "iPhone17,2": "iPhone 16 Pro Max"}
# the poster comes from about two seconds in, when the picture has settled
POSTER_FRAME = 60

locks, locks_guard = {}, threading.Lock()


def lock_for(sid):
    with locks_guard:
        return locks.setdefault(sid, threading.Lock())


def load(path):
    with open(path) as f:
        return json.load(f)


def bundle(sid):
    if not SID.match(sid):
        raise HTTPException(400, "bad session id")
    d = os.path.join(DATA, sid)
    if not os.path.exists(os.path.join(d, "report.json")):
        raise HTTPException(404, "no finished report for this recording")
    return d


def scripted_runs():
    """sha256 of a test run's manifest -> the scenario its folder is named after."""
    out = {}
    if os.path.isdir(RUNS):
        for name in os.listdir(RUNS):
            path = os.path.join(RUNS, name, "manifest.json")
            m = re.match(r"mode(\d)-(.+)-\d{6}$", name)
            if m and os.path.exists(path):
                with open(path, "rb") as f:
                    out[hashlib.sha256(f.read()).hexdigest()] = m.group(2)
    return out


def describe(d, runs):
    with open(os.path.join(d, "manifest.json"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    capture = checks_capture(d)
    model = (capture or {}).get("device_model") or ""
    if rig := projected.describe(capture, digest in runs):
        return rig
    if digest in runs:
        scenario = runs[digest]
        title, honest = SCENARIOS.get(scenario, (scenario.replace("-", " "), None))
        return {"source": "simulated", "scenario": scenario, "title": title, "honest": honest}
    if model.startswith("iPhone"):
        return {"source": "phone", "scenario": None, "title": "Phone recording", "device": MODELS.get(model, model), "honest": None}
    return {"source": "test", "scenario": None, "title": "Test upload", "honest": None}


def checks_capture(d):
    try:
        c = load(os.path.join(d, "capture.json"))
        return picture.usable(c)[0] if isinstance(c, dict) else None
    except (OSError, ValueError):
        return None


def read_manifest(d, report):
    """The manifest in revision 1's shape, and the original if it is a newer one."""
    m = load(os.path.join(d, "manifest.json"))
    return (fast.common(m, report["structural"]), m) if fast.is_fast(m) else (m, None)


def moment(ms):
    """A time that a page can show, or 0: a broken one is no date"""
    return ms if isinstance(ms, (int, float)) and 0 < ms < 4.1e12 else 0  # to the year 2099


def recorded(d, report):
    """When it was filmed, by the phone, and with how many cameras: (start in ms, seconds, cameras). Told even where the examination failed."""
    commits = read_manifest(d, report)[0]["commits"] if report.get("structural") else []
    if commits:
        first, last = commits[0]["body"]["t_start_ms"], commits[-1]["body"]["t_end_ms"]
        return moment(first) or moment(report.get("started")), round((last - first) / 1000, 1), 2 if any(p["kind"] == 2 for c in commits for p in c["body"]["parts"]) else 1
    try:
        m = load(os.path.join(d, "manifest.json"))
        times = [t for b in m.get("blocks") or m.get("commits") or [] for t in [((b.get("block") or {}).get("data") or b.get("body") or {}).get("t_start_ms")] if t]
    except (OSError, ValueError, AttributeError):
        times = []
    times = [t for t in times if moment(t)]
    return (min(times), round((max(times) - min(times)) / 1000, 1), 1) if times else (moment(report.get("started")), 0, 1)


def listing():
    runs, out = scripted_runs(), []
    if not os.path.isdir(DATA):
        return out
    for sid in os.listdir(DATA):
        d = os.path.join(DATA, sid)
        if not SID.match(sid) or not os.path.exists(os.path.join(d, "report.json")):
            continue
        try:
            r = load(os.path.join(d, "report.json"))
            item = {"session": sid, "score": score(r), "verdict": r.get("verdict"), "reasons": r.get("reasons", []), "started": r.get("started"),
                    "situation": situation(r), "checks": check_row(r), "has_video": bool(r.get("content", {}).get("frames")),
                    "ready": os.path.exists(os.path.join(CACHE, sid, "data.json"))}
            item.update(describe(d, runs))
            item["recorded"], item["seconds"], item["cameras"] = recorded(d, r)
            out.append(item)
        except Exception as e:  # one damaged recording must not take the others with it
            print("not listed:", sid[:8], repr(e)[:160], flush=True)
    out.sort(key=lambda x: moment(x["started"]), reverse=True)
    return out


def situation(report):
    c = report.get("content", {})
    return c.get("situation") or {1: "direct", 2: "reflected", 3: "projected"}.get(c.get("mode") or report.get("structural", {}).get("mode"))


def tri(v):
    return "pass" if v is True else "fail" if v is False else "none"


def signal(content, names, old):
    """The examiner's signals; reports from before it had them carry a plain pass instead."""
    if content.get("signals") is None:
        return tri((content.get(old) or {}).get("pass"))
    found = {x["result"] for x in content["signals"] if x["name"] in names}
    return "fail" if "contradicts" in found else "pass" if "supports" in found else "none"


def check_row(report):
    """pass / fail / none (not checked) for each family, in the page's column order."""
    s, c = report.get("structural") or {}, report.get("content") or {}
    named = {x["name"]: x["ok"] for x in s.get("checks", [])}
    media = named.pop("parts", None)
    window = named.pop("timing.window", None)
    return {
        "chain": tri(None if not named or [k for k, ok in named.items() if not ok] == ["online.reached"] else all(named.values())),  # a silent notary is no broken chain
        "window": tri(None if window and report.get("time_confirmed") is False else window),
        "media": tri(media),
        "pattern": signal(c, ("qr", "screen_colour", "light_on_face", "projected_pattern"), "pattern"),
        "motion": signal(c, ("motion",), "motion"),
        "rigid": signal(c, ("own_reflection",), "rigid"),
        "solid": tri(status_flag((report.get("solid") or c.get("solid") or {}).get("status"), "solid", ("flat", "inconsistent"))),
        "life": tri(status_flag((report.get("life") or c.get("life") or {}).get("status"), "signs_found", ("none_found",))),
    }


def status_flag(value, good, bad):
    return True if value == good else False if value in bad else None


def graph(manifest, t0):
    """The session's blocks as nodes and causal links. Times are the notary's for
    ticks and receipts and the phone's for slots and commits."""
    nodes, edges = {}, []

    def node(i, kind, lane, t, label, **detail):
        nodes.setdefault(i, {"id": i, "kind": kind, "lane": lane, "t": None if t is None else round(t - t0, 1), "label": label, **detail})

    def edge(a, b, rel):
        edges.append({"from": a, "to": b, "rel": rel})

    opened = manifest["open"]
    sid = None
    ticks = {}
    for tk in manifest["ticks"]:
        b = tk["body"]
        ticks[(b["witness"], b["seq"])] = dict(b, sig=tk["sig"])
    notaries = []
    for w in [t["witness"] for t in opened["body"]["ticks"]] + [r["body"]["witness"] for r in manifest["receipts"]]:
        if w not in notaries:
            notaries.append(w)
    name = {w: f"Notary {chr(65 + i)}" for i, w in enumerate(notaries)}

    ids = {}

    def tick(ref_w, seq, tid):
        ids[(ref_w, seq)] = tid
        b = ticks.get((ref_w, seq))
        node(tid, "tick", name.get(ref_w, ref_w[:8]), b and b["time_ms"], str(seq), entropy=b and b["entropy"], sig=b and b["sig"], by=ref_w)
        return tid

    commits = manifest["commits"]
    sid = commits[0]["body"]["session"] if commits else None
    if sid is None:
        return {"nodes": [], "edges": [], "notaries": []}
    node(sid, "open", "Session", opened["body"]["client_time_ms"], "open", sig=opened["sig"], by=opened["body"]["session_pk"], device=opened["body"]["device"])
    for t in opened["body"]["ticks"]:
        edge(tick(t["witness"], t["seq"], t["id"]), sid, "tick")
    order = [sid] + [c["body"]["prev"] for c in commits[1:]]
    last = manifest.get("close", {}) and manifest["close"]["body"]["last"]
    commit_ids = order[1:] + ([last] if last else [])
    prev = sid
    for i, c in enumerate(commits):
        b = c["body"]
        cid = commit_ids[i] if i < len(commit_ids) else f"commit-{i}"
        node(cid, "commit", "Session", b["t_end_ms"], str(b["index"]), parts=[{"kind": p["kind"], "hash": p["hash"], "len": p["len"], "file": manifest["parts"].get(p["hash"])} for p in b["parts"]],
             sig=c["sig"], by=opened["body"]["session_pk"])
        edge(prev, cid, "prev")
        prev = cid
        film = f"film-{i}"
        node(film, "film", "Cameras", b["t_end_ms"], str(b["index"]), start=b["t_start_ms"] - t0)
        edge(film, cid, "hash")
        for s in b["slots"]:
            slot = f"slot-{s['index']}"
            node(slot, "slot", "Pattern", s["t_ms"], str(s["index"]), index=s["index"])
            edge(slot, cid, "slot")
            if s["index"] == 0:
                edge(sid, slot, "session")
            for t in s["ticks"]:
                edge(tick(t["witness"], t["seq"], t["id"]), slot, "tick")
            for r in s["receipts"]:
                edge(r, slot, "receipt")
    # a pattern lights every stretch of film it was on screen for, not only the one that first names it
    ups = sorted((s["t_ms"], s["index"]) for c in commits for s in c["body"]["slots"])
    for i, c in enumerate(commits):
        for k, (t, n) in enumerate(ups):
            until = ups[k + 1][0] if k + 1 < len(ups) else float("inf")
            if t < c["body"]["t_end_ms"] and until > c["body"]["t_start_ms"]:
                edge(f"slot-{n}", f"film-{i}", "light")
    receipts = []
    for r in manifest["receipts"]:
        b = r["body"]
        rid = r.get("id") or receipt_id(b)
        node(rid, "receipt", name.get(b["witness"], b["witness"][:8]), b["recv_time_ms"], "receipt", entry=b["entry"], sig=r["sig"], by=b["witness"])
        edge(b["entry"], rid, "entry")
        edge(tick(b["witness"], b["tick_seq"], b["tick_id"]), rid, "tick")
        receipts.append({"notary": name.get(b["witness"]), "entry": b["entry"], "t": b["recv_time_ms"] - t0})
    beacons = {}
    # oldest first, so a beacon sits at the first tick that carried it
    for (w, seq), b in sorted(ticks.items(), key=lambda x: x[1]["time_ms"]):
        for a in b["anchors"]:
            if a["kind"] in ANCHOR and (w, seq) in ids:
                bid = f"{ANCHOR[a['kind']]}-{a['index']}"
                beacons.setdefault(bid, a)
                node(bid, "beacon", "Public beacons", b["time_ms"], f"{ANCHOR[a['kind']]} {a['index']}", value=a["value"][:128])
                edge(bid, ids[(w, seq)], "beacon")
    # what each tick contains: its predecessor, the receipts issued since, and the other
    # notaries' heads. The bundle holds only some ticks, so a link lands on the nearest one
    # held, which the hash chain in between makes equally binding.
    held = {}
    for w, seq in ids:
        if (w, seq) in ticks:
            held.setdefault(w, []).append(seq)
    for w, seqs in held.items():
        seqs.sort()
        for a, b in zip(seqs, seqs[1:]):
            edges.append({"from": ids[(w, a)], "to": ids[(w, b)], "rel": "chain", "skipped": b - a - 1})
        for seq in seqs:
            for a in ticks[(w, seq)]["anchors"]:
                older = [q for q in held.get(a["source"], []) if a["kind"] == 1 and q <= a["index"]]
                if older:
                    edge(ids[(a["source"], max(older))], ids[(w, seq)], "peer")
    for r in manifest["receipts"]:
        b = r["body"]
        later = [q for q in held.get(b["witness"], []) if q > b["tick_seq"]]
        if later:
            edge(r.get("id") or receipt_id(b), ids[(b["witness"], min(later))], "logged")
    known = set(nodes)
    return {"nodes": list(nodes.values()), "edges": [e for e in edges if e["from"] in known and e["to"] in known],
            "notaries": [name[w] for w in notaries], "commit_ids": commit_ids}


def receipt_id(b):
    body = bytes.fromhex(b["witness"]) + bytes.fromhex(b["entry"]) + b["recv_time_ms"].to_bytes(8, "big") + b["tick_seq"].to_bytes(8, "big") + bytes.fromhex(b["tick_id"])
    return hashlib.sha256(b"boreal/v1/receipt\x00" + body).hexdigest()


def fast_view(raw, report, t0):
    """graph, slots and commits of a revision-2 recording, in the form the page takes.

    One turn per front camera frame. Commits holding only motion or the back camera are
    folded into the next frame's commit, which their hash chain binds just as firmly."""
    blocks = fast.index(raw)
    # beacons carry no signature
    known = {fast.block_id(b["block"]): b.get("sig") for b in raw["blocks"]}
    links = {i: {} for i in blocks}
    for i, b in blocks.items():
        for link in b["links"]:
            links[i].setdefault(link["rel"], []).append(link["id"])
    sid, me = report["session"], report["session_pk"]
    of = lambda kind: sorted((i for i, b in blocks.items() if b["kind"] == kind), key=lambda i: (blocks[i]["seq"], blocks[i]["time_ms"]))
    chain = sorted((i for i in of("commit") if blocks[i]["author"] == me), key=lambda i: blocks[i]["seq"])
    shown = [i for i in chain if "video" in links[i]]
    if not shown:  # no picture was signed: the rest is still told, by the commits there are
        at = [blocks[i]["data"]["t_start_ms"] - t0 for i in chain]
        return {"nodes": [], "edges": [], "notaries": []}, [], [{"index": k, "start": a, "end": b} for k, (a, b) in enumerate(zip(at, at[1:] + [at[-1] + 33] if at else []))]
    # the frame commit that a folded one leads into, and the last one before it
    into, before, nxt = {}, {}, None
    for i in reversed(chain):
        nxt = i if "video" in links[i] else nxt
        into[i] = nxt
    last = None
    for i in chain:
        last = i if "video" in links[i] else last
        before[i] = last
    number = {i: k for k, i in enumerate(shown)}
    notaries = []
    for i in links[sid].get("tick", []) + of("tick"):
        if i in blocks and blocks[i]["author"] not in notaries:
            notaries.append(blocks[i]["author"])
    name = {w: f"Notary {chr(65 + k)}" for k, w in enumerate(notaries)}
    nodes, edges, seen = {}, [], set()

    def node(i, kind, lane, t, label, **detail):
        nodes.setdefault(i, {"id": i, "kind": kind, "lane": lane, "t": round(t - t0, 1), "label": label, **detail})

    def edge(a, b, rel, **more):
        if a and b and a != b and (a, b, rel) not in seen:
            seen.add((a, b, rel))
            edges.append({"from": a, "to": b, "rel": rel, **more})

    node(sid, "open", "Session", blocks[sid]["time_ms"], "open", sig=known.get(sid), by=me, device=blocks[sid]["data"]["device"])
    ticks = sorted(of("tick"), key=lambda i: blocks[i]["time_ms"])
    held = {}
    for i in ticks:
        b = blocks[i]
        node(i, "tick", name[b["author"]], b["time_ms"], str(b["seq"]), entropy=b["data"]["entropy"], sig=known.get(i), by=b["author"])
        if held.get(b["author"]):
            edge(held[b["author"]][-1], i, "chain", skipped=b["seq"] - blocks[held[b["author"]][-1]]["seq"] - 1)
        held.setdefault(b["author"], []).append(i)
        for peer in links[i].get("tick", []):
            if peer in blocks:
                edge(peer, i, "peer")
    for i in links[sid].get("tick", []):
        edge(i, sid, "tick")

    slots = [i for i in of("slot") if blocks[i]["author"] == me]
    starts = [blocks[i]["time_ms"] for i in slots]
    made = fast.hash_times(raw, blocks)
    frame_at = [blocks[i]["data"]["t_start_ms"] for i in shown]
    ends = frame_at[1:] + [frame_at[-1] + 33]
    prev = sid
    for k, i in enumerate(shown):
        b = blocks[i]
        parts = [{"kind": fast.PART_KIND.get(link["rel"], 9), "hash": link["id"], "len": link["len"], "file": (raw.get("files") or {}).get(link["id"])} for link in b["links"] if link["rel"] in fast.PART_KIND]
        node(i, "commit", "Session", made.get(i, b["time_ms"]), str(k), parts=parts, sig=known.get(i), by=me)
        edge(prev, i, "prev")
        prev = i
        node(f"film-{k}", "film", "Cameras", frame_at[k], str(k), start=frame_at[k] - t0)
        edge(f"film-{k}", i, "hash")
        up = int(np.searchsorted(starts, frame_at[k], side="right")) - 1
        if up >= 0:
            edge(f"slot-{blocks[slots[up]]['seq']}", f"film-{k}", "light")
    receipts = {}
    for i in of("receipt"):
        entry = links[i]["entry"][0]
        receipts[(blocks[i]["author"], entry)] = i
        if entry in number or entry == sid:
            node(i, "receipt", name.get(blocks[i]["author"], "?"), blocks[i]["time_ms"], "receipt", entry=entry, sig=known.get(i), by=blocks[i]["author"])
            edge(entry, i, "entry")
            for t in links[i].get("tick", []):
                if t in blocks:
                    edge(t, i, "tick")
            later = next((t for t in held.get(blocks[i]["author"], []) if blocks[t]["time_ms"] > blocks[i]["time_ms"]), None)
            edge(i, later, "logged")
    rep = {q["index"]: q for q in report["slots"]}
    out, newest = [], {}
    for i in slots:
        b = blocks[i]
        own = f"slot-{b['seq']}"
        node(own, "slot", "Pattern", b["time_ms"], str(b["seq"]), index=b["seq"])
        for p in links[i].get("prev", []):
            edge(sid if p == sid else f"slot-{blocks[p]['seq']}" if p in blocks else None, own, "session" if p == sid else "prev")
        for t in links[i].get("tick", []):
            if t in blocks:
                edge(t, own, "tick")
                newest[blocks[t]["author"]] = t
        for r in links[i].get("receipt", []):
            if r in blocks:
                entry = links[r]["entry"][0]
                edge(receipts.get((blocks[r]["author"], entry if entry == sid else before.get(entry))), own, "receipt")
        for c in links[i].get("latest", []):
            edge(sid if c == sid else before.get(c), own, "latest")
        for x in links[i].get("beacon", []):
            if x in blocks:
                beacon(node, blocks, x, b["time_ms"])
                edge(x, own, "beacon")
        q = rep.get(b["seq"], {})
        out.append({"index": b["seq"], "commit": None, "t": b["time_ms"] - t0, "rgb": q.get("rgb"), "rgb2": q.get("rgb2"), "color": q.get("color_name"), "qr": q.get("qr"), "qr2": None,
                    "seed": q.get("seed"), "window": q.get("window_ms"),
                    "bounds": [{"notary": w[:8], "tick": blocks[t]["seq"], "after": blocks[t]["time_ms"] - t0} for w, t in sorted(newest.items(), key=lambda x: notaries.index(x[0]))]})
    for c in chain:
        for q in links[c].get("slot", []):
            if q in blocks:
                edge(f"slot-{blocks[q]['seq']}", into[c], "slot")
    for i in ticks:
        for x in links[i].get("beacon", []):
            if x in blocks:
                beacon(node, blocks, x, blocks[i]["time_ms"])
                edge(x, i, "beacon")
                for t in links[x].get("tick", []):
                    if t in blocks:
                        edge(t, x, "stamp")
    edges = [e for e in edges if e["from"] in nodes and e["to"] in nodes]
    return ({"nodes": list(nodes.values()), "edges": edges, "notaries": [name[w] for w in notaries], "commit_ids": shown}, out,
            [{"index": k, "start": a - t0, "end": b - t0} for k, (a, b) in enumerate(zip(frame_at, ends))])


def beacon(node, blocks, i, t):
    b = blocks[i]
    source = b["data"]["source"].split("/")
    title = source[-1] if source[0] in ("rfc3161", "roughtime", "ots") else {"nist": "NIST"}.get(source[0], source[0])
    node(i, "beacon", "Public beacons", t, title, value=b["data"]["value"][:128])


def slots_of(manifest, report, t0):
    """Per slot and notary: when its randomness was published and when the
    commitment to its pixels was received, both on that notary's clock."""
    ticks = {(t["body"]["witness"], t["body"]["seq"]): t["body"]["time_ms"] for t in manifest["ticks"]}
    got = {}
    for r in manifest["receipts"]:
        got[(r["body"]["witness"], r["body"]["entry"])] = r["body"]["recv_time_ms"]
    commits = [c["body"] for c in manifest["commits"]]
    ids = [c["prev"] for c in commits[1:]] + ([manifest["close"]["body"]["last"]] if manifest.get("close") else [])
    rep = {s["index"]: s for s in report["structural"]["slots"]}
    out = []
    for i, c in enumerate(commits):
        for s in c["slots"]:
            r = rep.get(s["index"], {})
            bounds = []
            for t in s["ticks"]:
                a, b = ticks.get((t["witness"], t["seq"])), got.get((t["witness"], ids[i])) if i < len(ids) else None
                if a is not None and b is not None:
                    bounds.append({"notary": t["witness"][:8], "tick": t["seq"], "after": a - t0, "before": b - t0})
            out.append({"index": s["index"], "commit": i, "t": s["t_ms"] - t0, "rgb": r.get("rgb"), "color": r.get("color_name"),
                        "qr": r.get("qr"), "qr2": r.get("qr2"), "seed": r.get("seed"), "window": r.get("window_ms"), "bounds": bounds})
    return sorted(out, key=lambda s: s["index"])


def r3(values, n=3):
    return [None if v is None or not math.isfinite(v) else round(float(v), n) for v in values]


def outline(layout, capture, h):
    """The reflected screen's corners in the picture."""
    screen = (capture or {}).get("screen") or {}
    w = layout.width / 2.0
    hh = float(screen.get("height_mm") or layout.width * 2.167) / 2.0 if layout.metric else 1.0835
    return rigid.apply_h(h, np.array([[-w, hh], [w, hh], [w, -hh], [-w, -hh]], float))


def encoder(path, w, h, fps):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
        stdin=subprocess.PIPE)


def settle(out_dir, frames, names, mbit=3):
    """The playable copies at the rate they were filmed at, and small enough for two of them over a slow link."""
    steps = np.diff(frames["walls"])
    gap = float(np.median(steps[steps > 0])) if (steps > 0).any() else 33.3
    fps = float(min((24, 30, 60), key=lambda f: abs(f - 1000 / gap)))
    jobs = []
    for name in names:
        path = os.path.join(out_dir, name)
        # read as so many frames a second, whatever the first copy says
        jobs.append((path, subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-r", f"{fps:.0f}", "-i", path, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-maxrate", f"{mbit}M", "-bufsize", f"{2 * mbit}M",
             "-g", f"{fps:.0f}", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", path + ".part"])))
    if any([p.wait() for _, p in jobs]):
        raise RuntimeError("could not encode the playback copies")
    for path, _ in jobs:
        os.replace(path + ".part", path)
    frames["fps"] = fps


def trace(d, manifest, report, capture, out_dir):
    """One pass over the video: a browser-playable copy and per-frame readings."""
    session = report["structural"]["session"]
    collector, flow = rigid.Collector(capture), picture.Flow(capture)
    layout = collector.layout
    slots, reads = sorted(report["structural"]["slots"], key=lambda q: q["index"]), []
    texts, index = {t: which for t, (_, which) in picture.symbol_index(slots).items()}, align.code_spans(slots)[0]
    walls, quads, seen, below, tint, count = [], [], [], [], [], []
    two = any("rgb2" in s for s in report["structural"]["slots"])
    enc = size = None
    video = os.path.join(out_dir, "play.mp4")
    frames = picture.iter_frames(d, manifest, out_dir)
    for wall, frame in frames:
        h, w = frame.shape[:2]
        if enc is None:
            scale = min(1.0, MAX_SIDE / max(h, w))
            size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
            enc = encoder(video, *size, 30.0)
            cv2.imwrite(os.path.join(out_dir, "poster.jpg"), cv2.resize(frame, size), [cv2.IMWRITE_JPEG_QUALITY, 82])
        elif len(walls) == POSTER_FRAME:
            cv2.imwrite(os.path.join(out_dir, "poster.jpg"), cv2.resize(frame, size), [cv2.IMWRITE_JPEG_QUALITY, 82])
        flow.push(wall, frame)
        walls.append(wall)
        found = [(t, q) for t, q in picture.read_qr(frame) if picture.is_alethes_qr(t, session)]
        ours = [(texts.get(t), q) for t, q in found]
        reads.append([index.get(t, -1) for t, _ in found])  # -1: a code of this app that nobody issued
        count.append(sum(1 for w_, _ in ours if w_ is not None))
        quad = colour = lower = None
        if ours:
            loc = rigid.locate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), ours, layout)
            collector.push(wall, frame, loc)
            hm = loc["h"] if loc["located"] else rigid.fallback_h(ours, layout)
            # as the examiner measures it: each half by itself, and only where the screen was really found
            if not two:
                colour = picture.screen_colour(frame, hm, layout, None if loc["located"] else layout.colour_patches[:1])
            elif loc["located"]:
                colour, lower = picture.half_colour(frame, hm, layout, 0), picture.half_colour(frame, hm, layout, 1)
            if loc["located"]:
                quad = outline(layout, capture, hm) / [w, h]
        quads.append(None if quad is None else r3(np.ravel(quad), 4))
        seen.append(None if colour is None else [int(np.clip(v, 0, 255)) for v in colour])
        below.append(None if lower is None else [int(np.clip(v, 0, 255)) for v in lower])
        t, _ = picture.face_colour(frame)
        tint.append([int(np.clip(v, 0, 255)) for v in t])
        enc.stdin.write(cv2.resize(frame, size).tobytes())
    if enc is None:
        return None, None, None
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("could not encode the playback copy")
    return {"walls": walls, "quad": quads, "screen": seen, **({"screen2": below} if two else {}), "scene": tint, "qr": count, "reads": reads, "width": size[0], "height": size[1], "fps": 30.0}, flow.rows, collector


def second_view(d, manifest, walls, out_dir):
    """The other camera's video, resampled onto the primary's frames so one
    playhead drives both."""
    files = picture.part_files(d, manifest, 2)
    if not files:
        return None, []
    enc = size = held = None
    times, flow, own, n, at = [], picture.Flow(), [], 0, []  # own: which picture of the rear film each one is, -1 for none; at: when each of that film was taken

    def frames():
        if picture.part_files(d, manifest, 4):
            for t, frame in picture.iter_frames(d, manifest, out_dir, kind=2, init_kind=4, name="video2.mp4"):
                flow.push(t, frame)
                at.append(t)
                yield t, frame
            return
        for commit, path in files:
            for t, frame in picture._decode(path, commit["t_start_ms"] - align.BACK_LEAD_MS):
                flow.push(t, frame)
                at.append(t)
                yield t, frame

    steps = np.diff(walls)
    source, half = frames(), float(np.median(steps[steps > 0])) / 2 if (steps > 0).any() else 17
    upcoming, pace, cut = next(source, None), pace_of.Pace(), False  # cut: nothing was taken for long between the picture held and the next
    if upcoming is None:
        return None, []
    pace.broke(upcoming[0] / 1000)
    for wall in walls:
        while upcoming is not None and upcoming[0] <= wall + half:
            n += held is not None
            held, upcoming = upcoming, next(source, None)
            cut = upcoming is not None and pace.broke(upcoming[0] / 1000)
        t, frame = held or upcoming
        off = held is None or wall - t > (half if cut else 250 if upcoming is not None else 100)  # it had not begun or was done, or the recorder dropped it, as it does when the phone gets too warm
        if enc is None:
            h, w = frame.shape[:2]
            scale = min(1.0, MAX_SIDE / max(h, w))
            size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
            enc = encoder(os.path.join(out_dir, "play2.mp4"), *size, 30.0)
        enc.stdin.write(cv2.resize(frame, size).tobytes())
        times.append(abs(t - wall))
        own.append(-1 if off else n)
    for _ in source:  # what it took after the last picture of the other
        pass
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("could not encode the second video")
    return {"width": size[0], "height": size[1], "offset_ms_median": round(float(np.median(times)), 1), "own": own, "at": at}, flow.rows


def films(d, manifest, report, capture, out_dir):
    """trace() and second_view(), kept apart from the rest so that a new report does not encode the videos again."""
    path = os.path.join(out_dir, "films.pkl")
    key = (FILMS, os.path.getmtime(os.path.join(d, "manifest.json")), *([projected.FILMS] if projected.is_rig(report) else []))
    if os.path.exists(path):
        with open(path, "rb") as f:
            kept = pickle.load(f)
        if kept["key"] == key and all(os.path.exists(os.path.join(out_dir, n)) for n in kept["files"]):
            return kept["made"]
    if projected.is_rig(report):
        frames, rows, second, back = projected.films(d, manifest, picture, encoder, out_dir)
    else:
        frames, rows, _ = trace(d, manifest, report, capture, out_dir)
        second, back = second_view(d, manifest, frames["walls"], out_dir) if frames else (None, [])
    if frames:
        # a projected pattern changes everywhere at once, and smears at the usual rate
        settle(out_dir, frames, ["play.mp4"] + ["play2.mp4"] * bool(second), 12 if projected.is_rig(report) else 3)
    made = frames, rows, second, back
    with open(path + ".part", "wb") as f:
        pickle.dump({"key": key, "files": ["play.mp4"] * bool(frames) + ["play2.mp4"] * bool(second), "made": made}, f)
    os.replace(path + ".part", path)
    return made


def windows(report, t0):
    """What the examiner verified for every frame: the commit that covers it, and each notary's own window."""
    frames = (report.get("frame_bounds") or {}).get("frames")
    ids = {s["index"]: s["commit"] for s in (report.get("structural") or {}).get("segments") or []}
    return frames and [{"commit": f["commit"], "id": ids.get(f["commit"]), "seen": bool(f.get("seen")), "slot": f.get("slot"), "by": [{"notary": n, "after": b["not_before_ms"] - t0, "before": b["not_after_ms"] - t0} for n, b in f["by_notary"].items()
                                                      if b.get("not_before_ms") is not None and b.get("not_after_ms") is not None]} for f in frames]


def build(sid):
    d = bundle(sid)
    out_dir = os.path.join(CACHE, sid)
    path = os.path.join(out_dir, "data.json")
    stamp = stamp_of(d)
    if os.path.exists(path):
        data = load(path)
        if data.get("stamp") == stamp:
            return data
    os.makedirs(out_dir, exist_ok=True)
    report, capture = load(os.path.join(d, "report.json")), checks_capture(d)
    if not report.get("structural"):
        raise HTTPException(409, "the examination did not get as far as a report for this recording")
    manifest, raw = read_manifest(d, report)
    commits = manifest["commits"]
    # playback has no gaps between segments, so frames carry their own capture times
    t0 = commits[0]["body"]["t_start_ms"] if commits else recorded(d, report)[0]
    frames, rows, second, back = films(d, manifest, report, capture, out_dir)
    if raw:
        tree, slots, turns = fast_view(raw, report["structural"], t0)
    else:
        tree, slots = graph(manifest, t0), slots_of(manifest, report, t0)
        turns = [{"index": c["body"]["index"], "start": c["body"]["t_start_ms"] - t0, "end": c["body"]["t_end_ms"] - t0} for c in commits]
    data = {"bounds": windows(report, t0), "stamp": stamp, "session": sid, "t0": t0, **describe(d, scripted_runs()), "situation": situation(report), "checks": check_row(report),
            "capture": {k: (capture or {}).get(k) for k in ("device_model", "frame", "screen", "layout")},
            "report": {k: v for k, v in report.items() if k not in ("trace", "frame_bounds")}
            | {"frame_bounds": {"display_latency_ms": (report.get("frame_bounds") or {}).get("display_latency_ms")}},
            "slots": slots, "graph": tree,
            "commits": turns,
            "protocol": 2 if raw else 1, "second": None, "frames": None, "align": []}
    if frames:
        walls, reads = frames.pop("walls"), frames.pop("reads")
        data["unissued"] = [round(float(w - t0), 1) for w, r in zip(walls, reads) for k in r if k < 0]
        reads = [[k for k in r if k >= 0] for r in reads]
        frames["t"] = r3([w - t0 for w in walls], 1)
        data["frames"] = frames
        data["second"] = second and {**second, **({"at": r3([t - t0 for t in second["at"]], 1)} if "at" in second else {})}
        if projected.is_rig(report):
            data["rig"] = True
            return keep(path, data)
        imu = picture.read_imu(d, manifest)
        capture = picture.clocked(picture.usable(capture)[0], picture.signed_origin(d, manifest), walls[0])
        ordered = sorted(report["structural"]["slots"], key=lambda q: q["index"])
        wall = align.imu_wall(imu, capture, walls[0]) if len(imu) else None
        data["align"] = align.compare(t0, ordered, rows, back, imu, wall, walls, frames["scene"], frames["screen"], reads)
    return keep(path, data)


def keep(path, data):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)
    return data


SIGNALS_PY = os.environ.get("ALETHES_SIGNALS_PY", os.path.join(HERE, ".venv-vitals", "bin", "python"))


def signals(sid, make=False):
    """Face signals from signals.py, or None until they have been extracted."""
    path = os.path.join(CACHE, sid, "signals.json")
    fresh = os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(os.path.join(DATA, sid, "manifest.json"))
    if not fresh and make and os.path.exists(SIGNALS_PY):
        r = subprocess.run([SIGNALS_PY, os.path.join(HERE, "signals.py"), os.path.join(DATA, sid), path], capture_output=True, text=True, cwd=HERE)
        fresh = r.returncode == 0
        if not fresh:
            print("no signals for", sid[:8], r.stderr[-200:], flush=True)
    return load(path) if fresh else None


def keep_ready():
    """Prepares phone recordings as they are examined, so the browser opens them at once."""
    while True:
        for r in listing():
            if r["source"] == "phone" and r["has_video"]:
                try:
                    with lock_for(r["session"]):
                        build(r["session"])
                        if r["situation"] != "projected":
                            signals(r["session"], make=True)
                except Exception as e:
                    print("could not prepare", r["session"][:8], str(getattr(e, "detail", e))[:200], flush=True)
        time.sleep(10)


router = APIRouter()


@router.get("/viewer/api/recordings")
def api_list():
    return listing()


def has_scene(sid):
    """Whether scene3d.py rebuilt this recording well enough to show."""
    path = os.path.join(DATA, sid, "work", "scene.json")
    return os.path.exists(path) and load(path)["shown"] and not scene3d.outdated(os.path.join(DATA, sid), path)


def film_fps(sid, name):
    """The rate of a film as put together for the examiner: readings that name no capture time are placed by it"""
    path = os.path.join(DATA, sid, "work", name)
    return (cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30) if os.path.exists(path) else None


def slim(data):
    """What the page reads. Signatures, keys and whole hashes do not compress, and were nine tenths of what it waited for; bundle and report keep them."""
    def only(rows, *keys):
        return [{k: r[k] for k in keys if k in r} for r in rows]

    short, g, r, bounds = (lambda i: i and i[:16]), data["graph"], data["report"], data.get("bounds")
    kind = {n["id"]: n["kind"] for n in g["nodes"]}
    nodes = [{k: short(v) if k in ("id", "entry", "by") else v for k, v in n.items() if k in ("id", "kind", "t", "label", "index", "entry", "by")}
             for n in g["nodes"] if n["kind"] in ("commit", "slot", "beacon") or n["kind"] == "receipt" and not bounds]
    out = data | {"graph": {"nodes": nodes, "edges": [dict(e, **{"from": short(e["from"]), "to": short(e["to"])}) for e in g["edges"] if e["rel"] == "beacon" and kind.get(e["to"]) == "slot"]}}
    if bounds:
        out["bounds"] = [dict(b, id=short(b["id"])) for b in bounds]
    out["slots"] = [{k: v for k, v in q.items() if k not in ("seed", "qr", "qr2")} for q in data["slots"]]
    if s := r.get("structural"):
        out["report"] = r | {"structural": {k: v for k, v in s.items() if k not in ("segments", "slots")} | {"slots": only(s.get("slots") or [], "t_ms", "epoch", "epoch2", "torch_level")}}
    return out


@router.get("/viewer/api/recordings/{sid}")
def api_one(sid: str):
    if SID.match(sid) and os.path.exists(q := os.path.join(DATA, sid, "report.json")) and not (r := load(q)).get("structural") and r.get("verdict") == "error":
        raise HTTPException(409, "its examination failed before anything was checked.")
    with lock_for(sid):
        body = json.dumps(finite(slim(made := build(sid)) | {"signals": signals(sid), "scene": has_scene(sid), "shape": projected.has_shape(os.path.join(DATA, sid)), "confidence": any(grain.wanted({"noise": made["report"].get(k)}) for k in confidence.CAMERAS.values()), "matches": any((extra(sid, "matches.json") or {}).get("points") or []), "turned": bool((extra(sid, "turned.json") or {}).get("t")), "edits": extra(sid, "tamper.json") is not None, "edits2": extra(sid, "tamper2.json") is not None, "score": score(made["report"]), "film_fps": [film_fps(sid, x) for x in ("video.mp4", "video2.mp4")]}), separators=(",", ":"), allow_nan=False).encode()
    return Response(gzip.compress(body, 5), media_type="application/json", headers={"Content-Encoding": "gzip"})


def stamp_of(d):
    """Which examination a page was made from"""
    return f"{BUILD}:{os.path.getmtime(os.path.join(d, 'report.json'))}"


def extra(sid, name, asked=None):
    """What grain.json, confidence.json or a tamper.json holds, while it belongs to the film and the examination the page shows (`asked` is its stamp); else nothing"""
    d = os.path.join(DATA, sid)
    file = os.path.join(d, "work", name)
    if not os.path.exists(file) or (asked and asked != stamp_of(d)):
        return None
    told = made_.told(file)
    ours = {"grain.json": grain.fits, "confidence.json": confidence.fits}.get(name)
    return {**(told or {}), "v": str(os.stat(file).st_mtime_ns)} if (ours(load(os.path.join(d, "report.json")), told) if ours else {"matches.json": matches, "turned.json": turned}.get(name, tamper).fits(d, told)) else None


OWN = ("scene.json", "scene.bin", "turned.mp4", "wall.jpg", "wallmask.png", projected.SHAPE)
EXTRA = ("grain.json", "confidence.json", "matches.json", "turned.json", "tamper.json", "tamper2.json")
GRAIN = re.compile(r"(?:grain-(\d{1,4})(?P<thin>-thin)?\.jpg|(?P<of>tamper2?)-(?P<n>\d{1,4})\.png)")


def thinned(path):
    """Every second dot of every second line, for a film that is playing. Dots are left out and not blended, which would wash the grain away."""
    got, body = cv2.imencode(".jpg", cv2.imread(path)[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 75])
    return Response(body.tobytes(), media_type="image/jpeg")


@router.get("/viewer/api/recordings/{sid}/{name}")
def api_file(sid: str, name: str, stamp: str | None = None, v: str | None = None):
    if SID.match(sid) and name in EXTRA:
        if (told := extra(sid, name, stamp)) is None:
            raise HTTPException(404, "not made for this examination yet")
        return Response(gzip.compress(json.dumps(finite(told), separators=(",", ":")).encode(), 5), media_type="application/json", headers={"Cache-Control": "no-store", "Content-Encoding": "gzip"})
    if SID.match(sid) and (q := GRAIN.fullmatch(name)):
        path = os.path.join(DATA, sid, "work", *(("grain", f"{int(q[1])}.jpg") if q[1] else (q["of"], f"{int(q['n'])}.png")))
        made_by = os.path.join(DATA, sid, "work", "grain.json" if q[1] else q["of"] + ".json")
        if os.path.exists(path) and os.path.exists(made_by) and (v is None or v == str(os.stat(made_by).st_mtime_ns)):
            return thinned(path) if q["thin"] else FileResponse(path)
        raise HTTPException(404, "not of the examination asked for")
    if not SID.match(sid) or name not in ("play.mp4", "play2.mp4", "poster.jpg", *OWN):
        raise HTTPException(404, "no such file")
    path = os.path.join(DATA, sid, "work", name) if name in OWN else os.path.join(CACHE, sid, name)
    if not os.path.exists(path):
        raise HTTPException(404, "not prepared yet")
    return FileResponse(path)


@router.get("/viewer")
def page():
    # the script and the styles are fetched again whenever they change
    with open(os.path.join(HERE, "viewer", "index.html")) as f:
        html = f.read()
    for name in ("app.js", "scene.js", "turned.js", "rig.js", "style.css"):
        html = html.replace(f"static/{name}", f"static/{name}?v={int(os.path.getmtime(os.path.join(HERE, 'viewer', name)))}")
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-cache"})


def mount(app):
    app.include_router(router)
    app.mount("/viewer/static", StaticFiles(directory=os.path.join(HERE, "viewer")), name="viewer-static")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--build", nargs="*", metavar="SID")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    if args.build is not None:
        for sid in args.build or [r["session"] for r in listing()]:
            try:
                r = build(sid)
                print(sid[:8], r["title"], "ok" if r["frames"] else "no video")
            except Exception as e:
                print(sid[:8], "failed:", str(getattr(e, "detail", e))[:200])
    else:
        app = FastAPI(title="Alethes viewer")
        mount(app)
        threading.Thread(target=keep_ready, daemon=True).start()
        app.get("/")(lambda: RedirectResponse("/viewer"))
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
