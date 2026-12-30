"""Revision-2 bundles (manifest version 2: blocks, docs/PROTOCOL.md).

`common()` puts one into the form the content checks take for revision 1, so
they need not know which revision a recording is. `frame_bounds()` says, for
each frame, between which two notary times it can have been made.
"""
import hashlib
import struct

import numpy as np

KIND = {"beacon": 1, "tick": 2, "receipt": 3, "open": 4, "commit": 5, "close": 6, "slot": 7}
REL = {"prev": 1, "session": 2, "tick": 3, "receipt": 4, "beacon": 5, "entry": 6, "slot": 7, "latest": 8,
       "init": 16, "video": 17, "video2": 18, "imu": 19, "synthetic": 20, "info": 21, "depth": 22, "init2": 23}
# part kinds of the common form: revision 1's four, then what it had no number for
PART_KIND = {"init": 0, "video": 1, "video2": 2, "imu": 3, "init2": 4, "depth": 5, "synthetic": 6, "info": 7}
# a frame belongs to the commit that started no later than this after it
FRAME_SLACK_MS = 8.0


def is_fast(manifest):
    return isinstance(manifest, dict) and manifest.get("version") == 2 and "blocks" in manifest


def _str(s):
    raw = s.encode() if isinstance(s, str) else s
    return struct.pack(">I", len(raw)) + raw


def _data(kind, d):
    if kind == "tick":
        return bytes.fromhex(d["entropy"]) + bytes.fromhex(d["root"]) + struct.pack(">I", d["count"])
    if kind == "commit":
        return struct.pack(">Q", d["t_start_ms"])
    if kind == "open":
        return (struct.pack(">BBBII", d["version"], d["mode"], d["emitters"], d["slot_ms"], d["segment_ms"])
                + bytes.fromhex(d["nonce"]) + _str(d["device"]))
    if kind == "beacon":
        return _str(d["source"]) + _str(bytes.fromhex(d["value"]))
    if kind == "receipt":
        return bytes.fromhex(d.get("salt", ""))
    return b""


def block_id(block):
    """The id of a structured block from its JSON form (section 3)."""
    enc = struct.pack(">B", KIND[block["kind"]]) + bytes.fromhex(block["author"]) + struct.pack(">QQ", block["seq"], block["time_ms"])
    enc += struct.pack(">I", len(block["links"]))
    for link in block["links"]:
        enc += struct.pack(">B", REL[link["rel"]]) + bytes.fromhex(link["id"]) + struct.pack(">Q", link["len"])
    enc += _str(_data(block["kind"], block["data"]))
    return hashlib.sha256(b"boreal/2/block\x00" + enc).hexdigest()


def told(author, seq, hash_):
    """What a receipt names in a session of version 3 or later: the notary was sent a block's number and hash only."""
    return hashlib.sha256(b"boreal/3/entry\x00" + bytes.fromhex(author) + struct.pack(">Q", seq) + bytes.fromhex(hash_)).hexdigest()


def index(manifest):
    """Every block by its id. A receipt's entry link leads to the block it is for, and nowhere if it names none the way the session says it does."""
    blocks = {block_id(b["block"]): b["block"] for b in manifest["blocks"]}
    version = next((b["data"]["version"] for b in blocks.values() if b["kind"] == "open"), 2)
    meant = {told(b["author"], b["seq"], i) if version >= 3 else i: i for i, b in blocks.items() if b["kind"] in ("open", "commit", "close")}
    for i, b in blocks.items():
        if b["kind"] == "receipt":
            links = [{**l, "id": meant.get(l["id"], "")} if l["rel"] == "entry" else l for l in b["links"]]
            blocks[i] = {**b, "links": links}
    return blocks


def common(manifest, report, blocks=None):
    """The revision-1 shape of a revision-2 manifest: commits in chain order
    with their raw parts, and the file of each part. Only what the verifier's
    report lists is taken, so nothing outside the verified chain gets in."""
    blocks = index(manifest) if blocks is None else blocks
    commits = []
    segment = next((b["data"]["segment_ms"] for b in blocks.values() if b["kind"] == "open"), 33)
    for seg in sorted(report["segments"], key=lambda s: s["index"]):
        block = blocks.get(seg["commit"])
        if block is None or block["kind"] != "commit":
            raise RuntimeError(f"commit {seg['commit'][:16]} of the verifier's report is not in the manifest")
        commits.append({"body": {
            "index": seg["index"],
            "id": seg["commit"],
            "t_start_ms": block["data"]["t_start_ms"],
            "t_end_ms": block["time_ms"],
            "parts": [{"hash": p["id"], "kind": PART_KIND[p["rel"]], "len": p["len"]} for p in seg["parts"] if p["rel"] in PART_KIND],
        }})
    # a hash is made some time after its film ends, so a frame lasts until its camera's next one
    for kind in (PART_KIND["video"], PART_KIND["video2"]):
        mine = [c["body"] for c in commits if any(p["kind"] == kind for p in c["body"]["parts"])]
        for body, after in zip(mine, mine[1:] + [None]):
            body["t_end_ms"] = after["t_start_ms"] if after else body["t_start_ms"] + segment
    return {"version": 2, "commits": commits, "parts": dict(manifest.get("files") or {})}


def spans(report, blocks):
    """For each notary, by its own clock: from the first of its ticks that a pattern rests on to its last receipt for a picture. {notary: [ms, ms]}"""
    slots = sorted((b for b in blocks.values() if b["kind"] == "slot" and b["author"] == report["session_pk"]), key=lambda b: b["seq"])
    first, last = {}, {}
    for slot in slots:
        for link in slot["links"]:
            tick = blocks.get(link["id"]) if link["rel"] == "tick" else None
            if tick is not None:
                first.setdefault(tick["author"], tick["time_ms"])
    films = {seg["commit"] for seg in report["segments"] if any(p["rel"] in ("video", "video2") for p in seg["parts"])}
    signed = {}
    for b in blocks.values():
        if b["kind"] == "receipt":
            entry = next((l["id"] for l in b["links"] if l["rel"] == "entry"), None)
            if entry in films:
                k = (b["author"], entry)
                signed[k] = min(b["time_ms"], signed.get(k, b["time_ms"]))
    for (n, _), t in signed.items():
        last[n] = max(t, last.get(n, t))
    return {n: [first[n], last[n]] for n in first if n in last and last[n] > first[n]}


def hash_times(manifest, blocks=None):
    """When each front frame's hash was really made: {commit id: ms}. Empty where the commits say so
    themselves. Recordings from before they did claim the end of the film they cover; the back
    camera's hashes and the motion's did not have to, so the time those took to be signed is taken
    off the frame's signature."""
    blocks = index(manifest) if blocks is None else blocks
    segment = next((b["data"]["segment_ms"] for b in blocks.values() if b["kind"] == "open"), 33)
    signed, frames, others = {}, {}, {}
    for i, b in blocks.items():
        if b["kind"] == "receipt":
            entry = next(l["id"] for l in b["links"] if l["rel"] == "entry")
            signed.setdefault(entry, {})[b["author"]] = b["time_ms"]
        elif b["kind"] == "commit":
            (frames if any(l["rel"] == "video" for l in b["links"]) else others)[i] = b

    def capped(b):
        return segment <= b["time_ms"] - b["data"]["t_start_ms"] <= segment + 1
    if sum(map(capped, frames.values())) <= 0.8 * len(frames):
        return {}
    took = {}
    for i, b in others.items():
        if not capped(b):
            for n, at in signed.get(i, {}).items():
                took.setdefault(n, []).append(max(0, at - b["time_ms"]))
    usual = {n: float(np.median(v)) for n, v in took.items()}
    # a frame that only notaries without a usual time have signed keeps the time it was given
    return {i: max([b["time_ms"], *([min(q)] if (q := [at - usual[n] for n, at in signed.get(i, {}).items() if n in usual]) else [])]) for i, b in frames.items()}


def frame_bounds(manifest, report, frame_times, latency_ms=0.0, blocks=None, seen=None):
    """For each frame and notary: the publication of the newest tick behind the
    pattern on screen at that moment, and the receipt of the commit that holds
    the frame. Both are that notary's own clock. The frame was made between the two.
    `seen` names, per frame, the newest slot found in its picture; elsewhere the
    schedule and the fitted lateness say which one was on screen."""
    blocks = index(manifest) if blocks is None else blocks
    receipts = {}
    for block in blocks.values():
        if block["kind"] == "receipt":
            entry = next((l["id"] for l in block["links"] if l["rel"] == "entry"), None)
            at = receipts.setdefault(entry, {})
            at[block["author"]] = min(block["time_ms"], at.get(block["author"], block["time_ms"]))
    notaries = sorted({n for at in receipts.values() for n in at})
    slots = sorted((b for b in blocks.values() if b["kind"] == "slot" and b["author"] == report["session_pk"]), key=lambda b: b["seq"])
    # a slot with no tick from a notary still rests on the last one mixed in before it
    newest, behind = {}, []
    for slot in slots:
        for link in slot["links"]:
            tick = blocks.get(link["id"]) if link["rel"] == "tick" else None
            if tick is not None:
                newest[tick["author"]] = max(tick["time_ms"], newest.get(tick["author"], 0))
        behind.append(dict(newest))
    slot_start = np.array([s["time_ms"] for s in slots], dtype=float)
    video = [(seg["index"], seg["commit"], blocks[seg["commit"]]["data"]["t_start_ms"]) for seg in sorted(report["segments"], key=lambda s: s["index"])
             if seg["commit"] in blocks and any(p["rel"] == "video" for p in seg["parts"])]
    video_start = np.array([v[2] for v in video], dtype=float)
    frames, widths = [], {n: [] for n in notaries}
    by_index = {s["seq"]: i for i, s in enumerate(slots)}
    for i, t in enumerate(frame_times):
        k = int(np.searchsorted(slot_start, t - latency_ms, side="right")) - 1
        found = by_index.get(seen[i]) if seen and seen[i] is not None else None
        k = k if found is None else found
        c = int(np.searchsorted(video_start, t + FRAME_SLACK_MS, side="right")) - 1
        row = {"t_ms": int(round(t)), "slot": slots[k]["seq"] if k >= 0 else None, "commit": video[c][0] if c >= 0 else None, "seen": found is not None, "by_notary": {}}
        for n in notaries:
            tick = behind[k].get(n) if k >= 0 else None
            receipt = receipts.get(video[c][1], {}).get(n) if c >= 0 else None
            row["by_notary"][n[:8]] = {"not_before_ms": tick, "not_after_ms": receipt,
                                       "window_ms": receipt - tick if tick is not None and receipt is not None else None}
            if tick is not None and receipt is not None:
                widths[n].append(receipt - tick)
        frames.append(row)
    summary = {n[:8]: ({"frames_bounded": len(w), "min": int(min(w)), "median": int(np.median(w)), "p95": int(np.percentile(w, 95)), "max": int(max(w))}
                       if w else {"frames_bounded": 0}) for n, w in widths.items()}
    return {
        "what": "per frame and notary: not_before_ms is when the newest tick mixed into the pattern on screen was published, "
                "not_after_ms when the commit holding the frame was receipted, both on that notary's clock",
        "display_latency_ms": round(float(latency_ms), 1),
        "notaries": notaries,
        "window_ms": summary,
        "frames": frames,
    }
