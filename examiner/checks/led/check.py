"""Reads the LED's level off the face the back camera films, then compares it with the issued levels.

stdin: {"dir", "slots", "segments"}; stdout: one JSON object. The odds are made as in checks/light/check.py: each draw is one of four
levels, nothing issued is used before the comparison, and the score is a likelihood ratio whose mean over random
levels is one, so a film made without knowing them scores S bits or more with chance at most 2^-S."""
import json
import os
import sys
import tempfile

import numpy as np

from shared import picture
from checks.light import check as facelight
from shared import fast
from shared import films

NEAR_MS, SKIP_MS = 112.0, 14.0  # how far on either side of a change the picture is looked at, and what is left out
SPOILT = 0.03  # share of changes that something else spoils
GIVE = 0.35  # how much more or less than expected a single change may show
STRENGTH = np.geomspace(0.15, 6.0, 24)  # how much brighter the face may get at the highest level, as a share of the light already there
LAG_MS = np.arange(-20, 81, 10.0)
ENOUGH = 10.0


def draws(slots):
    """[(time, level)] of every fresh draw"""
    out = []
    for i, s in enumerate(slots):
        if i == 0 or s.get("epoch", i) != slots[i - 1].get("epoch", i - 1):
            out.append((float(s["t_ms"]), float(s["torch_level"])))
    return out


def jump(t, y, at, near=NEAR_MS, usual=None):
    """how much y differs between just after a moment and just before it, None across an interruption; the picture taken during it is left out.
    `usual`: seconds from one picture to the next"""
    if len(films.breaks(t[(t > at - near) & (t < at + near)] / 1000, films.interval(t / 1000) if usual is None else usual)):
        return None
    a, b = (t > at - near) & (t < at - SKIP_MS), (t > at + SKIP_MS) & (t < at + near)
    return y[b].mean() - y[a].mean() if a.sum() >= 2 and b.sum() >= 2 else None


def score(t, y, plan, palette, usual=None):
    """bits for the issued levels against random ones; and what was seen at each change. `usual`: seconds between the camera's pictures, which those with a face alone do not tell"""
    top, k = max(palette), len(palette)
    lv = np.array([p[1] for p in plan]) / top
    code = np.array([int(np.argmin(np.abs(np.array(palette) / top - v))) for v in lv])
    usual = films.interval(t / 1000) if usual is None else usual
    table = [[jump(t, y, p[0] + lag, usual=usual) for p in plan] for lag in LAG_MS]
    # what a moving head does by itself, where no change is due
    calm = [jump(t, y, (p[0] + q[0]) / 2 + d, 85.0, usual) for p, q in zip(plan, plan[1:]) for d in ((0,) if q[0] - p[0] < 400 else (-150, 0, 150))]
    calm = np.array([c for c in calm if c is not None])
    if len(calm) < 5:
        return None
    noise = max(1.48 * np.median(np.abs(calm)), 0.004) ** 2 * 1.3
    pal = np.array(palette) / top
    odds, best = [], None
    for row in table:
        if sum(j is not None for j in row[1:]) < 4:
            continue
        issued, random = [], []
        for s in STRENGTH:
            step = np.log1p(s * pal)[None, :] - np.log1p(s * pal)[:, None]  # from (row) to (column)
            told, blind, state = 0.0, 0.0, np.full(k, 1 / k)
            for e in range(1, len(plan)):
                if row[e] is None:
                    state = np.full(k, 1 / k)
                    continue
                j = row[e]
                var = noise + (GIVE * step) ** 2
                p = (1 - SPOILT) * np.exp(-0.5 * (j - step) ** 2 / var) / np.sqrt(var) + SPOILT * np.exp(-0.5 * j * j)
                told += np.log(p[code[e - 1], code[e]])
                state = state @ p / k
                c = state.sum()
                blind += np.log(c)
                state = state / c
            issued.append(told)
            random.append(blind)
            if best is None or told - blind > best[0]:
                best = (told - blind, s, row)
        # each delay against its own chance: they rest on different numbers of changes
        odds.append(np.logaddexp.reduce(issued) - np.logaddexp.reduce(random))
    if not odds:
        return None
    seen = [(plan[e][0], plan[e - 1][1], plan[e][1], round(float(best[2][e]), 3)) for e in range(1, len(plan)) if best[2][e] is not None]
    return (np.logaddexp.reduce(odds) - np.log(len(odds))) / np.log(2), float(best[1]), seen


def levels_of(slots):
    got = sorted({float(s["torch_level"]) for s in slots})
    for full in ([0, 0.1, 0.2, 0.4], [0, 0.33, 0.66, 1.0]):
        if all(min(abs(g - f) for f in full) < 0.02 for g in got):
            return full
    return got


def main():
    job = json.load(sys.stdin)
    d, slots = job["dir"], sorted(job["slots"], key=lambda s: s["index"])
    if any(s.get("torch_level") is None for s in slots) or len({s["torch_level"] for s in slots}) < 2:
        return {"status": "no_led"}
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    if fast.is_fast(manifest):
        manifest = fast.common(manifest, {"segments": job["segments"]})
    with tempfile.TemporaryDirectory(dir=os.path.join(d, "work")) as tmp:
        if picture.part_files(d, manifest, 4):
            film = picture.iter_frames(d, manifest, tmp, 2, 4, "video2.mp4")
        elif picture.part_files(d, manifest, 2):
            from shared import align

            film = (f for c, p in picture.part_files(d, manifest, 2) for f in picture._decode(p, c["t_start_ms"] - align.BACK_LEAD_MS))
        else:
            return {"status": "no_back_camera"}
        walls = []
        t, skin, pose = facelight.faces((walls.append(f[0]), f)[1] for f in film)
    near = pose[:, 2] > np.log(0.22 * 1280) if len(t) else []  # filmed directly: a reflection is much smaller
    if not len(t) or near.sum() < 30:
        return {"status": "not_seen"}
    t, y = t[near], skin[near].mean(1)
    got = score(t, y, draws(slots), levels_of(slots), films.interval(np.array(walls) / 1000))
    if got is None or len(got[2]) < 4:
        return {"status": "not_seen"}
    bits, strength, seen = got
    return {"status": "ok", "bits": float(bits), "full": max(levels_of(slots)), "changes": len(seen), "brighter": round(strength, 2),
            "reads": [{"t_ms": a, "from": b, "to": c, "step": s} for a, b, c, s in seen]}


if __name__ == "__main__":
    np.seterr(all="ignore")
    json.dump(main(), sys.stdout)
