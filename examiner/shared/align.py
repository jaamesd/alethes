"""Do a recording's independent signals agree, and only when they are lined up in time?

Each signal is compared with the thing that should explain it at every time shift
from -2 to +2 s. In a genuine recording agreement peaks sharply near zero shift.

  .venv/bin/python -m shared.align <bundle dir> [--imu-from <other bundle dir>]
"""
import json
import os
import sys
import tempfile

import numpy as np

from shared import picture
from shared import fast
from shared import films

SHIFTS = np.arange(-2000, 2001, 20)
# believable camera, display and sensor delay
NEAR = 150
# a signal that varies less than this did not move at all
STILL = 1e-6
BACK_LEAD_MS = picture.BACK_LEAD_MS


def moving(x, n):
    n = max(1, int(n) | 1)
    k = np.ones(n) / n
    return np.stack([np.convolve(np.pad(c, n // 2, mode="edge"), k, "valid") for c in np.asarray(x, float).T], axis=1)


def smooth(t_ms, x, n):
    """moving(), with nothing carried across an interruption"""
    return np.concatenate([moving(p, n) for p in np.split(np.asarray(x, float), films.breaks(np.asarray(t_ms, float) / 1000)) if len(p)])


def explained(y, x):
    """Share of y's variation a linear mix of x accounts for, and what is left over."""
    y = (y - y.mean(0)) / (y.std(0) + 1e-9)
    a = np.c_[x, np.ones(len(x))]
    left = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    return max(0.0, 1 - float((left ** 2).sum() / (y ** 2).sum())), y, left


def scan(t, y, source, need=0.45):
    """Agreement at each shift; source(t) gives the explaining values at those times, NaN where unknown."""
    curve = []
    for s in SHIFTS:
        x = source(t - s)
        ok = np.isfinite(x).all(1)
        good = ok.sum() >= max(60, need * len(t)) and (x[ok].std(0) > 0).any() and (y[ok].std(0) > STILL).any()
        curve.append(explained(y[ok], x[ok])[0] if good else np.nan)
    return np.array(curve)


def judge(curve):
    c = np.where(np.isfinite(curve), curve, -1)
    k = int(np.argmax(c))
    far = c[(np.abs(SHIFTS) > 400) & (c >= 0)]
    near = c[np.abs(SHIFTS) <= NEAR].max()
    if near < 0 or len(far) < 20:  # overlapping only when shifted far says nothing of the recording as it is
        return None
    # how far the aligned value stands above what wrong alignments reach by luck
    ceiling = float(np.percentile(far, 95))
    state = "agrees" if near >= 0.2 and near > 1.4 * ceiling else "disagrees" if c[k] > 1.4 * near and c[k] >= 0.3 else "unclear"
    j = int(np.argmax(np.where(np.abs(SHIFTS) <= NEAR, c, -1)))
    return {"at_ms": int(SHIFTS[j]), "aligned": round(float(near), 3), "elsewhere": round(ceiling, 3), "state": state}


def local(t, y, source, shift, half=500, film=None):
    """`film`: when the pictures behind t were taken; what lies beyond a stop of the camera is not near"""
    x = source(t - shift)
    ok = np.isfinite(x).all(1)
    if ok.sum() < 60:
        return None
    _, yy, left = explained(y[ok], x[ok])
    e, r = np.full(len(t), np.nan), np.full(len(t), np.nan)
    e[ok], r[ok] = (yy ** 2).sum(1), (left ** 2).sum(1)
    out = []
    floor, film = 0.15 * np.nanmean(e), np.asarray(t if film is None else film, float)
    piece = films.pieces(film / 1000)[np.clip(np.searchsorted(film, t), 0, len(film) - 1)]
    for v, here, own in zip(t, ok, piece):
        if not here:
            out.append(None)
            continue
        w = (np.abs(t - v) <= half) & (piece == own)
        a, b = np.nanmean(e[w]), np.nanmean(r[w])
        # nothing moved, so there is nothing to agree about
        out.append(None if a < floor or a <= 0 else round(float(np.clip(1 - b / a, 0, 1)), 2))
    return out


def overlay(t, y, source, shift, parts):
    """The signal and what the other one predicts for it, on the axis they share best."""
    x = source(t - shift)
    ok = np.isfinite(x).all(1)
    _, yy, left = explained(y[ok], x[ok])
    k = int(np.argmin(np.where(y[ok].std(0) > STILL, (left ** 2).sum(0) / ((yy ** 2).sum(0) + 1e-9), np.inf)))
    seen, told = np.full(len(t), np.nan), np.full(len(t), np.nan)
    seen[ok], told[ok] = yy[:, k], (yy - left)[:, k]
    out = lambda v: [None if not np.isfinite(q) else round(float(q), 2) for q in v]
    alike = float(np.corrcoef(seen[ok], told[ok])[0, 1]) if told[ok].std() > 0 else 0.0
    return {"part": parts[k], "seen": out(seen), "told": out(told), "alike": round(max(0.0, alike), 3)}  # of the two lines drawn, not of every axis


def rates(rows):
    f = np.array(rows, float)
    return f[:, 0] * 1000.0, smooth(f[:, 0] * 1000.0, f[:, 1:4], 3)


def follow(t0, v0):
    return lambda t: films.sample(np.asarray(t) / 1000, t0 / 1000, v0)


def imu_wall(imu, capture, start):
    pts = picture.usable(capture)[0].get("pts_to_wall_ms")
    return imu[:, 0] * 1000.0 + pts if pts is not None else (imu[:, 0] - imu[0, 0]) * 1000.0 + start


def code_spans(slots):
    """({text: row}, when each row's code came up, when it went). A row is a slot; where the lower code stays, the codes on it have rows of their own after those."""
    row = {t: k for k, s in enumerate(slots) for t in (s["qr"], s.get("qr2")) if t}
    starts, ends = np.array([s["t_ms"] for s in slots], float), picture.shown_until(slots)
    if picture.steady(slots):
        held = [k for k, s in enumerate(slots) if s.get("qr2")]
        row.update({slots[k]["qr2"]: len(slots) + n for n, k in enumerate(held)})
        starts, ends = np.r_[starts, starts[held]], np.r_[ends, picture.held_until(slots)[held]]
    return row, starts, ends


def compare(t0, slots, front, back, imu, wall, walls, scene, screen, reads):
    """All pairs this recording has data for. Times in `slots`, `wall` and `walls` share one clock."""
    out = []

    def add(key, name, against, t, y, source, need=0.45, parts=("rolling", "sideways", "up and down"), film=walls):
        curve = scan(t, y, source, need)
        verdict = judge(curve)
        if verdict:
            out.append({"key": key, "name": name, "against": against, **verdict, "curve": [None if not np.isfinite(v) else round(float(v), 3) for v in curve],
                        "t": [round(float(v - t0), 1) for v in t], "local": local(t, y, source, verdict["at_ms"], film=film), **overlay(t, y, source, verdict["at_ms"], parts)})

    gyro = follow(wall, smooth(wall, imu[:, 1:4], 7)) if len(imu) > 100 else None
    f = rates(front) if len(front) > 60 else None
    b = rates(back) if len(back) > 60 else None
    if f and gyro:
        add("front_gyro", "Front camera's motion", "the phone's gyro", *f, gyro)
    if b and gyro:
        add("back_gyro", "Back camera's motion", "the phone's gyro", *b, gyro, film=b[0])
    if f and b:
        add("front_back", "Front camera's motion", "the back camera's motion", *f, follow(*b))

    if not len(slots):
        return out
    starts = np.array([s["t_ms"] for s in slots], float)
    light = np.array([list(np.mean([s["rgb"], s.get("rgb2") or s["rgb"]], axis=0)) + [255 * (s.get("torch_level") or 0)] for s in slots], float) / 255
    if light[:, 3].std() == 0:
        light = light[:, :3]

    def shown(t):
        i = np.searchsorted(starts, t, side="right") - 1
        x = light[np.clip(i, 0, len(starts) - 1)].copy()
        x[i < 0] = np.nan
        return x

    walls = np.asarray(walls, float)
    fps = 1000.0 / max(1.0, films.interval(walls, 1000.0 / 30.0))
    pieces = np.split(np.arange(len(walls)), films.breaks(walls / 1000))

    def tint(values, key, name):
        have = np.array([v is not None for v in values])
        if have.sum() < 60:
            return
        v = np.log(np.array([v if v is not None else [1, 1, 1] for v in values], float)[have] + 1.0)
        c = np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 1]], axis=1)
        # slow drifts are the room and the camera, not the screen
        row = np.cumsum(have) - 1  # of c, for every picture that has one
        slow = np.concatenate([moving(c[row[p[have[p]]]], 1.6 * fps) for p in pieces if have[p].any()])
        add(key, name, "the colours drawn from the notaries' randomness", walls[have], c - slow, shown, 0.3, ("red against green", "blue against green"))

    tint([None if q is not None else s for s, q in zip(scene, screen)], "tint", "Tint on the scene")
    tint(screen, "mirror_colour", "Colour of the reflected screen")

    pairs = [(w, i) for w, r in zip(walls, reads) for i in r]
    if pairs:
        w, i = np.array(pairs, float).T
        _, starts, ends = code_spans(slots)
        i = i.astype(int)
        curve = np.array([np.mean((w - s >= starts[i]) & (w - s < ends[i])) for s in SHIFTS])
        verdict = judge(curve) if len(pairs) >= 10 else None
        if verdict or len(pairs) < 10:  # too few to say how well they agree are still shown
            out.append({"key": "qr", "name": "QR codes read in the mirror", "against": "the moment each was on screen", **(verdict or {"at_ms": 0, "aligned": 0.0, "elsewhere": 0.0, "state": "few"}),
                        "curve": [round(float(v), 3) for v in curve], "t": None, "local": None,
                        "reads": [[round(float(a - t0), 1), int(b)] for a, b in zip(w, i)], "shown": [[round(float(a - t0), 1), round(float(b - t0), 1)] for a, b in zip(starts, ends)]})
    return out


def from_bundle(d, imu_from=None, tmp_in=None):
    def load(p):
        with open(p) as fh:
            return json.load(fh)

    def manifest_of(d, report):
        m = load(os.path.join(d, "manifest.json"))
        return fast.common(m, report["structural"]) if fast.is_fast(m) else m

    report = load(os.path.join(d, "report.json"))
    manifest = manifest_of(d, report)
    cap = os.path.join(d, "capture.json")
    capture = load(cap) if os.path.exists(cap) else None
    slots = sorted(report["structural"]["slots"], key=lambda s: s["index"])
    session = report["structural"]["session"]
    index = code_spans(slots)[0]
    front, back, walls, scene, screen, reads = picture.Flow(), picture.Flow(), [], [], [], []
    with tempfile.TemporaryDirectory(dir=tmp_in or os.path.dirname(os.path.abspath(d))) as tmp:
        for wall, frame in picture.iter_frames(d, manifest, tmp):
            front.push(wall, frame)
            walls.append(wall)
            scene.append(picture.face_colour(frame)[0])
            screen.append(None)
            reads.append([index[t] for t, _ in picture.read_qr(frame) if picture.is_alethes_qr(t, session) and t in index])
        for t, frame in picture.iter_frames(d, manifest, tmp, 2, 4, "video2.mp4"):
            back.push(t, frame)
    imu = picture.read_imu(d, manifest)
    wall = imu_wall(imu, capture, walls[0]) if len(imu) else None
    if imu_from:
        imu = picture.read_imu(imu_from, manifest_of(imu_from, load(os.path.join(imu_from, "report.json"))))
        wall = (imu[:, 0] - imu[0, 0]) * 1000.0 + walls[0]
    t0 = manifest["commits"][0]["body"]["t_start_ms"]
    return compare(t0, slots, front.rows, back.rows, imu, wall, walls, scene, screen, reads)


if __name__ == "__main__":
    other = sys.argv[sys.argv.index("--imu-from") + 1] if "--imu-from" in sys.argv else None
    for r in from_bundle(sys.argv[1], other):
        print(f"  {r['name']:32s} vs {r['against'][:34]:34s} {r['state']:9s} aligned {r['aligned']:.2f} at {r['at_ms']:+4d} ms, elsewhere {r['elsewhere']:.2f}")
