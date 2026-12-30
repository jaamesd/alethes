"""Reads the phone's one-time codes where they are reflected in the glasses of the person filmed.

stdin: {"dir", "slots", "segments"}; stdout: one JSON object. Method, numbers and limits: GLASSES.md.

The reflection is found with the average of many codes, which favours none. Then the issued code is held against it
beside codes drawn at random. The score is a likelihood ratio whose mean over random codes is one, so a film made
without knowing the codes scores S bits or more with a chance of at most 2^-S. Runs in .venv-vitals."""
import base64
import itertools
import json
import os
import sys
import tempfile

import cv2
import numpy as np
import segno

from shared import picture
from shared import fast
from shared import made
from checks.solid import solid

Q, P, PAD = 21, 6, 2        # modules of a code, pixels a module when flattened, quiet modules around it
SMALL = 640                 # least distance between the eyes' outer corners, in a picture 3840 high; below it no module is resolved
CORNERS, KEEP = 0.2, 0.35   # match with a code's fixed squares from which a look counts, and with the average code from which it is followed on
EVEN = 5                    # contrast in grey levels below which a flat patch stays flat
AGAIN = 6                   # frames between searches while nothing is held
LAGS_MS = np.arange(10, 101, 15)
# a phone whose lower code stays writes just ahead of the light, about 30 ms later than the others, and its upper code is up for 17 ms only
LAGS_STEADY_MS = np.arange(-10, 61, 5)
TILT = (1.0, 2.0, 3.5)
DECOYS = 1024               # random codes that each issued one has to beat
HIDDEN = 0.5                # how often a code that was on is not to be seen: the screen shows none at times, or it is out of the glass
ENOUGH = 10.0


def draw(text, mask):
    return np.array([list(r) for r in segno.make(text, version=1, error="L", mode="alphanumeric", mask=mask, micro=False, boost_error=False).matrix], np.float32)


def decoy(text, rng):
    """a code with the same session and count, and the rest drawn anew"""
    return base64.b32encode(base64.b32decode(text)[:8] + rng.bytes(7)).decode()


class Codes:
    """What could be on the screen above and below: the issued codes, then the decoys, each in all eight masks"""

    def __init__(self, slots, drawn=None):
        """`drawn`: [(from, to)] in ms, when the screen showed codes at all; None if that was not told"""
        stays = picture.steady(slots)
        both, rng = not stays and any(s.get("qr2") for s in slots), np.random.default_rng(11)
        self.lags = LAGS_STEADY_MS if stays else LAGS_MS
        # one code a slot, turn by turn above and below, or two codes a slot
        until = picture.shown_until(slots)
        lists = [[(s["t_ms"], s["qr"], u) for s, u in zip(slots, until) if both or not s.get("symbol")], [(s["t_ms"], s["qr2"] if both else s["qr"], u) for s, u in zip(slots, until) if (s.get("qr2") if both else s.get("symbol"))]]
        if stays:
            lists[1] = [(s["t_ms"], s["qr2"], u) for s, u in zip(slots, picture.held_until(slots)) if s.get("qr2")]
        self.at, self.end = ([np.array([q[k] for q in v], float) for v in lists] for k in (0, 2))
        self.drawn = drawn
        known = [c for v in lists for _, c, _ in v]
        decoys = np.stack([[draw(decoy(known[i], rng), m) for m in range(8)] for i in rng.integers(0, len(known), DECOYS)])
        self.mean = decoys.mean((0, 1))
        self.use = decoys.reshape(-1, Q, Q).std(0) > 0.1
        self.dev = []
        for v in lists:
            a = np.concatenate([np.array([[draw(c, m) for m in range(8)] for _, c, _ in v], np.float32).reshape(-1, 8, Q, Q), decoys]).reshape(-1, Q, Q)
            a = (a - self.mean)[:, self.use]
            a = a - a.mean(1, keepdims=True)
            self.dev.append(a / np.linalg.norm(a, axis=1, keepdims=True))
        t = np.ones((Q + 2 * PAD,) * 2, np.float32)
        t[PAD:-PAD, PAD:-PAD] = 1 - self.mean
        self.picture = cv2.GaussianBlur(cv2.resize(t, None, fx=P, fy=P, interpolation=cv2.INTER_NEAREST), (0, 0), P * 0.55)

    def shown(self, symbol, t):
        """Which code was on the screen in that place at t ms, or None"""
        k = int(np.searchsorted(self.at[symbol], t, side="right")) - 1
        return k if k >= 0 and t < self.end[symbol][k] and (self.drawn is None or any(a <= t <= b for a, b in self.drawn)) else None

    def corners(self, seen):
        """match with what every code has: the three corner squares and the dotted lines. An empty bright screen has none"""
        return float(np.corrcoef(-seen[~self.use], self.mean[~self.use])[0, 1])

    def against(self, seen, symbol):
        """every code's match with a flattened look, issued ones first, in spreads of the decoys"""
        x = -(seen - cv2.GaussianBlur(seen, (0, 0), 3))[self.use]
        s = (self.dev[symbol] @ ((x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-9))).reshape(-1, 8).max(1)
        return (s - s[-DECOYS:].mean()) / (s[-DECOYS:].std() + 1e-9)


def lens(frame, m, side):
    """one glass, turned back from its mirror image, light evened out"""
    a, b = m[33], m[263]
    w = np.linalg.norm(b - a)
    x0, x1 = ((0.02, 0.48), (0.52, 0.98))[side]
    p, q = a + (b - a) * x0, a + (b - a) * x1
    lo = np.maximum([p[0], min(p[1], q[1]) - 0.16 * w], 0).astype(int)
    hi = np.minimum([q[0], max(p[1], q[1]) + 0.24 * w], frame.shape[1::-1]).astype(int)
    if (hi - lo).min() < 60:
        return None
    c = frame[lo[1]:hi[1], lo[0]:hi[0]]
    g = cv2.flip(c, 1).astype(np.float32).max(2)
    k = max(9, c.shape[1] // 14 | 1) / 2
    low = cv2.GaussianBlur(g, (0, 0), k)
    return np.clip((g - low) / (np.sqrt(cv2.GaussianBlur((g - low) ** 2, (0, 0), k)) + EVEN), -3, 3)


def search(g, tpl, module):
    """best affine from the flattened code to the glass, by trying sizes and slants"""
    n, best, q = tpl.shape[0], (-1, None), min(1.0, 2.6 / module)
    small = cv2.resize(g, None, fx=q, fy=q, interpolation=cv2.INTER_AREA) if q < 1 else g
    for size in module * np.array([0.7, 0.82, 0.95, 1.1, 1.27]):
        for wide in (0.62, 0.74, 0.88):
            for rot in (-0.14, 0, 0.14):
                for slant in (-0.12, 0, 0.12):
                    a = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ np.array([[wide, slant], [0, 1]]) * size * q / P
                    c = a @ np.array([[0, n, n, 0], [0, 0, n, n]], float)
                    o, s = c.min(1), np.ceil(np.ptp(c, axis=1)).astype(int)
                    if s[0] >= small.shape[1] or s[1] >= small.shape[0] or s.min() < 16:
                        continue
                    t = cv2.warpAffine(tpl, np.c_[a, -o], (int(s[0]), int(s[1])), flags=cv2.INTER_AREA, borderValue=float(tpl.mean()))
                    _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED))
                    if v > best[0]:
                        best = (v, np.vstack([np.c_[a / q, (np.array(at) - o) / q], [0, 0, 1]]))
    return best


def fit(g, tpl, h, mode=cv2.MOTION_HOMOGRAPHY):
    """(match, homography) after sliding the average code into place"""
    if h is None:
        return -1, None
    h = np.asarray(h, np.float32)[:3 if mode == cv2.MOTION_HOMOGRAPHY else 2].copy()
    try:
        v, h = cv2.findTransformECC(tpl, g + 3, h, mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)  # it fails on a picture with mean zero
    except cv2.error:
        return -1, None
    return v, h if h.shape[0] == 3 else np.vstack([h, [0, 0, 1]]).astype(np.float32)


def flatten(g, h):
    n = (Q + 2 * PAD) * P
    w = cv2.GaussianBlur(cv2.warpPerspective(g, h, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0), (0, 0), P * 0.3)
    i = (np.arange(Q) + PAD) * P + P // 2
    return w[np.ix_(i, i)]


def looks(frames, codes, gap):
    """(time, glass, symbol, match of the corners, every code's score) for each code pattern found in a glass. Where nothing tells which of
    the two codes it is, symbol is -1 and the scores are a pair, one for each. `gap` is the way from the upper code to the lower, in sides of a code"""
    find, held, tried, out, faces = solid.FaceFinder(), {}, {}, [], 0
    down = np.array([[1, 0, 0], [0, 1, gap * Q * P], [0, 0, 1]], np.float32)
    for i, (t, frame) in enumerate(frames):
        k = 1280 / max(frame.shape[:2])
        m = find(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame)
        if m is None:
            held.clear()
            continue
        m = m[:, :2] / min(k, 1)
        w = np.linalg.norm(m[263] - m[33])
        if w < SMALL * max(frame.shape[:2]) / 3840:
            held.clear()
            continue
        faces += 1
        for side in (0, 1):
            if held.get(side) is None and i - tried.get(side, -AGAIN) < AGAIN:
                continue
            g = lens(frame, m, side)
            if g is None:
                held[side] = None
                continue
            v, h = fit(g, codes.picture, held.get(side))
            if v < KEEP:
                tried[side] = i
                _, h = search(g, codes.picture, w / 160)
                v, h = max(fit(g, codes.picture, h, cv2.MOTION_AFFINE), (-1, None), key=lambda q: q[0])
                v, h = max((v, h), fit(g, codes.picture, h), key=lambda q: q[0])
            held[side] = h if v >= KEEP else None
            if held[side] is None:
                continue
            # which of the two codes it is shows by where the other one is
            above, below = (fit(g, codes.picture, h @ d) for d in (np.linalg.inv(down).astype(np.float32), down))
            symbol = 0 if below[0] >= above[0] else 1
            if max(below[0], above[0]) < KEEP and len(codes.at[0]) and len(codes.at[1]):
                seen = flatten(g, h)
                if codes.corners(seen) >= CORNERS:
                    out.append((t, side, -1, codes.corners(seen), tuple(codes.against(seen, s) for s in (0, 1))))
                continue
            for s, (q, at) in ((symbol, (v, h)), (1 - symbol, below if symbol == 0 else above)):
                if q >= KEEP and len(codes.at[s]):
                    seen = flatten(g, at)
                    if codes.corners(seen) >= CORNERS:
                        out.append((t, side, s, codes.corners(seen), codes.against(seen, s)))
    return out, faces


def told(z, tilt):
    """The issued code against itself and the decoys, as a logarithm of odds: one on average if it was drawn after the film was made"""
    return np.log(HIDDEN + (1 - HIDDEN) * np.exp(tilt * z[0] - np.logaddexp.reduce(tilt * z) + np.log(len(z))))


def read(found, codes):
    """bits for the issued codes against random ones, how each one fared, and the bits after every look: [ms, bits]"""
    lags = getattr(codes, "lags", LAGS_MS)
    odds, best, steps, times = [], None, [], sorted({t for t, *_ in found})
    # looks that could be either code are read as one and as the other, and the odds shared between the two
    guesses = (0, 1) if any(s < 0 for _, _, s, _, _ in found) else (0,)
    for lag, guess in itertools.product(lags, guesses):
        turns = {}
        looks = []
        for t, _, s, _, z in sorted(found, key=lambda q: q[0]):
            s, z = (guess, z[guess]) if s < 0 else (s, z)
            k = codes.shown(s, t - lag)
            if k is not None:
                turns.setdefault((s, k), []).append(np.r_[z[k], z[-DECOYS:]])
                looks.append((t, (s, k), np.sum(turns[s, k], 0) / np.sqrt(len(turns[s, k]))))
        if not turns:
            continue
        pooled = {j: z for _, j, z in looks}  # after its last look
        for tilt in TILT:
            each, sums = {}, {}
            for t, j, z in looks:  # a code tells when it is seen, whichever delay it is read with; seen again, it is weighed anew
                each[j] = told(z, tilt)
                sums[t] = sum(each.values())
            odds.append(sum(each.values()))
            steps.append((np.array(list(sums)), np.r_[0.0, list(sums.values())]))
            if best is None or odds[-1] > best[0]:
                best = (odds[-1], int(lag), pooled, {j: len(v) for j, v in turns.items()}, each)
    if best is None:
        return None
    bits = (np.logaddexp.reduce(odds) - np.log(len(lags) * len(guesses) * len(TILT))) / np.log(2)
    reads = [{"t_ms": float(codes.at[j[0]][j[1]]), "symbol": j[0], "right": bool(z[0] >= z.max()), "over": round(float(z[0]), 1), "best_decoy": round(float(z[1:].max()), 1), "bits": round(float(best[4][j] / np.log(2)), 1), "looks": best[3][j]}
             for j, z in sorted(best[2].items(), key=lambda q: codes.at[q[0][0]][q[0][1]])]
    # what could be said by then, not knowing yet which delay would turn out best; it ends at the whole
    so_far = (np.logaddexp.reduce([sums[np.searchsorted(when, times, side="right")] for when, sums in steps]) - np.log(len(lags) * len(guesses) * len(TILT))) / np.log(2)
    return float(bits), best[1], reads, [[float(t), round(float(v), 3)] for t, v in zip(times, so_far)]


def summary(found, faces, codes):
    got = read(found, codes) if found else None
    if got is None:
        return {"status": "not_seen", "faces": faces}
    bits, lag, reads, so_far = got
    return {"status": "ok", "bits": bits, "delay_ms": lag, "codes": len(reads), "right": sum(r["right"] for r in reads), "chance": round(len(reads) / (DECOYS + 1), 2), "looks": len(found), "faces": faces, "reads": reads, "so_far": so_far}


def signal(got):
    """Reported only when it speaks: most people wear no glasses, and a missing reflection is no fault."""
    if got.get("status") != "ok" or got["bits"] < ENOUGH:
        return []
    odds = str(int(got["bits"] * 0.30103)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return [{"name": "codes_in_glasses", "result": "supports", "strength": {"bits": round(got["bits"], 1), **{k: got[k] for k in ("codes", "right")}},
             "detail": f"The glasses reflect this phone's one-time codes at the right moment, which a guess would match this well once in 10{odds} tries."}]


def main():
    job = json.load(sys.stdin)
    d, slots = job["dir"], sorted(job["slots"], key=lambda s: s["index"])
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    capture, broken = picture.usable(made.told(os.path.join(d, "capture.json")))
    if not capture or "layout" in broken:
        return {"status": "no_capture_info", "reason": "where the codes sit on the screen is told by capture.json, which is missing or broken", "signals": []}
    qrs, drawn = (capture.get("layout") or {}).get("qrs") or [], picture.drawn_spans(capture)
    if len(qrs) != 2 or not all("center_mm" in q and "side_mm" in q for q in qrs) or not any(s.get("qr") for s in slots):
        return {"status": "no_codes", "signals": []}
    if fast.is_fast(manifest):
        manifest = fast.common(manifest, {"segments": job["segments"]})
    codes = Codes(slots, drawn)
    gap = (qrs[0]["center_mm"][1] - qrs[1]["center_mm"][1]) / qrs[0]["side_mm"]
    with tempfile.TemporaryDirectory(dir=os.path.join(d, "work")) as tmp:
        found, faces = looks(picture.iter_frames(d, manifest, tmp), codes, gap)
    if job.get("keep"):
        np.savez(job["keep"], z0=np.array([z for _, _, s, _, z in found if s == 0]), z1=np.array([z for _, _, s, _, z in found if s == 1]), look=np.array([q[:4] for q in found]))
    got = summary(found, faces, codes)
    return {**got, "signals": signal(got)}


if __name__ == "__main__":
    # it runs beside the examiner's other checks; on a Mac OpenCV takes every core unless told 1
    cv2.setNumThreads(1)
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "2")
    json.dump(main(), sys.stdout)
