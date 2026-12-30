"""Is the camera's own noise on the face, as it is on the rest of the picture?

Every pixel of a sensor answers light a little more or less than its neighbours, always in the same way. That pattern is
in every film the camera makes, fixed to the sensor, and survives the phone's video compression. It is learnt from other
recordings of the same phone and looked for in this one, on the face and beside it. A face that was made or filmed
elsewhere and put into the picture does not carry it. Method, numbers and limits: CAMNOISE.md.

stdin: {"dir", "film", "camera"}; stdout: one JSON object. Runs in .venv-vitals. Fingerprints are kept in work/fingerprints."""
import glob
import hashlib
import json
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from shared import ROOT
from shared import films
from shared import made
from checks.solid import solid

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("ALETHES_FINGERPRINTS", os.path.join(ROOT, "work", "fingerprints"))
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEVELS, SPREAD = 4, 49.0    # wavelet levels; what the noise is taken to measure, in grey levels squared
SAME_FILM = 0.25            # how alike two patterns are when one recording is a copy of the other; two of one phone reach 0.08
SAME_CAMERA = 15.0          # spreads from which two recordings share a pattern; different cameras stay below 8
EVERY, WORKERS = 3, 2       # frames; pictures worked on at once
RING = [(6, 0), (-6, 0), (0, 6), (0, -6), (5, 5), (-5, 5), (5, -5), (-5, -5)]
FAR = [(97, 41), (-211, 133), (55, -317), (-160, -96), (320, 64), (640, -128)]
ACROSS, DOWN = 4, 5         # patches the face is looked at in; they move with the head
SHORT, BLOCK = 36, 4        # cells along the picture's short side; cells along a block beside the face
# seconds, how many patches decide together, and whether they may say "found": not the whole face, or a part put in would pass with the rest
STEP_S, POOLS = 0.25, [(2.0, 0, True), (4.0, 0, True), (4.0, 1, True), (4.0, 2, False)]
LAG_S = 0.09                # seconds over which movement is measured
FOUND, OF_DUE = 4.0, 0.45   # spreads, and the share of what is due, from which the pattern is there
DUE, HARDLY = 8.0, 0.15     # only where this much is due can the pattern be missing: when less than this share came
AROUND_S = 2.0              # seconds before and after a picture of the face in which the rest of the picture is comparable with it
MOST = 12                   # recordings a fingerprint is learnt from
WHOLE = 0.55                # of what is due on the whole face, from which the back camera confirms it: real ones bring 0.63 or more, those with a mouth put in at most 0.47
BEFORE = ".undone"          # after a recording's id: its pattern was learnt from before the loop filters
ENOUGH, SHARE, CLEAR = 10.0, 0.2, 25.0
PART = 0.05                 # share of the face missing from which a part of it was put in; real ones reach 0.016 in front, 0.031 at the back
MUCH = 0.25                 # and from which the face as such was: live face swaps that make every pixel anew leave 0.32 and more
BLOCKS = os.environ.get("ALETHES_BLOCKS", os.path.join(ROOT, "..", "third_party", "hevc-blocks", "blocks"))     # made by blocks/build.sh
# what a block's noise is worth by the codec's quantiser, 1 to 50: the share of the pattern that survives, over the noise around it, measured on our own films (CAMNOISE.md)
WORTH = np.float32(0.05 + 0.95 / (1 + np.exp((np.arange(1, 51) - 21) / 3)))
WORTH /= WORTH[15]  # 16 counts one


PREDICT = []                    # for the front camera and the back one, each learnt from its own real recordings, CAMNOISE.md
for _name in ("due.json", "due_back.json"):
    with open(os.path.join(HERE, _name)) as _f:
        PREDICT.append(json.load(_f))

# Daubechies' wavelet with four vanishing moments
LOW = np.float32([0.23037781, 0.71484657, 0.63088077, -0.02798377, -0.18703481, 0.03084138, 0.03288301, -0.01059740])
HIGH = LOW[::-1] * np.float32([1, -1] * 4)


def split(x, across, down):
    """one band at half the size"""
    # the filter's first tap lies on the pixel itself
    return cv2.sepFilter2D(x, cv2.CV_32F, across, down, anchor=(0, 0), borderType=cv2.BORDER_REFLECT_101)[::2, ::2]


def join(bands, shape):
    """what the bands (across, down, band) add up to at twice the size"""
    out = np.zeros(shape, np.float32)
    for across, down, c in bands:
        up = np.zeros(shape, np.float32)
        up[::2, ::2] = c
        out += cv2.sepFilter2D(up, cv2.CV_32F, across[::-1].copy(), down[::-1].copy(), anchor=(7, 7), borderType=cv2.BORDER_CONSTANT)
    return out


def residual(g):
    """The noise of a picture after Mihcak et al. (1999), as in the published PRNU toolboxes: in every wavelet band, what is
    no stronger than noise is noise"""
    low, levels = g, []
    for _ in range(LEVELS):
        bands = []
        for across, down in ((HIGH, LOW), (LOW, HIGH), (HIGH, HIGH)):
            c = split(low, across, down)
            e = c * c
            v = np.minimum.reduce([cv2.blur(e, (k, k), borderType=cv2.BORDER_CONSTANT) for k in (3, 5, 7, 9)])
            bands.append((across, down, c * (SPREAD / (np.maximum(v - SPREAD, 0) + SPREAD))))
        levels.append((bands, low.shape))
        low = split(low, LOW, LOW)
    r = np.zeros_like(low)
    for bands, shape in reversed(levels):
        r = join([(LOW, LOW, r), *bands], shape)
    r[(g > 245) | (g < 6)] = 0
    return r


def clock(path, capture=True):
    """(seconds from the film's own first picture to each of them, or None where shared/films.py does not know or `capture` does not ask; seconds from the front camera's
    first picture to this film's). What is found in a film must not depend on when the other camera started: that only places it on the page."""
    walls = films.walls(path) if capture else None
    if walls is None or not len(walls):
        return None, 0.0
    return (walls - walls[0]) / 1000.0, float(films.seconds(path)[0])


def interruptions(path, capture=True):
    """Seconds at which the film goes on after nothing was filmed for a while"""
    own = clock(path, capture)[0]
    return np.zeros(0) if own is None else own[films.breaks(own)]


class Unread(Exception):
    """What the codec did to a film cannot be told: another codec, no tool, or it stopped"""


def codec(path):
    """What the codec did to every picture of an HEVC film, as it is stored: (the quantiser of each block, what the loop filters took from
    each pixel's luma, pixels a block, grey levels a step of luma)"""
    try:
        tool = subprocess.Popen([BLOCKS, path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 22)
    except OSError as e:
        raise Unread(path) from e
    try:
        head = tool.stdout.read(24)
        if len(head) < 24:
            raise Unread(path)
        across, down, size, w, h, full = np.frombuffer(head, np.int32).tolist()
        while told := tool.stdout.read(across * down + w * h):
            if len(told) < across * down + w * h:
                raise Unread(path)
            yield np.frombuffer(told, np.uint8, across * down).reshape(down, across), np.frombuffer(told, np.int8, offset=across * down).reshape(h, w), size, 1.0 if full else 255 / 219
        if tool.wait():
            raise Unread(path)
    finally:
        tool.kill()
        tool.stdout.close()
        tool.wait()


def upright(x, turned):
    """A picture as it is stored, turned as the film is shown"""
    return x if not turned % 360 else cv2.rotate(x, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[turned % 360])


def undone(g, told, turned):
    """A picture's light before the loop filters"""
    taken = upright(told[1], turned)
    if taken.shape != g.shape:
        raise Unread(f"{taken.shape} is not {g.shape}")
    return g + taken * np.float32(told[3])


def worth(told, turned):
    """What every pixel's noise counts for by its block's quantiser"""
    q, taken, size, _ = told
    each = cv2.resize(WORTH[np.clip(q, 1, len(WORTH)) - 1], (q.shape[1] * size, q.shape[0] * size), interpolation=cv2.INTER_NEAREST)
    return upright(each[:taken.shape[0], :taken.shape[1]], turned)


def film(path, every, capture=True):
    """(seconds from the first, picture) of every so many pictures, counted anew after an interruption, or a short run would go unseen"""
    for _, t, f in numbered(path, every, capture):
        yield t, f


def numbered(path, every, capture=True):
    """The same, and before it the picture's place in the film"""
    cap, i, first, own = cv2.VideoCapture(path), 0, 0, clock(path, capture)[0]
    fps, anew = cap.get(cv2.CAP_PROP_FPS) or 30.0, set() if own is None else set(films.breaks(own).tolist())
    if cap.get(cv2.CAP_PROP_FRAME_HEIGHT) < 2000:  # a small picture has fewer pixels to tell by, and costs little
        every = 1
    while cap.grab() and (own is None or i < len(own)):
        first = i if i in anew else first
        if (i - first) % every == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield i, i / fps if own is None else float(own[i]), f
        i += 1
    cap.release()


def noises(path, every, capture=True, read=False):
    """(time, picture, its light, its noise times light), two pictures at a time; the light and noise from before the loop filters if `read`"""
    for *told, _ in weighed(path, every, capture, read, False):
        yield told


def weighed(path, every, capture=True, read=False, weigh=True):
    """The same, and after it what every pixel's noise is worth by the codec's quantiser, or None"""
    cap = cv2.VideoCapture(path)
    turned = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    cap.release()

    def work(t, f, told):
        g, each = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), None
        if told is not None:
            g, each = undone(g, told, turned), worth(told, turned) if weigh else None
        return t, f, g, residual(g) * g, each
    said, last, told = codec(path) if read else None, -1, None
    with ThreadPoolExecutor(WORKERS) as pool:
        waiting = deque()
        for i, t, f in numbered(path, every, capture):
            while read and last < i:
                told, last = next(said, None), last + 1
                if told is None:
                    raise Unread(path)
            waiting.append(pool.submit(work, t, f, told))
            if len(waiting) > WORKERS:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def learn(path, every=4, read=False):
    """(sum of noise times light, sum of light squared): the parts of the best estimate of the pattern"""
    num = den = None
    for _, _, g, w in noises(path, every, read=read):
        if num is None:
            num, den = np.zeros_like(g), np.zeros_like(g)
        num += w
        den += g * g
    return num, den


def flat(k, top=None):
    """Nothing there that differs from pixel to pixel by more than rounding"""
    return not np.isfinite(k).all() or k.std() <= 1e-6 * (np.abs(k).max() if top is None else top)


def pattern(num, den):
    """The pattern with what repeats along rows, columns and the codec's blocks taken out, spread one; not a number where there is none"""
    k = num / (den + 1)
    top = np.abs(k).max()
    k = k - k.mean(0)
    k = k - k.mean(1, keepdims=True)
    if flat(k, top):
        return np.full(k.shape, np.nan, np.float32)
    f = np.fft.rfft2(k)
    a = np.abs(f).astype(np.float32)
    f = f / np.maximum(cv2.blur(a, (65, 65)), 1e-9)
    f = f * np.minimum(1, 3 / np.maximum(np.abs(f), 1e-9))
    k = np.fft.irfft2(f, k.shape).astype(np.float32)
    return (k - k.mean()) / k.std()


def alike(a, b):
    """Spreads by which two patterns match where they lie, or 0 if they match better shifted"""
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape)
    s = c.std()
    return float(c[0, 0] / s) if s > 0 and np.argmax(c) == 0 else 0.0


def to_size(parts, shape):
    if parts[0].shape == shape:
        return parts
    return tuple(cv2.resize(p, shape[::-1], interpolation=cv2.INTER_AREA) for p in parts)


def keep(d, sid, model, parts, read=False):
    """A recording's pattern learnt from before the loop filters lies beside the one learnt from the pictures as decoded: old reports name that one"""
    os.makedirs(os.path.join(STORE, model), exist_ok=True)
    num, den = parts
    path = os.path.join(STORE, model, sid + BEFORE * read + ".npz")
    revoke(sid)
    top = float(den.max())
    if flat(num / (den + 1)):
        return  # a black or empty film taught nothing
    with open(path + ".part", "wb") as f:
        np.savez(f, k=(num / (den + 1)).astype(np.float16), den=(den / top).astype(np.float16), top=top)
    os.replace(path + ".part", path)


def kept(sid, end):
    return [path for name in (sid, sid + BEFORE) for path in glob.glob(os.path.join(STORE, "*", name + end))]


def revoke(sid):
    for path in kept(sid, ".ok"):
        os.remove(path)


def copied(a, b):
    """The same film a second time, whatever was done to its file"""
    return np.ndim(a) == 2 and np.corrcoef(a.ravel()[::7], b.ravel()[::7])[0, 1] > SAME_FILM


def accept(sid, since=0.0):
    """Lets a recording vouch for others: only once everything else about it has been found right, and only with what was learnt since then"""
    for path in kept(sid, ".npz"):
        if os.path.getmtime(path) < since:
            continue
        open(path[:-4] + ".ok", "w").close()


class Parts(tuple):
    """A pattern's parts, and `who` they were learnt from: the recording's id and a hash of what is stored of it"""
    who = None


def stored(path, shape):
    """The parts kept of a recording, at this size; None if its pictures are of another shape or smaller"""
    with np.load(path) as z:
        k, den, top = z["k"], z["den"], float(z["top"])
    if k.shape[0] < shape[0] or abs(k.shape[0] / k.shape[1] - shape[0] / shape[1]) > 0.01:
        return None
    sha = hashlib.sha256(k.tobytes())
    sha.update(den.tobytes())
    sha.update(repr(top).encode())
    den = den.astype(np.float32) * top
    out = Parts(to_size((k.astype(np.float32) * (den + 1), den), shape))
    sid = os.path.basename(path)[:-4]
    out.who = {"id": sid.removesuffix(BEFORE), "sha256": sha.hexdigest()} | ({"undone": True} if sid.endswith(BEFORE) else {})
    return out


def together_from(who, model, shape):
    """Sums of the parts of exactly these recordings, as same_camera made them; None if one is no longer stored as it was"""
    num = den = 0
    for q in who:
        path = os.path.join(STORE, model, q["id"] + BEFORE * bool(q.get("undone")) + ".npz")
        parts = stored(path, shape) if os.path.exists(path) else None
        if parts is None or parts.who != q:
            return None
        num, den = joined(num, den, parts)
    return num, den


def joined(num, den, parts):
    scale = parts[1].mean()  # each recording counts alike, whatever its light
    return num + parts[0] / scale, den + parts[1] / scale


def earlier(sid, model, shape):
    """Patterns' parts of other accepted recordings by phones of this model, newest first; of each the one from before the loop filters, if it has one"""
    left = 3 * MOST
    for path in sorted(glob.glob(os.path.join(STORE, model, "*.npz")), key=os.path.getmtime, reverse=True):
        if os.path.basename(path)[:-4].removesuffix(BEFORE) == sid or not os.path.exists(path[:-4] + ".ok"):
            continue
        if not path.endswith(BEFORE + ".npz") and os.path.exists(path[:-4] + BEFORE + ".ok"):
            continue
        if not left:
            return
        parts = stored(path, shape)
        if parts is None:
            continue
        left -= 1
        yield parts


def same_camera(mine, others, who=None):
    """(spreads of each match, sums of the pattern's parts) over the recordings that share this one's pattern. One that is too weak
    against this recording alone still counts if it matches those that do. Which ones they were is added to the list `who`."""
    match, num, den, weak, films = [], 0, 0, [], []
    for known in (mine, None):
        if known is None:
            if not match:
                break
            known, others, weak = pattern(num, den), weak, []
        for parts in others:
            other = pattern(*parts)
            if (known is mine and copied(known, other)) or any(copied(k, other) for k in films):
                continue  # the same film again proves nothing about the camera, nor twice what it proves once
            z = alike(known, other)
            if z < SAME_CAMERA:
                weak.append(parts)
            elif len(match) < MOST:
                match.append(round(z, 1))
                films.append(other)
                num, den = joined(num, den, parts)
                if who is not None:
                    who.append(parts.who)
    return match, num, den


def spike(k):
    """The pattern less its surroundings: a pixel's own noise matches at one place only, a picture's edges also beside it"""
    around = np.zeros_like(k)
    for s in RING:
        around += np.roll(k, s, (0, 1))
    return k - around / len(RING)


def outline(m, size, shape):
    c = m[OVAL].mean(0)
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.round(c + (m[OVAL] - c) * size).astype(np.int32)), 1)
    return out


def looks(g, before):
    """What decides how much of the pattern gets through, for every cell: (cells, 7), and the small picture. `before` is the
    small picture of LAG_S earlier, whatever the frame rate, or movement would not mean the same in every film."""
    t = min(g.shape) // SHORT
    h, w = g.shape[0] // t, g.shape[1] // t
    g = g[:h * t, :w * t]
    mean = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    parts = lambda x: x.reshape(h, 6, w, 6).transpose(0, 2, 1, 3).reshape(h, w, 36)
    small = cv2.resize(g, (w * 6, h * 6), interpolation=cv2.INTER_AREA)
    fine = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    fine *= fine
    texture = parts(cv2.resize(fine, (w * 6, h * 6), interpolation=cv2.INTER_AREA))
    moved = np.zeros_like(small) if before is None else np.abs(small - before)
    clipped = mean(((g > 245) | (g < 6)).astype(np.float32))
    return np.stack([mean(g) / 255, np.log(texture.mean(2) + 0.01), np.log(np.percentile(texture, 15, axis=2) + 0.01), mean(1 / (1 + cv2.blur(fine, (5, 5)))),
                     clipped, np.log(parts(moved).mean(2) + 0.1), np.log(parts(small).std(2) + 0.1)], -1).astype(np.float32), small


def expected(f, back=False):
    """The match due in every cell, in spreads of chance, up to one factor for the recording; after Chen, Fridrich et al. (2008)"""
    told = PREDICT[back]
    x = np.clip((f - told["mean"]) / told["spread"], -2.5, 2.5)
    n = x.shape[-1]
    x = np.concatenate([np.ones(x.shape[:-1] + (1,)), x] + [x[..., i:i + 1] * x[..., i:] for i in range(n)], -1)
    return np.where(f[..., 4] > 0.5, 0, np.maximum(x @ np.array(told["weights"]), 0))


def patches(m, h, w, t):
    """The unit every cell belongs to: the face's patches first, then blocks beside it, -1 on the face's border; and the face's frame"""
    y, x = np.mgrid[:h, :w]
    unit = ACROSS * DOWN + y // BLOCK * -(-w // BLOCK) + x // BLOCK
    if m is None:
        return unit, None
    along = (m[263] - m[33]) / max(np.linalg.norm(m[263] - m[33]), 1e-6)
    down = np.array([-along[1], along[0]])
    p, q = m[OVAL] @ along, m[OVAL] @ down
    c = (np.stack([x, y], -1) + 0.5) * t
    col = np.clip((c @ along - p.min()) / np.ptp(p) * ACROSS, 0, ACROSS - 1).astype(int)
    row = np.clip((c @ down - q.min()) / np.ptp(q) * DOWN, 0, DOWN - 1).astype(int)
    share = lambda size: cv2.resize(outline(m * 6 / t, size, (h * 6, w * 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    unit = np.where(share(0.9) > 0.6, row * ACROSS + col, np.where(share(1.12) > 0, -1, unit))
    size = np.array([w, h]) * t
    return unit, [*((p.min() * along + q.min() * down) / size), *(np.ptp(p) * along / size), *(np.ptp(q) * down / size)]


def measure(path, k, read=False, back=False):
    """Per looked-at frame: match with the pattern, energy and pixels on the face and beside the head; and for every patch
    (frames, units, 4) its match, energy, match due and cells; if `read` also match and energy as the quantisers weigh them"""
    k = spike(k)
    k /= k.std()
    q = k.shape[1] / 2160
    nulls = [np.roll(k, (round(a * q), round(b * q)), (0, 1)) for a, b in FAR]
    find, rows, sums, past, fits, starts = solid.FaceFinder(), [], [], deque(), [], interruptions(path)
    for t, f, g, w, each in weighed(path, EVERY, read=read):
        s = min(1.0, 1280 / max(g.shape))
        m = find(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f)
        m = None if m is None else m[:, :2] / s
        whole, energy = w * k, w * w
        row = {"t": t, "run": int(np.searchsorted(starts, t, side="right")), "face": None, "rest": None, "outline": None, "head": None}
        areas = {"rest": None}
        if m is not None:
            areas = {"face": outline(m, 0.9, g.shape), "rest": 1 - outline(m, 1.6, g.shape)}
            row["outline"] = np.round(m[OVAL[::3]] / [g.shape[1], g.shape[0]], 3).tolist()
        sizes = {n: g.size if a is None else cv2.countNonZero(a) for n, a in areas.items()}
        areas = {n: a for n, a in areas.items() if enough(sizes[n], g.shape)}
        total = lambda x, n: cv2.mean(x, areas[n])[0] * sizes[n]
        for n in areas:
            row[n] = [total(whole, n), total(energy, n), float(sizes[n])]
        for shifted in nulls:
            x = cv2.multiply(w, shifted)
            for n in areas:
                row[n].append(total(x, n))
        if rows and rows[-1]["run"] != row["run"]:
            past.clear()
        while len(past) > 1 and past[1][0] <= t - LAG_S:
            past.popleft()
        seen, small = looks(g, past[0][1] if past and past[0][0] <= t - LAG_S else None)
        past.append((t, small))
        h, wide = seen.shape[:2]
        size = min(g.shape) // SHORT
        add = lambda x: x[:h * size, :wide * size].reshape(h, size, wide, size).sum((1, 3), dtype=np.float64)
        got, e = add(whole), np.maximum(add(energy), 1e-3)
        due = expected(seen, back) * np.sqrt(e)
        unit, head = patches(m, h, wide, size)
        row["head"] = head and [round(float(v), 4) for v in head]
        beside = unit >= ACROSS * DOWN
        fits.append([(got * due / e)[beside].sum(), (due * due / e)[beside].sum()])
        n = ACROSS * DOWN + -(-h // BLOCK) * -(-wide // BLOCK)
        v = w if each is None else w * each
        each_got = () if each is None else (add(v * k), np.maximum(add(v * v), 1e-3))
        sums.append(np.stack([np.bincount(unit[unit >= 0], x[unit >= 0], minlength=n) for x in (got, e, due, np.ones_like(e), *each_got)], -1))
        rows.append(row)
    sums = np.array(sums)
    # the light and the compression let more or less of the pattern through everywhere: learnt beside the face, while it was there
    fits = np.array(fits)[with_face(rows)].sum(0)
    sums[..., 2] *= max(fits[0], 0) / max(fits[1], 1e-9)
    return rows, sums, (-(-h // BLOCK), -(-wide // BLOCK))


def enough(size, shape):
    """Whether an area of so many pixels is large enough to be judged by itself"""
    return size > 40000 * (shape[1] / 2160) ** 2


def with_face(rows):
    """Which pictures were taken around the time a face was in view, without a break in the film between; all of them if none was"""
    t, run, seen = np.array([r["t"] for r in rows]), np.array([r.get("run", 0) for r in rows]), np.array([r["face"] is not None for r in rows])
    if not seen.any():
        return ~seen
    return np.array([(np.abs(t[seen & (run == b)] - a) <= AROUND_S).any() for a, b in zip(t, run)])


def strength(parts):
    """(spreads, correlation in thousandths, largest of the shifted patterns in spreads, megapixels)"""
    if not parts:
        return None
    p = np.array(parts).sum(0)
    z = p[[0, *range(3, len(p))]] / np.sqrt(p[1] + 1e-9)
    return float(z[0]), float(1000 * z[0] / np.sqrt(p[2])), float(np.abs(z[1:]).max()), float(p[2] / 1e6)


def judge(face, rest, others, whole=None, gone=0.0, back=False):
    """(result, sentence, whether it is worth a line). It stays silent where the pattern could not have been seen anyway.
    `whole` is (match, match due) of the whole face, `gone` the share of it in which the pattern is due and missing.
    A line that does not support means that the pattern should be there and is not, or too little of it: no such face is called live."""
    if not others:
        return "not_enough_evidence", "The camera's noise could not be compared: no other recording by this phone is known yet.", False
    if rest is None or rest[0] < CLEAR:
        return "not_enough_evidence", "The camera's own noise is too weak in this recording to look for it on the face.", False
    if face is None:
        return "not_enough_evidence", "The face was in view too briefly to look for the camera's noise on it.", False
    due = whole is not None and whole[1] >= 1.5 * ENOUGH
    if due and whole[0] < HARDLY * whole[1] or gone >= MUCH:
        return "contradicts", "This camera's own noise pattern is all over the picture but not on the face, so the face was put in.", True
    if gone >= PART:
        return "not_enough_evidence", "This camera's own noise pattern is missing from a part of the face.", True
    if back and due and whole[0] < WHOLE * whole[1]:
        return "not_enough_evidence", "This camera's own noise pattern is weaker on the face than it should be.", True
    if face[0] >= ENOUGH and face[0] >= 2 * face[2] and face[1] >= SHARE * rest[1]:
        return "supports", "The face carries this camera's own noise pattern, as the rest of the picture does.", True
    return "not_enough_evidence", "The camera's noise pattern is too weak on the face to tell.", False


def spreads(sums):
    """(match, match due) in spreads of chance"""
    s = np.sqrt(np.maximum(sums[..., 1], 1e-3))
    return sums[..., 0] / s, sums[..., 2] / s


def states(sums, grid):
    """1 where the pattern is as due, -1 where it is due and missing, 0 where this cannot be told. `sums` holds one array
    (units, 4 or 6) per entry of POOLS. Undecided patches are found together with undecided neighbours only, so that what was put
    into a small part does not hide in a large one; they are missing only if the whole group is, because the undecided are
    the weakest of it. Beside the face nothing is called missing: that was never tried on a picture changed there.
    The match as the blocks weigh it only ever finds: who made the film chose its quantisers, and must not get rid of what is missing by them."""
    face = np.arange(ACROSS * DOWN)
    r, c = face // ACROSS, face % ACROSS
    y, x = np.divmod(np.arange(grid[0] * grid[1]), grid[1])
    blocks = 100 + y // 2 * grid[1] + x // 2
    group = [np.arange(len(face) + len(blocks)), np.r_[(r + 1) // 2 * 2 + c // 2, blocks], np.r_[face * 0, blocks]]
    state = np.zeros(len(group[0]), int)
    for (_, level, may_find), part in zip(POOLS, sums):
        left = (state == 0) & (part[:, 3] > 0)
        g = group[level]
        pooled = lambda some: np.stack([np.bincount(g[some], part[some, j], minlength=g.max() + 1) for j in range(part.shape[1])], -1)
        mine = pooled(left)
        (got, due), (all_got, all_due) = spreads(mine), spreads(pooled(part[:, 3] > 0))
        if part.shape[1] > 4:
            got = spreads(mine[:, [4, 5, 2]])[0]
        gone = (all_due >= DUE) & (all_got < HARDLY * all_due) & (np.arange(len(got)) < 100 if level else np.arange(len(got)) < len(face))
        state = np.where(left, np.where(may_find & (got >= FOUND) & (got >= OF_DUE * due), 1, np.where(gone, -1, 0))[g], state)
    return state


def together(t, run, at):
    """The picture nearest to a moment, and which ones were filmed with it in one go; none are where nothing was filmed at that moment"""
    i = int(np.argmin(np.abs(t - at)))
    return i, (run == run[i]) & (abs(t[i] - at) <= max(STEP_S / 2, films.interval(t)))


def series(rows, sums, grid):
    """Over time: the state of every patch and block, and what came of the match due on the face and beside it, where enough is due to say"""
    t, run = np.array([r["t"] for r in rows]), np.array([r.get("run", 0) for r in rows])
    n = ACROSS * DOWN
    out = {"t": [], "seen": [], "face": [], "rest": [], "outline": [], "head": [], "states": []}
    for at in np.arange(0, t[-1] + STEP_S / 2, STEP_S):
        i, here = together(t, run, at)
        within = {w: sums[here & (np.abs(t - at) <= w / 2)].sum(0) for w in {w for w, _, _ in POOLS}}
        out["t"].append(round(float(at), 3))
        out["seen"].append(round(float(t[i]), 4) if here.any() else None)  # when the picture it goes by was taken
        out["outline"].append(rows[i]["outline"] if here.any() else None)
        out["head"].append(rows[i]["head"] if here.any() else None)
        for name, some in (("face", slice(0, n)), ("rest", slice(n, None))):
            got, due = spreads(within[POOLS[0][0]][some].sum(0))
            out[name].append(round(float(got / due), 3) if due >= DUE and (name == "rest" or rows[i]["outline"]) else None)
        out["states"].append("".join("m.f"[v + 1] for v in states([within[w] for w, _, _ in POOLS], grid)))
    return out | {"grid": grid, "patches": (DOWN, ACROSS)}


def missing(told, rows, sums):
    """Share of the face, over the time it was in view, in which the pattern is due and missing"""
    t, run = np.array([r["t"] for r in rows]), np.array([r.get("run", 0) for r in rows])
    size = np.array([sums[i, :ACROSS * DOWN, 3] * here.any() for i, here in (together(t, run, at) for at in told["t"])])
    gone = np.array([[c == "m" for c in q[:ACROSS * DOWN]] for q in told["states"]])
    return float((size * gone).sum() / max(size.sum(), 1))


def model_of(d):
    """The phone's model as a folder's name; "unknown" is one too, and only the patterns themselves match recordings in it"""
    try:
        with open(os.path.join(d, "capture.json")) as f:
            told = json.load(f).get("device_model")
    except (OSError, ValueError, AttributeError):
        told = None
    return "".join(c if c.isalnum() else "-" for c in str(told or "unknown"))


def main():
    asked = json.load(sys.stdin)
    d, back = asked["dir"], asked.get("camera") == "back"
    path, sid = asked.get("film") or os.path.join(d, "work", "video2.mp4" if back else "video.mp4"), os.path.basename(os.path.normpath(d))
    model = model_of(d) + "-back" * back
    try:
        own, read = learn(path, read=True), True
    except Unread:
        own, read = learn(path), False
    mine = pattern(*own)
    who = []
    match, num, den = same_camera(mine, earlier(sid, model, own[0].shape), who)
    keep(d, sid, model, own, read)
    if not match:
        return {"status": "first", "film": os.path.basename(path), "recordings": 0, "detail": judge(None, None, 0)[1], "signals": []}
    rows, sums, grid = measure(path, pattern(num, den), read, back)
    face, rest = (strength([r[n] for r, near in zip(rows, with_face(rows)) if r[n] and near]) for n in ("face", "rest"))
    told, whole = series(rows, sums, grid), [float(v) for v in spreads(sums[:, :ACROSS * DOWN].sum((0, 1)))]
    gone = missing(told, rows, sums)
    result, detail, speaks = judge(face, rest, len(match), whole, gone, back)
    which = "back" if back else "front"
    detail = detail.replace("this camera's", f"the {which} camera's").replace("This camera's", f"The {which} camera's")
    if back and result == "supports" and whole[0] < WHOLE * whole[1]:  # too little is due to say so, and too little is there to confirm
        speaks, detail = False, "The back camera's noise pattern does not tell enough about the face."
    own, late = clock(path)
    told |= {"until": round(float(rows[-1]["t"] if own is None else own[-1]) + late, 3)}  # where the film ends; the last moment told of may lie just before or after
    if own is not None:
        told |= {"clock": "capture", "t": [round(v + late, 3) for v in told["t"]], "seen": [None if v is None else round(v + late, 4) for v in told["seen"]]}
    named = lambda s: None if s is None else {k: round(v, 2) for k, v in zip(("spreads", "match", "chance_spreads", "megapixels"), s)}
    source = {"film": made.of(path), "times": made.timeline(path), "references": sorted(who, key=lambda q: q["id"])} | ({"undone": True} if read else {})
    return {"status": "ok", "film": os.path.basename(path), "made_from": source, "recordings": len(match), "alike": match, "face": named(face), "rest": named(rest), "of_due": round(whole[0] / whole[1], 3) if whole[1] >= DUE else None, "missing": round(gone, 3), "series": told, "detail": detail,
            "signals": [{"name": "back_camera_noise" if back else "camera_noise", "result": result, "strength": {"face": round(face[0], 1), "rest": round(rest[0], 1)}, "detail": detail}] if speaks else []}


def relearn(d):
    """Learns an accepted recording's patterns anew from before the loop filters, and lets them vouch as the old ones do: only from the very films its report was made from"""
    sid, report = os.path.basename(os.path.normpath(d)), made.told(os.path.join(d, "report.json")) or {}
    vouch = {path: os.path.getmtime(path) for path in kept(sid, ".ok")}
    for model, noise in ((model_of(d), report.get("noise")), (model_of(d) + "-back", report.get("noise_back"))):
        film = ((noise or {}).get("made_from") or {}).get("film") or {}
        path, ok = os.path.join(d, "work", film.get("name", "")), os.path.join(STORE, model, sid + ".ok")
        if ok not in vouch or not os.path.isfile(path) or made.of(path) != film:
            print(sid[:8], model, "left as it is")
            continue
        try:
            keep(d, sid, model, learn(path, read=True), True)
        except Unread:
            print(sid[:8], model, "the codec's work cannot be read")
            continue
        vouch[ok[:-3] + BEFORE + ".ok"] = vouch[ok]
        print(sid[:8], model, "learnt anew")
    for path, since in vouch.items():
        open(path, "w").close()
        os.utime(path, (since, since))


if __name__ == "__main__":
    # it runs beside the examiner's other checks; on a Mac OpenCV takes every core unless told 1
    cv2.setNumThreads(1)
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "2")
    np.seterr(all="ignore")
    if sys.argv[1:2] == ["relearn"]:
        for folder in sys.argv[2:]:
            relearn(folder)
    else:
        json.dump(main(), sys.stdout)
