"""Does the face move the way living skin does, once the head itself is held still?

A grid of points on the face and neck is followed through every unbroken stretch by TAPNext++ (pixels
only, no face model), the best rigid head is fitted to them and taken away. What is left is skin: lips,
cheeks, chin. A photo, a still on a screen and a rigid mask leave only tracking noise.

A face that holds still is no evidence of a mask, so this only ever speaks for a recording. It says
nothing about who the face is, and a played-back video of a living face moves too. Limits and how they
were set: SOFTFACE.md. stdin {"dir"}, stdout one JSON object; {"lids": true} also measures the eyelids,
which is not judged (reflections in glasses spoil it). {"films": {"front": path or null, "back": path or
null}} says which films to look at; without it those in work/ are taken. Runs in .venv-soft."""
import json
import os
import sys
import traceback

import cv2
import numpy as np

from shared import ROOT
from shared import films
from checks.head import check as head3d
from checks.solid import solid

WEIGHTS = os.path.expanduser("~/.cache/boreal-soft/tapnextpp_ckpt.pt")
WEIGHTS_URL = "https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt"

RATE = 15                   # frames a second that are looked at
BOX, FACE_PX, EYE_LINE = 512, 210.0, 185.0
MIN_FACE_PX = 150           # in a picture 1008 high
GAP_S, MIN_STRETCH_S, MAX_FRAMES = 0.25, 0.7, 230
MAX_TURN_DEG = 25
REGIONS = ("lids", "brows", "mouth", "cheeks", "chin", "nose", "forehead", "neck")
HOLD = (3, 5, 6)            # points that place the head; a robust fit lets cheeks go when they smile
STILL = (5, 6)              # points that set the noise
# in percent of the face's width; see SOFTFACE.md
SKIN_MOVES, OVER_NOISE, MIN_SECONDS = 0.28, 1.6, 2.0
JUDGED = ("mouth", "cheeks", "chin")
# a reflection in glasses slides about 1% of the face's width per degree and can cover one lid only
MAX_LID_TURN_DEG = 8

_BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
_UPPER = [159, 160, 158, 161, 157, 386, 385, 387, 384, 388]
_LOWER = [145, 144, 153, 163, 154, 374, 380, 373, 381, 390]
# both eyes in the steadied picture: x, y, width, height; and how large the tracker sees them
_EYES, _EYES_SEEN = (145, 130, 223, 111), (512, 256)
_ANCHORS = [33, 133, 362, 263, 168, 6]
_MODEL = None


def turn(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


# ---------------------------------------------------------------- pictures

def steady(img, m):
    """The face at a fixed size, place and tilt, and the warp that put it there."""
    eyes = m[[362, 263]].mean(0) - m[[33, 133]].mean(0)
    # three measures of its size, because each shrinks with some turn of the head
    size = np.median([np.linalg.norm(m[454] - m[234]), 1.55 * np.linalg.norm(eyes), 0.78 * np.linalg.norm(m[10] - m[152])])
    a, q = np.arctan2(eyes[1], eyes[0]), FACE_PX / size
    r = q * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    warp = np.c_[r, np.array([BOX / 2, EYE_LINE]) - r @ m[_ANCHORS].mean(0)]
    return cv2.warpAffine(img, warp, (BOX, BOX), flags=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), warp


def read(path, k_of):
    """Every whole face in view: times, steadied pictures, warps, face points in camera pixels.
    Times are when the pictures were taken where shared/films.py knows it ("clock"), else picture number by rate."""
    cap, finder, taken = cv2.VideoCapture(path), solid.FaceFinder(), films.seconds(path)
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / RATE))
    fps, i, rows, size = cap.get(cv2.CAP_PROP_FPS) or 30.0, 0, [], None
    while cap.grab():
        if taken is not None and i >= len(taken):
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            q = head3d.SIDE / max(f.shape[:2])
            f = cv2.resize(f, None, fx=q, fy=q, interpolation=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR)
            m, size = finder(f), f.shape[1::-1]
            if m is not None and np.linalg.norm(m[454] - m[234]) > MIN_FACE_PX:
                u = m[head3d.USE]
                if ((u > 3) & (u < np.array(size) - 3)).all(1).mean() > 0.97:
                    rows.append((i / fps if taken is None else taken[i], *steady(f, m), m))
        i += 1
    cap.release()
    k = k_of(*size) if size and rows else None
    if k is None:
        return None
    t, img, warp, m = (np.array(v) for v in zip(*rows))
    return {"t": t, "img": img, "A": warp, "m": m, "k": k, "clock": None if taken is None else "capture"}


# ---------------------------------------------------------------- points

def _model():
    global _MODEL
    if _MODEL is None:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(f"{WEIGHTS} is missing; fetch it from {WEIGHTS_URL}")
        sys.path.insert(0, os.path.join(ROOT, "..", "third_party", "tapnet"))
        from shared import device
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        _MODEL = TAPNextPP.from_checkpoint(WEIGHTS, device=device.name(), input_resolution=256)
    return _MODEL


def follow(img, start, q):
    """Points q of frame `start` in every frame, forwards and backwards."""
    n, model = len(img), _model()
    p, v = np.full((n, len(q), 2), np.nan), np.zeros((n, len(q)), bool)
    for order in (range(start, n), range(start, -1, -1)):
        state = None
        for i in order:
            p[i], v[i], state = model.track_frame(img[i], q) if state is None else model.track_frame(img[i], state=state)
    return p, v


def lay_out(l, step=13):
    """A grid over face and throat, and the region of each point, from one frame's face points."""
    oval, w, chin = l[solid._OVAL], np.linalg.norm(l[454] - l[234]), l[152]
    area = np.zeros((BOX, BOX), np.uint8)
    c = oval.mean(0)
    cv2.fillConvexPoly(area, cv2.convexHull(np.round(c + (oval - c) * [0.97, 1.0]).astype(np.int32)), 1)
    cv2.fillConvexPoly(area, np.round([chin + [x * w, y * w] for x, y in ((-0.33, 0.03), (0.33, 0.03), (0.30, 0.34), (-0.30, 0.34))]).astype(np.int32), 2)
    y, x = np.mgrid[6:BOX:step, 6:BOX:step]
    on = area[y, x] > 0
    q = np.c_[x[on], y[on]].astype(np.float32)
    near = lambda idx, r: np.linalg.norm(q[:, None] - l[idx][None], axis=2).min(1) < r * w
    at = head3d.C[np.argmin(np.linalg.norm(q[:, None] - l[None, :468], axis=2), 1)]
    eye, lips = head3d.C[_ANCHORS[:4], 1].mean(), head3d.C[solid._LIPS, 1].mean()
    x, y, reg = np.abs(at[:, 0]), at[:, 1], np.full(len(q), -1)
    reg[(x < 0.14) & (y > eye - 0.02) & (y < lips - 0.12)] = 5
    reg[y < eye - 0.16] = 6
    reg[(x >= 0.14) & (y > eye + 0.08) & (y < lips + 0.02)] = 3
    reg[y > lips + 0.08] = 4
    reg[near(solid._LIPS, 0.05)] = 2
    reg[near(_BROWS, 0.035)] = 1
    for e in (solid._EYE_A, solid._EYE_B):
        ring = np.float32(l[e]).reshape(-1, 1, 2)
        reg[np.array([cv2.pointPolygonTest(ring, (float(a), float(b)), False) >= 0 for a, b in q]) | near(e, 0.03)] = 0
    reg[area[q[:, 1].astype(int), q[:, 0].astype(int)] == 2] = 7
    return q, reg


# ---------------------------------------------------------------- the rigid head

def hold_still(p, seen, k, rot, tr, hold, rounds=25):
    """What a rigid head cannot explain, in units of the image plane: (frames, points, 2).

    p: tracks in camera pixels; poses start from the face points and are refitted to the tracks of the
    `hold` points; every point gets one place on the head."""
    u = np.nan_to_num((p - k[:2, 2]) / [k[0, 0], k[1, 1]])
    rot, tr, w = list(rot), list(tr), seen.astype(float)
    for _ in range(rounds):
        r, t = np.array(rot), np.array(tr)
        h, g, z = 0, 0, w / t[:, None, 2] ** 2
        for j in (0, 1):
            a = u[..., j:j + 1] * r[:, None, 2] - r[:, None, j]
            b = t[:, None, j] - u[..., j] * t[:, None, 2]
            h, g = h + np.einsum("nm,nmi,nmj->mij", z, a, a), g + np.einsum("nm,nmi,nm->mi", z, a, b)
        x = np.linalg.solve(h + 1e-7 * np.eye(3) * (np.trace(h, axis1=1, axis2=2)[:, None, None] + 1e-12), g[..., None])[..., 0]
        c = x @ r.transpose(0, 2, 1) + t[:, None]
        e = u - c[..., :2] / c[..., 2:]
        size = np.linalg.norm(e, axis=2)
        typical = np.median(size[seen & hold]) if (seen & hold).any() else 1.0
        w = seen / (1 + (size / (2 * typical + 1e-12)) ** 2)
        for i in range(len(p)):
            ok = hold & (w[i] > 0.02)
            if ok.sum() < 12:
                continue
            arm = x[ok] @ rot[i].T
            at = arm + tr[i]
            iz = 1 / at[:, 2]
            seen_at = at[:, :2] * iz[:, None]
            moved = lambda v: ((v[:, :2] - seen_at * v[:, 2:]) * iz[:, None]).ravel()
            jac = np.stack([moved(np.cross(ax, arm)) for ax in np.eye(3)] + [moved(np.tile(ax, (len(arm), 1))) for ax in np.eye(3)], 1)
            wt = np.repeat(w[i][ok], 2)[:, None]
            d = np.linalg.solve((jac * wt).T @ jac + 1e-9 * np.eye(6), (jac * wt).T @ (u[i][ok] - seen_at).ravel())
            rot[i], tr[i] = cv2.Rodrigues(d[:3])[0] @ rot[i], tr[i] + d[3:]
    return e, np.array(rot), np.array(tr)


def flatten(p, seen, start, hold):
    """What a flat sheet cannot explain, in pixels: every frame matched to `start` by one homography of the `hold` points."""
    out = np.full(p.shape, np.nan)
    for i in range(len(p)):
        ok = hold & seen[i] & seen[start]
        if ok.sum() < 12:
            continue
        h, _ = cv2.findHomography(p[start][ok], p[i][ok], cv2.RANSAC, 1.5)
        if h is not None:
            out[i] = p[i] - cv2.perspectiveTransform(p[start][None].astype(np.float64), h)[0]
    return out


def poses(m, k):
    """Head pose per frame from the face points, and how well one shape fits each frame."""
    u = head3d.USE
    pick = np.unique(np.linspace(0, len(m) - 1, 60).round().astype(int))
    shape = head3d.triangulate(m[pick][:, u], k)[0]
    rot, tr, miss = [], [], []
    for x in map(np.ascontiguousarray, m[:, u]):
        _, r, t = cv2.solvePnP(shape, x, k, None, flags=cv2.SOLVEPNP_SQPNP)
        r, t = cv2.solvePnPRefineLM(shape, x, k, None, r, t)
        rot.append(cv2.Rodrigues(r)[0])
        tr.append(t[:, 0])
        miss.append(np.median(np.linalg.norm(cv2.projectPoints(shape, r, t, k, None)[0][:, 0] - x, axis=1)) / np.linalg.norm(x.max(0) - x.min(0)))
    i = list(u)
    return np.array(rot), np.array(tr), np.array(miss), np.linalg.norm(shape[i.index(454)] - shape[i.index(234)])


# ---------------------------------------------------------------- one stretch, one clip

def stretches(t):
    cut = np.flatnonzero(np.diff(t) > GAP_S) + 1
    return [s for s in np.split(np.arange(len(t)), cut) if len(s) > 8 and t[s[-1]] - t[s[0]] >= MIN_STRETCH_S]


def lasted(t, rows=None):
    """Seconds between neighbouring pictures, both of them among `rows`; a gap is not time in view."""
    d, rows = np.diff(t), np.ones(len(t), bool) if rows is None else rows
    return float(d[(d <= GAP_S) & rows[1:] & rows[:-1]].sum())


def settled(t, fits, seen, hold):
    """Which pictures all the explanations were tried on and that are not blurred, in stretches long enough to count."""
    keep = np.ones(len(t), bool)
    for e in fits:
        known = seen & np.isfinite(e).all(2)
        kept = (known & hold).sum(1) >= 12
        if kept.sum() < 9:
            return None
        # a blurred frame moves every point; leave it out
        jolt = np.array([np.median(np.linalg.norm(a[b & hold], axis=1)) if c else np.inf for a, b, c in zip(e, known, kept)])
        keep &= jolt < 3 * np.median(jolt[kept])
    left = np.flatnonzero(keep)
    runs = stretches(t[left])
    return np.isin(np.arange(len(t)), left[np.concatenate(runs)]) if runs else None


def study(c, rot, tr, width):
    """Leftover motion in one unbroken stretch, as `measure` gives it."""
    t, m, k, warp = c["t"], c["m"], c["k"], c["A"]
    mid = min(range(len(t)), key=lambda i: np.median([turn(rot[i], r) for r in rot[::2]]))
    near = np.array([turn(r, rot[mid]) for r in rot]) < MAX_TURN_DEG
    sharp = np.array([cv2.Laplacian(cv2.cvtColor(i[60:330, 150:360], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() for i in c["img"]])
    start = int(np.argmax(np.where(np.array([turn(r, rot[mid]) for r in rot]) < 10, sharp, 0)))
    q, reg = lay_out(m[start] @ warp[start][:, :2].T + warp[start][:, 2])
    p, v = c["tracks"](start, q) if "tracks" in c else follow(c["img"], start, q)
    seen = v & near[:, None] & ((p > 4) & (p < BOX - 4)).all(2)
    back = np.array([cv2.invertAffineTransform(a) for a in warp])
    p = np.einsum("nij,nkj->nki", back[:, :, :2], p) + back[:, None, :, 2]
    hold = np.isin(reg, HOLD)
    use = (seen & hold).sum(1) >= 25
    if use.sum() < 9:
        return None
    t, seen = t[use], seen[use]
    p, start = p[use], int(np.argmin(np.abs(np.flatnonzero(use) - start)))
    e, rot, tr = hold_still(p, seen, k, rot[use], tr[use], hold)
    # in percent of the face's width; motion counts only if neither a rigid head nor a flat sheet explains it
    unit = 100 / (width * k[0, 0] / tr[:, 2])[:, None, None]
    fits = (e * [k[0, 0], k[1, 1]] * unit, flatten(p, seen, start, hold) * unit)
    calm = settled(t, fits, seen, hold)
    ways = [measure(t, x, seen, reg, hold, calm) for x in fits] if calm is not None else [None]
    if not all(ways):
        return None
    best = dict(min(ways, key=lambda w: w["noise"]))
    # a region's size, its trace and its time all come from the explanation that leaves least of it
    least = {n: min(ways, key=lambda w: w["size"][n]) for n in best["size"] if all(n in w["size"] for w in ways)}
    return {**best, **{key: {n: w[key][n] for n, w in least.items()} for key in ("size", "series", "held")}}


def measure(t, e, seen, reg, hold, calm=None):
    """Leftover motion per region over time, its size, for how long it was seen, and the size of the noise."""
    calm = settled(t, (e,), seen, hold) if calm is None else calm
    if calm is None:
        return None
    seen = seen & np.isfinite(e).all(2)
    t, seen, e = t[calm], seen[calm], e[calm]
    run = np.r_[0, np.cumsum(np.diff(t) > GAP_S)]
    near_t = np.exp(-0.5 * ((t[:, None] - t[None]) / 0.09) ** 2) * (run[:, None] == run[None])
    weight = near_t @ seen
    x = np.einsum("ab,bmi->ami", near_t, np.where(seen[..., None], e, 0)) / np.maximum(weight, 1e-6)[..., None]
    x[weight < 0.8] = np.nan
    good = (weight >= 0.8).mean(0) > 0.6
    still = np.isin(reg, STILL) & good
    if still.sum() < 6:
        return None
    x[:, good] -= np.nanmedian(x[:, good], 0)
    out = {"t": t, "seconds": lasted(t), "size": {}, "series": {}, "held": {}}
    out["noise"] = float(np.median(np.sqrt(np.nanmean((x[:, still] ** 2).sum(2), 0))))
    for j, name in enumerate(REGIONS):
        of = (reg == j) & good
        rows = (weight[:, of] >= 0.8).sum(1) >= 4
        if of.sum() < 4 or rows.sum() < 9:
            continue
        # what the region's points do together; noise is each point's own
        a, s, _ = np.linalg.svd(np.nan_to_num(x[rows][:, of]).reshape(rows.sum(), -1), full_matrices=False)
        out["size"][name] = float(s[0] / np.sqrt(rows.sum() * of.sum()))
        out["series"][name] = np.full(len(t), np.nan)
        out["series"][name][rows] = a[:, 0] * s[0] / np.sqrt(of.sum())
        out["held"][name] = lasted(t, rows)
    return out


def lay_out_lids(l, step=9):
    """A fine grid on both eyes, magnified: points to follow, and 0/1 upper/lower lid of one eye, 2/3 of the other."""
    x0, y0, w, h = _EYES
    y, x = np.mgrid[6:_EYES_SEEN[1]:step, 6:_EYES_SEEN[0]:step]
    q = np.c_[x.ravel(), y.ravel()].astype(np.float32)
    p = q / [_EYES_SEEN[0] / w, _EYES_SEEN[1] / h] + [x0, y0]
    width, reg = np.linalg.norm(l[454] - l[234]), np.full(len(q), -1)
    far = lambda idx: np.linalg.norm(p[:, None] - l[idx][None], axis=2).min(1)
    upper = far(_UPPER) <= far(_LOWER)
    for k, (ring, a, b) in enumerate(((solid._EYE_A, 33, 133), (solid._EYE_B, 362, 263))):
        edge = np.float32(l[ring]).reshape(-1, 1, 2)
        inside = np.array([cv2.pointPolygonTest(edge, (float(u), float(v)), True) for u, v in p]) > -0.028 * width
        middle = np.abs(p[:, 0] - (l[a, 0] + l[b, 0]) / 2) < 0.375 * np.linalg.norm(l[a] - l[b])
        reg[inside & middle] = 2 * k + np.where(upper, 0, 1)[inside & middle]
    return q[reg >= 0], reg[reg >= 0]


def lids(c, rot, tr, width):
    """How far the upper lids move against the lower ones, in percent of the face's width, over time.

    Upper against lower, because a reflection in glasses moves both. Poses come from the face points."""
    t, k, warp = c["t"], c["k"], c["A"]
    mid = min(range(len(t)), key=lambda i: np.median([turn(rot[i], r) for r in rot[::2]]))
    near = np.array([turn(r, rot[mid]) for r in rot]) < MAX_LID_TURN_DEG
    if near.sum() < 14:
        return None
    x0, y0, w, h = _EYES
    q, reg = lay_out_lids(c["m"][mid] @ warp[mid][:, :2].T + warp[mid][:, 2])
    if min(np.bincount(reg, minlength=4)) < 3:
        return None
    if "lid_tracks" in c:
        p, v = c["lid_tracks"](mid, q)
    else:
        p, v = follow(np.array([cv2.resize(i[y0:y0 + h, x0:x0 + w], _EYES_SEEN, interpolation=cv2.INTER_CUBIC) for i in c["img"]]), mid, q)
    p = p / [_EYES_SEEN[0] / w, _EYES_SEEN[1] / h] + [x0, y0]
    back = np.array([cv2.invertAffineTransform(a) for a in warp])
    u = (np.einsum("nij,nkj->nki", back[:, :, :2], p) + back[:, None, :, 2] - k[:2, 2]) / [k[0, 0], k[1, 1]]
    seen = v & near[:, None]
    a, g = 0, 0
    for j in (0, 1):
        row = u[..., j:j + 1] * rot[:, None, 2] - rot[:, None, j]
        a = a + np.einsum("nm,nmi,nmj->mij", seen.astype(float), row, row)
        g = g + np.einsum("nm,nmi,nm->mi", seen.astype(float), row, tr[:, None, j] - u[..., j] * tr[:, None, 2])
    x = np.linalg.solve(a + 1e-9 * np.eye(3) * (np.trace(a, axis1=1, axis2=2)[:, None, None] + 1e-12), g[..., None])[..., 0]
    at = x @ rot.transpose(0, 2, 1) + tr[:, None]
    e = 100 * (u - at[..., :2] / at[..., 2:]) * (tr[:, 2] / width)[:, None, None]
    upright = warp[:, :, :2] / np.linalg.norm(warp[:, 0, :2], axis=1)[:, None, None]
    down = np.einsum("nj,nkj->nk", upright[:, 1], e)
    down[~seen] = np.nan
    ok = near & (seen.mean(1) > 0.5)
    if ok.sum() < 14:
        return None
    down = down[ok] - np.nanmedian(down[ok], 0)
    each = np.full((4, len(down)), np.nan)
    for n in range(4):
        some = np.isfinite(down[:, reg == n]).any(1)
        each[n, some] = np.nanmedian(down[some][:, reg == n], 1)
    # blank where a lid was out of sight
    gap = (each[0] - each[1] + each[2] - each[3]) / 2
    whole = np.isfinite(gap)
    if whole.sum() < 14:
        return None
    return {"t": t[ok], "gap": gap - gap[whole].mean(), "seconds": lasted(t[ok], whole)}


def clip(c):
    """Every long enough stretch of one camera, put together by time."""
    parts, eyes = [], []
    whole = stretches(c["t"])
    whole.sort(key=len, reverse=True)
    left = MAX_FRAMES
    if whole:
        rot, tr, miss, width = poses(c["m"][np.concatenate(whole)], c["k"])
        order = {int(i): n for n, i in enumerate(np.concatenate(whole))}
        # a face found where there is none does not fit the head seen in the rest
        fits = miss < max(0.02, 3 * np.median(miss))
    for s in whole:
        s = np.array([i for i in s if fits[order[int(i)]]], int)[:left]
        if len(s) < 9 or c["t"][s[-1]] - c["t"][s[0]] < MIN_STRETCH_S:
            continue
        left -= len(s)
        n = [order[int(i)] for i in s]
        sub = {"t": c["t"][s], "img": c["img"][s], "A": c["A"][s], "m": c["m"][s], "k": c["k"]}
        if "tracks" in c:
            sub["tracks"] = c["tracks"](s)
            sub["lid_tracks"] = c["lid_tracks"](s)
        r, e = study(sub, rot[n], tr[n], width), lids(sub, rot[n], tr[n], width) if c.get("lids") else None
        if e:
            eyes.append(e)
        if r and r["seconds"] >= 0.5:
            parts.append(r)
        if left < 9:
            break
    return sorted(parts, key=lambda r: r["t"][0]), sorted(eyes, key=lambda r: r["t"][0])


def pool(parts, eyes=()):
    """Root mean square over the stretches, by seconds; a region's over those it was seen in."""
    total = sum(p["seconds"] for p in parts)
    held = {n: sum(p["held"].get(n, 0.0) for p in parts) for n in REGIONS if any(n in p["size"] for p in parts)}
    size = {n: float(np.sqrt(sum(p["held"][n] * p["size"][n] ** 2 for p in parts if n in p["size"]) / of)) for n, of in held.items() if of}
    noise = float(np.sqrt(sum(p["seconds"] * p["noise"] ** 2 for p in parts) / total)) if total else None
    looked = sum(np.isfinite(e["gap"]).sum() for e in eyes)
    gap = float(np.sqrt(sum(np.nansum(e["gap"] ** 2) for e in eyes) / looked)) if looked else None
    return {**({"lids": {"seconds": sum(e["seconds"] for e in eyes), "gap": gap}} if eyes else {}), "seconds": total, "noise": noise, "size": size, "held": held}


def limit(noise):
    """What a region's root mean square has to reach, in percent of the face's width."""
    return max(SKIN_MOVES, OVER_NOISE * noise)


def judge(got):
    """(result, sentence) from one camera's numbers, before they are rounded. Still skin never counts against anyone."""
    size, noise = got["size"], got["noise"]
    skin = [size[n] for n in JUDGED if n in size and got["held"][n] >= MIN_SECONDS]
    if noise is None or got["seconds"] < MIN_SECONDS or len(skin) < 3:
        return "not_enough_evidence", "The face was in view too briefly to see its skin move."
    if max(skin) >= limit(noise):
        return "supports", "The face moves like skin, not like a photo or a rigid mask."
    if max(skin) >= SKIN_MOVES:
        return "not_enough_evidence", "The picture is too unsteady to tell moving skin from tracking error."
    return "not_enough_evidence", "The face held still, so its skin shows nothing either way."


def told(got):
    """One camera's numbers as they go into the report."""
    out = {"seconds": round(got["seconds"], 1), "noise": None if got["noise"] is None else round(got["noise"], 3), "size": {n: round(v, 3) for n, v in got["size"].items()}}
    if "lids" in got:
        out = {"lids": {"seconds": round(got["lids"]["seconds"], 1), "gap": None if got["lids"]["gap"] is None else round(got["lids"]["gap"], 3)}, **out}
    if got["noise"] is not None:
        out["regions"] = {n: {"rms": round(got["size"][n], 3), "limit": round(limit(got["noise"]), 3), "seconds": round(got["held"][n], 1)} for n in JUDGED if n in got["size"]}
    return out


def combine(cameras):
    """One signal over the cameras: skin seen moving by one is enough."""
    best = max(cameras.values(), key=lambda g: (g["result"] == "supports", g["seconds"]), default=None)
    return [{"name": "living_skin", "result": best["result"] if best else "not_enough_evidence", "strength": None, "detail": best["detail"] if best else "No face was in view."}]


def line(parts, of, end=lambda v: None):
    """One trace over all the stretches; `end` makes what closes each unbroken piece from its last value, a blank for one."""
    pieces = [v for p in parts for v in np.split(np.asarray(of(p), float), np.flatnonzero(np.diff(p["t"]) > GAP_S) + 1)]
    return [None if v is None or not np.isfinite(v) else round(float(v), 3) for q in pieces for v in (*q, end(q[-1]))]


def one(path, capture, camera, job):
    """One camera's numbers and traces, or None where it shows no face."""
    c = read(path, lambda w, h: head3d.lens(capture, camera, w, h))
    if c is None:
        return None
    c["lids"] = bool(job.get("lids"))
    parts, eyes = clip(c)
    got = pool(parts, eyes)
    out = told(got)
    out["result"], out["detail"] = judge(got)
    clock = {"clock": c["clock"]} if c["clock"] else {}
    times = lambda rows: line(rows, lambda p: p["t"], lambda last: last + 0.01)
    series = {"t": times(parts), **clock, **{n: line(parts, lambda p: p["series"].get(n, np.full(len(p["t"]), np.nan))) for n in JUDGED}}
    if eyes:
        series["lids"] = {"t": times(eyes), **clock, "gap": line(eyes, lambda e: e["gap"])}
    return out, series


def main(job):
    d = job["dir"]
    capture = solid.described(os.path.join(d, "capture.json"))
    paths = job["films"] if "films" in job else {c: q for c, q in (("front", os.path.join(d, "work", "video.mp4")), ("back", os.path.join(d, "work", "video2.mp4"))) if os.path.exists(q)}
    # a guessed lens would leave motion that is not the skin's
    paths = {c: q for c, q in paths.items() if q}
    left_out = {c: "capture.json does not say what lens the pictures were taken with" for c in paths if head3d.lens(capture, c, 9, 16) is None}
    cameras, series, failed = {}, {}, {}
    for camera in [c for c in paths if c not in left_out]:
        try:
            found = one(paths[camera], capture, camera, job)
        except Exception as e:
            # whatever is wrong with one camera's film, the other's stands
            traceback.print_exc()
            failed[camera] = f"{type(e).__name__}: {str(e)[:200]}"
            continue
        if found:
            cameras[camera], series[camera] = found
    left_out.update(failed)
    out = {"signals": combine(cameras), "cameras": cameras, "series": series, **({"left_out": left_out} if left_out else {})}
    if paths and len(left_out) == len(paths):
        return {"status": "error" if failed else "unavailable", "reason": next(iter((failed or left_out).values())), **out, "signals": []}
    return {"status": "ok", **out}


if __name__ == "__main__":
    json.dump(main(json.load(sys.stdin)), sys.stdout, default=float)
