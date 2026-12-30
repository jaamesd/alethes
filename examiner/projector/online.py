"""The rig worked out from a recording itself: nobody has to measure anything beforehand. Every pair of cells flickers after a code of its own, so what a camera's
pixel did over a few seconds says which pair lit it. Those places are what calibrate.solve() needs; whatever moved, or was not lit, agrees with no code."""

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate
import field
import settle
import shape

SIDES, dev, T = shape.SIDES, shape.dev, shape.T
SURE = 0.45  # how well a pixel must follow a code, or more in a short recording: among 16,200 codes one always fits a little
LAGS = np.arange(0.02, 0.30, 0.008)
SMALL = 540  # pixels across the shorter side that are looked at
MOST = 400  # frames of each camera
LAST = {}  # every pair's own delay, for looking at
ENOUGH = 150  # pairs seen by both cameras. A poor rig made from few is told by how far it has to be bent afterwards: examine.sure_of_rig()
PIECE = 2.5  # seconds: whoever moves stands still for that long somewhere, and what they hide shows somewhere


def unit(x):
    x = x - x.mean(0)
    return x / (x.norm(dim=0) + 1e-9)


def slot_at(starts, t):
    return np.searchsorted(starts, t, "right") - 1


def flicker(frames, step, wide=25):
    """What every spot did against its surroundings: frames by height by width. Lamps, colours and the camera's own changes go, the cells stay"""
    out, k = [], 2 * int(round(wide / step / 2)) + 1
    for f in frames:
        x = shape.light(cv2.resize(f, (f.shape[1] // step, f.shape[0] // step), interpolation=cv2.INTER_AREA))
        b = F.avg_pool2d(x[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
        out.append((x - b) / (b + 2e-3))
    return torch.stack(out)


def follow(X, codes):
    """For every pixel the pair whose code it follows best, and how well: X frames by pixels, codes frames by pairs. Below 0: the pair's other half"""
    a, c, val, who = unit(X), unit(codes), [], []
    for i in range(0, a.shape[1], 20000):
        r = a[:, i : i + 20000].T @ c
        j = r.abs().argmax(1)
        who.append(j)
        val.append(r.gather(1, j[:, None])[:, 0])
    return torch.cat(val).cpu().numpy(), torch.cat(who).cpu().numpy()


def middles(val, who, across, step, sure):
    """{pair: (its middle in the projector's picture, in the camera's)}"""
    y, x = np.divmod(np.arange(len(who)), across)
    ok = np.abs(val) > sure
    order = np.argsort(who[ok], kind="stable")
    ids, first, num = np.unique(who[ok][order], return_index=True, return_counts=True)
    x, y, v = x[ok][order], y[ok][order], val[ok][order]
    out = {}
    for i, s, n in zip(ids, first, num):
        xs, ys, vs = x[s : s + n], y[s : s + n], v[s : s + n]
        near = (np.abs(xs - np.median(xs)) < 30 / step) & (np.abs(ys - np.median(ys)) < 30 / step)
        halves = []
        for sign in (1, -1):
            k = near & (vs * sign > 0)
            if k.sum() < 2:
                break
            g = np.abs(vs[k]) - 0.8 * sure
            halves.append([np.average(xs[k], weights=g), np.average(ys[k], weights=g)])
        if len(halves) < 2 or near.mean() < 0.8:
            continue
        r, p = divmod(int(i), field.PAIRS)
        out[int(i)] = (np.array([(2 * p + 1) * field.CELL, (r + 0.5) * field.CELL], float), (np.mean(halves, 0) + 0.5) * step - 0.5)
    return tidy(out)


def tidy(M, off=2.5, least=8):
    """Without those that do not lie where their neighbours say"""
    P = np.full((field.ROWS, field.PAIRS, 2), np.nan)
    for i, (_, at) in M.items():
        P[divmod(i, field.PAIRS)] = at
    keep = {}
    for i in M:
        r, c = divmod(i, field.PAIRS)
        a, b = slice(max(r - 3, 0), min(r + 4, field.ROWS)), slice(max(c - 3, 0), min(c + 4, field.PAIRS))
        rr, cc = np.mgrid[a, b]
        q = P[a, b].reshape(-1, 2)
        k = np.isfinite(q[:, 0]) & ((rr.ravel() != r) | (cc.ravel() != c))
        if k.sum() < least:
            continue
        A = np.c_[rr.ravel()[k] - r, cc.ravel()[k] - c, np.ones(k.sum())]
        z, wt = q[k], np.ones(k.sum())
        for _ in range(4):
            s = np.linalg.lstsq(A * wt[:, None], z * wt[:, None], rcond=None)[0]
            e = np.linalg.norm(A @ s - z, axis=1)
            wt = 1 / (1 + (e / max(np.median(e), 0.3)) ** 2)
        if np.linalg.norm(s[2] - M[i][1]) < off and np.median(e) < off:
            keep[i] = M[i]
    return keep


@torch.no_grad()
def places(film, side, note=print):
    """Every pair that can be told by its flicker, the delay, and each such pair's own delay"""
    starts, h, w = film.starts, *film.frames[side][0].shape[:2]
    pick = np.arange(len(film.times[side]))
    pick = pick[film.times[side] > starts[0] + 0.05][:MOST]
    t, step = film.times[side][pick], max(1, min(h, w) // SMALL)
    X = flicker([film.frames[side][i] for i in pick], step)
    n, H, W = X.shape
    X = X.reshape(n, -1)
    codes = torch.stack([film.codes[k].reshape(-1) for k in range(len(starts))])
    sure = max(SURE, 5.2 / np.sqrt(max(len(np.unique(slot_at(starts, t))), 1)))
    some = torch.randperm(H * W, generator=torch.Generator().manual_seed(0))[:6000].to(dev)
    curve = []
    for lag in LAGS:
        k = slot_at(starts, t - lag)
        ok = T(np.nonzero(k >= 0)[0]).long()
        curve.append(float(((unit(X[ok][:, some]).T @ unit(codes[T(k[k >= 0]).long()])).abs().amax(1) > sure).float().mean()))
    curve = np.array(curve)
    curve = curve - np.median(curve)
    if curve.max() < 0.004:
        return {}, None, {}
    lag = float(np.mean(LAGS[curve > 0.7 * curve.max()]))
    own = np.full(codes.shape[1], lag)
    M, trace, X0 = {}, 0.0, X
    for again in range(2):
        k = slot_at(starts, t[:, None] - own[None])
        use = (k >= 0).all(1)
        seen = codes.gather(0, T(k[use]).long()) if again else codes[T(k[use][:, 0]).long()]
        val, who = follow(X[T(np.nonzero(use)[0]).long()], seen)
        M = middles(val, who, W, step, sure)
        if len(M) < 100:
            return M, lag, {}
        # how each pair's two halves went, against its code at every delay
        ids = np.array(sorted(M))
        at = np.array([M[i][1] for i in ids])
        d = np.diff(at, axis=0)[np.diff(ids) == 1]
        way = np.median(d, 0) / 4 / step
        g = lambda q: F.grid_sample(X.reshape(n, 1, H, W), T((q + 0.5) / [W, H] * 2 - 1)[None, None].expand(n, 1, -1, 2), align_corners=False)[:, 0, 0]
        P = g((at + 0.5) / step - 0.5 - way) - g((at + 0.5) / step - 0.5 + way)
        P = P - P.mean(0)
        P = P / (P.abs().mean(0) + 1e-9)
        tries = np.arange(max(lag - 0.03, 0.0), lag + 0.03, 0.002)
        R = []
        for l in tries:
            k = slot_at(starts, t - l)
            ok = k >= 0
            R.append((torch.sign(P[T(np.nonzero(ok)[0]).long()]) * codes[T(k[ok]).long()][:, T(ids).long()]).mean(0))
        R = torch.stack(R).cpu().numpy()
        top = R.max(0)
        g = np.clip(R - 0.6 * top, 0, None)
        mine, good = (g * tries[:, None]).sum(0) / np.maximum(g.sum(0), 1e-9), top > 0.4
        LAST[side] = ids[good], mine[good]
        r, c = np.divmod(ids, field.PAIRS)
        A = np.c_[np.ones(len(ids)), r / field.ROWS - 0.5, c / field.PAIRS - 0.5]
        wt = np.ones(good.sum())
        for _ in range(8):
            s = np.linalg.lstsq(A[good] * wt[:, None], mine[good] * wt, rcond=None)[0]
            e = np.abs(A[good] @ s - mine[good])
            wt = 1 / (1 + (e / 0.002) ** 2)
        # Frames and patterns may keep the same beat: then all delays within a refresh look alike and only the edges between two say where the slope is.
        # So the slope itself is moved to where most dots agree.
        there = lambda s: R[np.clip(np.round((A @ s - tries[0]) / 0.002).astype(int), 0, len(tries) - 1), np.arange(len(ids))].mean()
        have = there(s)
        for size in (0.008, 0.004, 0.002, 0.001):
            moved = True
            while moved:
                moved = False
                for d in np.r_[np.eye(3), -np.eye(3)] * [size, 4 * size, 4 * size]:
                    v = there(s + d)
                    if v > have + 1e-5:
                        s, have, moved = s + d, v, True
        rr, cc = np.divmod(np.arange(codes.shape[1]), field.PAIRS)
        lo, hi = np.percentile(A @ s, [1, 99]) + [-0.004, 0.004]
        own = np.clip(s[0] + s[1] * (rr / field.ROWS - 0.5) + s[2] * (cc / field.PAIRS - 0.5), lo, hi)
        lag = float(np.median(A @ s))
        # How much of the frame before to take off so that a frame says most clearly what it shows: its light that still lingers, and
        # whatever else both have in common. One number for the whole camera, from all dots together.
        k = np.clip(slot_at(starts, t[:, None] - own[None, ids]), 0, len(starts) - 1)
        y = codes[:, T(ids).long()].gather(0, T(k).long())
        if len(M) >= 300 and np.median(np.diff(pick)) == 1:
            u, v, w = P[1:].ravel(), P[:-1].ravel(), y[1:].ravel()
            uu, uv, vv = float(u @ u), float(u @ v), float(v @ v)
            g0, g1 = np.linalg.solve([[uu, uv], [uv, vv]], [float(u @ w), float(v @ w)])
            trace = float(np.clip(-g1 / max(g0, 1e-6), 0, 0.6))
            X = X0.clone()
            X[1:] -= trace * X0[:-1]
    note(side, f"{len(M)} pairs, delay {1000 * lag:.0f} ms, from {1000 * lo:.0f} to {1000 * hi:.0f} over the picture, {100 * trace:.0f} % of the frame before taken off each; {100 * np.mean(np.abs(val) > sure):.0f} % of its pixels follow a pair")
    film.trace[side] = trace
    film.pieces[side] = pieces(X, codes, starts, t, own, W, step)
    return M, lag, own.reshape(field.ROWS, field.PAIRS)


def pieces(X, codes, starts, t, own, across, step):
    """As places(), in overlapping pieces of the recording: {its beginning, counted in half pieces: pairs}"""
    k, out = slot_at(starts, t[:, None] - own[None]), {}
    for j in range(int((t[-1] - t[0]) / (PIECE / 2))):
        a = starts[0] + 0.25 + j * PIECE / 2
        use = np.nonzero((k >= 0).all(1) & (t >= a) & (t < a + PIECE))[0]
        if len(use) < 60:
            continue
        val, who = follow(X[T(use).long()], codes.gather(0, T(k[use]).long()))
        out[j] = middles(val, who, across, step, max(SURE, 5.2 / np.sqrt(len(np.unique(k[use][:, 0])))))
    return out


def together(M, parts):
    """Adds what stood still for a piece of the recording only. Both cameras must have it in the same piece: by the next it may be elsewhere"""
    M = {c: dict(M[c]) for c in SIDES}
    held = {}
    for j in set(parts["left"]) & set(parts["right"]):
        for i in set(parts["left"][j]) & set(parts["right"][j]):
            held.setdefault(i, []).append([parts[c][j][i] for c in SIDES])
    for i, seen in held.items():
        if i in M["left"] and i in M["right"]:
            continue
        for c, v in zip(SIDES, seen[len(seen) // 2]):
            M[c][i] = v
    return M


@torch.no_grad()
def faint(film, G, have, side, reach=3.0, near=0.8, far=16.0, least=0.05):
    """The pairs that single pixels do not tell, on what is far and out of focus: every ray's whole recording added up along the line its light can show on.
    `reach`: how many cells off that line it may be, as the rig is not known well there yet"""
    rig = shape.Rig(G, near, far)
    cell, (w, h) = settle.cell_px(G, side), G[side]["size"]
    n = len(film.times[side])
    pick = [i for i in range(n) if film.times[side][i] > film.starts[0] + 0.25]
    pick = pick[:: max(1, len(pick) // 60)]
    offs, home, best = np.arange(-reach, reach + 0.01, 0.3), rig.at[side], None
    score, inv, other = [], [], []
    lights = [film.light(side, i) for i in pick]
    for off in offs:
        rig.at[side] = home + T((0.0, 2 * off * cell / h))
        up = low = 0
        for i, l in zip(pick, lights):
            a, b = film.vote(rig, side, i, l)
            up, low = up + a, low + b
        v, s, o = shape.best_of(rig, up, low, 7, 9)
        inv.append(v), score.append(s), other.append(o)
    rig.at[side] = home
    score, inv, other = torch.stack(score), torch.stack(inv), torch.stack(other)
    best, a = score.max(0)
    m = a.clamp(1, len(offs) - 2)
    x, y, z = (score.gather(0, (m + e)[None])[0] for e in (-1, 0, 1))
    bend = (0.5 * (x - z) / (x - 2 * y + z).clamp_max(-1e-6)).clamp(-0.5, 0.5)
    down = (offs[0] + (m + bend).cpu().numpy() * (offs[1] - offs[0])) * cell
    v = inv.gather(0, a[None])[0].cpu().numpy()
    uv = rig.project(side, shape.points(rig, v))
    uv[..., 1] += down
    clear = ((best > least) & (best > 1.6 * other.gather(0, a[None])[0]) & (a > 0) & (a < len(offs) - 1)).cpu().numpy() & (uv > 2).all(-1) & (uv < [w - 3, h - 3]).all(-1)
    clear &= (v > rig.inv[1]) & (v < rig.inv[-2])
    out = {}
    for r, c in zip(*np.nonzero(clear)):
        i = int(r * field.PAIRS + c)
        if i not in have:
            out[i] = (np.array([(2 * c + 1) * field.CELL, (r + 0.5) * field.CELL], float), uv[r, c])
    return tidy(out, 4.0, 16)


@torch.no_grad()
def present(film, side, long=1.5, close=0.64):
    """Whether the issued pattern is in a camera's pictures at all, however little of it, for when no rig can be worked out: somebody may have filled the view
    and moved. Some pixels then follow a code closely, in one stretch after another, always at the same delay. Against another recording's codes a few do too,
    but now at this delay and now at that. None where it cannot be told: a picture that is almost black, or too few patterns to tell 16,200 codes apart"""
    long = max(long, 85 * film.slot_ms / 1000)
    t, codes = film.times[side], torch.stack([film.codes[k].reshape(-1) for k in range(len(film.starts))])
    h, w = film.frames[side][0].shape[:2]
    n, counts = int(np.searchsorted(t - t[0], long)), []
    if len(t) < 2 * n or np.percentile(np.mean([f[::16, ::16].mean(-1) for f in film.frames[side][:: max(1, len(t) // 30)]], 0), 90) < 16:
        return None
    for a in range(len(t) % n, len(t) - n + 1, n):
        i = np.arange(a, a + n)
        X = flicker([film.frames[side][j] for j in i], max(1, min(h, w) // SMALL)).reshape(n, -1)
        some = torch.randperm(X.shape[1], generator=torch.Generator().manual_seed(a))[:40000].to(dev)
        x, slots = unit(X[:, some]), [slot_at(film.starts, t[i] - lag) for lag in LAGS]
        bar = max(close, 5.8 / np.sqrt(max(len(np.unique(slots[0])), 1)))
        counts.append([int(((x.T @ unit(codes[T(k).long()])).abs().amax(1) > bar).sum()) if (k >= 0).all() else 0 for k in slots])
    c = np.array(counts)
    near = np.maximum(c, np.maximum(np.pad(c, ((0, 0), (1, 0)))[:, :-1], np.pad(c, ((0, 0), (0, 1)))[:, 1:]))
    film.counts = getattr(film, "counts", {}) | {side: c}
    often = (near >= 10).sum(0)
    return bool((often >= max(2, 0.6 * len(c))).any())


def plain(mean):
    """Points of the room both cameras show in their averaged pictures, by their look alone: pixels left, pixels right"""
    find, even, got = cv2.SIFT_create(6000, contrastThreshold=0.01), cv2.createCLAHE(3, (8, 8)), []
    for c in SIDES:
        m = np.clip(mean[c] * min(8.0, 200 / max(float(np.percentile(mean[c], 97)), 1)), 0, 255).astype(np.uint8)
        got.append(find.detectAndCompute(even.apply(m), None))
    if any(d is None or len(k) < 50 for k, d in got):
        return np.zeros((2, 0, 2))
    pairs = [v[0] for v in cv2.BFMatcher().knnMatch(got[0][1], got[1][1], k=2) if len(v) == 2 and v[0].distance < 0.72 * v[1].distance]
    L, R = np.array([got[0][0][a.queryIdx].pt for a in pairs]).reshape(-1, 2), np.array([got[1][0][a.trainIdx].pt for a in pairs]).reshape(-1, 2)
    if len(L) < 30:
        return np.zeros((2, 0, 2))
    ok = cv2.findFundamentalMat(L, R, cv2.FM_RANSAC, 2.5, 0.999, 5000)[1]
    ok = np.zeros(len(L), bool) if ok is None else ok.ravel() > 0
    return np.stack([L[ok], R[ok]])


def rig_of(film, baseline=0.25, note=print, lenses=None, learn=False):
    """The calibration calibrate.py would have written, with delays, or None when the recording does not say. `lenses` are those of earlier recordings;
    `learn`: also what this one says of them by itself"""
    got = {c: places(film, c, note) for c in SIDES}
    M = {c: v[0] for c, v in got.items()}
    if all(v[1] is not None and len(v[2]) for v in got.values()):
        alone = len(set(M["left"]) & set(M["right"]))
        M = together(M, film.pieces)
        note(alone, "pairs stood still throughout in both,", len(set(M["left"]) & set(M["right"])) - alone, "more for a while")
    both = set(M["left"]) & set(M["right"])
    if any(v[1] is None for v in got.values()) or len(both) < ENOUGH:
        note({c: len(v) for c, v in M.items()}, "pairs placed,", len(both), "by both: too few")
        return None
    film.lag = {c: v[1] for c, v in got.items()}
    film.own = {c: v[2] for c, v in got.items()}
    film.kept.clear()
    size, mean = {c: film.frames[c][0].shape[1::-1] for c in SIDES}, {}
    for c in SIDES:
        n = len(film.frames[c])
        mean[c] = np.mean([cv2.cvtColor(film.frames[c][i], cv2.COLOR_BGR2GRAY).astype(np.float32) for i in np.linspace(0, n - 1, min(n, 60)).astype(int)], 0)
    guess = calibrate.guessed(lambda c, name: mean[c], note)
    guess["plain"], guess["least"] = plain(mean), ENOUGH
    shape.let_go()
    G = calibrate.finish(M, size, baseline, note, lenses, **guess)
    for _ in range(2):
        more = {}
        for c in SIDES:
            more[c] = faint(film, G, M[c], c)
            shape.let_go()
        there = set(more["left"]) & set(more["right"])
        note({c: len(v) for c, v in more.items()}, "faint pairs,", len(there), "in both")
        if len(there) < 60:
            break
        # numbered below 0, calibrate.solve() trusts each a little less
        M = {c: M[c] | {-1 - i: v for i, v in more[c].items()} for c in SIDES}
        G = calibrate.finish(M, size, baseline, note, lenses, **guess)
    if learn and G["lenses"]["known"]:
        own = calibrate.finish(M, size, baseline, note, **guess)["lenses"]
        G["lenses"]["own"] = own["found"] if own["believable"] else None
    elif G["lenses"]["believable"] and not G["lenses"]["known"]:
        G["lenses"]["own"] = G["lenses"]["found"]
    return G
