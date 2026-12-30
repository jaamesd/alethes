"""Which parts of a picture change colour as the projector's patches were told to. The dots prove more, but only where they are in focus; a patch is
as wide as sixteen of them and is still told apart on a wall far behind. Nothing here knows or cares what is in the picture."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field

ACROSS = 120  # places across the picture
REACH = 5  # epochs to either side that say what a place usually looks like: longer changes are the room's own
LAGS = (0.06, 0.09, 0.12, 0.15, 0.18)  # seconds, when the dots do not say
SIDES = ("left", "right")
LONG = 26  # epochs that are looked at together, about 5 s
DIM = 0.25  # of the usual brightness: in what is darker than that the light is too weak to be followed, whatever it is
MOVED = 4.0  # times brighter at one time than at another within a stretch: something else came into view there. What stands still stays below 3.4 with patches passing over it
LEAST = 16  # epochs: with fewer, some patch agrees with any place by chance
DOWN, WIDE = field.ROWS // field.PATCH_ROWS, field.PAIRS // field.PATCH_PAIRS


def blends():
    """What a place may be lit by: one patch, or two or four that meet there. Mixes by patches"""
    out = []
    for h, w in ((1, 1), (1, 2), (2, 1), (2, 2)):
        for r in range(DOWN - h + 1):
            for c in range(WIDE - w + 1):
                m = np.zeros((DOWN, WIDE), np.float32)
                m[r : r + h, c : c + w] = 1 / (h * w)
                out.append(m.ravel())
    return np.array(out)


def told(seeds, slot_ms):
    """The slots that begin an epoch, and the linear light of every patch in it: epochs by patches by RGB"""
    at = np.unique([field.epoch(k, slot_ms) for k in range(len(seeds))]).astype(int)
    return at, field.linear(field.PALETTE)[np.stack([field.colours(seeds[k]).ravel() for k in at])].astype(np.float32)


def small(frames):
    """Frames as places, linear RGB"""
    h, w = frames[0].shape[:2]
    size = (ACROSS, max(1, round(ACROSS * h / w)))
    return np.stack([field.linear(cv2.resize(im, size, interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)) for im in frames]).astype(np.float32)


def by_epoch(pictures, times, began, lag, settle=0.02):
    """Every place's colour in every epoch, and in how many frames it was seen"""
    out, n = np.zeros((len(began), *pictures.shape[1:]), np.float32), np.zeros(len(began), int)
    for x, t in zip(pictures, np.asarray(times) - lag):
        e = int(np.searchsorted(began, t, "right") - 1)
        if e >= 0 and t - began[e] >= settle and (e + 1 >= len(began) or began[e + 1] - t >= 0.005):
            out[e] += x
            n[e] += 1
    return out / np.maximum(n, 1)[:, None, None, None], n


def lean(x, there):
    """What is left of a series once its own surroundings in time are taken away: epochs by places by RGB"""
    k = np.array([[there[b] if abs(a - b) <= REACH else 0.0 for b in range(len(x))] for a in range(len(x))], np.float32)
    k /= np.maximum(k.sum(1, keepdims=True), 1)
    return (x - np.tensordot(k, x, 1)) * there[:, None, None]


def agree(D, X):
    """How far every place's changes follow each mix's, -1 to 1: places by mixes"""
    a, b = (v.transpose(0, 2, 1).reshape(-1, v.shape[1]) for v in (D, X))
    return (a / np.maximum(np.linalg.norm(a, axis=0), 1e-9)).T @ (b / np.maximum(np.linalg.norm(b, axis=0), 1e-9))


def may(G, side, shape, near=0.45, far=8.0):
    """Which mixes can light a place at all: those on the line its view draws across the projector's picture. Places by mixes"""
    g, p = G[side], G["projector"]
    y, x = np.mgrid[: shape[0], : shape[1]]
    px = (np.stack([x, y], -1).reshape(-1, 2) + 0.5) * [g["size"][0] / shape[1], g["size"][1] / shape[0]] - 0.5
    d = cv2.undistortPoints(px[:, None].astype(np.float64), np.array(g["K"], float), np.array(g["dist"], float))[:, 0]
    R, t, K = np.array(g["R"], float), np.array(g["t"], float), np.array(p["K"], float)
    on = np.zeros((len(d), DOWN * WIDE), bool)
    for inv in np.linspace(1 / far, 1 / near, 60):
        X = (np.c_[d, np.ones(len(d))] / inv - t) @ R  # from the camera to the projector
        uv = X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        for e in (-30, 30):  # the lens and the fit are good to a few cells
            r, c = np.floor((uv[:, 1] + e) / (field.CELL * field.PATCH_ROWS)).astype(int), np.floor(uv[:, 0] / (2 * field.CELL * field.PATCH_PAIRS)).astype(int)
            k = np.flatnonzero((X[:, 2] > 0) & (r >= 0) & (r < DOWN) & (c >= 0) & (c < WIDE))
            on[k, r[k] * WIDE + c[k]] = True
    return (on @ (MIXES > 0).T.astype(np.float32)) >= (MIXES > 0).sum(1)


def follows(pictures, times, starts, seeds, slot_ms, lag, can=None):
    """For every place of a camera's picture: how far it follows the mix of patches it follows best, which one, and what chance reaches. None when too
    short. can: from may()"""
    at, light = told(seeds, slot_ms)
    seen, n = by_epoch(pictures, times, starts[at], lag)
    there = (n > 0).astype(np.float32)
    if there.sum() < LEAST:
        return None
    mean = seen[n > 0].mean(0)
    D = lean((seen / (mean + 2e-3)).reshape(len(at), -1, 3), there)
    # the projector's three colours are not the camera's: the mix that fits the places that follow best
    X, mix = lean(np.einsum("epc,mp->emc", light, MIXES), there), np.eye(3, dtype=np.float32)
    for _ in range(3):
        r = agree(D, X @ mix)
        good, i = np.argsort(r.max(1))[-max(40, len(r) // 10) :], r.argmax(1)
        mix = np.linalg.lstsq(X[:, i[good]].reshape(-1, 3), D[:, good].reshape(-1, 3), rcond=None)[0].astype(np.float32)
    only = (lambda r: r) if can is None else lambda r: np.where(can, r, -1.0)
    r = only(agree(D, X @ mix))
    # the same pictures held against the colours of other moments
    m, shape = len(at), pictures.shape[1:3]
    chance = np.concatenate([only(agree(D, np.roll(X, s, 0) @ mix)).max(1) for s in np.unique(np.linspace(REACH + 1, m - REACH - 1, 10).astype(int))])
    return dict(moved=moved(pictures, times), follow=r.max(1).reshape(shape), mix=r.argmax(1).reshape(shape), chance=float(np.percentile(chance, 99.5)), bright=mean.mean(-1), epochs=int(there.sum()))


def moved(pictures, times):
    """Places something else came into view at. Half a second at a time, so that patches and noise even out"""
    parts = np.stack([v.mean(0) for v in np.array_split(pictures.mean(-1), max(2, round((times[-1] - times[0]) / 0.45)))])
    return parts.max(0) > MOVED * parts.min(0) + 1e-4


MIXES = blends()


def solid(m):
    """What is left of a mask once whatever is narrower than two is taken away. cv2's own opening moves the result by one cell when the square is even"""
    k = np.ones((2, 2), np.uint8)
    return cv2.dilate(cv2.erode(m.astype(np.uint8), k, borderValue=0), k, anchor=(0, 0), borderValue=0)


def lit(got):
    """Where the issued light is, for certain"""
    return solid(got["follow"] > max(got["chance"], 0.45)).astype(bool)


def places(got):
    """How much of a picture each patch lights, in places, and the middle of where it does"""
    on, w = lit(got), MIXES[got["mix"]]
    w = w * on[..., None]
    n = w.sum((0, 1))
    y, x = np.mgrid[: on.shape[0], : on.shape[1]]
    alone = w == 1
    k = np.maximum(alone.sum((0, 1)), 1)
    return n, np.stack([(alone * x[..., None]).sum((0, 1)) / k, (alone * y[..., None]).sum((0, 1)) / k], -1), alone.sum((0, 1))


def lost(counts):
    """Patches seen by either camera, and for each camera those whose light it should see and does not: it sees others on both sides of them. Light
    lands somewhere, and a shadow only means that it landed on what casts it. What lands on black, glass or a screen is lost, and so is what lands
    where something was pasted over the picture"""
    n = {c: v.reshape(DOWN, WIDE) for c, v in counts.items()}
    most = np.max(list(n.values()), 0)
    usual = np.median(most[most > 0]) if (most > 0).any() else 1
    on = {c: v > 0.25 * np.maximum(most, 0.6 * usual) for c, v in n.items()}
    upto = np.maximum.accumulate
    between = {c: upto(a, 1) & upto(a[:, ::-1], 1)[:, ::-1] | upto(a, 0) & upto(a[::-1], 0)[::-1] for c, a in on.items()}
    return np.any(list(on.values()), 0), {c: between[c] & ~on[c] for c in on}


def gap(ok):
    """The largest piece without readable dots that has them on all four sides, as a share of all that have them. Out of focus they fade towards an
    edge; where a picture was painted over they are missing in the middle of what is sharp"""
    upto = np.maximum.accumulate
    # a few stray ones make no side
    on = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    inside = upto(on, 1) & upto(on[:, ::-1], 1)[:, ::-1] & upto(on, 0) & upto(on[::-1], 0)[::-1]
    m = cv2.morphologyEx((inside & ~ok).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return float(cv2.connectedComponentsWithStats(m)[2][1:, 4].max(initial=0) / max(on.sum(), 1))


def block(gone):
    """The largest solid piece of what is lost, in patches"""
    return int(cv2.connectedComponentsWithStats(solid(gone), connectivity=4)[2][1:, 4].max(initial=0))


def depth(G, got):
    """How far off each patch lands, from where the two cameras see its middle: patches by XYZ, NaN where they do not tell"""
    out = np.full((DOWN * WIDE, 3), np.nan)
    seen = {c: places(g) for c, g in got.items()}
    n = {c: s[2] for c, s in seen.items()}
    usual = {c: np.median(v[v > 0]) if (v > 0).any() else 1 for c, v in n.items()}
    # as large in one picture as in the other: else a part of it is hidden from one
    k = np.flatnonzero(np.logical_and.reduce([n[c] > 0.35 * usual[c] for c in n]) & (np.abs(np.log(np.maximum(n["left"], 1) / np.maximum(n["right"], 1))) < 0.35))
    if not len(k):
        return out
    P, uv = [], []
    for c in SIDES:
        g, h = G[c], got[c]["follow"].shape
        px = (seen[c][1][k] + 0.5) * [g["size"][0] / h[1], g["size"][1] / h[0]] - 0.5
        uv.append(cv2.undistortPoints(px[:, None].astype(np.float64), np.array(g["K"], float), np.array(g["dist"], float))[:, 0])
        P.append(np.c_[np.array(g["R"], float), np.array(g["t"], float)])
    X = cv2.triangulatePoints(P[0], P[1], uv[0].T, uv[1].T)
    X = (X[:3] / X[3]).T
    off = np.max([np.linalg.norm((q := X @ p[:, :3].T + p[:, 3])[:, :2] / q[:, 2:] - u, axis=1) for p, u in zip(P, uv)], 0)
    ok = (X[:, 2] > 0) & (off < 0.012)
    out[k[ok]] = X[ok]
    return out


def sheet_off(X):
    """How far points lie from one smooth sheet, flat or bent, as a share of their distance: a picture of a scene is such a sheet, a scene is not"""
    X = X[np.isfinite(X[:, 2])]
    if len(X) < 14:
        return None
    X = X[:: max(1, len(X) // 3000)]
    far = np.median(X[:, 2])
    x, y, z = ((X - np.median(X, 0)) / far).T
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    w = np.ones(len(x))
    for _ in range(20):
        e = np.abs(A @ np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0] - z)
        w = np.sqrt(1 / (1 + (e / max(np.median(e), 5e-3)) ** 2))
    return dict(points=len(x), most=float(np.percentile(e, 75)), typical=float(np.median(e)), off=float(np.mean(e > 0.08)), near=float(np.percentile(X[:, 2], 5)), far=float(np.percentile(X[:, 2], 95)))


def scene(G, film):
    """What the patches say of a recording, or None when it is too short. G: where the rig stands, None when nobody knows. In stretches of a few
    seconds: whatever moves is lit by one patch and then by another"""
    x = {c: small(film.frames[c]) for c in SIDES}
    can = {c: None if G is None else may(G, c, x[c].shape[1:3]) for c in SIDES}
    first = np.unique([field.epoch(k, film.slot_ms) for k in range(len(film.starts))]).astype(int)
    lags = {c: float(np.median(film.own[c])) if film.own is not None else getattr(film, "lag", {}).get(c) for c in SIDES}

    def stretch(c, a, z, lag):
        t = film.times[c] - lag
        f = (t >= film.starts[a]) & (t < (film.starts[z] if z < len(film.starts) else np.inf))
        return follows(x[c][f], film.times[c][f], film.starts[a:z], film.codes.seeds[a:z], film.slot_ms, lag, can[c]) if f.sum() >= LEAST else None

    out, n = [], len(first)
    for b in range(0, max(1, n - LONG // 2), LONG // 2):
        if b and n - b < LEAST:
            break
        a, z = int(first[b]), int(first[b + LONG]) if b + LONG < n else len(film.starts)
        got = {}
        for c in SIDES:
            tries = [(g, v) for v in ([lags[c]] if lags[c] is not None else LAGS) if (g := stretch(c, a, z, v))]
            if tries:
                got[c], lags[c] = max(tries, key=lambda q: np.sort(q[0]["follow"].ravel())[-800:].mean())
        if len(got) < 2:
            continue
        maps = {c: lit(g) for c, g in got.items()}
        on, gone = lost({c: places(g)[0] for c, g in got.items()})
        out.append(dict(at=[float(film.starts[a] + lags["left"]), float(film.starts[min(z, len(film.starts) - 1)] + lags["left"])], lit={c: float(m.mean()) for c, m in maps.items()},
                        patches=int(on.sum()), lost={**{c: block(v) for c, v in gone.items()}, "both": block(gone["left"] & gone["right"])}, sheet=None if G is None else sheet_off(depth(G, got)),
                        maps={c: dict(across=m.shape[1], down=m.shape[0], bits=np.packbits(m).tobytes().hex()) for c, m in maps.items()}, seen={c: (m, got[c]["bright"], got[c]["moved"]) for c, m in maps.items()}))
    if not out:
        return None
    mid = lambda v: float(np.median(v)) if len(v) else None
    flat = [q["sheet"] for q in out if q["sheet"]]
    return dict(lit={c: mid([q["lit"][c] for q in out]) for c in SIDES}, lost={c: mid([q["lost"][c] for q in out]) for c in out[0]["lost"]},
                sheet={k: mid([f[k] for f in flat]) for k in flat[0]} if flat else None, stretches=out)



def on_face(scene, faces, wide, k=0.8):
    """How much of the face takes the issued colours: the median over the stretches, by camera. They are still seen where the dots are out of focus"""
    out = {}
    for c in SIDES:
        T, B = faces[c]
        part = []
        for q in scene["stretches"] if len(T) else []:
            m = q["maps"][c]
            on = np.unpackbits(np.frombuffer(bytes.fromhex(m["bits"]), np.uint8))[: m["down"] * m["across"]].reshape(m["down"], m["across"])
            now = [b for t, b in zip(T, B) if q["at"][0] <= t <= q["at"][1]]
            if len(now) < 3:
                continue
            x, y, w, h = np.median(now, 0) * (m["across"] / wide)
            v, u = np.mgrid[: m["down"], : m["across"]] + 0.5
            oval = ((u - x) / (w * k)) ** 2 + ((v - y) / (h * k)) ** 2 < 1
            if oval.sum() >= 8:
                part.append(float(on[oval].mean()))
        out[c] = float(np.median(part)) if part else None
    return out


def landed(X, G, side, shape):
    """Inverse distance of the nearest thing in every place of a camera's picture, 0 where nothing is known. X: points where the projector tells them"""
    g = G[side]
    q = X @ np.array(g["R"], float).T + np.array(g["t"], float)
    q = q[q[:, 2] > 0.05]
    p = cv2.projectPoints(q.astype(np.float64), np.zeros(3), np.zeros(3), np.array(g["K"], float), np.array(g["dist"], float))[0][:, 0]
    j, i = (np.floor((p[:, a] + 0.5) * shape[b] / g["size"][a]).astype(int) for a, b in ((0, 1), (1, 0)))
    on, D = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1]), np.zeros(shape, np.float32)
    np.maximum.at(D, (i[on], j[on]), 1 / q[on, 2].astype(np.float32))
    return D


def shaded(D, on, hole, far, G, side):
    """Which places of a hole may lie in the shadow of something: were they as far off as what surrounds them, would the way to the projector be blocked?"""
    g, (h, w) = G[side], D.shape
    K, d, eye = np.array(g["K"], float), np.array(g["dist"], float), np.array(g["t"], float)  # the projector's place as the camera has it
    i, j = np.nonzero(hole)
    px = np.stack([(j + 0.5) * g["size"][0] / w, (i + 0.5) * g["size"][1] / h], -1) - 0.5
    x = np.c_[cv2.undistortPoints(px[:, None], K, d)[:, 0], np.ones(len(i))] / far
    out = np.zeros(len(i), bool)
    for part in np.linspace(0.02, 0.9, 60):
        q = x + (eye - x) * part
        ahead = q[:, 2] > 0.1
        p = cv2.projectPoints(np.where(ahead[:, None], q, [0, 0, 1.0]), np.zeros(3), np.zeros(3), K, d)[0][:, 0]
        a, b = np.floor((p[:, 1] + 0.5) * h / g["size"][1]).astype(int), np.floor((p[:, 0] + 0.5) * w / g["size"][0]).astype(int)
        there = ahead & (a >= 0) & (b >= 0) & (a < h) & (b < w)
        a, b = a.clip(0, h - 1), b.clip(0, w - 1)
        out |= there & on[a, b] & (D[a, b] > np.maximum(1.0 / np.maximum(q[:, 2], 0.1), 1.04 * far))
    m = np.zeros(D.shape, np.uint8)
    m[i[out], j[out]] = 1
    # shadows have soft edges, and a place is a coarse thing
    return cv2.dilate(m, np.ones((3, 5), np.uint8)).astype(bool)


def holes(G, side, on, bright, X, moved=None):
    """Pieces without the issued light, with it all around, that no shadow and no darkness explains: their sizes in places, the largest first, and where"""
    D = landed(X, G, side, on.shape)
    # the scene's edges are uncertain by a place
    D = np.where(on, D, 0)
    k, lab, st, _ = cv2.connectedComponentsWithStats((~on).astype(np.uint8), connectivity=4)
    dim, found, where = DIM * np.median(bright[on]) if on.any() else 0, [], np.zeros(on.shape, bool)
    for n in range(1, k):
        hole = lab == n
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~hole
        x, y, w, h = st[n][:4]
        if x == 0 or y == 0 or x + w == on.shape[1] or y + h == on.shape[0] or st[n][4] < 9:
            continue
        around = D[ring & (D > 0)]
        # a shadow can be told from a hole only where the distance of what surrounds it is known
        if len(around) < max(6, 0.6 * (ring & on).sum()):
            continue
        left = hole & (bright > dim)
        # hair before a wall and the wall behind it are lit by different patches, so a place that shows both by turns follows neither
        if moved is not None:
            left &= ~moved
        # what lies in the shadow may be as far off as anything around it
        for far in np.unique(np.percentile(around, (3, 15, 40))):
            left &= ~shaded(D, on, hole, float(far), G, side)
        left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if left.any():
            found.append(int(left.sum()))
            where |= left
    return sorted(found, reverse=True), where


HOLE = 25  # places, of 120 by 68, the median over a recording's stretches. Real rooms have had up to 18 that nothing explained, single stretches of them 35; a pasted piece of 6 by 10 % of the picture left 28 in a real recording and 15 in the simulated scene, where 8 by 12 % is found


def explain(scene, G, points):
    """Looks for holes in every stretch of scene(), against the 3D points of the moment nearest to its middle: [(seconds, points)]. Pieces of a picture
    that were pasted in, or give light of their own, come out from 6 by 10 % of the picture up in a real recording, from 8 by 12 % in the simulated scene, where 6 by 10 % does not; those that were lit again with the right colours do not"""
    for q in scene["stretches"]:
        seen, mid = q.pop("seen"), sum(q["at"]) / 2
        if points:
            X = min(points, key=lambda p: abs(p[0] - mid))[1]
            q["holes"], q["hole_at"] = {}, {}
            for c, (on, bright, moved) in seen.items():
                sizes, where = holes(G, c, on, bright, X, moved)
                q["holes"][c] = max(sizes, default=0)
                # around all of them, shares of the picture: left, top, right, bottom
                i, j = np.nonzero(where)
                q["hole_at"][c] = [round(float(v), 3) for v in (j.min() / on.shape[1], i.min() / on.shape[0], (j.max() + 1) / on.shape[1], (i.max() + 1) / on.shape[0])] if len(i) else None
                if q["holes"][c] >= HOLE:
                    q["maps"][c]["missing"] = np.packbits(where).tobytes().hex()
                if os.environ.get("RIG_HOLES"):
                    np.savez(f"{os.environ['RIG_HOLES']}_{c}_{int(mid * 10)}.npz", on=on, bright=bright, X=X.astype(np.float32), where=where, **{k: np.array(G[c][k]) for k in ("R", "t", "K", "dist", "size")})
    if points:
        scene["holes"] = {c: float(np.median([q["holes"][c] for q in scene["stretches"]])) for c in SIDES}
