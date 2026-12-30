"""The wall the mirror hangs on and the mirror's frame as one sharp picture, and where in it the glass is.

.venv-scene: wallside.py FOLDER      after wallpath.py. Writes wallside.npz: the picture (wall.png), how surely each part was filmed, the glass, and its place in the room.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import time

import cv2
import numpy as np

from scene.frame import filmed, lens_cover, zooms
from scene.split import kept_out

w = sys.argv[1]
t0 = time.time()
T, Z, S = np.load(w + "/poses.npz"), np.load(w + "/marks.npz"), np.load(w + "/side.npz")
W = np.load(w + "/wallpath.npz")
if os.path.exists(w + "/wall.refused"):  # the one solve would not have it: laid on by itself it would be just as wrong
    raise SystemExit(print("this wall was refused"))
if not len(T["mirror"]):
    raise SystemExit(print("no mirror"))
cams = [str(c) for c in T["cams"]]
shrunk = zooms(np.load(w + "/times.npz"), T, S, cams)
ids, R, C, X, see = W["ids0"], W["R0"], W["C0"], W["X0"], W["see0"]
m, d = T["mirror"][:3], float(T["mirror"][3])
GRAIN = 0.0008  # metres of wall to a pixel
unit = lambda q: q / np.linalg.norm(q)

# ---- its own space onto the room's: turned by the pictures both know, then scaled by how far the phone went between them
held_ = T["seen"] if "on_wall" not in T.files or not T["on_wall"].size else T["on_wall"]
both = np.flatnonzero([max(T["seen"][j, i], held_[j, i] if held_[j, i] >= 8 else 0) > 0 for j, i in ids])
if len(both) < 10:
    raise SystemExit(print("too few pictures in common"))
Ro, Co = (np.array([T[q][j, i] for j, i in ids[both]]) for q in "RC")
turns = np.einsum("nij,nkj->nik", Ro, R[both])
wt = np.ones(len(both))
for _ in range(30):
    U, _, V = np.linalg.svd((turns * wt[:, None, None]).sum(0))
    Q = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    off = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", turns, Q) - 1) / 2, -1, 1)))
    wt = 1 / (1 + (off / 2.0) ** 2)
a, b = C[both] @ Q.T, Co
p, q = np.triu_indices(len(both), 1)
la, lb = np.linalg.norm(a[p] - a[q], axis=1), np.linalg.norm(b[p] - b[q], axis=1)
far = lb > np.percentile(lb, 60)
k = float(np.median(lb[far] / la[far]))
t = np.median(b - k * a, 0)
print("turned alike within deg", np.percentile(off, [50, 90]).round(2), "scale", round(k, 4), "apart mm", (1000 * np.percentile(np.linalg.norm(k * a + t - b, axis=1), [50, 90])).round(), "pictures", len(ids), "in common", len(both))
own = np.sign(np.median((k * C @ Q.T + t) @ m - d))
num = np.bincount(see[:, 2].astype(int), minlength=len(X))

Y, Cw, Rw = k * X @ Q.T + t, k * C @ Q.T + t, np.array([Q @ r for r in R])
JOINT = "joint" in T.files and bool(T["joint"])


def again():
    """Every point placed anew from the pictures as the one solve of room, mirror and wall has them; its pictures and points, and which are good."""
    fine = off_ < 6
    R_, C_ = np.array([T["R"][j, i] for j, i in ids]), np.array([T["C"][j, i] for j, i in ids])
    at = {(int(j), int(i)): r_ for r_, (j, i) in enumerate(ids)}
    r_ = np.array([at[int(j), int(i)] for j, i in see[:, :2]])
    s_ = see[fine[r_]]
    r_ = r_[fine[r_]]
    j, p_ = s_[:, 0].astype(int), s_[:, 2].astype(int)
    KK = np.stack([Z[c + "_k"] for c in cams])
    u = np.c_[(s_[:, 3] - 0.5 - KK[j, 0, 2]) / KK[j, 0, 0], (s_[:, 4] - 0.5 - KK[j, 1, 2]) / KK[j, 1, 1]] / T["focal"][j][:, None]
    q = u.copy()
    for _ in range(6):
        q = u / (1 + T["k1"][j] * (q**2).sum(1))[:, None]
    ray = np.einsum("nij,nj->ni", R_[r_], np.c_[q, np.ones(len(q))])
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    A_ = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    wt, P3 = np.ones(len(r_)), None
    for _ in range(5):
        H_, b_ = np.zeros((len(X), 3, 3)), np.zeros((len(X), 3))
        np.add.at(H_, p_, A_ * wt[:, None, None])
        np.add.at(b_, p_, np.einsum("nij,nj->ni", A_, C_[r_]) * wt[:, None])
        P3 = np.linalg.solve(H_ + 1e-9 * np.eye(3), b_[..., None])[..., 0]
        d_ = P3[p_] - C_[r_]
        e_ = np.linalg.norm(np.einsum("nij,nj->ni", A_, d_), axis=1) / np.maximum(np.linalg.norm(d_, axis=1), 0.05) * KK[j, 0, 0]
        wt = 1 / (1 + (e_ / 2.0) ** 2) ** 2
    n_ = np.bincount(p_[e_ < 5], minlength=len(X))
    print("placed from the one solve: px", np.percentile(e_, [50, 90]).round(2), "points in four pictures or more", int((n_ >= 4).sum()), "of", len(X))
    return P3, C_[fine], R_[fine], ids[fine], n_


if JOINT:
    off_ = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", np.einsum("nij,nkj->nik", np.array([T["R"][j, i] for j, i in ids]), R), Q) - 1) / 2, -1, 1)))
    off_[np.array([held_[j, i] for j, i in ids]) < 8] = 99.0
    Y, Cw, Rw, ids, num = again()
    see = see[np.isin(see[:, 0] * 1e5 + see[:, 1], ids[:, 0] * 1e5 + ids[:, 1])]

# ---- the wall: the one big plane near the mirror's
near = np.flatnonzero((abs(Y @ m - d) < 0.25) & (num >= 4))
if len(near) < 120:
    raise SystemExit(print("no wall found:", len(near), "points near the mirror"))
rng, best = np.random.default_rng(0), (0,)
for _ in range(6000):
    x = Y[rng.choice(near, 3, False)]
    n = np.cross(x[1] - x[0], x[2] - x[0])
    if np.linalg.norm(n) < 1e-7:
        continue
    n = unit(n)
    n = n * np.sign(n @ m) * own  # towards the phone
    if abs(n @ m) < 0.9:
        continue
    s = (abs((Y[near] - x[0]) @ n) < 0.004).sum()
    if s > best[0]:
        best = (s, n, x[0])
if best[0] < 120:
    raise SystemExit(print("no wall found:", best[0], "points"))
_, n, o = best
for lim in (0.008, 0.006, 0.005):
    q = near[abs((Y[near] - o) @ n) < lim]
    o = Y[q].mean(0)
    n_ = np.linalg.svd(Y[q] - o, full_matrices=False)[2][2]
    n = n_ * np.sign(n_ @ n)
hh = (Y - o) @ n
print("wall points", len(q), "of", len(near), "tilted from the mirror by deg", round(float(np.degrees(np.arccos(abs(n @ m)))), 1), "cm from it", round(100 * float((o @ m - d) * own), 1))
flat_ = near[abs(hh[near]) < 0.006]


def leans():
    """How the glass hangs before the wall, and the true scale: the phone's own codes, whose size is known, as each picture shows them reflected."""
    from scipy.optimize import least_squares

    q = np.load(w + "/codes.npz")["marks"] if os.path.exists(w + "/codes.npz") else np.zeros((0, 5))
    place = {int(i): r_ for r_, (j, i) in enumerate(ids) if cams[j] == "f"}
    q = q[[int(i) in place for i in q[:, 0]]] if len(q) else q
    if len(q) < 40 or len(np.unique(q[:, 0])) < 6:
        return None
    j, K = cams.index("f"), Z["f_k"]
    r_ = np.array([place[int(i)] for i in q[:, 0]])
    arm = np.einsum("nij,nj->ni", Rw[r_], np.c_[-q[:, 3:5] / 1000, np.zeros(len(q))] + T["screen"])
    a_ = unit(np.cross(n, T["down"]))
    b_ = np.cross(n, a_)

    def off(p):
        g_, C_ = unit(n + p[1] * a_ + p[2] * b_), o + np.exp(p[0]) * (Cw[r_] - o)
        X_ = C_ + arm
        y = np.einsum("ni,nij->nj", X_ - 2 * ((X_ - o) @ g_ - p[3])[:, None] * g_ - C_, Rw[r_])
        z = np.maximum(y[:, 2], 0.03)
        a, b = y[:, 0] / z, y[:, 1] / z
        f = T["focal"][j] * (1 + T["k1"][j] * np.minimum(a * a + b * b, 2.0)) * K[0, 0]
        return np.r_[a * f + K[0, 2] - q[:, 1], b * f + K[1, 2] - q[:, 2]]

    p, size = np.zeros(4), lambda p: np.percentile(np.hypot(*off(p).reshape(2, -1)), [50, 90]).round(1).tolist()
    was = size(p)
    for soft in (40, 10, 3):
        p = least_squares(off, p, loss="cauchy", f_scale=soft, x_scale=[0.05, 0.02, 0.02, 0.01]).x
    ok = size(p)[0] < 12 and abs(p[0]) < 0.7 and np.hypot(p[1], p[2]) < 0.35
    print("codes in the glass", len(q), "in", len(np.unique(r_)), "pictures: px", was, "->", size(p), "scale", round(float(np.exp(p[0])), 3), "glass leans deg", np.degrees(p[1:3]).round(1).tolist(), "before the wall cm", round(100 * float(p[3]), 1), "" if ok else "not believed")
    if not ok:
        raise SystemExit(print("the codes in the glass do not fit this wall"))
    return p, unit(n + p[1] * a_ + p[2] * b_)


got, face, on_glass = None if JOINT else leans(), n, o
if got:
    p, face = got
    Y, Cw, hh, k = o + np.exp(p[0]) * (Y - o), o + np.exp(p[0]) * (Cw - o), hh * np.exp(p[0]), k * np.exp(p[0])
    on_glass = o + p[3] * face
if not JOINT:  # the room tells where the mirror's plane is: the glass is laid on it, and the wall and the cameras before it go along
    to = m * own
    c_ = np.cross(face, to)
    a_ = np.arctan2(np.linalg.norm(c_), face @ to)
    R_ = cv2.Rodrigues(c_ / max(np.linalg.norm(c_), 1e-12) * a_)[0]
    foot = np.median(Cw, 0)
    foot = foot - ((foot - on_glass) @ face) * face
    s_ = foot - ((foot @ m) - d) * m
    Y, Cw, Rw = (Y - foot) @ R_.T + s_, (Cw - foot) @ R_.T + s_, np.array([R_ @ q_ for q_ in Rw])
    n = R_ @ n
o = Y[flat_].mean(0)
v = unit(T["down"] - (T["down"] @ n) * n)
h = np.cross(n, v)  # to the right, for someone facing the wall
o = np.median(Cw, 0) - ((np.median(Cw, 0) - o) @ n) * n
plane = lambda P_: np.stack([(P_ - o) @ h, (P_ - o) @ v], -1)

# ---- the glass: what lies behind the wall is seen through it
row = {(int(j), int(i)): r for r, (j, i) in enumerate(ids)}
r = np.array([row[int(j), int(i)] for j, i in see[:, :2]])
x = see[:, 2].astype(int)
dirs = Y[x] - Cw[r]
hit = plane(Cw[r] + dirs * (((o - Cw[r]) @ n) / (dirs @ n))[:, None])
through = hit[(hh[x] < -0.08) & (num[x] >= 4)]


def reflected():
    """Where on the wall the one solve saw points of the room in the mirror: there is glass"""
    q = T["vo"]
    j, i = q[:, 0].astype(int), q[:, 1].astype(int)
    C, P = T["C"][j, i], T["pts"][q[:, 4].astype(int)]
    ray = P - 2 * (P @ m - d)[:, None] * m - C
    y, K = np.einsum("nij,ni->nj", T["R"][j, i], ray), np.stack([Z[c + "_k"] for c in cams])[j]
    a, b = (y[:, k] / np.maximum(y[:, 2], 0.05) for k in (0, 1))
    f = T["focal"][j] * (1 + T["k1"][j] * np.minimum(a * a + b * b, 2.0))
    off = np.hypot(a * f * K[:, 0, 0] + K[:, 0, 2] - q[:, 2], b * f * K[:, 1, 1] + K[:, 1, 2] - q[:, 3])
    return plane(C + ray * (((o - C) @ n) / (ray @ n))[:, None])[(y[:, 2] > 0.1) & (off < 3)]


if JOINT and "vo" in T.files and len(T["vo"]):  # the wall's own reconstruction may have few, and none near an edge
    through = np.r_[through, reflected()]
flat = plane(Y[(abs(hh) < 0.005) & (num >= 4)])
mid = np.median(through, 0)
G = np.r_[np.percentile(through, 3, 0), np.percentile(through, 97, 0)]
found = set()
for _ in range(4):
    for side in range(4):
        ax, up = side % 2, side >= 2
        ot = 1 - ax
        a = through[(through[:, ot] > G[ot]) & (through[:, ot] < G[2 + ot]), ax]
        b = flat[(flat[:, ot] > G[ot]) & (flat[:, ot] < G[2 + ot]), ax]
        b = b[b > mid[ax]] if up else b[b < mid[ax]]
        a, b = (a, b) if up else (-a, -b)
        a = a[a > (mid[ax] if up else -mid[ax])]
        if len(a) < 20:
            continue
        cut = np.linspace(np.percentile(a, 50), max(np.percentile(a, 99.5), np.percentile(b, 95) if len(b) else -9) + 0.01, 400)
        bad = np.array([(a > c).mean() + ((b < c).mean() if len(b) >= 15 else 0) for c in cut])
        c = cut[np.flatnonzero(bad <= bad.min() + 1e-9)].mean() if len(b) >= 15 else np.percentile(a, 99)
        G[side] = c if up else -c
        # reflections are placed worse than the wall, so the wall's own points decide
        (found.add if len(b) >= 100 and (b < c).mean() < 0.06 and (a > c).mean() < 0.4 else found.discard)(side)
print("glass cm", np.round(100 * (G[2:] - G[:2]), 1), "seen through", len(through), round(time.time() - t0), "s", flush=True)

if not found:
    raise SystemExit(print("no edge of the glass was filmed"))

if JOINT:  # pictures the wall's own reconstruction left out, in quick turns say: the one solve knows where the phone was in them too
    had_ = {(int(j), int(i)) for j, i in ids}
    more_ = [
        (j, i)
        for j, c in enumerate(cams)
        for i in np.flatnonzero(~S[c + "_direct"].astype(bool) & (T["seen"].sum(0) >= 12) & ~(S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False))
        if (j, int(i)) not in had_
    ]
    if more_:
        ids = np.r_[ids, np.array(more_, dtype=ids.dtype)]
        Rw = np.r_[Rw, np.array([T["R"][j, i] for j, i in more_])]
        Cw = np.r_[Cw, np.array([T["C"][j, i] for j, i in more_])]
        print("pictures laid by the one solve alone", len(more_))

# ---- one picture out of all of them
ends = []
for r_, (j, i) in enumerate(ids):
    K, (WW, HH) = Z[cams[j] + "_k"], Z[cams[j] + "_size"].astype(int)
    y = np.array([((x_ - K[0, 2]) / K[0, 0], (y_ - K[1, 2]) / K[1, 1], 1.0) for x_ in (0, WW) for y_ in (0, HH)]) @ Rw[r_].T
    s = ((o - Cw[r_]) @ n) / (y @ n)
    ok = (s > 0) & (s < 2)
    ends.append(plane(Cw[r_] + y[ok] * s[ok, None]))
sure_ends = np.concatenate([e_ for e_, (j, i) in zip(ends, ids) if not JOINT or (int(j), int(i)) in had_] or ends)
ends = np.concatenate(ends)
lo, hi = np.maximum(np.percentile(ends, 0.3, 0), -0.8), np.minimum(np.percentile(ends, 99.7, 0), 0.8)
# those placed by the other camera may add to it, but not run away with it
lo, hi = np.maximum(lo, np.percentile(sure_ends, 1, 0) - 0.15), np.minimum(hi, np.percentile(sure_ends, 99, 0) + 0.15)
nx, ny = np.ceil((hi - lo) / GRAIN).astype(int)
gx, gy = np.meshgrid(lo[0] + GRAIN * (np.arange(nx) + 0.5), lo[1] + GRAIN * (np.arange(ny) + 0.5))
P_ = o + gx[..., None] * h + gy[..., None] * v
lay = []
COVER = {c: lens_cover(w, c) for c in cams}
for r_, (j, i) in enumerate(ids):
    c, K = cams[j], Z[cams[j] + "_k"]
    y = (P_ - Cw[r_]) @ Rw[r_]
    z = np.where(y[..., 2] < 0.05, np.nan, y[..., 2])
    a, b = y[..., 0] / z, y[..., 1] / z
    f = T["focal"][j] * (1 + T["k1"][j] * np.minimum(a * a + b * b, 2.0)) * K[0, 0]
    ux, uy = (np.nan_to_num(q, nan=-99).astype(np.float32) for q in (a * f + K[0, 2], b * f + K[1, 2]))
    im = cv2.imread(f"{w}/images/{c}{i:04d}.jpg")
    ok = np.zeros(im.shape[:2], np.uint8)
    ok[10:-10, 10:-10] = 255
    ok[~filmed(shrunk[j, i], K[:2, 2], ok.shape[::-1], cover=COVER[c])] = 0
    ok = cv2.remap(ok, ux, uy, cv2.INTER_NEAREST) > 0
    if ok.mean() < 0.02:
        continue
    slant = abs(((P_ - Cw[r_]) @ n)) / np.linalg.norm(P_ - Cw[r_], axis=-1)
    fine = f * slant / np.nan_to_num(z, nan=9)  # pixels to a metre of wall, across the worse way
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lay.append((cv2.remap(im, ux, uy, cv2.INTER_LINEAR), ok, np.where(ok, fine, 0).astype(np.float16), cv2.Laplacian(g, cv2.CV_32F).var() / (g.var() + 50), r_))
def fits(new, sure_):
    """Whether a picture placed by the other camera falls where the wall is known already, and how far it must be shifted to: pixels of the wall's picture"""
    evened = lambda g: (g - cv2.GaussianBlur(g, (0, 0), 12)) / (np.sqrt(cv2.GaussianBlur((g - cv2.GaussianBlur(g, (0, 0), 12)) ** 2, (0, 0), 12)) + 4)
    wall_ = (gx < G[0]) | (gx > G[2]) | (gy < G[1]) | (gy > G[3])
    if not sure_:
        return None
    many = sum((l[1] & wall_).astype(np.uint8) for l in sure_[:: max(1, len(sure_) // 40)])
    best = max((l for l in sure_), key=lambda l: (l[1] & new[1] & wall_).sum() * l[3] ** 0.5)
    both = cv2.erode((best[1] & new[1] & wall_ & (many >= 1)).astype(np.uint8), np.ones((9, 9), np.uint8))
    if both.sum() < 6000:
        return None
    a, b = (evened(cv2.cvtColor(q[0], cv2.COLOR_BGR2GRAY).astype(np.float32)) for q in (best, new))
    sm_ = new[3] / best[3]
    a = cv2.GaussianBlur(a, (0, 0), 2.5 if sm_ < 0.5 else 1.2)
    b = cv2.GaussianBlur(b, (0, 0), 1.2)
    try:
        cc, M = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), cv2.erode((new[1] & wall_).astype(np.uint8), np.ones((9, 9), np.uint8)), 5)
    except cv2.error:
        return None
    mid_ = np.array([nx / 2, ny / 2])
    return cc, M, float(np.linalg.norm(M[:, :2] @ mid_ + M[:, 2] - mid_)) * GRAIN * 1000


ok_ = []
for l in lay:
    j, i = ids[l[4]]
    if not JOINT or (int(j), int(i)) in had_ or T["seen"][j, i] >= 12:
        ok_.append(l)
        continue
    f_ = fits(l, [q for q in lay if (int(ids[q[4]][0]), int(ids[q[4]][1])) in had_])
    print("  placed by the other camera:", cams[j], int(i), "overlap agrees %.2f, off by mm %.1f" % (f_[0], f_[2]) if f_ else "no overlap to tell by")
    if f_ and f_[0] > 0.35 and f_[2] < 15:
        mv_ = lambda q, how: cv2.warpAffine(q, f_[1], (nx, ny), flags=how | cv2.WARP_INVERSE_MAP)
        ok_.append((mv_(l[0], cv2.INTER_LINEAR), mv_(l[1].astype(np.uint8), cv2.INTER_NEAREST) > 0, mv_(l[2].astype(np.float32), cv2.INTER_LINEAR).astype(np.float16), *l[3:]))
lay = ok_
taught = [l for l in lay if not kept_out(int(ids[l[4]][1]))]  # the pictures kept out teach neither its look nor its light
lay = taught
if not lay:
    raise SystemExit("the wall is in no picture that may teach it")
any_ = np.any([l[1] for l in lay], 0)
rows_, cols_ = np.flatnonzero(any_.any(1)), np.flatnonzero(any_.any(0))
cut_ = (slice(rows_[0], rows_[-1] + 1), slice(cols_[0], cols_[-1] + 1))
lay = [(l[0][cut_], l[1][cut_], l[2][cut_], *l[3:]) for l in lay]
gx, gy, P_ = gx[cut_], gy[cut_], P_[cut_]
lo = lo + GRAIN * np.array([cols_[0], rows_[0]])
ny, nx = gx.shape
A, OK, FINE = (np.stack([l[q] for l in lay]) for q in range(3))
crisp = np.array([l[3] for l in lay])
print("wall m", np.round(hi - lo, 2), "pictures laid", len(lay), round(time.time() - t0), "s", flush=True)
# one light: the screen tints every picture its own way, and tells by what is plainly wall
outside = (gx < G[0] - 0.01) | (gx > G[2] + 0.01) | (gy < G[1] - 0.01) | (gy > G[3] + 0.01)
s_ = (slice(None, None, 6),) * 2
B = A[(slice(None), *s_)].astype(np.float32)
oks = OK[(slice(None), *s_)] & outside[s_][None]
B[~oks] = np.nan
gain = np.ones((len(B), 3), np.float32)
first = np.nanmedian(B.reshape(len(B), -1, 3), 1)
gain = np.where(np.isfinite(first), np.nanmedian(first, 0) / np.maximum(first, 4), 1).astype(np.float32)
for _ in range(12):
    med = np.nanmedian(B * gain[:, None, None], 0)
    for q in range(len(B)):
        e = oks[q] & (np.nanmin(med, 2) > 25) & (B[q].max(2) < 235)
        if e.sum() > 150:
            gain[q] = np.nanmedian(med[e] / np.maximum(B[q][e], 4), 0)
gain = gain.clip(0.3, 6)
# the light that fell on the wall in each picture, red green blue: the exposure is locked while recording
told = np.isfinite(first).all(1) & (oks.reshape(len(oks), -1).sum(1) > 150)
light, lit = (1 / gain)[told][:, ::-1], np.array([l[4] for l in lay])[told]
SMALL = 8
sm = lambda a, how=cv2.INTER_AREA: cv2.resize(a, (nx // SMALL, ny // SMALL), interpolation=how)
num_, den_ = np.zeros((ny // SMALL, nx // SMALL, 3), np.float32), np.zeros((ny // SMALL, nx // SMALL), np.float32)
low = []
for q in range(len(A)):  # the light that falls on the wall: smooth, and the same for all but for the screen's glow
    ok = OK[q].astype(np.float32)
    c_ = sm(ok)
    a = sm(A[q].astype(np.float32) * gain[q] * ok[..., None])
    b_ = cv2.GaussianBlur(c_, (0, 0), 6)
    l = cv2.GaussianBlur(a, (0, 0), 6) / np.maximum(b_, 1e-3)[..., None]
    edge = cv2.distanceTransform((cv2.copyMakeBorder((c_ > 0.99).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)), cv2.DIST_L2, 3)[1:-1, 1:-1]
    wt = np.minimum(edge / 25, 1) ** 2 + 1e-4 * (c_ > 0.5)
    low.append(l)
    num_ += l * wt[..., None]
    den_ += wt
base = num_ / np.maximum(den_, 1e-6)[..., None]
base = cv2.resize(base, (nx, ny), interpolation=cv2.INTER_LINEAR)
low = np.stack(low)
out, sure = np.zeros((ny, nx, 3), np.float32), np.zeros((ny, nx), np.float32)
up = np.stack([cv2.resize(l, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float16) for l in low])
for q in range(0, ny, 64):
    ok = OK[:, q : q + 64]
    a = A[:, q : q + 64].astype(np.float32) * gain[:, None, None] - up[:, q : q + 64]
    a[~ok] = np.nan
    med = np.nanmedian(a, 0)
    e = np.nan_to_num(np.abs(a - med).max(-1), nan=999)
    wt = np.where(ok, np.nan_to_num(FINE[:, q : q + 64]).astype(np.float32) ** 2 * (crisp / np.median(crisp)).clip(0.05, 4)[:, None, None] ** 2, 0)
    wt = wt * np.exp(-((e / 24) ** 2))
    top = np.partition(wt, -min(5, len(wt)), 0)[-min(5, len(wt))]  # the sharpest few: more only blur each other
    wt = np.where(wt >= top, wt, 0)
    out[q : q + 64] = base[q : q + 64] + (np.nan_to_num(a) * wt[..., None]).sum(0) / np.maximum(wt.sum(0), 1e-9)[..., None]
    sure[q : q + 64] = ok.sum(0)
del up, A

# an edge of the glass nobody filmed: the glass goes on to the end of the picture
G_ = G.copy()
filmed = sure > 0
for side in range(4):
    if side in found:
        continue
    ax, sg = side % 2, 1 if side >= 2 else -1
    G_[side] = (lo + GRAIN * np.array([nx, ny]) * (sg > 0))[ax]
inside = (gx > G_[0]) & (gx < G_[2]) & (gy > G_[1]) & (gy < G_[3])
disc = lambda n_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n_, n_))
glass = inside & filmed  # what hangs before it too: laid flat on the wall it would lie over the person
glass = cv2.morphologyEx(cv2.morphologyEx(glass.astype(np.uint8), cv2.MORPH_OPEN, disc(15)), cv2.MORPH_CLOSE, disc(25))
k_, lab, st, _ = cv2.connectedComponentsWithStats(glass)
keep = [q for q in range(1, k_) if st[q, 4] > 0.08 * st[1:, 4].max()]
glass = np.isin(lab, keep).astype(np.float32)
glass = cv2.GaussianBlur(glass, (0, 0), 1.5)
cover = cv2.distanceTransform(cv2.copyMakeBorder((sure >= 1).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
cover = np.clip(cover / 14, 0, 1)
# the wall is dim beside a lit screen: brought to a plain wall's brightness, one factor for all
plain = outside & (sure >= 3)
bright = np.percentile(out[plain].mean(-1), 70) if plain.sum() > 1000 else 128
raised = float(np.clip(170 / max(bright, 1), 1, 2.6))
out = out * raised
cv2.imwrite(w + "/wall.png", out.clip(0, 255).astype(np.uint8))
cv2.imwrite(w + "/wallmask.png", np.stack([np.zeros_like(cover), 255 * glass, 255 * cover], -1).clip(0, 255).astype(np.uint8))
np.savez(w + "/wallside.npz", glass=G_, found=np.array(sorted(found)), lo=lo, grain=GRAIN, o=o, h=h, v=v, n=n, scale=k, turn=Q, shift=t, ids=ids, R=Rw, C=Cw, light=light, lit=lit, raised=raised)
print("picture", nx, ny, "filmed", round(float((sure > 0).mean()), 2), "glass", round(float(glass.mean()), 3), "edges filmed", sorted(found), round(time.time() - t0), "s")
q = np.where(cover[..., None] > 0, out, 0).clip(0, 255)
q = q * (1 - 0.35 * glass[..., None]) + np.array([90, 60, 0]) * glass[..., None]
cv2.imwrite(w + "/wall.look.jpg", cv2.resize(q.clip(0, 255).astype(np.uint8), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA))
