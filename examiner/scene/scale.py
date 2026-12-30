"""Each frame's learned depth brought to metres by the room points in it; and where on the mirror's plane the glass surely is.

.venv-scene: scale.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, numpy as np, cv2
from scene.frame import passing
from scene.rim import edges, grid

w = sys.argv[1]
Z = np.load(w + "/marks.npz")
S = np.load(w + "/side.npz")
P = np.load(w + "/poses.npz")
E = np.load(w + "/deep.npz")
H_ = np.load(w + "/headpose.npz")
cams = [str(c) for c in P["cams"]]
n = P["C"].shape[1]
D = {k: d for k, d in zip(E["names"], E["depth"])}
dh, dw = E["depth"].shape[1:]
m, dd = (P["mirror"][:3], P["mirror"][3]) if len(P["mirror"]) else (None, None)
down = P["down"]
X = P["pts"]


def und(c, uv):
    j = cams.index(c)
    K = Z[c + "_k"]
    q = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]], 1) / P["focal"][j]
    p = q.copy()
    for _ in range(5):
        p = q / (1 + P["k1"][j] * (p**2).sum(1, keepdims=True))
    return p


def samp(a, uv, W, H):
    return cv2.remap(a, (uv[:, 0] * dw / W).astype(np.float32)[None], (uv[:, 1] * dh / H).astype(np.float32)[None], cv2.INTER_LINEAR)[0]


def fit(u, v):
    A = np.c_[u, np.ones(len(u))]
    wt = np.ones(len(u))
    for _ in range(20):
        c = np.linalg.lstsq(A * wt[:, None], v * wt, rcond=None)[0]
        r = v - A @ c
        wt = 1 / (1 + (r / (1.5 * np.median(abs(r)) + 1e-4)) ** 2)
    return c, np.median(abs(r) / v)


def near_right(c, i, a_, b_):
    """How many times too far a picture's depth puts the phone's own reflection, whose place is known; None where it is not in view"""
    j = cams.index(c)
    W, H = Z[c + "_size"]
    body = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 7), np.linspace(-0.03, 0.1, 9), [0.0]), -1).reshape(-1, 3)
    x = P["C"][0][i] + body @ P["R"][0][i].T
    y = (x - 2 * ((x @ m) - dd)[:, None] * m - P["C"][j][i]) @ P["R"][j][i]
    z = np.maximum(y[:, 2], 0.01)
    K, f = Z[c + "_k"], P["focal"][j]
    uv = np.c_[y[:, 0] / z * K[0, 0] * f + K[0, 2], y[:, 1] / z * K[1, 1] * f + K[1, 2]]
    ok = (y[:, 2] > 0.05) & (uv > 0).all(1) & (uv < [W, H]).all(1)
    if ok.sum() < 20:
        return None
    return float(np.median(1 / np.clip(a_ / samp(D[f"{c}{i:04d}"], uv[ok], W, H) + b_, 1 / 14.0, None) / z[ok]))


def grown(box, cell=0.01, reach=0.8):
    """The glass, as far out as the pictures have something well behind its plane: a frame or the wall round it lies on the plane itself.
    Only by pictures whose depth has the phone's reflection about where it is: the others may take a frame for a part of the room"""
    G = int(round(2 * reach / cell))
    mid = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    deep_, flat_ = np.zeros((G, G)), np.zeros((G, G))
    off = {k: near_right(*k, *q[:2]) for k, q in scale.items() if q[3]}
    off = {k: x for k, x in off.items() if x is not None}
    good = {k: max(x, 1.0) for k, x in off.items() if 0.6 < x < 2.4}
    print("pictures whose depth has the phone's reflection in place", len(good), "of", len(off))
    if len(good) < max(8, 0.5 * len(off)):
        return box
    for (c, i), g_ in good.items():
        a_, b_ = scale[c, i][:2]
        W, H = Z[c + "_size"]
        g = np.stack(np.meshgrid(np.arange(8, W, 8), np.arange(8, H, 8)), -1).reshape(-1, 2).astype(float)
        j = cams.index(c)
        r = np.c_[und(c, g), np.ones(len(g))]
        far = 1 / np.clip(a_ / samp(D[f"{c}{i:04d}"], g, W, H) + b_, 1 / 14.0, None)
        r_ = r @ P["R"][j][i].T
        t = (dd - P["C"][j][i] @ m) / (r_ @ m)
        at = P["C"][j][i] + r_ * t[:, None] - ref
        u = np.floor((np.c_[at @ h, at @ v] - mid + reach) / cell).astype(int)
        ok = (t > 0.05) & (t < 3) & (u >= 0).all(1) & (u < G).all(1)
        for A, q in ((deep_, far > 1.5 * g_ * t), (flat_, far < 1.35 * g_ * t)):
            seen = np.zeros((G, G))
            seen[u[ok & q, 1], u[ok & q, 0]] = 1
            A += seen  # one say for each picture
    at_ = lambda x, k: int(np.clip(round((x - mid[k] + reach) / cell), 0, G))
    b = [at_(box[0], 0), at_(box[1], 1), at_(box[2], 0), at_(box[3], 1)]
    open_ = [True] * 4
    while any(open_):
        for k in range(4):
            if not open_[k]:
                continue
            e = b[k] - 1 if k < 2 else b[k]
            if not 0 <= e < G:
                open_[k] = False
                continue
            s = (np.s_[b[1] : b[3], e], np.s_[e, b[0] : b[2]])[k % 2]
            d_, f_ = deep_[s], flat_[s]
            held = d_ + f_ >= 3
            # some of the strip looked at, and hardly a place in it that lies on the plane
            if held.mean() < 0.15 or ((f_ > 0.2 * (d_ + f_)) & held).sum() > 0.04 * held.sum():
                open_[k] = False
                continue
            b[k] += -1 if k < 2 else 1
    new = [b[0] * cell - reach + mid[0], b[1] * cell - reach + mid[1], b[2] * cell - reach + mid[0], b[3] * cell - reach + mid[1]]
    new = [min(new[0], box[0]), min(new[1], box[1]), max(new[2], box[2]), max(new[3], box[3])]
    print("glass by its depth cm", np.round(100 * np.array(new)), "from", np.round(100 * np.array(box)))
    return new


def swept(h, v):
    """How far learned depth has things behind the mirror's plane, for each picture that looks at it, also those only the motion sensor places"""
    S = np.load(w + "/side.npz")
    usual = {j: [q[2] for (c, _), q in scale.items() if c == cams[j] and not q[3]] for j in range(len(cams))}
    on = {(j, i) for i in passing(P["seen"], np.load(w + "/times.npz")["t"]) for j in range(len(cams))} | {(cams.index(c), i) for (c, i), q in scale.items() if q[3]}
    X_ = grid(ref, h, v)
    for j, i in sorted(on):
        c = cams[j]
        if len(usual[j]) < 5 or S[c + "_direct"][i]:
            continue
        W, H = (int(x) for x in Z[c + "_size"])
        y = (X_ - P["C"][j][i]) @ P["R"][j][i]
        a, b = y[..., 0] / np.maximum(y[..., 2], 0.05), y[..., 1] / np.maximum(y[..., 2], 0.05)
        f = P["focal"][j] * (1 + P["k1"][j] * np.minimum(a * a + b * b, 2.0))
        x_, y_ = a * f * Z[c + "_k"][0, 0] + Z[c + "_k"][0, 2], b * f * Z[c + "_k"][1, 1] + Z[c + "_k"][1, 2]
        ok = (y[..., 2] > 0.05) & (x_ > 6) & (x_ < W - 6) & (y_ > 6) & (y_ < H - 6)
        if ok.mean() < 0.005:
            continue
        d = cv2.remap(cv2.resize(D[f"{c}{i:04d}"], (W, H)).astype(np.float32), x_.astype(np.float32), y_.astype(np.float32), cv2.INTER_LINEAR)
        yield np.where(ok, d / np.median(usual[j]) / np.maximum(y[..., 2], 0.05), np.nan)


scale = {}
err = {}
for O, mir in ((P["do"], False), (P["vo"], True)):
    for j, c in enumerate(cams):
        W, H = Z[c + "_size"]
        for i in range(n):
            q = O[(O[:, 0] == j) & (O[:, 1] == i)] if len(O) else O
            if len(q) < 12:
                continue
            x = X[q[:, 4].astype(int)]
            x = x - 2 * ((x @ m) - dd)[:, None] * m if mir else x
            z = ((x - P["C"][j][i]) @ P["R"][j][i])[:, 2]
            ok = z > 0.1
            u = 1 / samp(D[f"{c}{i:04d}"], q[ok, 2:4], W, H)
            v = 1 / z[ok]
            if ok.sum() < 12:
                continue
            co, e = fit(u, v)
            s1 = np.median(v / u)
            e1 = np.median(abs(v - s1 * u) / v)
            if co[0] <= 0 or np.ptp(u) < 0.15 * np.median(u):
                co, e = np.array([s1, 0.0]), e1
            # a line through few points, or one that sets a nearest or farthest distance for the whole room, says nothing of it
            if ok.sum() < 30 or abs(co[1]) > 0.4 or not 0.3 <= co[0] / s1 <= 4:
                co, e = np.array([s1, 0.0]), e1
            if e > 0.15:
                continue
            scale[c, i] = (*co, s1, mir)
            err[c, i] = e
for mir in (False, True):
    v = [err[k] for k in err if scale[k][3] == mir]
    print("mirror" if mir else "direct", "frames scaled", len(v), "median rel error %.3f" % np.median(v) if v else "")
if m is not None:
    h = np.cross(down, m)
    h /= np.linalg.norm(h)
    vax = down - (down @ m) * m
    vax /= np.linalg.norm(vax)
    o0 = m * dd
    side = np.sign(np.median(P["C"][0] @ m - dd))
    Cm = P["C"].reshape(-1, 3).mean(0)
    ref = o0 + ((Cm - o0) @ h) * h + ((Cm - o0) @ vax) * vax
k = sorted(scale)
np.savez(w + "/scale.npz", keys=[(cams.index(c), i) for c, i in k], v=np.array([scale[q] for q in k], float), err=[err[q] for q in k])

if m is not None:
    Wl = np.load(w + "/wall.npz")
    h_ = h
    v_ = vax
    m, dd = P["mirror"][:3], P["mirror"][3]
    h, v = h_, v_
    vo = P["vo"]
    X = P["pts"]
    n = P["C"].shape[1]
    side = np.sign(np.median(P["C"][0] @ m - dd))
    j, i, p = vo[:, 0].astype(int), vo[:, 1].astype(int), vo[:, 4].astype(int)
    x = X[p]
    x = x - 2 * ((x @ m) - dd)[:, None] * m
    C = P["C"][j, i]
    y = np.einsum("nji,nj->ni", P["R"][j, i], x - C)
    a, b = y[:, 0] / y[:, 2], y[:, 1] / y[:, 2]
    f = P["focal"][j] * (1 + P["k1"][j] * (a * a + b * b))
    K = np.stack([Z[c + "_k"] for c in cams])
    e = np.hypot(a * f * K[j, 0, 0] + K[j, 0, 2] - vo[:, 2], b * f * K[j, 1, 1] + K[j, 1, 2] - vo[:, 3])
    ok = (e < 3) & (y[:, 2] > 0.5)
    r = x - C
    t = (dd - C @ m) / (r @ m)
    hit = C + r * t[:, None]
    H = np.c_[(hit - ref) @ h, (hit - ref) @ v][ok]
    F = Wl["o"][Wl["direct"]][:, :3]
    ht = 100 * side * (F @ m - dd)
    F = F[(ht > 1) & (ht < 12)]
    F = np.c_[(F - ref) @ h, (F - ref) @ v]
    q = np.percentile(H, [1, 99], axis=0)
    u0, v0, u1, v1 = q[0, 0], q[0, 1], q[1, 0], q[1, 1]
    print("rays through the glass", ok.sum(), "span cm", np.round(100 * np.array([u0, v0, u1, v1])), "by camera", np.bincount(j[ok], minlength=2), "frame points", len(F))
    lim = [-9.0, -9.0, 9.0, 9.0]
    near = 0.25
    if len(F) >= 8:
        s = lambda A: A[len(A) // 8] if len(A) > 4 else None
        row = (F[:, 1] > v0) & (F[:, 1] < v1 + 0.3)
        col = (F[:, 0] > u0) & (F[:, 0] < u1)
        for k, (sel, val, edge, sg) in enumerate(((row, F[:, 0], u0, -1), (col, F[:, 1], v0, -1), (row, F[:, 0], u1, 1), (col, F[:, 1], v1, 1))):
            A = val[sel]
            A = A[(A - edge) * sg > -0.02]
            A = A[(A - edge) * sg < near]
            A = np.sort((A - edge) * sg)
            if len(A) > 4:
                lim[k] = edge + sg * max(0, A[len(A) // 10])
    inner = [u0, v0, u1, v1]
    if len(F) < 30:  # else a frame was filmed, and its points say best where the glass ends
        inner = grown(inner)
        lim = [x if (x < e) == (k < 2) else 9.0 * (-1 if k < 2 else 1) for k, (x, e) in enumerate(zip(lim, inner))]  # a few points are no edge where the glass goes on
    edge = np.full(4, np.nan) if len(F) >= 30 else edges(list(swept(h, v)), inner)
    print("edges of the glass filmed in passing cm", np.round(100 * edge))
    inner = [e if np.isfinite(e) else x for e, x in zip(edge, inner)]
    lim = [e + 0.01 * (-1 if k < 2 else 1) if np.isfinite(e) else x for k, (e, x) in enumerate(zip(edge, lim))]
    u0, v0, u1, v1 = inner
    outer = [
        max(u0 - 0.12, lim[0] - 0) if lim[0] > -9 else u0 - 0.12,
        max(v0 - 0.12, lim[1]) if lim[1] > -9 else v0 - 0.12,
        min(u1 + 0.12, lim[2]) if lim[2] < 9 else u1 + 0.12,
        9.0 if np.isnan(edge[3]) else lim[3],
    ]
    print(
        "surely glass cm", np.round(100 * np.array(inner)), "surely not beyond", np.round(100 * np.array(outer)), "frame edge seen", [l not in (-9.0, 9.0) for l in lim]
    )
    np.savez(w + "/glass_rect.npz", h=h, v=v, ref=ref, inner=inner, outer=outer, edge=edge)
