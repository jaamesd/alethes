"""The head's place in the room, in metres, from the face marks of both cameras.

.venv-vitals: head.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, numpy as np, cv2
from checks.head import check as h
from scene.split import kept_out


def mid(rs):  # the rotation nearest to the sum of these
    a, _, b = np.linalg.svd(np.sum(rs, 0))
    return a @ np.diag([1, 1, np.linalg.det(a @ b)]) @ b


w = sys.argv[1]
Z = np.load(w + "/marks.npz")
S = np.load(w + "/side.npz")
P = np.load(w + "/poses.npz")
T = np.load(w + "/times.npz")
cams = [str(c) for c in P["cams"]]
n = len(T["t"])
K0 = np.array([[1000.0, 0, 0], [0, 1000, 0], [0, 0, 1]])
V = []
key = []
ins = []
for j, c in enumerate(cams):
    K = Z[c + "_k"]
    W, H = Z[c + "_size"]
    for i in range(n):
        m = Z[c + "_marks"][i]
        if not (S[c + "_direct"][i] or S[c + "_apart"][i]) or not np.isfinite(m[0, 0]) or np.ptp(m[:, 1]) < 0.15 * H:
            continue
        q = np.stack([(m[:, 0] - K[0, 2]) / K[0, 0], (m[:, 1] - K[1, 2]) / K[1, 1]], 1) / P["focal"][j]
        r2 = (q**2).sum(1, keepdims=True)
        q = q / (1 + P["k1"][j] * r2)
        V.append(q * 1000)
        key.append((j, i))
        ins.append(((m > 4) & (m < [W - 4, H - 4])).all(1))
V = np.array(V)
key = np.array(key)
ins = np.array(ins)[:, h.USE]
whole = ins.mean(1) > 0.92
print("views", len(V), "whole", whole.sum(), {c: int((key[whole, 0] == j).sum()) for j, c in enumerate(cams)})
a = np.flatnonzero(whole & ~kept_out(key[:, 1].astype(int)))  # its shape is learned from these alone; every view gets a pose
a = a[np.unique(np.linspace(0, len(a) - 1, min(130, len(a))).astype(int))]
shape, rot, tr, err = h.triangulate(V[a][:, h.USE], K0)
s, q, t = h.similarity(shape, h.C[h.USE])
X = s * shape @ q.T + t
pose = {}
for g in range(len(V)):
    o = ins[g]
    if o.sum() < 40:
        continue
    x, m = X[o], V[g][h.USE][o]
    try:
        ok, r, v, inl = cv2.solvePnPRansac(x, m, K0, None, reprojectionError=9, iterationsCount=300, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        continue
    if ok and inl is not None and len(inl) >= 0.6 * len(x):
        r, v = cv2.solvePnPRefineLM(x[inl[:, 0]], m[inl[:, 0]], K0, None, r, v)
        pose[tuple(key[g])] = (cv2.Rodrigues(r)[0], v[:, 0], np.median(np.linalg.norm(cv2.projectPoints(x, r, v, K0, None)[0][:, 0] - m, axis=1)))
# marks drawn on a chin or an ear can give a head upside down: no head turns that far from where it is most of the time around
ks = sorted(pose)
Rr = np.array([P["R"][j][i] @ pose[j, i][0] for j, i in ks])
tr_ = np.array([T["t"][i] for _, i in ks])
off = np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", Rr, Rr) - 1) / 2, -1, 1))) > 75
by = (abs(tr_[:, None] - tr_[None]) <= 1.5) & ~np.eye(len(ks), dtype=bool)
wrong = (by.sum(1) >= 3) & ((off & by).sum(1) > 0.5 * by.sum(1))
for k, b in zip(ks, wrong):
    if b:
        del pose[k]
print("poses dropped as impossible", [(cams[k[0]], round(float(T["t"][k[1]]), 2)) for k, b in zip(ks, wrong) if b])
print("posed", len(pose), "px@1000", np.round(np.percentile([p[2] for p in pose.values()], [50, 90]), 2), "relief", np.round(h.relief(shape), 2))


def track(c):
    I = np.array(sorted(i for j, i in pose if j == c))
    return I, P["C"][c][I], np.einsum("nij,nj->ni", P["R"][c][I], np.array([pose[c, i][1] for i in I]))


def second(I, Y, t):
    k = [q for q in range(1, len(I) - 1) if I[q + 1] - I[q - 1] == 2]
    a = np.array([(t[I[q]] - t[I[q - 1]]) / (t[I[q + 1]] - t[I[q - 1]]) for q in k])
    return np.array([Y[q] - Y[q - 1] * (1 - b) - Y[q + 1] * b for q, b in zip(k, a)])


def width(cs):
    x = np.concatenate([second(*(lambda I, C, T_: (I, T_, T["t"]))(*track(c))) for c in cs]).ravel()
    y = np.concatenate([second(*(lambda I, C, T_: (I, C, T["t"]))(*track(c))) for c in cs]).ravel()
    b = -(x @ y) / (y @ y)  # the phone's path is the exact side, the face's distance the noisy one
    for _ in range(30):
        r = x + b * y
        wt = 1 / (1 + (r / (1.5 * np.median(abs(r)) + 1e-9)) ** 2)
        b = -(wt * x @ y) / (wt * y @ y)
    f = -(x @ y) / (x @ x)
    for _ in range(30):
        r = y + f * x
        wt = 1 / (1 + (r / (1.5 * np.median(abs(r)) + 1e-9)) ** 2)
        f = -(wt * x @ y) / (wt * x @ x)
    # too small one way round, too large the other; an adult's face is 14.2 cm wide, give or take 5%
    lo, hi = sorted((abs(f) + 1e-6, abs(1 / b)))
    sg = max(0.03, np.log(hi / lo) / 2)
    return np.exp((np.log(lo * hi) / 2 / sg**2 + np.log(0.142) / 0.05**2) / (1 / sg**2 + 1 / 0.05**2)), (lo, hi)


for j, c in enumerate(cams):
    if sum(k[0] == j for k in pose) > 8:
        print(c, "face width m %.3f" % width([j])[0])
js = [j for j in range(len(cams)) if sum(k[0] == j for k in pose) > 8]
u = width(js)[0]
# instants nothing places in the room, soon after ones that are placed: the head is taken to have stayed where it was, the phone goes round it
fixed = np.flatnonzero(P["seen"].sum(0) >= 12)
t_ = T["t"]
held = np.zeros(n, bool)
for a_, b_ in zip(fixed[:-1], fixed[1:]):
    held[a_ : b_ + 1] = t_[b_] - t_[a_] <= 2.5
held |= np.abs(t_[:, None] - t_[fixed][None]).min(1) <= 0.4 if len(fixed) else False
Pc = P["C"].copy()
stand = np.zeros(n, bool)
last = None
when = -9.0
for i in range(n):
    v = [j for j in range(len(cams)) if (j, i) in pose]
    if held[i]:
        if v:
            last = np.mean([P["C"][j][i] + u * P["R"][j][i] @ pose[j, i][1] for j in v], 0)
        when = t_[i]
        far_ = 3.0
    elif v and last is not None and t_[i] - when <= far_:
        Pc[:, i] += last - np.mean([P["C"][j][i] + u * P["R"][j][i] @ pose[j, i][1] for j in v], 0)
        stand[i] = True
        when = t_[i]
        far_ = 1.0
if len(fixed):
    q_ = dict(np.load(w + "/poses.npz"))
    q_["C"] = Pc
    q_["stand"] = stand
    np.savez(w + "/poses.npz", **q_)
    P = np.load(w + "/poses.npz")
    print("instants placed only by the head %d" % stand.sum())
rng = np.random.default_rng(0)
print("both %.3f m" % u)
I = np.array(sorted({i for _, i in pose}))
R = []
C = []
for i in I:
    r = [P["R"][j][i] @ pose[j, i][0] for j in range(len(cams)) if (j, i) in pose]
    R.append(mid(r))
    C.append(np.mean([P["C"][j][i] + u * P["R"][j][i] @ pose[j, i][1] for j in range(len(cams)) if (j, i) in pose], 0))
C = np.array(C)
R = np.array(R)


def in_glass():
    """The head's place from its reflection, wherever the mirror's own is confirmed: {(camera, instant): (R, C)}. Flipped, a reflection is a plain view
    from behind the mirror; its marks are named as on a face the other way round."""
    if not len(P["mirror"]) or float(P["sure"]) < 0.05:
        return {}
    m, d = P["mirror"][:3], P["mirror"][3]
    other = np.linalg.norm(h.C[:, None] * [-1, 1, 1] - h.C[None], axis=2).argmin(1)
    F, M = np.diag([-1.0, 1, 1]), np.eye(3) - 2 * np.outer(m, m)
    out = {}
    for j, c in enumerate(cams):
        K, (W, H) = Z[c + "_k"], Z[c + "_size"]
        for i in np.flatnonzero(~S[c + "_direct"].astype(bool) & ~S[c + "_apart"].astype(bool) & np.isfinite(Z[c + "_marks"][:, 0, 0]) & (P["seen"].max(0) >= 12)):
            a_ = Z[c + "_marks"][i]
            o = ((a_ > 4) & (a_ < [W - 4, H - 4])).all(1)[other][h.USE]
            if np.ptp(a_[:, 1]) < 0.08 * H or o.sum() < 40:
                continue
            if "f" in cams:  # what lies behind the phone in the glass was made up by the face finder
                f_ = cams.index("f")
                X_ = P["C"][f_][i] + (np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [0.041, 0.079, 0] + P["screen"]) @ P["R"][f_][i].T
                y_ = (X_ @ M + 2 * d * m - P["C"][j][i]) @ P["R"][j][i]
                if (y_[:, 2] > 0.05).all():
                    b_ = (y_[:, :2] / y_[:, 2:] * P["focal"][j] * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(np.float32)
                    o = o & np.array([cv2.pointPolygonTest(cv2.convexHull(b_), tuple(map(float, e_)), False) < 0 for e_ in a_[other][h.USE]])
                    if o.sum() < 60:
                        continue
            q_ = np.stack([(a_[:, 0] - K[0, 2]) / K[0, 0], (a_[:, 1] - K[1, 2]) / K[1, 1]], 1) / P["focal"][j]
            q_ = q_ / (1 + P["k1"][j] * (q_**2).sum(1, keepdims=True)) * [-1000, 1000]
            x, y = X[o], q_[other][h.USE][o]
            try:
                ok, r, v, inl = cv2.solvePnPRansac(x, y, K0, None, reprojectionError=9, iterationsCount=300, flags=cv2.SOLVEPNP_EPNP)
            except cv2.error:
                continue
            if not ok or inl is None or len(inl) < 0.6 * len(x):
                continue
            r, v = cv2.solvePnPRefineLM(x[inl[:, 0]], y[inl[:, 0]], K0, None, r, v)
            Rv = F @ P["R"][j][i].T @ M
            out[j, i] = (Rv.T @ cv2.Rodrigues(r)[0], Rv.T @ (u * v[:, 0] - F @ P["R"][j][i].T @ (2 * d * m - P["C"][j][i])))
    return out


glass = in_glass()
at_ = {i: k for k, i in enumerate(I)}
of = {i: (mid([g[0] for (_, a), g in glass.items() if a == i]), np.mean([g[1] for (_, a), g in glass.items() if a == i], 0)) for i in {i for _, i in glass}}
turn_ = lambda r: cv2.Rodrigues(np.asarray(r, float))[0]


def carried_over(i, I, R, C):  # between the direct views before and after
    a = int(np.clip(np.searchsorted(I, i), 1, len(I) - 1))
    f = float(np.clip((T["t"][i] - T["t"][I[a - 1]]) / (T["t"][I[a]] - T["t"][I[a - 1]]), 0, 1))
    return R[a - 1] @ turn_(f * turn_(R[a - 1].T @ R[a])[:, 0]), C[a - 1] + f * (C[a] - C[a - 1]), a


def from_glass(i, I, R, C, noise, turns):
    """The head at `i`: carried over, and moved by what the glass shows only where that is more than a reflection's own error."""
    r0, c0, a = carried_over(i, I, R, C)
    d, q = [], []
    for k in of:
        if I[a - 1] < k < I[a] and abs(T["t"][k] - T["t"][i]) < 0.35:
            r, c, _ = carried_over(k, I, R, C)
            d.append(of[k][1] - c)
            q.append(turn_(r.T @ of[k][0])[:, 0])
    ease = min(1.0, min(abs(T["t"][i] - T["t"][I[a - 1]]), abs(T["t"][I[a]] - T["t"][i])) / 0.2)
    d, q = np.median(d, 0), np.median(q, 0)
    part = lambda v, e: v * ease * np.clip(np.linalg.norm(v) / e - 1, 0, 1)
    if turns is None or np.linalg.norm(q) > np.radians(75):  # a face read this far off is misread
        return r0, c0 + part(d, noise)
    return r0 @ turn_(part(q, turns)), c0 + part(d, noise)


BROW, CHIN = (int(np.linalg.norm(h.C[h.USE] - h.C[q], axis=1).argmin()) for q in (10, 152))


def phone_at(j, i, wide=1.0):
    """The outline of the phone itself in the glass, as camera j saw it at i."""
    if "f" not in cams:
        return None
    m, d, f_ = P["mirror"][:3], P["mirror"][3], cams.index("f")
    K = Z[cams[j] + "_k"]
    x = P["C"][f_][i] + (np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [0.041 * wide, 0.079 * wide, 0] + P["screen"]) @ P["R"][f_][i].T
    y = (x @ (np.eye(3) - 2 * np.outer(m, m)) + 2 * d * m - P["C"][j][i]) @ P["R"][j][i]
    if (y[:, 2] < 0.05).any():
        return None
    return cv2.convexHull((y[:, :2] / y[:, 2:] * P["focal"][j] * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(np.float32))


def outlined(i, r, c):
    """Whether the person's outline in the glass has a head just there: True, False, or None where too little of the place can be seen."""
    m, d = P["mirror"][:3], P["mirror"][3]
    M, told = np.eye(3) - 2 * np.outer(m, m), []
    for j, a in enumerate(cams):
        if S[a + "_direct"][i] or S[a + "_apart"][i] or P["seen"][j, i] < 12:
            continue
        K, (W, H) = Z[a + "_k"], Z[a + "_size"]
        im = [cv2.imread(f"{w}/person/{q}{a}{i:04d}.png", 0) for q in ("", "rough_")]
        im = [q for q in im if q is not None]
        if not im:
            continue
        im = np.max(im, 0) > 127

        def on(x):
            y = (x @ M + 2 * d * m - P["C"][j][i]) @ P["R"][j][i]
            return y[:, :2] / y[:, 2:] * P["focal"][j] * [K[0, 0], K[1, 1]] + K[:2, 2]

        face = on(c + u * X @ r.T)
        above = face[CHIN] + (face[BROW] - face[CHIN]) * np.linspace(1.5, 1.8, 12)[:, None]  # clear of the hair
        hides = None
        if "f" in cams:
            f_ = cams.index("f")
            hides = cv2.convexHull(on(P["C"][f_][i] + (np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [0.041, 0.079, 0] + P["screen"]) @ P["R"][f_][i].T).astype(np.float32))

        def seen(p):
            ok = ((p > 3) & (p < [W - 4, H - 4])).all(1) & np.array([hides is None or cv2.pointPolygonTest(hides, tuple(map(float, q)), False) < 0 for q in p])
            q = p[ok].astype(int)
            return ok.mean(), im[q[:, 1], q[:, 0]].mean() if ok.any() else 0

        (n1, in1), (n2, in2) = seen(face), seen(above)
        if n1 > 0.25 and n2 > 0.5:
            told.append(in1 > 0.7 and in2 < 0.3)
    return None if not told else all(told)


both_ = [(np.linalg.norm(C[at_[i]] - of[i][1]), np.degrees(np.linalg.norm(turn_(R[at_[i]].T @ of[i][0])))) for i in of if i in at_]
more = []
if len(both_) >= 8:
    off_ = np.median(both_, 0)
    far_ = np.percentile(both_, 90, axis=0)
    turns_ = np.radians(far_[1]) if off_[1] <= 12 else None  # how it looks in the glass counts only where that has proved right
    print("reflected faces", len(glass), "against the direct view of the same moment:", len(both_), "off by cm, deg", np.round([100 * off_[0], off_[1]], 1), "nine in ten under", np.round(far_ * [100, 1], 1))
    if "try=1" in sys.argv:
        for gap in (0.6, 1.2, 2.4):
            e = []
            for i in of:
                if i not in at_:
                    continue
                k = np.abs(T["t"][I] - T["t"][i]) > gap / 2
                if (T["t"][I[k]] < T["t"][i]).sum() < 1 or (T["t"][I[k]] > T["t"][i]).sum() < 1:
                    continue
                g = (carried_over(i, I[k], R[k], C[k])[:2], of[i], from_glass(i, I[k], R[k], C[k], far_[0], turns_))
                e.append([[100 * np.linalg.norm(c - C[at_[i]]), np.degrees(np.linalg.norm(turn_(R[at_[i]].T @ r)))] for r, c in g])
            e = np.array(e)
            print("reflected, hidden for", gap, "s", len(e), *(f"| {nm}: cm {np.median(e[:, q, 0]):.1f} / {np.percentile(e[:, q, 0], 90):.1f}, deg {np.median(e[:, q, 1]):.0f} / {np.percentile(e[:, q, 1], 90):.0f}" for q, nm in enumerate(("carried over", "glass", "both"))))
    if off_[0] < 0.05:
        for i in sorted(set(of) - set(at_)):
            if I[0] < i < I[-1]:
                more.append((i, *from_glass(i, I, R, C, far_[0], turns_)))
        print("instants known only from the mirror", len(more), "at s", np.round([T["t"][q_[0]] for q_ in more], 1).tolist()[:30])
direct_only = I.copy()


def still(a):
    """Whether they stood in one place from one direct view to the next: told by both, unless one was placed by taking that for granted, or by faces in the glass between them"""
    if np.linalg.norm(C[a] - C[a - 1]) > 0.10:
        return False
    if not (P["stand"][I[a]] or P["stand"][I[a - 1]]):
        return True
    return sum(np.linalg.norm(of[k][1] - carried_over(k, I, R, C)[1]) < 0.06 for k in of if I[a - 1] < k < I[a] and not kept_out(k)) >= 5


def stays():
    """Moments at which nothing tells where the head is, but parts of the person are in the glass and they stand in one place before and after: they are
    drawn there still. Nothing is learned from these."""
    out = []
    if not len(P["mirror"]) or float(P["sure"]) < 0.05:
        return out
    for i in range(I[0] + 1, I[-1]):
        if i in at_ or kept_out(i):
            continue
        r, c, a = carried_over(i, I, R, C)
        if not still(a) or outlined(i, r, c) is False:
            continue
        for a_ in cams:
            im = cv2.imread(f"{w}/person/rough_{a_}{i:04d}.png", 0)
            if S[a_ + "_direct"][i] or S[a_ + "_apart"][i] or im is None or P["seen"][cams.index(a_), i] < 12:
                continue
            im = (im > 127).astype(np.uint8)
            hides = phone_at(cams.index(a_), i, 1.15)
            if hides is not None:  # the outline takes the phone in with them
                cv2.fillConvexPoly(im, hides.reshape(-1, 2).clip(-9000, 9000).astype(np.int32), 0)
            # and the outline must lie where their neck and chest would be, not just anywhere: a jacket before the glass is dark and large too
            j = cams.index(a_)
            K, m, d = Z[a_ + "_k"], P["mirror"][:3], P["mirror"][3]
            low, side = P["down"] / np.linalg.norm(P["down"]), np.cross(P["down"], P["mirror"][:3])
            side = side / np.linalg.norm(side)
            x = c + np.array([p_ * low + q_ * side for p_ in np.linspace(0.13, 0.36, 8) for q_ in np.linspace(-0.11, 0.11, 7)])
            y = (x @ (np.eye(3) - 2 * np.outer(m, m)) + 2 * d * m - P["C"][j][i]) @ P["R"][j][i]
            if (y[:, 2] < 0.05).any():
                continue
            at = (y[:, :2] / y[:, 2:] * P["focal"][j] * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(int)
            ok = ((at >= 0) & (at < [im.shape[1], im.shape[0]])).all(1)
            if hides is not None:
                ok &= np.array([cv2.pointPolygonTest(hides, tuple(map(float, q_)), False) < 0 for q_ in at])
            if im.mean() > 0.02 and ok.sum() >= 12 and im[at[ok, 1], at[ok, 0]].mean() > 0.7:
                out.append(i)
                break
    return out


there = stays()
for a_, b_ in zip(I[:-1], I[1:]):  # found there several times between two direct views from one and the same place: they did not come and go in between
    if sum(a_ < i < b_ for i in there) >= 5:
        there = sorted(set(there) | {i for i in range(a_ + 1, b_) if outlined(i, *carried_over(i, I, R, C)[:2]) is not False})
print("moments they are in the glass and stand where they stood", len(there), "at s", np.round([T["t"][i] for i in there], 1).tolist()[:40])
if more:
    o_ = np.argsort(np.r_[I, [q_[0] for q_ in more]])
    I, R, C = np.r_[I, [q_[0] for q_ in more]][o_], np.r_[R, [q_[1] for q_ in more]][o_], np.r_[C, [q_[2] for q_ in more]][o_]
print("head moves in the room m", np.ptp(C, axis=0).round(2))
for a, b in zip(I, I[1:]):
    if b - a > 3:
        print(
            "  unseen %.1f to %.1f s, head shifts by %.2f m, turns %.0f deg"
            % (
                T["t"][a],
                T["t"][b],
                np.linalg.norm(C[list(I).index(b)] - C[list(I).index(a)]),
                np.degrees(np.linalg.norm(cv2.Rodrigues(R[list(I).index(a)].T @ R[list(I).index(b)])[0])),
            )
        )
np.savez(
    w + "/headpose.npz",
    I=I,
    glass=np.isin(I, direct_only, invert=True),
    there=np.array(there, int),
    R=R,
    C=C,
    width=u,
    X=X,
    keys=np.array(list(pose)),
    Rc=np.array([p[0] for p in pose.values()]),
    Tc=np.array([p[1] for p in pose.values()]),
    use=h.USE,
    canon=h.C,
)
