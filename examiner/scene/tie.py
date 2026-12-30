"""The phone's path in metres: pictures, reflections, gyro and accelerometer in one adjustment, with the mirror's plane and the lenses.

.venv-scene: tie.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, time, numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.sparse import lil_matrix, csr_matrix
from scene.byface import agrees, few, pairs

w = sys.argv[1]
Z = np.load(w + "/marks.npz")
P = np.load(w + "/path.npz")
T = np.load(w + "/times.npz")
n = len(T["t"])
cams = [str(c) for c in P["cams"]]
F = np.diag([-1.0, 1, 1])
t0 = time.time()
ang = lambda A: np.degrees(np.arccos(np.clip((np.trace(A, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
g = {c: Z[c + "_gyro"] for c in cams}


def mean(R):
    R = np.array(R)
    q = np.ones(len(R))
    for _ in range(15):
        m = Ro.from_matrix(R).mean(q).as_matrix()
        e = ang(m.T @ R)
        q = 1 / (1 + (e / max(0.5, 2 * np.median(e))) ** 2)
    return m, e


D = {(cams[k], int(i)): (R, t) for (k, i), R, t in zip(P["d_key"], P["d_R"], P["d_t"])}
V = {(cams[k], int(i)): (R, t) for (k, i), R, t in zip(P["v_key"], P["v_R"], P["v_t"])}
A, _ = mean([D[k][0].T @ g[k[0]][k[1]].T for k in D])
G = {c: A @ g[c] for c in cams}
good = {k for k in D if ang((D[k][0].T).T @ G[k[0]][k[1]]) < 3}
print("direct views that agree with the gyro", len(good), "of", len(D))
pts = P["pts"].copy()
size = 3.0
do = P["do"]
vo = P["vo"]
K = {c: Z[c + "_k"] for c in cams}
W = {c: Z[c + "_size"][0] for c in cams}
cnt = np.bincount(do[:, 4].astype(int), minlength=len(pts)) + 3 * (np.bincount(vo[:, 4].astype(int), minlength=len(pts)) if len(vo) else 0)
keep = np.argsort(-cnt)[:900]
keep = keep[cnt[keep] >= 4]
new = np.full(len(pts), -1)
new[keep] = np.arange(len(keep))
pts = pts[keep]
do[:, 4] = new[do[:, 4].astype(int)]
do = do[do[:, 4] >= 0]
if len(vo):
    vo = vo.copy()
    vo[:, 4] = new[vo[:, 4].astype(int)]
    vo = vo[vo[:, 4] >= 0]


def once(o):  # one keypoint may have matched the same point through many pictures
    _, q = np.unique(np.c_[o[:, :2], o[:, 4], o[:, 2:4].round()], axis=0, return_index=True)
    return o[q]


do = once(do)
vo = once(vo) if len(vo) else vo
print("points", len(pts), "observations", len(do), len(vo))
# the phone's own marks in the mirror: its screen's finder patterns in the front picture, its LED in the back one
use = next((a[6:] for a in sys.argv[2:] if a.startswith("codes=")), "11")  # codes=00 leaves both out, for comparison
cq, lq = np.zeros((0, 5)), np.zeros((0, 4))
if os.path.exists(w + "/codes.npz"):
    Q_ = np.load(w + "/codes.npz")
    if use[0] == "1" and "f" in cams:
        cq = Q_["marks"]
    if use[1] == "1" and "b" in cams and len(Q_["spots"]):
        lq = Q_["spots"]
        lq = lq[~np.load(w + "/side.npz")["b_direct"][lq[:, 0].astype(int)]]  # facing the person, a bright spot is a lamp
SCREEN = np.array([0.0112, 0.0655, 0.0])  # the screen's centre as the front camera sees it, metres
# the back lens from the front one, and how surely, in the front camera's axes; the LED shows which of the two back lenses it is
LENS, LENS_ = np.array([-0.02, 0, -0.008]), np.array([0.01, 0.01, 0.001])  # a phone is only so thick
LED, LED_ = np.zeros(3), np.array([0.025, 0.025, 0.004])  # the light from the back lens, likewise
if os.path.exists(w + "/codes.npz") and "lens=0" not in sys.argv and str(np.load(w + "/codes.npz").get("device", "")) == "iPhone17,3":
    LENS, LENS_ = np.array([-0.0150, 0.0195, -0.0080]), np.array([0.00001, 0.00001, 0.00001])  # held: left 0.2 mm, twenty thousand points of the wall pulled it 9 mm away
    LED, LED_ = np.array([-0.0177, -0.0116, -0.0020]), np.array([0.0003, 0.0003, 0.0005])  # where three recordings with codes to tell the distance have it; let free, it takes any distance
# start: mirror plane and phone positions
N = []
for (c, i), (R, t) in V.items():
    S = G[c][i] @ F @ R
    _, E = np.linalg.eigh((S + S.T) / 2)
    N.append(E[:, 0])
if len(cq):  # a screen of known size, seen in a mirror, says by itself how the mirror stands
    from shared import rigid

    for i in np.unique(cq[:, 0]).astype(int):
        q = cq[cq[:, 0] == i]
        if len(q) >= 5:
            for r_, t_, e_ in rigid.planar_poses(q[:, 3:5], q[:, 1:3], K["f"]):
                nn_, off_ = rigid.reflection_of(r_)
                if off_ < 5 and e_ < 3:
                    N.append(G["f"][i] @ nn_)
have = len(N) > 8
if not have:
    cq, lq = cq[:0], lq[:0]
tm = T["t"]
if have:
    N = np.array(N)
    m = N[0]
    for _ in range(20):
        N *= np.sign(N @ m)[:, None]
        a = np.degrees(np.arccos(np.clip(N @ m, -1, 1)))
        m = (N / (1 + (a / 2) ** 2)[:, None]).sum(0)
        m /= np.linalg.norm(m)
    bas = np.linalg.svd(m[None])[2][1:]
# what the accelerometer says between instants, in room axes, per unit of g
I = Z["imu"]
ti = I[:, 0]
aw = np.einsum("nij,nj->ni", A @ Z["imu_R"], I[:, 4:7])
ste = np.gradient(ti)
dV = np.zeros((n - 1, 3))
dP = np.zeros((n - 1, 3))
hs = np.diff(tm)
for i in range(n - 1):
    q = (ti >= tm[i]) & (ti < tm[i + 1])
    dV[i] = (aw[q] * ste[q, None]).sum(0)
    dP[i] = (aw[q] * (ste[q] * (tm[i + 1] - ti[q]))[:, None]).sum(0)
O = 12
np0, nd0, nv0 = len(pts), len(do), len(vo)


def slipped(off, ok, seen):
    """Pictures the wall's reconstruction has elsewhere, though the room places them well: a frame's ornament repeats, and they slid along it. off: metres"""
    known = ok & (seen >= 40)
    return known & (off > max(0.03, 4 * np.median(off[known]))) if known.sum() >= 10 else np.zeros(len(off), bool)


def before_the_wall():
    """What wallpath.py followed on the wall and in its mirror, as points and observations of this same solve; and the last answer to start from."""
    global pts, do, vo, from_wall, by_itself
    by_itself = 10**9
    q, old, last = np.load(w + "/wallpath.npz"), np.load(w + "/poses.npz"), np.load(w + "/tied.npz")
    if not have or not len(old["mirror"]) or len(last["x"]) != O * n + 3 * np0 + 26:
        raise SystemExit(print("nothing to add the wall to"))
    at, R_, C_, Y_, see = q["ids0"].astype(int), q["R0"], q["C0"], q["X0"], q["see0"]
    to = Ro.from_matrix(np.einsum("nij,nkj->nik", old["R"][at[:, 0], at[:, 1]], R_))
    mid = to[int(np.argmin([np.median((to * e.inv()).magnitude()) for e in to]))]
    ok = np.degrees((to * mid.inv()).magnitude()) < 6
    if ok.sum() < 15:
        open(w + "/wall.refused", "w").close()
        raise SystemExit(print("the wall's pictures are not turned as the room's are:", ok.sum(), "of", len(ok)))
    a, b, wt = mid.apply(C_), old["C"][at[:, 0], at[:, 1]], ok.astype(float)
    for _ in range(20):
        ma, mb = np.average(a, 0, wt), np.average(b, 0, wt)
        k = (wt[:, None] * (a - ma) * (b - mb)).sum() / (wt[:, None] * (a - ma) ** 2).sum()
        e = np.linalg.norm(k * (a - ma) + mb - b, axis=1)
        wt = ok / (1 + (e / max(0.005, 1.5 * np.median(e[ok]))) ** 2)
    slid = slipped(e, ok, old["seen"][at[:, 0], at[:, 1]])
    ok = ok & ~slid
    if ok.sum() < 15:
        open(w + "/wall.refused", "w").close()
        raise SystemExit(print("the wall's pictures lie elsewhere than the room's:", ok.sum(), "of", len(ok)))
    Y = k * (mid.apply(Y_) - ma) + mb
    m_, d_ = old["mirror"][:3], old["mirror"][3]
    side = np.sign(np.median(old["C"][at[ok, 0], at[ok, 1]] @ m_ - d_))
    high = side * (Y @ m_ - d_)
    fine = {tuple(e) for e in at[ok]}
    see = see[np.array([tuple(e) in fine for e in see[:, :2].astype(int)])]
    besides = np.zeros((0, 3))
    hide = next((e[5:] for e in sys.argv if e.startswith("hide=")), "")  # a stretch of the front camera's wall left out, to see whether it is found again
    if hide:
        a_, b_ = (float(e) for e in hide.split(","))
        see = see[~((see[:, 0] == cams.index("f")) & (T["t"][see[:, 1].astype(int)] > a_) & (T["t"][see[:, 1].astype(int)] < b_))]
    only = next((e[5:] for e in sys.argv if e.startswith("only=")), "")  # the wall by one camera alone, for comparison
    if only in cams:
        see = see[see[:, 0] == cams.index(only)]
    num = np.bincount(see[:, 2].astype(int), minlength=len(Y))
    pick = []
    for kind, most in ((high > -0.06, 300), (high < -0.25, 200)):  # on the wall or before it; well behind it, so reflected
        c_ = np.flatnonzero(kind & (num >= 5))
        pick.append(c_[np.argsort(-num[c_])[:most]])
    print("before the wall: pictures", int(ok.sum()), "of", len(ok), "scale %.4f" % k, "centres off cm", np.round(100 * np.percentile(e[ok], [50, 90]), 1), "slid along it", int(slid.sum()), "points on it", len(pick[0]), "in its mirror", len(pick[1]))
    if len(pick[0]) + len(pick[1]) < 30:
        open(w + "/wall.refused", "w").close()
        raise SystemExit(print("too little of the wall to go by"))
    new_ = np.full(len(Y), -1)
    new_[pick[0]], new_[pick[1]] = np0 + np.arange(len(pick[0])), np0 + len(pick[0]) + np.arange(len(pick[1]))
    see = np.c_[see[:, :2], see[:, 3:5] - 0.5, new_[see[:, 2].astype(int)]]
    on, seen_ = see[(see[:, 4] >= 0) & (see[:, 4] < np0 + len(pick[0]))], see[see[:, 4] >= np0 + len(pick[0])]
    seen_[:, 2] = np.array([W[c] for c in cams])[seen_[:, 0].astype(int)] - 1 - seen_[:, 2]
    if os.path.exists(w + "/wallmore.npz"):  # what wallmore.py matched since, by the same points
        extra = np.load(w + "/wallmore.npz")
        old_, new_o = extra["see"], extra["new"]
        old_[:, 4] += np0
        new_o[:, 4] += np0 + len(pick[0]) + len(pick[1])
        by_itself = len(on)
        on, besides = np.r_[on, old_, new_o], extra["X"]
    from_wall = len(pick[0])
    real = Y[pick[1]] - 2 * ((Y[pick[1]] @ m_) - d_)[:, None] * m_
    more = np.r_[Y[pick[0]], real, besides]
    pts, do, vo = np.r_[pts, more], np.r_[do, on], np.r_[vo, seen_] if len(vo) else seen_
    x_ = last["x"]
    return np.r_[x_[: O * n + 3 * np0], more.ravel(), x_[O * n + 3 * np0 :]], last["is_led"], last["px"]


WALL = "wall=1" in sys.argv
from_, led0, px0 = before_the_wall() if WALL else (None, None, None)
np_ = len(pts)
nx = O * n + 3 * np_ + 3 + 3 + 1 + 3 + 4 + 3 + 3 + 4 + 2  # per instant: position, velocity, small turn; points; offset; mirror tilt+distance; scale; accelerometer bias; lenses; the screen's centre and the LED, each from its camera; how long each camera takes to read a picture across and down
x0 = np.zeros(nx)
a0 = O * n + 3 * np_
ci, ii, pi = do[:, 0].astype(int), do[:, 1].astype(int), do[:, 4].astype(int)
cj, ij, pj = (vo[:, 0].astype(int), vo[:, 1].astype(int), vo[:, 4].astype(int)) if have and len(vo) else (np.zeros(0, int),) * 3
Gc = np.stack([G[c] for c in cams])
Kc = np.stack([K[c] for c in cams])
Wc = np.array([W[c] for c in cams])
isb = np.array([c == "b" for c in cams])
uvd = do[:, 2:4]
uvv = vo[:, 2:4].copy() if len(cj) else np.zeros((0, 2))
uvv[:, 0] = Wc[cj] - 1 - uvv[:, 0] if len(cj) else 0  # back to the picture as filmed


# a picture is read line by line while the phone turns: how fast it turned, about each camera's own axes
from scipy.spatial.transform import Slerp

turning = Slerp(Z["imu"][:, 0], Ro.from_matrix(Z["imu_R"]))
AX = {"f": np.diag([-1.0, -1, 1]), "b": np.diag([1.0, -1, -1])}
Wc3 = []
for c in cams:
    tc = T["t"] if c == "f" else T["tb"]
    a_, b_ = (turning(np.clip(tc + e, Z["imu"][0, 0], Z["imu"][-1, 0])).as_matrix() @ AX[c] for e in (-0.006, 0.006))
    Wc3.append(Ro.from_matrix(np.einsum("nji,njk->nik", a_, b_)).as_rotvec() / 0.012)
Wc3 = np.stack(Wc3)
Hc = np.array([Z[c + "_size"][1] for c in cams])
RS = "rs=0" not in sys.argv
# a lens zooms a little as it focuses: the pictures of the near wall have a focal length of their own
sides = np.load(w + "/side.npz")
# by about the focal length over the distance, 2.7 mm and 20 to 30 cm; not at all where the phone told and film.py has evened it
told_ = T["evened"] if "evened" in T.files else np.zeros(2, bool)
told_ = told_ | ("zoom=0" in sys.argv)
ZOOM, ZOOM_ = np.where(told_, 0.0, 0.009), np.where(told_, 0.0005, 0.006)
NEAR = np.stack([~sides[c + "_direct"].astype(bool) & ~(sides[c + "_apart"].astype(bool) if c + "_apart" in sides.files else False) for c in cams]).astype(float)
FOCAL_ = np.where(told_, 0.004, 0.03)[: len(cams)]  # where the phone told it, it is known better
LATER = (T["tb"] - T["t"]) * ("late=0" not in sys.argv) if "b" in cams else np.zeros(n)  # the back picture is not taken at the same moment as the front one


def read(x, c, uv):  # how long after the middle of the picture each place in it was read
    r = x[a0 + 20 : a0 + 24].reshape(2, 2)[c]
    return r[:, 0] * (uv[:, 0] / Wc[c] - 0.5) + r[:, 1] * (uv[:, 1] / Hc[c] - 0.5)


def unturned(v, y):
    """Each y as seen after the turn v: Ro.from_rotvec(v).inv().apply(y), without a matrix for each"""
    a = np.sqrt((v * v).sum(1))
    u = np.stack([v[:, 1] * y[:, 2] - v[:, 2] * y[:, 1], v[:, 2] * y[:, 0] - v[:, 0] * y[:, 2], v[:, 0] * y[:, 1] - v[:, 1] * y[:, 0]], 1)
    uu = np.stack([v[:, 1] * u[:, 2] - v[:, 2] * u[:, 1], v[:, 2] * u[:, 0] - v[:, 0] * u[:, 2], v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]], 1)
    return y - np.sinc(a / np.pi)[:, None] * u + (0.5 * np.sinc(a / (2 * np.pi)) ** 2)[:, None] * uu


def look(x, c, i, X, uv=None):
    s = x[: O * n].reshape(n, O)
    # one turn a picture, however many points were seen in it
    turns = np.stack([Gc[k] @ Ro.from_rotvec(s[:, 9:12] if isb[k] else s[:, 6:9]).as_matrix() for k in range(len(cams))])
    centres = np.stack([s[:, :3] + isb[k] * (Gc[0] @ x[a0 : a0 + 3] + s[:, 3:6] * LATER[:, None]) for k in range(len(cams))])
    d = X - centres[c, i]
    if uv is not None and RS:
        dt = read(x, c, uv)[:, None]
        y = unturned(Wc3[c, i] * dt, np.einsum("nji,nj->ni", turns[c, i], d - s[i, 3:6] * dt))
    else:
        y = np.einsum("nji,nj->ni", turns[c, i], d)
    z = np.where(abs(y[:, 2]) < 1e-3 * size, 1e-3 * size, y[:, 2])
    a = y[:, 0] / z
    b = y[:, 1] / z
    q = np.where(c == 0, x[a0 + 10] + NEAR[c, i] * x[a0 + 24], x[a0 + 11] + NEAR[c, i] * x[a0 + 25])
    k1 = np.where(c == 0, x[a0 + 12], x[a0 + 13])
    d_ = np.exp(q) * (1 + k1 * np.minimum(a * a + b * b, 2.0))
    return np.stack([a * d_ * Kc[c, 0, 0] + Kc[c, 0, 2], b * d_ * Kc[c, 1, 1] + Kc[c, 1, 2]], 1), y[:, 2]


def plane(x):
    q = m + bas.T @ x[a0 + 3 : a0 + 5]
    q = q / np.linalg.norm(q)
    return q, x[a0 + 5]


def flip(x, X):
    q, d = plane(x)
    return X - 2 * ((X @ q) - d)[:, None] * q


qi, li = cq[:, 0].astype(int), lq[:, 0].astype(int)
is_led = np.zeros(len(lq))  # which of the bright spots are the LED: none until the mirror's place is roughly known
jb = cams.index("b") if "b" in cams else 0


def marks(x):  # where the phone's own marks should appear, in the front and the back picture
    s = x[: O * n].reshape(n, O)
    out = []
    if len(cq):
        R = Gc[0, qi] @ Ro.from_rotvec(s[qi, 6:9]).as_matrix()
        dt = read(x, np.zeros(len(cq), int), cq[:, 1:3])[:, None] if RS else np.zeros((len(cq), 1))
        R = R @ Ro.from_rotvec(Wc3[0, qi] * dt).as_matrix()
        v = np.c_[-cq[:, 3] / 1000, -cq[:, 4] / 1000, np.zeros(len(cq))] + x[a0 + 14 : a0 + 17]
        out.append(look(x, np.zeros(len(cq), int), qi, flip(x, s[qi, :3] + s[qi, 3:6] * dt + np.einsum("nij,nj->ni", R, v)), cq[:, 1:3])[0] - cq[:, 1:3])
    if len(lq):
        R = Gc[jb, li] @ Ro.from_rotvec(s[li, 9:12]).as_matrix()
        dt = read(x, np.full(len(lq), jb), lq[:, 1:3])[:, None] if RS else np.zeros((len(lq), 1))
        R = R @ Ro.from_rotvec(Wc3[jb, li] * dt).as_matrix()
        c = s[li, :3] + s[li, 3:6] * (dt + LATER[li][:, None]) + np.einsum("nij,j->ni", Gc[0, li], x[a0 : a0 + 3])
        out.append(look(x, np.full(len(lq), jb), li, flip(x, c + R @ x[a0 + 17 : a0 + 20]), lq[:, 1:3])[0] - lq[:, 1:3])
    return out


by_face = pairs(Z, sides, G, cams, LENS) if have and "face=0" not in sys.argv else (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)))
hi, half, HALF_ = few(*by_face[:2], m if have else np.zeros(3))  # half way between the face and its image stands the mirror
IMAGE = 0.12  # how far off the face's image may lie, of the way between the two
SP = 0.001
LOOSE = next((float(a[6:]) for a in sys.argv if a.startswith("loose=")), 1.0)  # how much less a point of the wall counts than one of the room
less_d, less_v = np.where(np.arange(len(ci)) < nd0, 1.0, 1 / LOOSE)[:, None], np.where(np.arange(len(cj)) < nv0, 1.0, 1 / LOOSE)[:, None]
SV = 0.008  # of what the accelerometer's integrals may be off, in g*s^2 and g*s, over a tenth of a second


def res(x):
    s = x[: O * n].reshape(n, O)
    X = x[O * n : a0].reshape(-1, 3)
    r = [(look(x, ci, ii, X[pi], uvd)[0] - uvd) / 1.5 * less_d]
    if len(cj):
        r.append((look(x, cj, ij, flip(x, X[pj]), uvv)[0] - uvv) / 2.0 * less_v)
    r += [q * e for q, e in zip(marks(x), ([1.0] if len(cq) else []) + ([is_led[:, None] / 2.0] if len(lq) else []))]
    r = [4 * np.sign(q) * (np.sqrt(1 + np.abs(q) / 2) - 1) if 0 else q for q in r]
    k = -9.81
    ba = x[a0 + 7 : a0 + 10]
    r += [(s[1:, :3] - s[:-1, :3] - s[:-1, 3:6] * hs[:, None] - k * (dP - ba * hs[:, None] ** 2 / 2)) / SP, (s[1:, 3:6] - s[:-1, 3:6] - k * (dV - ba * hs[:, None])) / SV]
    r += [s[:, 6:9] / np.radians(0.15), s[:, 9:12] / np.radians([1.0, 1.0, 0.3])]
    e = np.concatenate(
        [q.ravel() for q in r]
        + [
            (x[a0 : a0 + 3] - LENS) / LENS_,
            X.ravel() / 30.0,
            ba / 0.03,
            x[a0 + 10 : a0 + 12] / FOCAL_,
            x[a0 + 12 : a0 + 14] / 0.05,
            [x[a0 + 6] / 0.01],
            (x[a0 + 14 : a0 + 17] - SCREEN) / [0.010, 0.006, 0.002],
            (x[a0 + 17 : a0 + 20] - LED) / LED_,
            x[a0 + 20 : a0 + 24] / 0.015,
            (x[a0 + 24 : a0 + 26] - ZOOM) / ZOOM_,
            ((s[hi, :3] + half) @ plane(x)[0] - x[a0 + 5]) / (HALF_ * max(1, len(hi)) ** 0.5) if len(hi) else [],
        ]
    )
    return e


# sparsity
nd, nv, nq, nl_ = len(ci), len(cj), len(cq), len(lq)
rowsN = 2 * nd + 2 * nv + 2 * nq + 2 * nl_ + 3 * (n - 1) * 2 + 6 * n + 3 + 3 * np_ + 3 + 4 + 1 + 6 + 4 + 2 + len(hi)
S = lil_matrix((rowsN, nx), dtype=np.int8)


def mark(r0, C_, I_, P_, mir):
    for a in range(len(I_)):
        for e in (0, 1):
            S.rows[r0 + 2 * a + e] = sorted(
                [O * I_[a] + q for q in ((0, 1, 2, 3, 4, 5, 9, 10, 11) if isb[C_[a]] else (0, 1, 2, 3, 4, 5, 6, 7, 8))]
                + [O * n + 3 * P_[a] + q for q in range(3)]
                + [a0, a0 + 1, a0 + 2]
                + [a0 + 10, a0 + 11, a0 + 12, a0 + 13]
                + [a0 + 20 + q for q in range(6)]
                + ([a0 + 3, a0 + 4, a0 + 5] if mir else [])
            )
            S.data[r0 + 2 * a + e] = [1] * len(S.rows[r0 + 2 * a + e])


mark(0, ci, ii, pi, False)
mark(2 * nd, cj, ij, pj, True)
r0 = 2 * nd + 2 * nv
lens = [a0 + q for q in (3, 4, 5, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25)]
for I_, L_ in ((qi, [6, 7, 8, a0 + 14, a0 + 15, a0 + 16]), (li, [6, 7, 8, 9, 10, 11, a0, a0 + 1, a0 + 2, a0 + 17, a0 + 18, a0 + 19])):
    for i in np.repeat(I_, 2):
        S.rows[r0] = sorted([O * i + q for q in (0, 1, 2, 3, 4, 5)] + [O * i + q if q < O else q for q in L_] + lens)
        S.data[r0] = [1] * len(S.rows[r0])
        r0 += 1
for i in range(n - 1):
    for q in range(3):
        for b, rr in ((0, r0 + 3 * i + q), (1, r0 + 3 * (n - 1) + 3 * i + q)):
            L = sorted([O * i + 3 + q, O * (i + 1) + 3 + q, a0 + 6, a0 + 7 + q] + ([O * i + q, O * (i + 1) + q] if b == 0 else []))
            S.rows[rr] = L
            S.data[rr] = [1] * len(L)
r0 += 6 * (n - 1)
for i in range(n):
    for q in range(3):
        S[r0 + 3 * i + q, O * i + 6 + q] = 1
        S[r0 + 3 * n + 3 * i + q, O * i + 9 + q] = 1
r0 += 6 * n
for q in range(3):
    S[r0 + q, a0 + q] = 1
r0 += 3
for q in range(3 * np_):
    S[r0 + q, O * n + q] = 1
r0 += 3 * np_
for q in range(3):
    S[r0 + q, a0 + 7 + q] = 1
for q in range(4):
    S[r0 + 3 + q, a0 + 10 + q] = 1
S[r0 + 7, a0 + 6] = 1
for q in range(12):
    S[r0 + 8 + q, a0 + 14 + q] = 1
for k, i in enumerate(hi):
    for q in (O * i, O * i + 1, O * i + 2, a0 + 3, a0 + 4, a0 + 5):
        S[r0 + 20 + k, q] = 1
from concurrent.futures import ThreadPoolExecutor

from scipy.optimize._numdiff import group_columns

S = S.tocsr()
S.sort_indices()
gr = group_columns(S)
ROW = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
BY = [np.flatnonzero(gr[S.indices] == g) for g in range(gr.max() + 1)]
AT_ONCE = ThreadPoolExecutor(6)
npx = 2 * nd + 2 * nv + 2 * nq + 2 * nl_


def slopes(x, e):
    """The derivative of res by differences: the unknowns of a group share no residual, and the groups are told at the same time"""
    h = np.finfo(float).eps ** 0.5 * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
    h = (x + h) - x
    values = np.empty(S.nnz)

    def group(g):
        k = BY[g]
        d = res(x + np.where(gr == g, h, 0.0)) - e
        values[k] = d[ROW[k]] / h[S.indices[k]]

    list(AT_ONCE.map(group, range(gr.max() + 1)))
    return csr_matrix((values, S.indices, S.indptr), shape=S.shape)


def stepped(H, b, more):
    """(H + more on its diagonal) \\ b. No residual holds two points, so each point is solved for by itself given the rest, and only the rest needs a full solve"""
    pts_, rest = slice(O * n, a0), np.r_[0 : O * n, a0:nx]
    Hrp = H[rest][:, pts_].tocsr()
    own = np.arange(O * n, a0).reshape(-1, 3)
    B = np.stack([np.stack([np.asarray(H[own[:, p], own[:, q]]).ravel() for q in range(3)], 1) for p in range(3)], 1)
    B[:, range(3), range(3)] += more[own]
    B = np.linalg.inv(B)
    k = np.arange(3 * len(own)).reshape(-1, 3)
    inv = csr_matrix((B.ravel(), (np.repeat(k, 3, 1).ravel(), np.tile(k, (1, 3)).ravel())), shape=(k.size, k.size))
    M = Hrp @ inv
    A = H[rest][:, rest].toarray() - M.toarray() @ Hrp.toarray().T  # half full: quicker whole
    A[np.diag_indices_from(A)] += more[rest]
    dx = np.empty(nx)
    dx[rest] = cho_solve(cho_factor(A, overwrite_a=True, check_finite=False), b[rest] - M @ b[pts_], check_finite=False)
    dx[pts_] = inv @ (b[pts_] - Hrp.T @ dx[rest])
    return dx


def solve(x, steps, verbose=""):
    lam = 1e-3
    for f in steps:

        def weigh(e):  # pixels: Geman-McClure, so a wrong match ends up counting for nothing; the rest: mild
            q = e[:npx].reshape(-1, 2)
            r2 = (q**2).sum(1)
            wt = 1 / (1 + r2 / f**2) ** 2
            W_ = np.ones(len(e))
            W_[:npx] = np.repeat(wt, 2)
            t = e[npx:]
            W_[npx:] = 1 / np.sqrt(1 + (t / 3) ** 2)
            return W_, (f**2 * r2 / (f**2 + r2)).sum() + (18 * (np.sqrt(1 + (t / 3) ** 2) - 1)).sum()

        e = res(x)
        W_, c = weigh(e)
        for it in range(12):
            J = slopes(x, e)
            JW = J.multiply(W_[:, None]).tocsr()
            H = (J.T @ JW).tocsr()
            b = -(JW.T @ e)
            dg = np.maximum(H.diagonal(), 1e-9)
            done = False
            for _ in range(6):
                try:
                    dx = stepped(H, b, lam * dg)
                except Exception:
                    lam *= 10
                    continue
                e2 = res(x + dx)
                w2, c2 = weigh(e2)
                if c2 < c:
                    gain = (c - c2) / c
                    x, e, W_, c = x + dx, e2, w2, c2
                    lam = max(lam / 5, 1e-8)
                    done = True
                    break
                lam *= 6
            if not done or gain < 1e-4:
                break
    return x, c


from scipy.linalg import cho_factor, cho_solve

# ---- linear start, in metres: rotations from the gyro, the accelerometer for scale, every ray through its point
from scipy.sparse import coo_matrix, vstack as spv
from scipy.sparse.linalg import splu


def start():
    nl = 6 * n + 3 * np_ + 1 + 3 + 3
    oC = lambda i: 6 * i
    oV = lambda i: 6 * i + 3
    oX = lambda p: 6 * n + 3 * p
    oD = 6 * n + 3 * np_
    oB = oD + 1
    oA = oD + 4

    def rays(c, i, uv):
        r = np.stack([(uv[:, 0] - Kc[c, 0, 2]) / Kc[c, 0, 0], (uv[:, 1] - Kc[c, 1, 2]) / Kc[c, 1, 1], np.ones(len(uv))], 1)
        r = np.einsum("nij,nj->ni", Gc[c, i], r)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    H = np.eye(3) - 2 * np.outer(m, m) if have else np.eye(3)
    c = np.r_[ci, cj]
    i = np.r_[ii, ij]
    p = np.r_[pi, pj]
    M = np.r_[np.zeros(len(ci)), np.ones(len(cj))].astype(bool)
    r = np.r_[rays(ci, ii, uvd), rays(cj, ij, uvv)] if len(cj) else rays(ci, ii, uvd)
    Q = np.eye(3) - r[:, :, None] * r[:, None, :]  # Q (Hx+2dm - C) = 0
    QX = np.where(M[:, None, None], Q @ H, Q)
    QD = np.where(M[:, None], 2 * np.einsum("nij,j->ni", Q, m), 0) if have else np.zeros((len(c), 3))
    isB = isb[c]
    QB = np.where(isB[:, None, None], -Q @ Gc[0, i], 0)
    N_ = len(c)
    dep = np.full(N_, 3.0)
    w8 = np.ones(N_)
    rr = 3 * np.arange(N_)[:, None, None] + np.arange(3)[None, :, None]
    co = lambda b: (b[:, None, None] + np.arange(3)[None, None, :])
    R_ = np.concatenate([np.broadcast_to(rr, (N_, 3, 3)).ravel()] * 3 + [(3 * np.arange(N_)[:, None] + np.arange(3)).ravel()])
    C_ = np.concatenate(
        [
            np.broadcast_to(co(6 * i), (N_, 3, 3)).ravel(),
            np.broadcast_to(co(6 * n + 3 * p), (N_, 3, 3)).ravel(),
            np.broadcast_to(co(np.full(N_, oB)), (N_, 3, 3)).ravel(),
            np.full(3 * N_, oD),
        ]
    )
    V_ = np.concatenate([-Q.ravel(), QX.ravel(), QB.ravel(), QD.ravel()])
    Ab = coo_matrix((V_, (R_, C_)), shape=(3 * N_, nl)).tocsr()
    a, b_, v_, y = [], [], [], []
    k = 0
    for q in range(n - 1):
        for e in range(3):
            for cc, vv in ((oC(q + 1) + e, 1), (oC(q) + e, -1), (oV(q) + e, -hs[q]), (oA + e, -9.81 * hs[q] ** 2 / 2)):
                a.append(k)
                b_.append(cc)
                v_.append(vv / SP)
            y.append(-9.81 * dP[q, e] / SP)
            k += 1
            for cc, vv in ((oV(q + 1) + e, 1), (oV(q) + e, -1), (oA + e, -9.81 * hs[q])):
                a.append(k)
                b_.append(cc)
                v_.append(vv / SV)
            y.append(-9.81 * dV[q, e] / SV)
            k += 1
    for e in range(3):
        a += [k, k + 1, k + 2]
        b_ += [oC(0) + e, oB + e, oA + e]
        v_ += [1 / 0.001, 1 / 0.01, 1 / 0.02]
        y += [0, 0, 0]
        k += 3
    for q in range(3 * np_):
        a.append(k)
        b_.append(6 * n + q)
        v_.append(1 / 30.0)
        y.append(0)
        k += 1
    a.append(k)
    b_.append(oD)
    v_.append(1 / 10.0)
    y.append(0)
    k += 1
    As = coo_matrix((v_, (a, b_)), shape=(k, nl)).tocsr()
    y = np.array(y)
    rH = np.where(M[:, None], r @ H, r)
    rd = np.where(M, 2 * (r @ m), 0) if have else np.zeros(N_)
    rB = np.where(isB[:, None], -np.einsum("ni,nij->nj", r, Gc[0, i]), 0)
    g3 = np.arange(3)
    ro = np.repeat(np.arange(N_), 3)
    Ad = coo_matrix(
        (
            np.concatenate([(-r).ravel(), rH.ravel(), rB.ravel(), rd]),
            (
                np.concatenate([ro, ro, ro, np.arange(N_)]),
                np.concatenate([(6 * i[:, None] + g3).ravel(), (6 * n + 3 * p[:, None] + g3).ravel(), np.tile(oB + g3, N_), np.full(N_, oD)]),
            ),
        ),
        shape=(N_, nl),
    ).tocsr()
    want = np.where(M, 4.0, 3.0)  # how far along its ray each point lies
    for it in range(4):
        sg = np.sqrt(w8) / (np.maximum(dep, 0.3) * 0.004)
        s3 = np.repeat(sg, 3)
        sd = np.full(N_, 1.0)
        AA = spv([Ab.multiply(s3[:, None]), As, Ad.multiply(sd[:, None])]).tocsr()
        z = splu((AA.T @ AA).tocsc()).solve(AA.T @ np.r_[np.zeros(3 * N_), y, want * sd])
        e = np.linalg.norm((Ab @ z).reshape(-1, 3), axis=1)
        Cc = z[: 6 * n].reshape(n, 6)[:, :3]
        X = z[6 * n : oD].reshape(-1, 3)
        XX = np.where(M[:, None], X[p] @ H + 2 * z[oD] * (m if have else np.zeros(3)), X[p])
        dv = ((XX - Cc[i]) * r).sum(1)
        dep = np.where(dv > 0.3, dv, 0.3)
        er = e / dep
        er = np.where(dv < 0.1, 1, er)
        [print("   it", it, "depth", np.percentile(dv, [5, 50, 95]).round(2), "mrad", np.round(1000 * np.median(er), 1)) if it in (0, 1, 3) else 0]
        f = max(0.006, 0.1 * 0.8**it)
        w8 = 1 / (1 + (er / f) ** 2) ** 2
    print(
        "linear start: ray error mrad",
        np.round(1000 * np.percentile(er, [50, 75, 90]), 1),
        "mirror ones",
        np.round(1000 * np.percentile(er[M], [50, 75]), 1) if M.any() else "",
        "travel m",
        np.ptp(Cc, axis=0).round(2),
        "offset cm",
        (100 * z[oB : oB + 3]).round(1),
        "depth m",
        np.percentile(dep, [5, 50, 95]).round(2),
        round(time.time() - t0),
        "s",
    )
    return z, Cc, X, z[oD], z[oB : oB + 3], z[oA : oA + 3]


z, Cc, X_, d_, b_, ba_ = start() if not WALL else (np.zeros(6 * n + 3 * np_ + 7), np.zeros((n, 3)), np.zeros((np_, 3)), 0.0, LENS, np.zeros(3))
x0[: O * n].reshape(n, O)[:, :3] = Cc
x0[: O * n].reshape(n, O)[:, 3:6] = z[: 6 * n].reshape(n, 6)[:, 3:6]
x0[O * n : a0] = X_.ravel()
x0[a0 : a0 + 3] = np.clip(b_, LENS - 2 * LENS_, LENS + 2 * LENS_)
x0[a0 + 7 : a0 + 10] = ba_
if have:
    x0[a0 + 5] = d_
x0[a0 + 14 : a0 + 17] = SCREEN
if len(cq) and not WALL:  # half way between the screen and its image stands the mirror
    D_ = []
    for i in np.unique(qi):
        q = cq[qi == i]
        for r_, t_, e_ in rigid.planar_poses(q[:, 3:5], q[:, 1:3], K["f"])[:1]:
            D_.append(m @ (Cc[i] + Gc[0, i] @ (SCREEN + t_ / 1000) / 2))
    print("mirror by the codes at m", np.round(np.percentile(D_, [10, 50, 90]), 3), "by the room", np.round(d_, 3))
    x0[a0 + 5] = np.median(D_)
if len(hi) and not WALL:
    by_ = float(np.median((Cc[hi] + half) @ m))
    print("mirror by the face at m", round(by_, 3), "give or take", round(HALF_, 3), "by the rest", round(float(x0[a0 + 5]), 3))
    if not len(cq):
        x0[a0 + 5] = by_
if WALL:
    x0, is_led[:] = from_, led0
x, cost = solve(x0, (40, 12))
if len(lq) and not WALL:  # the LED is at one place on the phone: the spots that agree on it are the LED
    st = x[: O * n].reshape(n, O)
    far = abs(st[li, :3] @ plane(x)[0] - x[a0 + 5])
    x[a0 + 17 : a0 + 20] = 0
    at = -marks(x)[-1] * (2 * far / (Kc[jb, 0, 0] * np.exp(x[a0 + 11])))[:, None]
    near_ = np.linalg.norm(at[:, None] - at[None], axis=2) < 0.003
    votes = np.array([len(np.unique(li[q])) for q in near_]) * (np.linalg.norm(at, axis=1) < 0.045)
    k = int(votes.argmax())
    if votes[k] >= 8:
        at0 = np.median(at[near_[k]], 0)
        x[a0 + 17 : a0 + 19] = at0
        is_led[np.linalg.norm(at - at0, axis=1) < 0.005] = 1
    print("LED in", int(votes[k]), "pictures of", len(np.unique(li)), "at mm", np.round(1000 * at[near_[k]].mean(0), 1), "within", np.round(1000 * at[near_[k]].std(0), 1))
x, cost = solve(x, (5, 2.5))
X = x[O * n : a0].reshape(-1, 3)
st = x[: O * n].reshape(n, O)
u = 1.0
ed = np.linalg.norm(look(x, ci, ii, X[pi], uvd)[0] - uvd, axis=1)
if WALL:
    ew = np.linalg.norm(look(x, cj[nv0:], ij[nv0:], flip(x, X[pj[nv0:]]), uvv[nv0:])[0] - uvv[nv0:], axis=1)
    print("wall px", np.round(np.percentile(ed[nd0:], [50, 90]), 2), {c: round(float(np.median(ed[nd0:][ci[nd0:] == j])), 2) for j, c in enumerate(cams) if (ci[nd0:] == j).any()}, "in its mirror px", np.round(np.percentile(ew, [50, 90]), 2) if len(ew) else "none", {c: round(float(np.median(ew[cj[nv0:] == j])), 2) for j, c in enumerate(cams) if (cj[nv0:] == j).any()})
    on_wall = np.zeros((len(cams), n), int)
    np.add.at(on_wall, (np.r_[ci[nd0:], cj[nv0:]], np.r_[ii[nd0:], ij[nv0:]]), 1)
    nw0 = np0 + from_wall
    onwall_ = (np.arange(len(pi)) >= nd0) & (np.arange(len(pi)) < nd0 + by_itself) & (pi < nw0)  # not what was matched to it later
    wallpts, wallsee = X[np0:nw0], np.c_[ci, ii, uvd, pi - np0][onwall_]
    # from here on only the room's own, as before
    ed, ci, ii, pi, uvd = ed[:nd0], ci[:nd0], ii[:nd0], pi[:nd0], uvd[:nd0]
    cj, ij, pj, uvv = cj[:nv0], ij[:nv0], pj[:nv0], uvv[:nv0]
print("read across and down in ms", {c: np.round(1000 * x[a0 + 20 + 2 * j : a0 + 22 + 2 * j], 1).tolist() for j, c in enumerate(cams)}, "fastest turn deg/s", np.round(np.degrees(np.linalg.norm(Wc3, axis=2).max())))
print("direct px", np.round(np.percentile(ed, [50, 90]), 2), {c: round(float(np.median(ed[ci == j])), 2) for j, c in enumerate(cams) if (ci == j).any()})
if have:
    q, dd = plane(x)
if len(cj):
    ev = np.linalg.norm(look(x, cj, ij, flip(x, X[pj]), uvv)[0] - uvv, axis=1)
    print(
        "mirror px",
        np.round(np.percentile(ev, [50, 90]), 2),
        {c: round(float(np.median(ev[cj == j])), 2) for j, c in enumerate(cams) if (cj == j).any()},
        "phone to mirror m",
        np.round(np.percentile(abs(st[:, :3] @ q - dd) / u, [5, 50, 95]), 2),
    )
qe = marks(x)
fit_px = {}
for nm, e_ in zip((["codes"] if len(cq) else []) + (["LED"] if len(lq) else []), qe):
    fit_px[nm] = np.linalg.norm(e_, axis=1)[is_led > 0 if nm == "LED" else slice(None)]
    if not len(fit_px[nm]):
        continue
    print(nm, "px", np.round(np.percentile(fit_px[nm], [50, 90]), 2), "of", len(fit_px[nm]), "from the camera mm", np.round(1000 * x[a0 + (14 if nm == "codes" else 17) :][:3], 1))
each = np.full((len(cams), n), np.nan)  # how well the room fits in every picture
_r = [(ci, ii, ed)] + ([(cj, ij, ev)] if len(cj) else [])
for _j in range(len(cams)):
    for _i in range(n):
        _e = np.concatenate([e_[(c_ == _j) & (i_ == _i)] for c_, i_, e_ in _r])
        each[_j, _i] = np.median(_e) if len(_e) >= 8 else np.nan
px_ = np.array([np.median(ed), np.median(ev) if len(cj) else 0.0, np.median(fit_px["codes"]) if len(fit_px.get("codes", [])) else 0.0])
if WALL:
    print("room, reflections, codes px", px0.round(2), "->", px_.round(2))
    told = [True, True, len(cq) >= 40 and len(np.unique(qi)) >= 6]  # a code or two, blurred, do not outweigh all the rest
    if ((px_ > np.maximum(1.3 * px0, px0 + 1.0)) & told).any():
        open(w + "/wall.refused", "w").close()
        raise SystemExit(print("the wall does not go with the rest: left out"))
    was_ = np.load(w + "/poses.npz")  # as it was without the wall
    f_ = was_["C"][0][by_face[0]] if len(hi) else None
    if len(hi) and agrees(st[by_face[0], :3], *by_face[1:], q, dd) > max(IMAGE, 2 * agrees(f_, *by_face[1:], was_["mirror"][:3], was_["mirror"][3])):
        open(w + "/wall.refused", "w").close()
        raise SystemExit(print("the wall puts the face's image where it is not: left out"))
    X = X[:np0]
else:
    np.savez(w + "/tied.npz", x=x, is_led=is_led, px=px_)
down = np.mean([Gc[0, i] @ Z["f_down"][i] for i in range(n)], 0)
down /= np.linalg.norm(down)
print(
    "scale %.3f" % (1 + x[a0 + 6]),
    "accelerometer bias mg",
    np.round(1000 * x[a0 + 7 : a0 + 10], 1),
    "focal x",
    np.round(np.exp(x[a0 + 10 : a0 + 12]), 4),
    "and before the wall",
    np.round(np.exp(x[a0 + 24 : a0 + 26]), 4),
    "k1",
    np.round(x[a0 + 12 : a0 + 14], 4),
    "lens offset cm",
    np.round(x[a0 : a0 + 3] / u * 100, 1),
    "turn correction deg",
    np.round(np.degrees(np.percentile(np.linalg.norm(st[:, 6:9], axis=1), [50, 90])), 2),
    np.round(np.degrees(np.percentile(np.linalg.norm(st[:, 9:12], axis=1), [50, 90])), 2),
    "accelerometer misfit mm",
    np.round(1000 * np.median(np.linalg.norm(st[1:, :3] - st[:-1, :3] - st[:-1, 3:6] * hs[:, None] + 9.81 * dP, axis=1)), 1),
    "travel m",
    np.round(np.ptp(st[:, :3], axis=0) / u, 2),
    "cost %.0f" % cost,
    round(time.time() - t0),
    "s",
)
if have:
    print("mirror tilt from vertical %.2f deg" % (90 - np.degrees(np.arccos(abs(q @ down)))))
R = np.stack([Gc[j] @ Ro.from_rotvec(st[:, 9:12] if c == "b" else st[:, 6:9]).as_matrix() for j, c in enumerate(cams)], 0)
Cn = np.stack([st[:, :3] + (np.einsum("nij,j->ni", Gc[0], x[a0 : a0 + 3]) + st[:, 3:6] * LATER[:, None] if c == "b" else 0) for c in cams], 0)
seen = np.zeros((len(cams), n), int)
np.add.at(seen, (ci, ii), 1)
np.add.at(seen, (cj, ij), 1)
assert do[:nd0, 4].max() < len(X) and (not len(pj) or pj.max() < len(X))  # what follows looks these points up
np.savez(
    w + "/poses.npz",
    R=R,
    C=Cn,
    pts=X,
    down=down,
    per_m=u,
    mirror=np.r_[q, dd] if have else [],
    joint=WALL,
    on_wall=on_wall if WALL else [],
    wallpts=wallpts if WALL else [],
    px=px_,
    each=each,
    wallsee=wallsee if WALL else [],
    seen=seen,
    A=A,
    do=do[:nd0],
    vo=np.c_[cj, ij, uvv, pj],
    cams=cams,
    focal=np.exp(x[a0 + 10 : a0 + 12]),
    zoom=np.exp(x[a0 + 24 : a0 + 26]),
    k1=x[a0 + 12 : a0 + 14],
    screen=x[a0 + 14 : a0 + 17],
    read=x[a0 + 20 : a0 + 24].reshape(2, 2),
    led=x[a0 + 17 : a0 + 20] if is_led.any() else [],
    codes=[len(cq), np.median(fit_px["codes"]) if len(cq) else 99.0],
)
# tracks on the mirror side: seen directly, or in the glass?
mt = P["mt"]
sure = 0.0  # the share of things followed on the mirror's side that agree with where the mirror was put
if len(mt) and have:
    from collections import defaultdict

    L = defaultdict(list)
    for c, i, a, b, j in mt:
        L[int(j)].append((int(c), int(i), Wc[int(c)] - 1 - a, b))
    out = []

    def ray(c, a, b):
        q_ = np.array([(a - Kc[c, 0, 2]) / Kc[c, 0, 0], (b - Kc[c, 1, 2]) / Kc[c, 1, 1]]) / np.exp(x[a0 + 10 + c] + x[a0 + 24 + c])
        p_ = q_.copy()
        for _ in range(6):
            p_ = q_ / (1 + x[a0 + 12 + c] * (p_ @ p_))
        return np.r_[p_, 1]

    def tri(obs, mir):
        M = []
        Y = []
        for c, i, a, b in obs:
            r = R[c, i] @ ray(c, a, b)
            o = Cn[c, i]
            if mir:
                r = r - 2 * (r @ q) * q
                o = o - 2 * (o @ q - dd) * q
            r /= np.linalg.norm(r)
            Q = np.eye(3) - np.outer(r, r)
            M.append(Q)
            Y.append(Q @ o)
        X_ = np.linalg.lstsq(sum(M), sum(Y), rcond=None)[0]
        c_, i_ = np.array([(o[0], o[1]) for o in obs]).T
        XX = np.repeat(X_[None], len(obs), 0)
        p_, z_ = look(x, c_, i_, flip(x, XX) if mir else XX)
        return X_, np.median(np.linalg.norm(p_ - np.array([o[2:] for o in obs]), axis=1)), (z_ > 0).all()

    for j, obs in L.items():
        a = tri(obs, False)
        if a[1] >= 4 and len(obs) >= 6:  # one bad link in a chain of matches spoils the whole: keep the part that agrees
            c_, i_ = np.array([(o[0], o[1]) for o in obs]).T
            e_ = np.linalg.norm(look(x, c_, i_, np.repeat(a[0][None], len(obs), 0))[0] - np.array([o[2:] for o in obs]), axis=1)
            obs = [o for o, q_ in zip(obs, e_) if q_ <= np.median(e_)]
            a = tri(obs, False)
        Cs = np.array([Cn[o[0], o[1]] for o in obs])
        v_ = a[0] - Cs
        v_ /= np.linalg.norm(v_, axis=1, keepdims=True)
        par_ = np.degrees(np.arccos(np.clip((v_ @ v_.T).min(), -1, 1)))
        out.append((*a[0], a[1] if a[2] else 99, par_, len(obs), obs[0][0]))
    o = np.array(out)
    side = np.sign(np.median(st[:, :3] @ q - dd))
    fit_ = (o[:, 3] < 3) & (o[:, 4] > 2)
    h_ = 100 * side * (o[:, :3] @ q - dd)
    di = fit_ & (h_ > -3)
    mi = fit_ & (h_ < -15)
    sure = float(di.mean()) if di.sum() >= 300 else 0.0
    print("mirror-side tracks", len(o), "that fit", fit_.sum(), "on or before the mirror plane", di.sum(), "behind it (reflections)", mi.sum())
    print(
        "  heights before the plane, cm",
        np.round(np.percentile(h_[fit_], [2, 10, 25, 50, 75, 90, 98]), 1) if fit_.any() else "none",  # a phone held still sees none of them from two sides
        "direct ones by camera",
        np.bincount(o[di, 6].astype(int), minlength=2),
    )
    np.savez(w + "/wall.npz", o=o, direct=di, glass=mi, h=h_)
q_ = dict(np.load(w + "/poses.npz"))
if have:
    # a mirror that fills the picture leaves little wall to follow beside it: room points filmed both ways, or the phone's own codes, say as much
    sys.path.insert(1, os.path.join(sys.path[0], "scene"))
    from bothways import check

    both = check(q_, Kc)
    print("room points filmed both ways %d, %d looks in the glass, the half left out missed by %.1f px" % both)
    if both[0] >= 60 and both[1] >= 300 and both[2] < 2.5:
        sure = max(sure, 0.5)
    I_, h_, g_ = by_face
    if len(I_):
        off_ = agrees(st[I_, :3], h_, g_, q, dd)
        print("the face seen both ways in", len(I_), "pictures, its image off by a share of", round(off_, 3))
        if len(I_) >= 15 and off_ < IMAGE:
            sure = max(sure, 0.5)
q_["sure"] = sure
np.savez(w + "/poses.npz", **q_)
print("mirror confirmed by %.3f of what was followed on its side" % sure)
