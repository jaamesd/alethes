"""bodyfit.py and skin.py on a made-up skeleton whose motion is known. .venv-scene/bin/python test_body.py"""
import os
import sys
import tempfile

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scene"))
from bodyfit import MAIN, before_it, chain, changed_hands, fit
from skin import Body

import torch

rng = np.random.default_rng(0)
n = 60
# a body at rest, y up, arms out: where each bone begins and which one it hangs on
at = {"root": (0, 0, 0), "head": (0, 0.62, 0)}
spine = ["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head"]
for k, b in enumerate(spine):
    at[b] = (0, 0.62 * k / 9, 0)
arm = ["clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist"]
for s, g in (("L", 1), ("R", -1)):
    for k, b in enumerate(arm):
        at[f"{b}.{s}"] = (g * (0.03 + 0.1 * k), 0.42, 0)
names = MAIN
parents = [-1] + [names.index(spine[k - 1]) for k in range(1, 10)]
for s in "LR":
    parents += [names.index("spine01")] + [names.index(f"{arm[k - 1]}.{s}") for k in range(1, 7)]
parents = np.array(parents)
rest = np.tile(np.eye(4), (len(names), 1, 1))
rest[:, :3, 3] = [at[b] for b in names]

t = np.arange(n) / 30
base = Ro.from_euler("yx", np.c_[0.4 * np.sin(2 * t), 0.1 * np.sin(3 * t)]).as_matrix()
G = np.repeat(base[:, None], len(names), 1)
for s, g in (("L", 1), ("R", -1)):
    up, low = Ro.from_euler("zy", np.c_[-g * (1.0 + 0.1 * np.sin(2 * t)), 0 * t]).as_matrix(), Ro.from_euler("yz", np.c_[-g * (1.7 + 0.2 * np.sin(3 * t + g)), 0 * t]).as_matrix()
    for b in arm[2:4]:
        G[:, names.index(f"{b}.{s}")] = base @ up
    for b in arm[4:]:
        G[:, names.index(f"{b}.{s}")] = base @ up @ low
root = np.c_[0.1 * np.sin(2 * t), 0 * t, 0.05 * np.cos(2 * t)]
true = chain(torch.tensor(G), torch.tensor(root), torch.tensor(rest), parents, 1.1).numpy()
hold = (np.arange(n) >= 30).astype(int)
wrist = names.index("wrist.R")
pr = Ro.from_euler("y", 0.5 * np.sin(t)[:, None]).as_matrix()
pc = true[:, wrist] - np.einsum("nij,j->ni", pr, [0.02, -0.06, 0.01])

K = np.array([[900.0, 0, 360], [0, 900, 640], [0, 0, 1]])
V, B = dict(R=[], C=[], K=[], i=[], mirror=[]), dict(q=[], conf=[], rot=[], j2d=[])
for i in range(n):
    for mirror, far in ((True, 1.1), (False, 0.35)):
        c = true[i, names.index("spine01" if mirror else "head")] + [0.1, 0.05, far]
        R = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # looks back along z, upright
        y = (true[i] - c) @ R.T
        uv = y[:, :2] / y[:, 2:] * 900 + [360, 640]
        noise = 0.12 if mirror else 0.5
        bad = 1.2 if rng.random() < 0.08 else 0.0  # some pictures are read quite wrongly
        rot = np.einsum("ij,bjk->bik", R, G[i]) @ Ro.from_rotvec(rng.normal(0, noise + bad, (len(names), 3))).as_matrix()
        for k, v in dict(R=R, C=c, K=K, i=i, mirror=mirror).items():
            V[k].append(v)
        for k, v in dict(q=len(B["q"]), conf=1.0, rot=rot, j2d=uv + rng.normal(0, 8, uv.shape)).items():
            B[k].append(v)
V, B = {k: np.array(v) for k, v in V.items()}, {k: np.array(v) for k, v in B.items()}
B.update(names=np.array(names), parents=parents, rest=rest)
V["t"] = np.arange(n) / 15
h = names.index("head")
headR = G[:, h] @ Ro.from_euler("x", 0.2).as_matrix()
headC = true[:, h] + np.einsum("nij,j->ni", headR, [0, 0.03, 0.06])
g2, a2, size, sides = fit(B, V, (headR, headC), (pr, pc, np.ones(n, bool)), hold, steps=600)
off = 100 * np.linalg.norm(a2 - true, axis=2)
arms = [k for k, b in enumerate(names) if b.split(".")[0] in arm[3:]]
print(f"joints off by cm: all {np.median(off):.2f}, arms {np.median(off[:, arms]):.2f}, nine in ten arms {np.percentile(off[:, arms], 90):.2f}; size {size:.3f} of 1.100; held by {sides}")
assert np.median(off[:, arms]) < 1.5 and np.percentile(off[:, arms], 90) < 4 and set(sides.values()) == {"R"}

# the same with the other model's arms read 9 cm off, and points of hands to put them right: the phone in the right hand, a fifth of the pictures wild
from bodyfit import holder, inside
from frame import edge_map

far = dict(B, j2d=B["j2d"].copy())
low = [k for k, b in enumerate(names) if b.split(".")[0] in ("lowerarm01", "lowerarm02", "wrist")]
far["j2d"][:, low] += [70, 60]
H = dict(q=[], kp=[], s=[])
palm = np.array([[0, 0, 0]] + [[0.02 * f - 0.05, -0.02 - 0.02 * k, 0.0] for f in range(5) for k in range(4)])  # 21 points, fixed in the hand
for q in np.flatnonzero(V["mirror"]):
    i, kp, sc = V["i"][q], np.zeros((133, 2)), np.zeros(133)
    look = lambda x: ((x - V["C"][q]) @ V["R"][q].T)[:, :2] / ((x - V["C"][q]) @ V["R"][q].T)[:, 2:] * 900 + [360, 640]
    for j, s in enumerate("LR"):
        w_ = names.index(f"wrist.{s}")
        turned = pr[i] if s == "R" else G[i, w_]  # the holding hand turns with the phone
        kp[91 + 21 * j : 112 + 21 * j] = look(true[i, w_] + palm @ turned.T)
        kp[[5 + j, 7 + j, 9 + j]] = look(true[i, [names.index(f"{b}.{s}") for b in ("upperarm01", "lowerarm01", "wrist")]])
    sc[:] = 4
    kp += rng.normal(0, 5, kp.shape) + (rng.normal(0, 200, (1, 2)) if rng.random() < 0.2 else 0)
    for k, v in dict(q=q, kp=kp, s=sc).items():
        H[k].append(v)
H = {k: np.array(v) for k, v in H.items()}
middle = np.array([-0.02, 0.06])
kept = holder(V, H, (pr, pc, np.ones(n, bool)), hold, 0, middle)
print("holds it, by the hands' points:", {s: f"{100 * k[1]:.1f} cm loose" for s, k in kept.items()})
errors = []
for h_ in (None, H):
    _, a3, _, held = fit(far, V, (headR, headC), (pr, pc, np.ones(n, bool)), hold, steps=600, hands=h_, middle=middle, say=lambda *x, **y: None)
    errors.append(np.median(100 * np.linalg.norm(a3 - true, axis=2)[:, low]))
print(f"lower arms off by cm: {errors[0]:.2f} without the hands' points, {errors[1]:.2f} with them; held by {held}")
assert min(kept, key=lambda s: kept[s][1]) == "R" and set(held.values()) == {"R"} and errors[1] < 2 and errors[1] < 0.5 * errors[0]

# the free arm read as held out in every picture, its wrist's distance measured in half of them
H0, L0 = dict(H, s=np.where(np.isin(np.arange(133), [5, 7, 9, *range(91, 112)]), 0, H["s"])), [k for k, b in enumerate(names) if b.split(".")[0] in arm[2:] and b.endswith(".L")]
out = dict(B, rot=B["rot"].copy(), j2d=B["j2d"].copy())
for q in np.flatnonzero(V["mirror"]):
    out["rot"][q][L0] = V["R"][q] @ Ro.from_euler("x", 0.9).as_matrix() @ V["R"][q].T @ out["rot"][q][L0]
wl = names.index("wrist.L")
deep = np.array([(k, 0, 2, ((true[V["i"][q], wl] - V["C"][q]) @ V["R"][q].T)[2] + rng.normal(0, 0.02), 0.06) for k, q in enumerate(H["q"]) if k % 2])
wrong = []
for d_ in (None, deep):
    _, a4, _, _ = fit(out, V, (headR, headC), (pr, pc, np.ones(n, bool)), hold, steps=600, hands=dict(H0, s=np.where(H0["s"] > 0, H0["s"], 2.6 * (np.arange(133) == 9))), middle=middle, deep=d_, say=lambda *x, **y: None)
    wrong.append(np.median(100 * np.abs(a4 - true)[:, wl, 2]))
print(f"free wrist's distance off by cm: {wrong[0]:.1f} as guessed, {wrong[1]:.1f} with learned depth")
assert wrong[1] < 4 and wrong[1] < 0.5 * wrong[0]

# a hand behind the phone, its fingers read as bent to the front of the screen: a picture from the front cannot tell, but it says that they are hidden
from bodyfit import FINGERS

def side_of(near, far, points=slice(None)):
    """before_it() of made-up votes on a hand's points, one row per picture, taken from either side of the phone"""
    shows = np.array([*near, *far], float)
    n, K = len(shows), np.array([[500.0, 0, 360], [0, 500, 640], [0, 0, 1]])
    z = np.r_[np.full(len(near), -1.0), np.ones(len(far))]
    views = dict(i=np.zeros(n, int), mirror=np.ones(n, bool), K=np.tile(K, (n, 1, 1)), C=np.c_[z * 0, z * 0, z], R=np.array([np.diag([1.0, k, k]) for k in -z]))
    votes = np.zeros((n, 133))
    votes[:, 91:112] = shows
    hands = dict(q=np.arange(n), kp=np.tile([360.0, 640], (n, 133, 1)), s=np.full((n, 133), 5.0), shows=votes)
    return before_it(views, hands, (np.eye(3)[None], np.zeros((1, 3)), np.array([True])), np.zeros(1, int), 0, 0, np.zeros(2), points)


vote = lambda rows, **at: [[at.get(f"p{k}", [0] * rows)[r] for k in range(21)] for r in range(rows)]
t, near = side_of(vote(5, p0=[1] * 5), vote(4, p0=[1] * 4, p1=[1] * 4))
assert near == -1 and t[0] == 1, "five pictures that agree on one point beat four that tell of two"
t, near = side_of(vote(11, p0=[-1] * 11), vote(5, p0=[1, 1, 1, -1, -1], p1=[1, 1, 1, -1, -1]))
assert near == -1 and t[0] == -1, "votes that are split settle nothing"
t, near = side_of(vote(5, p0=[1] * 5), vote(6, p4=[1] * 6, p8=[1] * 6), [0, 1, 2])
assert near == -1 and t[0] == 1, "points nobody asks for do not count"
print("ok  the side of the phone that settles more")


fingers = [f"{b}.{s}" for s in "LR" for b in FINGERS]
more, up_ = names + fingers, list(parents)
for b in fingers:
    f, k, s = int(b[6]), int(b[8]), b[-1]
    up_.append(more.index(f"finger{f}-{k - 1}.{s}" if k > 1 else f"wrist.{s}"))
rest2, G2 = np.tile(np.eye(4), (len(more), 1, 1)), np.repeat(base[:, None], len(more), 1)
rest2[: len(names)], G2[:, : len(names)] = rest, G
G2[:, wrist] = pr
for b in fingers:
    f, k = int(b[6]), int(b[8])
    j = more.index(b)
    rest2[j, :3, 3] = rest2[names.index(f"wrist.{b[-1]}"), :3, 3] + [0.02 * f - 0.09, 0.03 + 0.025 * k, 0]
    G2[:, j] = G2[:, names.index(f"wrist.{b[-1]}")]
true2 = chain(torch.tensor(G2), torch.tensor(root), torch.tensor(rest2), np.array(up_), 1.0).numpy()
pc2 = true2[:, wrist] - np.einsum("nij,j->ni", pr, [0.02, -0.06, -0.02])
B2, H2 = dict(q=[], conf=[], rot=[], j2d=[]), dict(q=[], kp=[], s=[], shows=[])
for q in range(len(V["i"])):
    i, R, C = V["i"][q], V["R"][q], V["C"][q]
    see = lambda x: ((x - C) @ R.T)[:, :2] / ((x - C) @ R.T)[:, 2:] * 900 + [360, 640]
    read = G2[i].copy()
    read[len(names) :] = read[len(names) :] @ Ro.from_euler("x", 0.6).as_matrix()
    for k, v in dict(q=q, conf=1.0, rot=np.einsum("ij,bjk->bik", R, read), j2d=see(true2[i]) + rng.normal(0, 4, (len(more), 2))).items():
        B2[k].append(v)
    if V["mirror"][q]:
        kp, sc = np.zeros((133, 2)), np.zeros(133)
        for j, s in enumerate("LR"):
            kp[[5 + j, 7 + j, 9 + j, 91 + 21 * j]] = see(true2[i, [names.index(f"{b}.{s}") for b in ("upperarm01", "lowerarm01", "wrist", "wrist")]])
            kp[[91 + 21 * j + k for k in FINGERS.values()]] = see(true2[i, [more.index(f"{b}.{s}") for b in FINGERS]])
            sc[[5 + j, 7 + j, 9 + j, 91 + 21 * j, *(91 + 21 * j + k for k in FINGERS.values())]] = 2.4  # seen, not clearly
        for k, v in dict(q=q, kp=kp + rng.normal(0, 3, kp.shape), s=sc, shows=-np.ones(133)).items():
            H2[k].append(v)
B2, H2 = {k: np.array(v) for k, v in B2.items()} | dict(names=np.array(more), parents=np.array(up_), rest=rest2), {k: np.array(v) for k, v in H2.items()}
_, a5, _, held2 = fit(B2, V, (headR, true2[:, h] + np.einsum("nij,j->ni", headR, [0, 0.03, 0.06])), (pr, pc2, np.ones(n, bool)), 0 * hold, steps=600, hands=H2, middle=middle, say=lambda *x, **y: None)
on_it = np.einsum("nji,nbj->nbi", pr, a5[:, [more.index(f"{b}.R") for b in FINGERS]] - pc2[:, None])
over = (np.abs(on_it[..., :2] - middle) < [0.0358, 0.0738]).all(2)
print(f"a hidden hand: {int(over.sum())} joints over the phone, {(on_it[..., 2][over] > 0).mean():.2f} of them before the screen, the worst tenth at {1000 * np.percentile(on_it[..., 2][over], 90):.0f} mm; held by {held2}")
assert over.sum() > 200 and held2 == {0: "R"} and np.percentile(on_it[..., 2][over], 90) < -0.012

# places on it: to rest and back again
skin = np.concatenate([rest[k, :3, 3] + rng.normal(0, 0.03, (60, 3)) for k in range(len(names))]) * size
turn = g2 @ rest[None, :, :3, :3].transpose(0, 1, 3, 2)
move = a2 - np.einsum("nbij,bj->nbi", turn, rest[:, :3, 3] * size)
own = np.repeat(np.arange(len(names)), 60)
with tempfile.TemporaryDirectory() as d:
    np.savez(d + "/body.npz", turn=turn, move=move, rest=skin, weights=np.c_[np.ones(len(own)), np.zeros(len(own))], bones=np.c_[own, own], faces=np.zeros((0, 3), int), names=np.array(names))
    b = Body(d + "/body.npz")
x, _ = b.at(20)
y, d_ = b.back(x, 20)
z, _ = b.forth(b.share(b.tree, y)[0], y, 20)
one = np.array([names[k].startswith(("wrist", "head", "lowerarm02")) for k in own])
print(f"to rest and back: {1000 * np.median(np.linalg.norm(z - x, axis=1)):.1f} mm; {1000 * np.median(np.linalg.norm(y - skin, axis=1)[one]):.1f} mm from where it was at rest")
assert np.median(np.linalg.norm(z - x, axis=1)) < 0.004 and np.median(np.linalg.norm(y - skin, axis=1)[one]) < 0.02
# a body of eight corners, and a point of no face in the middle of its front, nearer to what lies there than any corner
corner = np.array([[x, y, z] for x in (-1.0, 1) for y in (-1.0, 1) for z in (-1.0, 1)])
box = cKDTree(corner).query(corner)[1][ConvexHull(corner).simplices]
box = np.array([f if np.cross(corner[f[1]] - corner[f[0]], corner[f[2]] - corner[f[0]]) @ corner[f].mean(0) > 0 else f[::-1] for f in box])
with tempfile.TemporaryDirectory() as d:
    one_, none_ = np.eye(3)[None, None], np.zeros((1, 1, 3))
    np.savez(d + "/body.npz", turn=one_, move=none_, rest=np.r_[corner, [[0, -1.0, 0]]], weights=np.ones((9, 1)), bones=np.zeros((9, 1), int), faces=box, names=np.array(["spine01"]))
    n_, off = Body(d + "/body.npz").outward(np.array([[0.1, -1.1, 0.1], [0.9, 0.9, 0.9]]))
assert np.allclose(np.linalg.norm(n_, axis=1), 1) and n_[0, 1] < -0.3 and (n_[1] > 0.3).all() and off[0] > 1, "every place has a way out"
with tempfile.TemporaryDirectory() as d:  # an eye, a forearm and a brow, each a few points
    at_ = np.array([[0.03, -0.1, 0.5], [0.3, 0.0, 0.0], [0.0, -0.1, 0.6]])
    np.savez(d + "/body.npz", turn=np.tile(np.eye(3), (1, 3, 1, 1)), move=np.zeros((1, 3, 3)), rest=np.repeat(at_, 6, 0), weights=np.ones((18, 1)), bones=np.repeat([0, 1, 2], 6)[:, None], faces=np.zeros((0, 3), int), names=np.array(["eye.L", "lowerarm02.L", "head"]))
    assert Body(d + "/body.npz").worn(at_ + 0.01).tolist() == [True, True, False], "glasses and a watch are worn at the eyes and on the forearm"
# the phone goes from the left hand to the right half way, and is held by one hand in the other recording
rim = {k: v.copy() for k, v in H.items()}
rim["kp"][:, 112] = [715, 640]  # the wrist lies outside the picture, and is put on its rim
rim["kp"][::2, 129] = [-595, 600]
rim["s"][:, 112] = 0
rim["s"][::2, 129] = 0  # as inside() has it
edge = holder(V, rim, (pr, pc, np.ones(n, bool)), hold, 0, middle)
print({k: (np.round(100 * v[0][[0, 5, 9, 13, 17]], 1).tolist(), round(100 * v[1], 1), v[2]) for k, v in edge.items()}, np.round(100 * kept["R"][0][[0, 5, 9, 13, 17]], 1).tolist())
assert "R" in edge and np.isnan(edge["R"][0][0]).all() and np.linalg.norm(edge["R"][0][[5, 9, 13]] - kept["R"][0][[5, 9, 13]], axis=1).max() < 0.015, "points on the rim have no say in where the phone is held"
assert (changed_hands(hold, V, rim, (pr, pc, np.ones(n, bool)), middle) == changed_hands(hold, V, H, (pr, pc, np.ones(n, bool)), middle)).all(), "nor in which hand it is"
y_, x_ = np.mgrid[0:1280, 0:720]
film = (x_ - 360) ** 2 / 340**2 + (y_ - 640) ** 2 / 600**2 < 1  # what was filmed ends in a curve
at_ = np.stack([rng.uniform(-50, 770, (2, 133)), rng.uniform(-50, 1330, (2, 133))], 2)
told = inside(dict(kp=at_, s=np.full((2, 133), 4.0)), np.stack([edge_map(film)] * 2))["s"] > 0
far = lambda a, b: (at_[..., 0] - 360) ** 2 / a**2 + (at_[..., 1] - 640) ** 2 / b**2 < 1
assert not (told & ~far(335, 595)).any() and told[far(320, 580)].all(), "the rim is that of what was filmed, curved as it is"
assert (inside(dict(kp=at_, s=np.full((2, 133), 4.0)))["s"] > 0).sum() > told.sum(), "without its edge the picture's own counts"
print("ok  points on the rim")


def held(which):
    m = 40
    V_ = dict(R=np.repeat(np.diag([1.0, -1, -1])[None], m, 0), C=np.tile([0, 0, 1.0], (m, 1)), K=np.repeat(K[None], m, 0), i=np.arange(m), mirror=np.ones(m, bool), t=np.arange(m) / 15)
    kp, sc = np.zeros((m, 133, 2)), np.zeros((m, 133))
    for k in range(m):
        for side, a in enumerate((91, 112)):
            if which[k] == side or k % 7 == 0:  # now and then both are taken for the one that holds it
                x = np.random.default_rng(k).normal(0, 0.01, (21, 2)) + [0.02, 0.03]
                kp[k, a : a + 21], sc[k, a : a + 21] = x * [1, -1] * 900 + [360, 640], 4.0
    return V_, dict(q=np.arange(m), kp=kp, s=sc), (np.repeat(np.eye(3)[None], m, 0), np.zeros((m, 3)), np.ones(m, bool))
for which, want in ((np.r_[np.zeros(20, int), np.ones(20, int)], [19]), (np.zeros(40, int), []), (np.r_[np.zeros(12, int), np.ones(14, int), np.zeros(14, int)], [11, 25]), (np.r_[np.zeros(20, int), np.ones(2, int), np.zeros(18, int)], [])):
    V_, H_, ph = held(which)
    w_ = changed_hands(np.zeros(40, int), V_, H_, ph, np.zeros(2))
    print("ways of holding", w_.max() + 1, "changed at", np.flatnonzero(np.diff(w_)))
    got = np.flatnonzero(np.diff(w_)).tolist()
    assert len(got) == len(want) and all(abs(x - y) <= 1 for x, y in zip(got, want))
print("ok")
