"""Whether hands cut by the picture's edge are left out, and skin no picture showed is filled from its own limb.   PYTHONPATH=.:scene .venv-scene/bin/python tests/test_healed.py"""
import os
import tempfile

import numpy as np

from scene.bodyfit import inside, visible
from scene.hands import clear
from scene.join import boxed, donors, healed, in_phone, of_face, on_head, places, posed
from scene.skin import Body

rng = np.random.default_rng(0)
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", what)


kp, sc = rng.uniform(300, 500, (133, 2)), np.full(133, 4.0)
kp[112:133, 0] = 719.0  # one hand put on the picture's rim
got = clear(kp, sc)
check("of a picture filmed directly only the whole hand stays", (got[91:112] > 0).all() and not got[112:].any() and not got[:91].any())
h = inside(dict(q=np.arange(1), kp=np.where(np.arange(133)[None, :, None] == 7, 0.0, kp[None]), s=sc[None]))
check("points on the rim say nothing", h["s"][0, 7] == 0 and not h["s"][0, 112:].any() and h["s"][0, 9] == 4)
check("an arm is seen where its points are", visible(h, 0)[0] == 1 and visible(dict(h, s=h["s"] * 0.2), 0)[0] == 0)


def tube(a, b, r, bone, m=60, k=40):
    """Skin of a limb from a to b: corners, faces with their outsides out, and the bone each corner is on"""
    a, b = np.array(a, float), np.array(b, float)
    z = (b - a) / np.linalg.norm(b - a)
    x = np.cross(z, [0, 1.0, 0] if abs(z[1]) < 0.9 else [1.0, 0, 0])
    x /= np.linalg.norm(x)
    t, u = np.meshgrid(np.linspace(0, 1, m), np.arange(k) * 2 * np.pi / k, indexing="ij")
    v = a + t[..., None] * (b - a) + r * (np.cos(u)[..., None] * x + np.sin(u)[..., None] * np.cross(z, x))
    n = np.arange(m * k).reshape(m, k)
    c = np.roll(n, -1, 1)
    f = np.concatenate([np.stack([n[:-1], c[:-1], c[1:]], -1).reshape(-1, 3), np.stack([n[:-1], c[1:], n[1:]], -1).reshape(-1, 3)])
    return v.reshape(-1, 3), f, np.full(m * k, bone)


names = ["spine03", "lowerarm01.L", "head"]
parts = [tube((0, -0.3, 0), (0, 0.2, 0), 0.13, 0), tube((0.17, 0, 0), (0.45, 0, 0), 0.04, 1), tube((0, 0.3, 0), (0, 0.5, 0), 0.08, 2)]
v, own = np.concatenate([p[0] for p in parts]), np.concatenate([p[2] for p in parts])
f = np.concatenate([p[1] + sum(len(q[0]) for q in parts[:k]) for k, p in enumerate(parts)])
with tempfile.TemporaryDirectory() as d:
    at = os.path.join(d, "body.npz")
    np.savez(at, turn=np.tile(np.eye(3), (2, 3, 1, 1)), move=np.zeros((2, 3, 3)), rest=v, weights=np.ones((len(v), 1)), bones=own[:, None], faces=f, names=np.array(names))
    B = Body(at)
seen = (v[:, 2] > 0.005) | (own == 0) & (v[:, 0] < 0)  # the arm from the front alone; the trunk but for its back on the arm's side
p = dict(low=[-1.0, -1, -1], high=[1.0, 1, 1])
rows = np.zeros((seen.sum(), 20), np.uint8)
rows[:, :6] = ((v[seen] + 1) / 2 * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
rows[:, 9], rows[:, 17] = 255, 3
rows[:, 14:17] = np.array([[200, 100, 40], [180, 140, 130], [90, 90, 90]])[own[seen]]
rim = (own[seen] == 1) & (v[seen][:, 2] < 0.012) & (rng.random(seen.sum()) < 0.5)
rows[rim, 14:17] = 230  # its outermost pieces have the wall's colour
new = healed(B, rows, p, 1.0)[0]
x = places(new, p)
arm = x[:, 0] > 0.15
near = np.linalg.norm(v[(own == 1) & ~seen][:, None] - x[arm][None], axis=2).min(1)
check("the arm's far side is closed", (near < 0.012).mean() > 0.97)
check("it lies on the skin", np.abs(np.linalg.norm(x[arm][:, 1:], axis=1) - 0.04).max() < 0.006)
check("nothing is put on what was filmed", (x[arm][:, 2] < 0.012).all())
check("the arm has the arm's colour, not the wall's or the shirt's", np.abs(new[arm, 14:17].astype(int) - [180, 140, 130]).max() < 12)
check("the trunk has the shirt's", np.abs(new[~arm & (x[:, 1] < 0.2), 14:17].astype(int) - [200, 100, 40]).max() < 12)
check("the head is let be", not (x[:, 1] > 0.28).any())
sleeve = (own[seen] == 1) & (v[seen][:, 0] < 0.28)  # and of the bare part next to it far more was filmed
rows[sleeve, 14:17], rows[sleeve & (rng.random(len(rows)) < 0.8), 9] = [200, 100, 40], 0
worn = healed(B, rows, p, 1.0)[0]
x = places(worn, p)
check("a sleeve goes round the arm", np.abs(worn[(x[:, 0] > 0.18) & (x[:, 0] < 0.26), 14:17].astype(int) - [200, 100, 40]).max() < 12 and np.abs(worn[x[:, 0] > 0.31, 14:17].astype(int) - [180, 140, 130]).max() < 12)
ends = (v[seen][:, 0] < 0.2) | (v[seen][:, 0] > 0.42)
hidden = rows.copy()
hidden[(own[seen] == 1) & ~ends, 9] = 0
x = places(healed(B, hidden, p, 1.0, reach=0.03)[0], p)
check("an arm filmed at both ends is whole", np.histogram(x[:, 0], np.arange(0.2, 0.42, 0.02))[0].min() > 20)
hidden[(own[seen] == 1) & (v[seen][:, 0] > 0.2), 9] = 0
x = places(healed(B, hidden, p, 1.0, reach=0.03)[0], p)
check("one filmed at the shoulder alone gets no more than its neighbourhood", (x[:, 0] > 0.17).any() and x[:, 0].max() < 0.24)
other = rows.copy()
other[own[seen] == 1, 9] = 255
other[:, 17] = np.where((own[seen] == 1) & ~ends, 3, 3 + 12)  # held the second way, the middle of the arm was not filmed
worn = healed(B, other, p, 1.0)[0]
x = places(worn, p)
mid = (x[:, 0] > 0.22) & (x[:, 0] < 0.4)
check("and so for each way the phone is held", ((worn[mid, 17] >> 2 & 3) == 3).all() and (worn[mid, 17] == 15).any() and not (worn[:, 17] >> 4).any())

from scipy.spatial import cKDTree

other[:, 17] = np.where((own[seen] == 1) & ~ends, 3, 3 + 12)
worn, whole = healed(B, other, p, 1.0)[0], v[(own == 1) & (v[:, 0] > 0.24) & (v[:, 0] < 0.38)]
second = np.r_[places(worn, p)[(worn[:, 17] >> 2 & 3) > 0], places(other, p)[(other[:, 17] >> 2 & 3) > 0]]
far = cKDTree(second).query(whole)[0]
check("held the second way there is skin all round the gap, also where it was filmed only the first way", (far < 0.012).mean() > 0.97)
apart = rows.copy()
apart[own[seen] == 1, 9] = 0
apart[(own[seen] == 1) & ends, 9] = 255
high = v[seen][:, 0] > 0.3
apart[:, 17] = np.where(own[seen] == 0, 15, np.where(high, 12, 3))  # one end filmed the first way, the other the second
got = healed(B, apart, p, 1.0, reach=0.03)[0]
x = places(got, p)
check("a gap whose ends were filmed in different holds is not bridged", not ((x[:, 0] > 0.27) & (x[:, 0] < 0.35)).any())
few = other.copy()
few[own[seen] == 1, 9] = 0
for side in (v[seen][:, 0] < 0.24, v[seen][:, 0] > 0.38):
    few[np.flatnonzero((own[seen] == 1) & side)[:50], 9] = 255
few[own[seen] != 1, 17] = 3
few[own[seen] == 1, 17] = 15  # the second way, the arm's two ends are all there is
got = healed(B, few, p, 1.0)[0]
x = places(got[(got[:, 17] >> 2 & 3) > 0], p)
check("a hold with few pieces is filled like any other", ((x[:, 0] > 0.26) & (x[:, 0] < 0.36)).sum() > 300)
lone = rows.copy()
lone[own[seen] == 1, 9] = 0
lone[np.flatnonzero(own[seen] == 1)[0], 9] = 255
check("a limb of which one piece was filmed ends nothing", len(healed(B, lone, p, 1.0)[0]) > 0)

rows[own[seen] == 1, 9] = 255
rows[own[seen] == 1, 17] = 1
check("it is there whenever its limb is", (healed(B, rows, p, 1.0)[0][arm, 17] == 1).all())
low, high = np.array(p["low"]) - 0.4, np.array(p["high"]) + 0.7
check("in a larger box the pieces are where they were", np.abs(places(boxed(rows, p, low, high), dict(low=low, high=high)) - places(rows, p)).max() < 1e-4)
seen_, way = np.full((1, 24), 20), (np.arange(24) >= 12).astype(int)
C_ = np.zeros((1, 24, 3))
C_[0, :12], C_[0, 12:] = v[own == 1].mean(0) - [0.006, 0.061, -0.004], [5, 5, 5]
Z = dict(seen=seen_, cams=np.array(["f"]), C=C_, R=np.tile(np.eye(3), (1, 24, 1, 1)))


class Still:  # a body that does not move
    tree = B.tree
    share = staticmethod(lambda tree, x: (np.zeros((len(x), 1)),))
    forth = staticmethod(lambda W, x, i: (x, None))


spot = v[own == 1].mean(0)
at = np.array([spot, [0.0, 0, 0], spot + [0, 0, 0.02], spot + [0, 0, 0.02]])
got = in_phone(Still, at, np.r_[at[:3], at[3:] - [[0, 0, 0.04]]], Z, way)
check("the phone takes the place of skin only as it is held that way", got[:3].tolist() == [[True, False, False, False], [False] * 4, [False] * 4])
check("and of skin that would come out behind it", got[3].tolist() == [True, False, False, False])
names = ["spine03", "neck01", "head", "eye.L"]
parts = [tube((0, -0.3, 0), (0, 0.2, 0), 0.13, 0), tube((0, 0.2, 0), (0, 0.3, 0), 0.05, 1), tube((0, 0.3, 0), (0, 0.5, 0), 0.09, 2), tube((-0.03, 0.42, 0.085), (0.03, 0.42, 0.085), 0.005, 3)]
v, own = np.concatenate([p[0] for p in parts]), np.concatenate([p[2] for p in parts])
f = np.concatenate([p[1] + sum(len(q[0]) for q in parts[:k]) for k, p in enumerate(parts)])
with tempfile.TemporaryDirectory() as d:
    at = os.path.join(d, "body.npz")
    np.savez(at, turn=np.tile(np.eye(3), (20, 4, 1, 1)), move=np.zeros((20, 4, 3)), rest=v, weights=np.ones((len(v), 1)), bones=own[:, None], faces=f, names=np.array(names))
    B = Body(at)
shirt = own == 0
rows = np.zeros((shirt.sum(), 20), np.uint8)
rows[:, :6] = ((v[shirt] + 1) / 2 * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
rows[:, 9], rows[:, 17], rows[:, 14:17] = 255, 3, [200, 100, 40]
filmed = ((own == 1) | (own == 2)) & (v[:, 2] > 0.03)  # from the front; the face itself 3 cm further back than the skeleton's
head = v[filmed] - [0, 0, 0.03] * (own[filmed] == 2)[:, None], np.where((own[filmed] == 1)[:, None], [180, 140, 130], [20, 20, 20]).astype(float)
got = healed(B, rows, p, 1.0, head=head)[0]
x = places(got, p)
check("nothing is put on the face", not ((x[:, 1] > 0.31) & (x[:, 1] < 0.46) & (x[:, 2] > 0.05)).any() and of_face(B, np.array([[0, 0.4, 0.09]])).all())
hair, neck = (x[:, 1] > 0.33) & (x[:, 2] < 0), (x[:, 1] > 0.24) & (x[:, 1] < 0.27)
check("the hair goes on behind, in its colour", hair.sum() > 300 and np.abs(got[hair, 14:17].astype(int) - 20).max() < 12)
check("the neck has the neck's colour, not the shirt's", neck.sum() > 50 and np.abs(got[neck, 14:17].astype(int) - [180, 140, 130]).max() < 12)
shapes, many = 3, 150
pa = np.zeros((many, 18 + 3 * shapes + 3 + 2), np.uint8)
there = rng.uniform(-0.4, 0.4, (many, 3))
pa[:, :6] = ((there + 1) / 2 * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
pa[:, 9], pa[:, 14:17], pa[:, 18 : 18 + 3 * shapes] = 255, 20, rng.integers(-60, 60, (many, 3 * shapes)).astype(np.int8).view(np.uint8)
pa[:, 17] = rng.choice([0, 0, 120], many)
turn_ = lambda deg: [float(np.cos(np.radians(deg / 2))), 0.0, float(np.sin(np.radians(deg / 2))), 0.0]
time = [k / 10 for k in range(20)]
old = dict(t=time, unit_m=1.0, shapes=shapes, room=dict(count=0, size=20), person=dict(count=many, size=pa.shape[1], reach=0.1, **p))
old |= dict(coef=rng.uniform(-0.3, 0.3, (20, shapes)).tolist(), qh=[turn_(0)] * 10 + [turn_(40)] * 10, th=[[0.1, 0, 0]] * 20, qt=[turn_(0)] * 20, tt=[[0.1, 0, 0.0]] * 20)
new_ = dict(unit_m=1.0, person_seen=[1] * 10 + [0] * 10, nodes=dict(times=time))
whose = rng.integers(0, many, len(got))
rows_, x = on_head(B, (old, pa.tobytes()), (new_, b""), np.ones(many, bool), got, p, whose)
old["person"] |= dict(low=(low := x.min(0)).tolist(), high=(high := x.max(0)).tolist())
rows_[:, :6] = ((x - low) / (high - low) * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
near = np.linalg.norm(posed(rows_, old, 4) - places(got, p), axis=1)
check("what is filled in on the head lies where the skeleton has it while the head is filmed", np.percentile(near, 90) < 0.03 and rows_.shape[1] == pa.shape[1])
one, solid = pa[whose], dict(old, person=dict(old["person"], **p))
free = one[:, 17] == 0
still = dict(old, coef=[[0.0] * shapes] * 20), dict(solid, coef=[[0.0] * shapes] * 20)
apart_ = [np.linalg.norm(posed(rows_, still[0], j) - posed(one, still[1], j), axis=1)[free] for j in (4, 15)]
check("and turns with the head where the skeleton does not", np.abs(apart_[0] - apart_[1]).max() < 1e-3)
skull = np.array([[0, 0.42, -0.08], [0, 0.22, -0.05]])  # the back of the skull, and the neck
close = np.array([[0, 0.40, -0.08], [0, 0.42, 0.08], [0, 0.22, 0.05]])
check("the skull goes with what turns with the head, though skin that goes with the trunk is nearer", donors(B, skull, np.array([-1, 2]), close, np.array([1.0, 0, 1])).tolist() == [1, 2])
assert not bad
