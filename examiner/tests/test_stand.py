"""stand.py on a made-up body whose place is known. .venv-scene/bin/python test_stand.py"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scene"))
from stand import solve

rng = np.random.default_rng(0)
n, H, W = 60, 160, 90
K = np.array([[440.0, 0, 180], [0, 440, 320], [0, 0, 1]]) * [[2], [2], [1]]  # of the full picture; the maps are a quarter of it
pivot = np.array([0.0, 0.25, 0.0])
face = np.c_[rng.uniform(-0.06, 0.06, (120, 2)) + [0, -0.12], np.zeros(120)]
face[:, 2] = -np.sqrt(0.09**2 - face[:, 0] ** 2)
t = np.arange(n) / n
turn = np.c_[0.05 * np.sin(5 * t), 0.35 * np.sin(4 * t), 0.06 * np.cos(3 * t) - 0.06]
move = np.c_[0.05 * np.sin(3 * t), 0.02 * t, 0.04 * np.sin(6 * t)]
B = Ro.from_rotvec(turn).as_matrix()


def body(o, d):
    """Where rays meet the torso, an ellipsoid with a dent and a bump so that a turn shows: depth along the ray, by marching."""
    c, r = pivot, np.array([0.2, 0.32, 0.11])

    def f(x):
        u = (x - c) / r
        bump = 0.25 * np.exp(-(((x - c - [0.08, -0.08, -0.1]) / 0.05) ** 2).sum(-1)) - 0.2 * np.exp(-(((x - c - [-0.07, 0.06, -0.1]) / 0.06) ** 2).sum(-1))
        return np.linalg.norm(u, axis=-1) - 1 - bump

    s = np.full(d.shape[:-1], 0.05)
    for _ in range(120):
        s = s + 0.09 * np.clip(f(o + d * s[..., None]), -0.5, 0.5)
    return np.where((np.abs(f(o + d * s[..., None])) < 5e-3) & (s < 3), s, 0)


views, truth = [], []
for q in range(90):
    i, kind = int(rng.integers(n)), q % 2
    yaw = rng.uniform(-0.5, 0.5)
    C = np.array([np.sin(yaw), 0.05 + 0.1 * rng.normal(), -np.cos(yaw)]) * (0.55 if kind else 0.8)
    f = np.array([0, 0.15, 0]) - C
    f /= np.linalg.norm(f)
    x = np.cross([0, 1.0, 0], f)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(f, x), f])
    v, u = np.mgrid[0:H, 0:W]
    ray = np.stack([(8 * u + 4 - K[0, 2]) / K[0, 0], (8 * v + 4 - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    ray[..., 0], ray[..., 1] = ray[..., 0], ray[..., 1]
    world = ray @ R
    z = body((C - pivot - move[i]) @ B[i] + pivot, world @ B[i])
    P = C + world * z[..., None]
    nr = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-12
    nr *= -np.sign((nr * world).sum(-1, keepdims=True))
    m = (z > 0) & (np.roll(z, 1, 0) > 0) & (np.roll(z, -1, 0) > 0) & (np.roll(z, 1, 1) > 0) & (np.roll(z, -1, 1) > 0)
    a = float(np.exp(rng.normal(0, 0.12)))  # the learned depth is off by this factor
    learned = np.where(m, 1 / np.maximum(z, 1e-3) / a, 0) * np.exp(rng.normal(0, 0.004, z.shape))
    see = rng.random() < 0.8  # the face is hidden in every fifth picture
    fw = 1 / ((face - C) @ R.T)[:, 2] if see else np.zeros(0)
    fw0 = fw / a * np.exp(rng.normal(0, 0.01, len(fw)))
    g = m & (rng.random(m.shape) < 0.25)
    K8 = K.copy()
    K8[:2] /= 2  # the maps here are an eighth: tell the solver so by halving the lens
    views.append(dict(i=i, kind=kind, C=C, R=R, K=K8, D=learned.astype(np.float32), N=nr.astype(np.float32), ray=world[g], w=learned[g], nrm=nr[g], fw=fw, fw0=fw0, ab=(float(np.median(fw / fw0)) if see else 1.0, 0.0)))
    truth.append((a, see, P[g], i))

start = np.zeros((n, 3))
before = np.median([np.median(np.linalg.norm(v["C"] + v["ray"] / (v["ab"][0] * v["w"])[:, None] - p[2], axis=1)) for v, p in zip(views, truth) if not p[1]])
ab, t2, m2 = solve(views, n, pivot, start)
B2 = Ro.from_rotvec(t2).as_matrix()
off = {True: [], False: []}
for v, (a, see, P, i), c in zip(views, truth, ab):
    off[see].append(np.median(np.linalg.norm(v["C"] + v["ray"] / (c[0] * v["w"] + c[1])[:, None] - P, axis=1)))
used = np.unique([v["i"] for v in views])
rel = np.einsum("nij,kj->nik", B2, B2[used[0]])
rel0 = np.einsum("nij,kj->nik", B, B[used[0]])
turned = np.degrees([Ro.from_matrix(rel[i] @ rel0[i].T).magnitude() for i in used])
print(f"off with the face in sight {100 * np.median(off[True]):.2f} cm, with it hidden {100 * np.median(off[False]):.2f} cm (was {100 * before:.2f}); turn off by {np.median(turned):.1f} deg of {np.degrees(np.ptp(turn[:, 1])):.0f}")
assert np.median(off[True]) < 0.01 and np.median(off[False]) < 0.5 * before and np.median(turned) < 6
print("ok")
