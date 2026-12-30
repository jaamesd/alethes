"""The mirror's own proof: points filmed directly and in the glass. .venv-scene/bin/python test_bothways.py"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scene"))
from bothways import check

rng = np.random.default_rng(0)
K = np.array([[[880.0, 0, 360], [0, 880, 640], [0, 0, 1]]] * 2)
m, d = np.array([0.0, 0, 1]), -0.3
flip = lambda X: X - 2 * ((X @ m) - d)[:, None] * m


def scene(points=200, noise=0.7, wrong=None):
    """Camera 0 looks into the room, camera 1 the other way into the glass; `wrong` moves the reflections of the real mirror"""
    n = 40
    C = np.c_[rng.uniform(-0.2, 0.2, (n, 2)), rng.uniform(-0.1, 0.1, n)]
    R = np.array([[Ro.from_euler("xy", rng.uniform(-8, 8, 2), degrees=True).as_matrix() @ np.diag(q) for _ in range(n)] for q in ([1.0, 1, 1], [-1.0, 1, -1])])
    X = np.c_[rng.uniform(-1, 1, (points, 2)), rng.uniform(1.5, 3, points)]
    P = dict(mirror=np.r_[m, d], focal=np.ones(2), k1=np.zeros(2), R=R, C=np.stack([C, C]), do=[], vo=[])
    for j, key in ((0, "do"), (1, "vo")):
        for i in range(n):
            Y = X if j == 0 else (flip(X) if wrong is None else wrong(X))
            y = (Y - C[i]) @ R[j, i]
            uv = y[:, :2] / y[:, 2:] * 880 + [360, 640] + rng.normal(0, noise, (points, 2))
            ok = (y[:, 2] > 0.1) & (uv > 0).all(1) & (uv < [720, 1280]).all(1)
            P[key] += [(j, i, *uv[k], k) for k in np.flatnonzero(ok)]
        P[key] = np.array(P[key], float)
    return P


good = check(scene(), K)
print("a true mirror:", good)
assert good[0] >= 60 and good[1] >= 300 and good[2] < 2.5
# reflections of things that move, or of another room: no plane fits the half it was not found from
shift = rng.normal(0, 0.08, (200, 3))
bad = check(scene(wrong=lambda X: flip(X + shift)), K)
print("reflections that do not belong:", bad)
assert bad[2] >= 2.5
few = check(scene(points=15), K)
print("too few points:", few)
assert few[2] >= 2.5
print("ok")
