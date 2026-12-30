"""scene/byface.py finds the mirror by the face filmed directly and in the glass.   .venv-scene/bin/python tests/test_byface.py"""
import numpy as np
from checks.head import check as h
from scene.byface import WIDE, agrees, few, pairs
from scipy.spatial.transform import Rotation as Ro

bad = 0


def check(what, ok, got=""):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", what, got)


rng = np.random.default_rng(0)
K, size, lens = np.array([[640.0, 0, 360], [0, 640, 640], [0, 0, 1]]), np.array([720, 1280]), np.array([-0.015, 0.0195, -0.008])
n, m, d = 24, np.array([0.05, 0.02, 1.0]), 0.17  # the mirror 17 cm behind the phone, a little askew
m = m / np.linalg.norm(m)
TURN = np.diag([-1.0, 1, -1])  # the back camera looks the other way


def filmed(X, R, C):
    y = (X - C) @ R
    return y[:, :2] / y[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2] + rng.normal(size=(len(X), 2)) * 0.5


def film(wide=WIDE, mirror=True):
    G, C = dict(f=[], b=[]), np.cumsum(rng.normal(size=(n, 3)) * 0.001, 0)
    M = dict(f=[], b=[])
    for i in range(n):
        R = Ro.from_rotvec(rng.normal(size=3) * 0.05).as_matrix() @ np.diag([-1.0, 1, -1])  # the front one looks at the person, on the far side from the mirror
        face = h.C @ Ro.from_rotvec([0.1, 0.2 * np.sin(i), 0]).as_matrix().T * wide @ np.diag([-1.0, 1, -1]).T + [0.02, 0.03, -0.32]
        image = face - 2 * (face @ m - d)[:, None] * m if mirror else np.roll(face, 1, 1) * 0.4 + [0.3, 0.1, 1.5]
        G["f"].append(R)
        G["b"].append(R @ TURN)
        M["f"].append(filmed(face, R, C[i]))
        M["b"].append(filmed(image, R @ TURN, C[i] + R @ lens))
    S = type("npz", (dict,), {"files": ["f_direct", "b_direct"]})(f_direct=np.ones(n, bool), b_direct=np.zeros(n, bool))
    Z = {c + k: v for c in "fb" for k, v in (("_marks", np.array(M[c])), ("_k", K), ("_size", size))}
    return Z, S, {c: np.array(G[c]) for c in "fb"}, C


Z, S, G, C = film()
I, half, gap = pairs(Z, S, G, ["f", "b"], lens)
there = float(np.median((C[I] + half) @ m))
check("the mirror stands half way between the face and its image", len(I) == n and abs(there - d) < 0.01, (len(I), round(there, 3)))
check("and the image is where that puts it", agrees(C[I], half, gap, m, d) < 0.05, round(agrees(C[I], half, gap, m, d), 3))
check("which a mirror put too near does not", agrees(C[I], half, gap, m, 0.065) > 0.12, round(agrees(C[I], half, gap, m, 0.065), 3))
k, at, sure = few(I, half, m)
check("a handful stands for all, and is taken for no better than it is", 0 < len(k) <= 8 and abs(np.median((C[k] + at) @ m) - d) < 0.015 and sure >= 0.02, (len(k), sure))
Z, S, G, C = film(wide=1.1 * WIDE)
I, half, gap = pairs(Z, S, G, ["f", "b"], lens)
check("a face a tenth wider than most is off by no more than told", abs(np.median((C[I] + half) @ m) - d) < 1.5 * few(I, half, m)[2])
check("one camera alone says nothing", len(pairs(Z, S, G, ["f"], lens)[0]) == 0 and len(few(*pairs(Z, S, G, ["f"], lens)[:2], m)[0]) == 0)
Z["b_marks"][:] = np.nan
check("nor does a mirror with no face in it", len(pairs(Z, S, G, ["f", "b"], lens)[0]) == 0)
print("BYFACE", "OK" if not bad else f"{bad} FAILED")
raise SystemExit(bad > 0)
