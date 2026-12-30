"""scene/carry.py. .venv-scene: test_carry.py"""
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scene.carry import carried

rng = np.random.default_rng(0)
I, R, C = np.arange(0, 40, 2), Ro.random(20, random_state=1).as_matrix(), rng.normal(size=(20, 3))
glass = np.isin(I, [10, 12, 30])
D, s = Ro.from_euler("xyz", [4, -3, 2], degrees=True).as_matrix(), np.array([0.01, -0.02, 0.015])
R2, C2 = R @ D, C + R @ s  # a later step finds the same head with its axes and middle a little elsewhere
i, r, c, g = carried(dict(I=I, R=R, C=C, glass=glass), I[~glass], R2[~glass], C2[~glass])
bad = 0
for ok, what in ((list(i) == list(I), "every instant is there, in order"), (np.allclose(r, R2) and np.allclose(c, C2), "those of the mirror move as the others did"), (list(g) == list(glass), "and are still known as such")):
    bad += not ok
    print("ok  " if ok else "FAIL", what)
i, r, c, g = carried(dict(I=I, R=R, C=C, glass=glass), I[I != 30], R2[I != 30], C2[I != 30])
ok = len(i) == 20 and g.sum() == 1 and g[list(i).index(30)]
bad += not ok
print("ok  " if ok else "FAIL", "where a later step did see the face itself, that counts")
i, r, c, g = carried(dict(I=I, R=R, C=C), I, R2, C2)
bad += not (len(i) == 20 and not g.any())
print("ok  " if len(i) == 20 and not g.any() else "FAIL", "a path from before the mirror was used is left alone")
print("CARRY", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
