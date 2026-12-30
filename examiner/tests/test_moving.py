"""Whether join.py moves a body's pieces as the viewer does. .venv-scene/bin/python tests/test_moving.py"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from scene.join import carried, moving, places

rng = np.random.default_rng(0)
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", what)


rest, low, high = rng.uniform(-0.5, 0.5, (30, 3)), np.full(3, -2.0), np.full(3, 2.0)
turn, move = Ro.from_rotvec([[0, 0, 0], [0, 0.6, 0]]), np.array([[0, 0, 0], [0.3, 0.1, 0]])
path = []
for R, m in zip(turn, move):
    q = np.tile(R.as_quat()[[3, 0, 1, 2]], (30, 1))
    path.append(np.c_[q * 32767, (R.apply(rest) + m - low) / (high - low) * 65534 - 32767])
s = dict(unit_m=0.5, body=dict(low=[-1.0] * 3, high=[1.0] * 3), nodes=dict(rest=rest.ravel().tolist(), reach=[0.2] * 30, times=[0.0, 0.1], low=low.tolist(), high=high.tolist(), hold=[0, 1]))
rows = np.zeros((500, 20), np.uint8)
rows[:, :6] = rng.integers(0, 65536, (500, 3)).astype("<u2").view(np.uint8).reshape(-1, 6)
rows[:, 17] = 3  # there in the first hold alone
data = np.array(path).round().astype("<i2").tobytes()
at, x = moving(rows, s, data), places(rows, s["body"])
y, q, there = at(0.1)
check("a body that turns as one goes as one", np.abs(y / 0.5 - turn[1].apply(x) - move[1]).max() < 1e-3 and np.abs(q - turn[1].as_quat()[[3, 0, 1, 2]]).max() < 1e-3 and there.max() == 0)
check("at its own moments as carried() has it", all(np.abs(at(t)[0] - carried(rows, s, data)(i)).max() < 1e-4 for i, t in enumerate((0.0, 0.1))))
y, q, there = at(0.05)
half = Ro.from_quat(q[:, [1, 2, 3, 0]]).magnitude()
check("half way between them it is turned half as far, and half there", np.abs(half - 0.3).max() < 1e-3 and np.allclose(there, 0.5))
check("before the first and after the last it stays", np.allclose(at(-1)[0], at(0.0)[0]) and np.allclose(at(9)[0], at(0.1)[0]))
assert not bad
