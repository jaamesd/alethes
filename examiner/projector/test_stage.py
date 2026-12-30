"""The scene for the page: planes, colours carried on, outlines and the way numbers are packed. .venv-scene/bin/python projector/test_stage.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage

bad = 0


def check(name, ok, said=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, said)


rng = np.random.default_rng(2)
# the same numbers are read back in tests/test_stage.mjs
check("numbers are packed as the page reads them", stage.Parts.steps(np.array([5, 3, 300, 0, 70000]), 3).ravel().tolist() == [10, 3, 82, 87, 224, 0, 0, 2, 2, 34, 0, 0, 0, 0, 2])
x, y = rng.uniform(0, 1280, 4000), rng.uniform(0, 700, 4000)
d = 0.03 * x - 0.01 * y + 200 + rng.normal(0, 0.1, 4000)
d[:1500] += rng.uniform(5, 90, 1500)  # things before the wall
check("the wall is found behind what stands before it", np.abs(stage.plane(x, y, d) - [0.03, -0.01, 200]).max() < 0.1)
im = np.dstack([np.linspace(50, 200, 320)[None].repeat(200, 0)] * 3).astype(np.float32)
hole = np.ones((200, 320), np.uint8)
hole[60:140, 100:180] = 0
out = stage.carried(np.where(hole[..., None], im, 0), hole)
check("colours are carried over a hole and left alone beside it", np.abs(out - im)[60:140, 100:180].max() < 25 and np.abs(out - im)[:, :90].max() < 2, round(float(np.abs(out - im)[60:140, 100:180].max()), 1))
# somebody 40 pixels of disparity before a wall; SAM 2's outline is 6 pixels too wide on one side and too narrow on the other
H, W = stage.H, stage.W
true = {"left": np.zeros((H, W), bool), "right": np.zeros((H, W), bool)}
true["left"][200:600, 700:900] = true["right"][200:600, 460:660] = True  # 240 apart
with tempfile.TemporaryDirectory() as work:
    for c in stage.SIDES:
        np.save(f"{work}/d_{c}.npy", (np.where(true[c], 240, 200)[None] * 64).astype(np.uint16))
        said = np.roll(true[c], 6, 1)
        np.save(f"{work}/who_{c}.npy", np.where(said[::2, ::2], 60, -60)[None].astype(np.int8))
    got = stage.cut((work, 0, {c: np.full((H, W), 200.0, np.float32) for c in stage.SIDES}, 1.0))
    off = {c: int((np.unpackbits(got[c]).reshape(H, W).astype(bool) != true[c]).sum()) for c in stage.SIDES}
    check("an outline is set right where the distance jumps", max(off.values()) < 60, off)
row = np.r_[np.full(20, 60.0), 60 + 1.5 * np.arange(1, 30), np.full(20, 103.5), np.full(20, 80.0)][None] + rng.normal(0, 0.05, (1, 89))
one = stage.holds(row, 0.4)[0]
check("a side seen at a slant is one surface, and an edge is an end", one[:67].all() and not one[68] and one[70:].all(), np.nonzero(~one)[0].tolist())
G = dict(R=np.eye(3).tolist(), dist=[-0.28, 0.1, 0, 0, 0], size=[1920, 1080])
pair = stage.Pair(dict(left=dict(G, K=[[1900, 0, 700], [0, 1900, 620], [0, 0, 1]], t=[0.125, 0, 0]), right=dict(G, K=[[1800, 0, 1200], [0, 1800, 570], [0, 0, 1]], t=[-0.125, 0, 0])))
X = np.array([[0.1, 0.05, z] for z in (0.6, 1.8, 50.0)])
at = {c: ((X - pair.back[c][1]) @ pair.back[c][0]) for c in stage.SIDES}
at = {c: v[:, :2] / v[:, 2:] * pair.f + pair.c[c] for c, v in at.items()}
check("a distance is its disparity and nothing else, however the pictures sit", np.abs(pair.fb / (at["left"] - at["right"])[:, 0] - X[:, 2]).max() < 1e-6 and np.abs(at["left"] - at["right"])[:, 1].max() < 1e-6)
print("STAGE", f"{bad} FAILED" if bad else "OK")
sys.exit(bad > 0)
