"""Lenses known from earlier recordings: they put a room at its true depth, are dropped when they are not these cameras', and are learned only from
recordings that told them well. Runs in .venv-scene"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import calibrate as K
import projected

SIZE = (1920, 1080)
true = np.array([[1712, 948, 611, -0.278, 0.10], [1617, 1034, 573, -0.283, 0.108]])
rng = np.random.RandomState(1)
turn = lambda *deg: np.radians(deg)
place = lambda r, at: np.r_[r, -cv2.Rodrigues(r)[0] @ np.array(at)]
c = np.r_[place(turn(1, 2, 1.5), (-0.5, 0.1, 0)), true[0], place(turn(-0.4, 1.6, -1.6), (0.5, 0.1, 0)), true[1], 1800, K.W / 2, 570, 0, 0, 0]
# a wall 14 baselines away and somebody in front of it
P = np.stack(np.meshgrid(np.arange(60, K.W - 60, 30.0), np.arange(60, K.H - 60, 30.0)), -1).reshape(-1, 2)
z = np.where(np.linalg.norm((P - [900, 600]) / [260, 420], axis=1) < 1, 9 + 0.4 * np.sin(P[:, 0] / 90), 14 + P[:, 0] / 900)
U = K.model(c, np.c_[(P - c[23:25]) / c[22], 1 / z])[:, :2] + rng.normal(0, 0.12, (len(P), 2, 2))
seen = ((U > 5) & (U < np.array(SIZE) - 5)).all((1, 2))
M = {s: {i: (P[i], U[i, k]) for i in np.nonzero(seen)[0]} for k, s in enumerate(K.SIDES)}
quiet = lambda *a: None


def deep(lenses):
    G = K.finish(M, {s: SIZE for s in K.SIDES}, 1.0, quiet, lenses)
    return G["quality"]["depth_m"][1] / np.median(z[seen]), G["lenses"]


r, l = deep(true)
print("known lenses: depth %.2f of the true one" % r)
assert l["known"] and l["believable"] and abs(r - 1) < 0.1
r, l = deep(true * [1.03, 1, 1, 1, 1])
print("focused anew: depth %.2f" % r)
assert l["known"] and abs(r - 1) < 0.15
for name, wrong in (("left and right exchanged", true[::-1]), ("other lenses", true * [0.6, 1, 1, 1, 1])):
    l = deep(wrong)[1]
    print(name + ":", "kept" if l["known"] else "dropped")
    assert not l["known"]
assert K.believable(true, SIZE) and not K.believable(np.array([[1930, 703, 629, 0, 0], [1802, 1215, 574, 0, 0]]), SIZE)

with tempfile.TemporaryDirectory() as d:
    of = lambda name, size=(1920, 1080): projected.Lenses(f"{d}/bundles/{name}", {"cameras": {s: {"id": s, "name": "cam", "size": size, "turn": 0} for s in K.SIDES}})
    told = lambda own, shape="supports": {"lenses": {"own": own}, "signals": [{"name": "projected_pattern", "result": "supports"}, {"name": "one_shape", "result": shape}]}
    assert of("a").job() == {"lenses": None, "learn": True}
    of("a").learn(told(true.tolist()))
    of("b").learn(told((2 * true).tolist(), "contradicts"))
    of("c").learn(told(None))
    assert of("a").job()["lenses"] is None, "a recording must not vouch for itself"
    assert np.allclose(of("b").job()["lenses"], true) and of("b", (1080, 1920)).job()["lenses"] is None
    for i in range(30):
        of(f"n{i}").learn(told(true.tolist()))
    assert of("z").job()["learn"] is False and len(next(iter(json.load(open(d + "/lenses.json")).values()))) == 4 * projected.LEARN
    assert projected.Lenses(f"{d}/bundles/x", None).job()["lenses"] is None and projected.Lenses(f"{d}/bundles/x", {"cameras": []}).job()["lenses"] is None
print("LENSES OK")
