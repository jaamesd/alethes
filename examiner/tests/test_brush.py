"""The parts of scene/brush.py that need no GPU: what it hands over, and what it reads back. .venv-scene: test_brush.py"""

import os
import shutil
import struct
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scene"))
import brush

bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what)


def turned(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


rng = np.random.default_rng(0)
R = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(200)]
R = [r * np.sign(np.linalg.det(r)) for r in R] + [np.diag(d) for d in ([1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1])]
check(max(abs(turned(brush.wxyz(r)) - r).max() for r in R) < 1e-9, "turns survive as quaternions, half turns too")

at = os.path.join(HERE, "work", "test_brush")
shutil.rmtree(at, ignore_errors=True)
K = np.array([[500.0, 0, 160], [0, 510, 240], [0, 0, 1]])
im, use = rng.random((480, 320, 3)), np.zeros((480, 320), bool)
use[:100] = True
C = np.array([0.3, -0.2, 1.0])
brush.dataset(at, [dict(name="f0001", im=im, use=use, K=K, R=R[0], C=C)], np.c_[rng.normal(size=(5, 3)), rng.random((5, 3)) * 1.2])
line = open(at + "/sparse/0/images.txt").readline().split()
q, t = np.array(line[1:5], float), np.array(line[5:8], float)
X = np.array([0.5, 0.1, 3.0])
check(np.allclose(turned(q) @ X + t, R[0].T @ (X - C)), "a point lands in the camera's axes where the fit puts it")
m = cv2.imread(at + "/masks/f0001.png", 0)
check(m[:100].min() == 255 and m[100:].max() == 0, "only what was filmed of the room is shown to the trainer")
back = cv2.imread(at + "/images/f0001.png")[:, :, ::-1] / 255.0
check(abs(back - im).max() < 0.003, "colours in the right order")
rgb = np.array([l.split()[4:7] for l in open(at + "/sparse/0/points3D.txt").read().splitlines()], int)
check(rgb.min() >= 0 and rgb.max() <= 255, "colours of points stay in range")

names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"]
v = rng.normal(size=(4, 14)).astype("<f4")
v[1, 6], v[2, 0] = -9, np.nan  # one all but invisible, one broken
with open(at + "/a.ply", "wb") as f:
    f.write(("ply\nformat binary_little_endian 1.0\nelement vertex 4\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode() + v.tobytes())
g = brush.ply(at + "/a.ply")
check(len(g["means"]) == 2 and np.allclose(g["means"], v[[0, 3], :3]) and np.allclose(g["sh"][:, 0], v[[0, 3], 11:]), "pieces are read back by name; invisible and broken ones are dropped")
# a floor one metre below, filmed by four cameras looking down at a slant; the left half of it was tracked
v, u = np.mgrid[0:240, 0:160]
tip = np.array([[1.0, 0, 0], [0, np.cos(0.7), np.sin(0.7)], [0, -np.sin(0.7), np.cos(0.7)]])
looks = []
for x0 in (-0.1, -0.03, 0.04, 0.1):
    ray = np.stack([(2 * u + 1 - K[0, 2]) / K[0, 0], (2 * v + 1 - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ tip.T
    down = ray[..., 1] > 0.3
    looks.append(dict(im=im, use=np.ones((480, 320), bool), depth=np.where(down, 1 / np.where(down, ray[..., 1], 1), 0).astype(np.float32), K=K, R=tip, C=np.array([x0, 0, 0])))
known = np.c_[np.stack(np.meshgrid(np.arange(-2, 0, 0.03), 1.0, np.arange(0, 4, 0.03)), -1).reshape(-1, 3), np.zeros((67 * 134, 3))]
g = brush.glimpsed(looks, known)
check(len(g) > 100 and abs(g[:, 1] - 1).max() < 0.02 and g[:, 0].min() > 0.03, "a floor nobody tracked gets points to start from, on the floor and only where there were none")
check(len(brush.glimpsed(looks[:2], known)) == 0 and brush.glimpsed([], known).shape == (0, 6), "what fewer than three pictures measured is not trusted")
for f in looks:
    f["use"] = np.zeros((480, 320), bool)
check(len(brush.glimpsed(looks, known)) == 0, "nothing starts where the person was")

app, brush.APP = brush.APP, "/usr/bin/false"
try:
    brush.room(at, [dict(name="f0001", im=im, use=use, K=K, R=R[0], C=C)], np.zeros((3, 6)))
    check(False, "a trainer that fails is reported")
except RuntimeError:
    check(True, "a trainer that fails is reported")
brush.APP = app
shutil.rmtree(at, ignore_errors=True)
print("BRUSH", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
