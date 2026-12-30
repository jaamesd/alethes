"""A made-up wall with an ornate frame that repeats and a mirror in it, filmed by a phone whose place is wrong for a while: is it found again?

.venv-scene: test_wallmore.py
"""

import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scene"))
import wallmore

r = np.random.RandomState(3)
w = os.path.join(HERE, "work", "test_wallmore")
shutil.rmtree(w, ignore_errors=True)
os.makedirs(w + "/images")
os.makedirs(w + "/person")

GR = 0.0005  # metres to a pixel of the made-up wall, which reaches 0.4 m from its middle
N = 1600
soft = lambda s, k: cv2.GaussianBlur(r.rand(N, N).astype(np.float32), (0, 0), k) * s
wall = 150 + soft(500, 6) - 250
wall += soft(300, 40) - 150
piece = cv2.GaussianBlur(r.rand(90, 90).astype(np.float32), (0, 0), 2.5)
piece = (piece - piece.mean()) / piece.std() * 45 + 90
frame = np.tile(piece, (N // 90 + 1, N // 90 + 1))[:N, :N] + soft(500, 3) - 250  # the same piece over and over, with a little of its own
room = cv2.resize(cv2.GaussianBlur(r.rand(400, 400).astype(np.float32), (0, 0), 1.5) * 900 - 350, (N, N))
yy, xx = np.mgrid[:N, :N] * GR - 0.4
hole = (abs(xx) < 0.17) & (abs(yy) < 0.20)
rim = (abs(xx) < 0.22) & (abs(yy) < 0.25) & ~hole
wall = np.where(rim, frame, wall)

n, W, H = 46, 480, 640
K = np.array([[380.0, 0, 240], [0, 380, 320], [0, 0, 1]])
s_ = np.linspace(0, 1, n)
C = np.stack([0.10 - 0.13 * np.sin(2 * np.pi * s_) ** 2, -0.24 + 0.16 * s_, -0.24 + 0.02 * np.sin(9 * s_)], 1)
R = np.array([cv2.Rodrigues(np.array([0.05 * np.sin(5 * a), 0.06 * np.cos(4 * a), 0.25 * np.sin(6 * a)]))[0] for a in s_])
v, u = np.mgrid[:H, :W].astype(float)
d0 = np.stack([(u - 240) / 380, (v - 320) / 380, np.ones_like(u)], -1)
at = lambda pic, x, y: cv2.remap(pic.astype(np.float32), ((x + 0.4) / GR).astype(np.float32), ((y + 0.4) / GR).astype(np.float32), cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
for i in range(n):
    d = d0 @ R[i].T
    X = C[i] + d * (-C[i, 2] / d[..., 2])[..., None]
    far = C[i] + d * ((1.6 - C[i, 2]) / d[..., 2])[..., None]  # what the mirror shows is 1.6 m behind it
    glass = (abs(X[..., 0]) < 0.17) & (abs(X[..., 1]) < 0.20)
    im = np.where(glass, at(room, far[..., 0] / 4, far[..., 1] / 4), at(wall, X[..., 0], X[..., 1]))
    cv2.imwrite(f"{w}/images/f{i:04d}.jpg", (im * (0.8 + 0.2 * np.sin(i)) + r.randn(H, W) * 3).clip(0, 255).astype(np.uint8))

pick = np.flatnonzero((rim | ((abs(xx) < 0.3) & (abs(yy) < 0.33) & ~hole)).ravel())
pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(N * N)], 1)[r.choice(pick, 250, replace=False)]
pts[:2] = [[3.0, -2.5, 0], [-2.0, 4.0, 0.3]]  # two that were placed badly, metres away
see = []
gone = range(17, 29)
for i in range(n):
    y = (pts - C[i]) @ R[i]
    uv = y[:, :2] / y[:, 2:] * 380 + [240, 320]
    for k in np.flatnonzero((uv > 8).all(1) & (uv < [W - 8, H - 8]).all(1)):
        if i not in gone:
            see.append((0, i, *uv[k], k))
slip = np.zeros((n, 3))
q = np.arange(gone[0], gone[-1] + 1)
slip[q, 0] = 0.024 * np.sin((q - q[0] + 1) / (len(q) + 1) * np.pi)
slip[q, 1] = -0.010 * np.sin((q - q[0] + 1) / (len(q) + 1) * np.pi)
np.savez(w + "/poses.npz", R=R[None], C=(C + slip)[None], cams=["f"], wallpts=pts, wallsee=np.array(see), down=np.array([0, 1.0, 0]), focal=[1.0], zoom=[1.0], k1=[0.0], mirror=[0, 0, 1.0, 0])
np.savez(w + "/marks.npz", f_k=K)
np.savez(w + "/side.npz", f_direct=np.zeros(n))
np.savez(w + "/times.npz", t=np.arange(n) / 15)

bad = 0


def check(name, ok, *more):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, *more)


wallmore.more(w)
m = np.load(w + "/wallmore.npz")


def off(rows, X):
    """Pixels between where things are said to show and where they truly do"""
    e = []
    for _, i, a, b, k in rows:
        y = (X[int(k)] - C[int(i)]) @ R[int(i)]
        e.append(np.linalg.norm(y[:2] / y[2] * 380 + [240, 320] - (a, b)))
    return np.array(e)


hit = {int(i) for i in np.r_[m["see"], m["new"]][:, 1]} & set(gone)
check("pictures without the wall get it back", len(hit) >= len(gone) - 1, len(hit), "of", len(gone))
if len(m["see"]):
    e = off(m["see"], pts)
    check("matched points are where they are", np.percentile(e, 90) < 3, np.percentile(e, [50, 90, 100]).round(1).tolist())
# new points may lie anywhere on the wall, but each must show at one and the same place of it
spread, glassy = [], 0
for k in range(len(m["X"])):
    rows = m["new"][m["new"][:, 4] == k]
    P = []
    for _, i, a, b, _ in rows:
        d = R[int(i)] @ [(a - 240) / 380, (b - 320) / 380, 1]
        P.append((C[int(i)] - d * C[int(i), 2] / d[2])[:2])
    P = np.array(P)
    spread.append(1000 * np.linalg.norm(P - np.median(P, 0), axis=1).max())
    c = np.median(P, 0)
    glassy += abs(c[0]) < 0.16 and abs(c[1]) < 0.19
spread = np.array(spread)
check("followed points stay in one place, mm", len(spread) > 20 and np.percentile(spread, 90) < 3, len(spread), np.percentile(spread, [50, 90, 100]).round(1).tolist())
check("few of them are in the glass", glassy < 0.1 * max(len(spread), 1), glassy)
a = np.c_[r.rand(40, 2) * 300, np.zeros(40)][:, :2]
went = np.array([20.0, 0])
b = a + np.where(np.arange(40)[:, None] < 14, [3.0, 0], [21.0, 0])  # fewer on the wall than in the glass, and the place off by 3
on = wallmore.Wall.on_it(a, b, np.ones(40, bool), went)
check("wall told from glass though there is more glass", on[:14].all() and not on[14:].any())
on = wallmore.Wall.on_it(a[14:], b[14:], np.ones(26, bool), went)
check("glass alone is not taken for the wall", not on.any())
shutil.rmtree(w)
print("WALLMORE OK" if not bad else "WALLMORE FAIL")
sys.exit(bad > 0)
