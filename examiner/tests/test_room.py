"""How room.py holds the room to the measured depth, and what of a picture counts as filmed: with a made-up wall, no GPU. .venv-scene: test_room.py"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "scene")]
import frame
import room

bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, more)


# a wall 2 m off, seen by eight cameras side by side
K = np.array([[600.0, 0, 360], [0, 600, 640], [0, 0, 1]])
N = 8
C = np.stack([np.linspace(-0.3, 0.3, N), np.zeros(N), np.zeros(N)], 1)
R = np.tile(np.eye(3), (N, 1, 1))
D = [np.full((640, 360), 2.0, np.float32) for _ in range(N)]

sure = room.agreed(D, [K] * N, R, C)
check(min(t[100:500, 100:250].min() for t in sure) > 0.8, "a depth that all pictures have is believed", round(float(min(t[100:500, 100:250].min() for t in sure)), 2))
D[3][200:300, 150:250] = 0.6
sure = room.agreed(D, [K] * N, R, C)
check(sure[3][220:280, 170:230].max() < 0.1, "one that a single picture has is not", round(float(sure[3][220:280, 170:230].max()), 2))
check(np.median(sure[0][100:500, 100:250]) > 0.6, "nor does it take the others down with it")
D[3][200:300, 150:250] = 2.0

d, who, use = np.full((640, 360), 2.4, np.float32), np.zeros((640, 360), np.uint8), np.ones((640, 360), bool)
d[320:], who[320:] = 0.4, 255
d[200:320] = 0.5
use &= who < 60
got = room.measured(d, who, use)
check((got[320:] == 0).all() and (got[200:320] == 0).all() and (got[:200] == d[:200]).all(), "the person's depth is not the room's, nor a ceiling that seems to touch their head")

X = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
far = X(np.full((4, 4), 0.5)).requires_grad_(True)
room.pull(far, X(np.full((4, 4), 2.0)), X(np.ones((4, 4)))).backward()
check(bool((far.grad < 0).all()), "what is drawn at a quarter of the measured depth is still pulled back", round(float(far.grad.mean()), 3))

looks = [(X(D[a]), X(np.ones((640, 360))), X(K), X(R[a]), X(C[a])) for a in range(N)]
x = X([[0, 0, 2.0], [0, 0, 2.05], [0, 0, 1.0], [0, 0, 1.75], [0, 0, 3.5], [5.0, 0, 2.0]])
none = (X(np.zeros((0, 3))), X(np.zeros((0, 3))))
check(room.loose(x, torch.full((6,), 0.01), looks, none).tolist() == [False, False, True, False, True, True], "loose is what hangs before the wall, what lies far behind it, and what nobody saw; not what is on it or nearly")
check(room.loose(x[2:3], torch.full((1,), 0.01), looks[:1], none).tolist() == [True] and not room.loose(x[:1], torch.full((1,), 0.01), looks[:2], none)[0], "two pictures are enough to confirm a piece")
unsure = [(d_, t * 0.1, *more) for d_, t, *more in looks]
near = X([[0, 0, 1.52]]), torch.full((1,), 0.01)
check(room.loose(*near, looks, none)[0] and not room.loose(*near, unsure, none)[0], "a depth the pictures do not agree on condemns nothing")
line = (X([[0, 0, 0]]), X([[0, 0, 0.6]]))
check(room.in_air(X([[0.1, 0, 0.3], [0, 0, 0.8], [0.5, 0, 0.3], [0, 0, 2.0]]), *line).tolist() == [True, True, False, False], "between the phone and the head is air")

rng = np.random.default_rng(0)
xs = rng.random((60000, 3)) * 0.6
col = xs / 0.6 * 0.8 + 0.1
M = np.array([[0.9, 0.05, 0, 0.02], [0, 1.1, 0, 0], [0, 0.1, 0.8, 0.01]])
x2, first = np.concatenate([xs] * 2), np.repeat([True, False], 60000)
c2 = np.concatenate([col, col @ M[:, :3].T + M[:, 3]])
A = room.alike(x2, c2, first)
off = lambda c: float(np.abs(c - c2[60000:]).mean())
check(off(col @ A[:, :3].T + A[:, 3]) < off(col) / 2, "the second camera's colours are found from places both saw, though held near no change", (round(off(col), 3), round(off(col @ A[:, :3].T + A[:, 3]), 3)))
# a picture shrunk by a tenth shows film in the middle and its last pixel round it
import cv2

W, H, z, mid = 720, 1280, 1.1, (365.0, 630.0)
im = rng.integers(0, 255, (H, W), np.uint8)
small = cv2.warpAffine(np.full((H, W), 255, np.uint8), np.array([[1 / z, 0, mid[0] * (1 - 1 / z)], [0, 1 / z, mid[1] * (1 - 1 / z)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
on = frame.filmed(z, mid, (W, H))
check((small[on] == 255).all() and on.mean() > (small == 255).mean() - 0.02, "what lies beyond the film is known, and little else is lost", (round(float(on.mean()), 3), round(float((small == 255).mean()), 3)))
check(frame.filmed(0.99, mid, (W, H)).all(), "a picture that was not shrunk is film to its edge")
T, P, S = (type("Z", (dict,), {"files": property(lambda s: list(s))})(q) for q in (dict(t=np.zeros(2), zoomed=np.array([[1.0, 1.0], [1.08, 1.08]])), dict(zoomed=np.array([1.0, 1.05])), dict(f_direct=np.array([0, 1]), b_direct=np.array([1, 0]))))
check(np.allclose(frame.zooms(T, P, S, ["f", "b"]), [[1, 1], [1.08, 1.134]]), "the pictures of the wall were shrunk twice", frame.zooms(T, P, S, ["f", "b"]).round(3).tolist())
print("ROOM", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
