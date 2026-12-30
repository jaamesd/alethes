"""Whether a picture filmed in passing stands where the motion sensor says, told by made-up pictures.   PYTHONPATH=. .venv-scene/bin/python tests/test_glance.py"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scene.glance import off, sharp

K = np.array([[900.0, 0, 360], [0, 900, 640], [0, 0, 1]])
rng = np.random.default_rng(0)
wall = cv2.GaussianBlur(cv2.resize(rng.integers(0, 255, (160, 90), np.uint8), (720, 1280), interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
turn = Rotation.from_euler("yx", [6, 2], degrees=True).as_matrix()  # a to b
seen = cv2.warpPerspective(wall, K @ turn @ np.linalg.inv(K), (720, 1280))
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("ok  " if ok else "WRONG", what, more)


right = off(wall, seen, K, turn)
check("one turned as told misses by next to nothing", right is not None and right < 1.5, right)
wrong = off(wall, seen, K, Rotation.from_euler("y", 2, degrees=True).as_matrix() @ turn)
check("one told two degrees wrong misses by about thirty pixels", wrong is not None and 25 < wrong < 45, wrong)
check("a bare wall says nothing", off(np.full_like(wall, 128), seen, K, turn) is None)
check("nor does a picture of something else", off(cv2.resize(rng.integers(0, 255, (160, 90), np.uint8), (720, 1280)), seen, K, turn) is None)
check("a smeared picture is less sharp", sharp(cv2.blur(wall, (31, 1))) < sharp(wall))
print("GLANCE", "WRONG" if bad else "OK")
raise SystemExit(bad > 0)
