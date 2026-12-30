"""Where a mirror ends, told by made-up pictures that sweep across its edge.   PYTHONPATH=. python tests/test_rim.py"""

import sys

import numpy as np

from scene.rim import CELL, REACH, edges, ends

BOX = [-0.15, -0.30, 0.18, 0.28]
A = np.arange(-REACH, REACH, CELL) + CELL / 2
X, Y = np.meshgrid(A, A)
rng = np.random.default_rng(0)
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("ok  " if ok else "WRONG", what, more)


def picture(right=0.25, x=(0.05, 0.5), y=(-0.2, 0.2), frame=1.2, thing=None):
    """A room four times as far as the glass, a frame from `right` on, and perhaps something reflected before it"""
    e = np.where(X < right, 4.0, frame) * np.exp(rng.normal(0, 0.03, X.shape))
    if thing is not None:
        e[(X > thing) & (X < right)] = 2.0
    e[(X < x[0]) | (X > x[1]) | (Y < y[0]) | (Y > y[1])] = np.nan
    return e


got = edges([picture(0.25 + d) for d in (-0.005, 0, 0.005, 0)], BOX)
check("an edge four pictures agree on is found", abs(got[2] - 0.25) < 0.01, got.round(3))
check("and none on sides nobody filmed", np.isnan(got[[0, 1, 3]]).all())
check("on the left just as well", abs(edges([picture()[:, ::-1] for _ in range(4)], BOX)[0] + 0.25) < 0.01)
check("and at the bottom", abs(edges([picture(0.31, y=(-0.1, 0.1)).T for _ in range(4)], BOX)[3] - 0.31) < 0.01)
check("two pictures are not enough", np.isnan(edges([picture(), picture()], BOX)).all())
check("one that moves from picture to picture is reflected, or before the mirror", np.isnan(edges([picture(q) for q in (0.2, 0.24, 0.28, 0.32, 0.36)], BOX)).all())
check("one further in than what was followed in the glass is reflected", np.isnan(edges([picture(0.6, thing=0.1) for _ in range(5)], BOX)).all())
check("beyond it there must be something about where the mirror is", np.isnan(edges([picture(frame=2.6) for _ in range(4)], BOX)).all())
check("no pictures, no edges", np.isnan(edges([], BOX)).all())
check("a scene without a measured glass tells the viewer nothing", ends("/nowhere", 1.0) == {})
print("RIM OK" if not bad else f"{bad} WRONG")
sys.exit(bad > 0)
