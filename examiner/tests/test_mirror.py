"""scene/mirror.py and the phone's own marks in tie.py, on a made-up phone before a made-up mirror."""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation as Ro

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scene"))
from mirror import BODY, Mirror  # noqa: E402

ok = []


def expect(name, good, said=""):
    ok.append(bool(good))
    print("ok  " if good else "FAIL", name, said)


N, W, H = 60, 720, 1280
K = np.array([[880.0, 0, 360], [0, 880, 640], [0, 0, 1]])
rng = np.random.default_rng(2)
t = np.arange(N) / 15
# the front camera looks at a mirror 0.25 m off along +z, swaying; the room lies behind it
turn = Ro.from_euler("xyz", np.c_[4 * np.sin(2 * t), 6 * np.cos(1.7 * t), 5 * np.sin(1.3 * t)], degrees=True).as_matrix()
at = np.c_[0.05 * np.sin(1.1 * t), 0.03 * np.cos(1.9 * t), 0.04 * np.sin(0.8 * t)]
SCREEN, m, d = np.array([0.006, 0.061, 0.001]), np.array([0, 0, 1.0]), 0.25

with tempfile.TemporaryDirectory(dir=HERE) as w:
    np.savez(w + "/poses.npz", R=turn[None], C=at[None], mirror=np.r_[m, d], cams=["f"], focal=[1.0], k1=[0.02], screen=SCREEN, led=[], codes=[300, 0.5])
    np.savez(w + "/marks.npz", f_k=K, f_size=[W, H])
    np.savez(w + "/times.npz", t=t)
    I = np.arange(0, N, 2)
    head = np.array([0.0, -0.05, -0.35])
    np.savez(w + "/headpose.npz", I=I, R=np.repeat(np.eye(3)[None], len(I), 0), C=np.repeat(head[None], len(I), 0), width=0.142)
    G = Mirror(w)
    x = rng.normal(size=(50, 3))
    expect("a reflection of a reflection is the thing itself", np.allclose(G.flip(G.flip(x)), x))
    expect("the plane stays where it is", np.allclose(G.flip(np.c_[x[:, :2], np.full(50, d)]), np.c_[x[:, :2], np.full(50, d)]))
    i = 7
    uv, z = G.see(0, i, G.phone(i, (0, 0, 0)))
    away = d - at[i] @ m
    expect("the phone's image is twice as far off as the mirror", abs(z[0] - 2 * away) < 0.03, f"{z[0]:.3f} m, mirror {away:.3f} m")
    corners = G.see(0, i, G.body(i))[0]
    expect("the phone shows as an upright phone", np.ptp(corners[:, 1]) > 1.8 * np.ptp(corners[:, 0]))
    expect("the head shows above and beyond the phone", (lambda a: a[1][0] > z[0])(G.see(0, i, G.head(i, (0, 0, 0)))))
    p = G.plane(0, i, 8)
    expect("the mirror's distance is right along the middle of the view", abs(p[80, 45] * (turn[i].T @ m)[2] - away) < 0.01)
    # a dot on the screen, right of the middle as its owner reads it, appears on the right in a mirror
    a, b = G.see(0, i, G.phone(i, [(-0.02, 0, 0), (0.02, 0, 0)]))[0]
    expect("the image is the mirror's, not the camera's", a[0] < b[0])
    expect("nothing is drawn from points behind the camera", not np.isfinite(G.see(0, i, np.array([[0, 0, 5.0]]), glass=True)[0]).all())
sys.exit(0 if all(ok) else 1)
