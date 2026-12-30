"""scene/wallside.py on a made-up wall whose glass, lean and scale are known. .venv-scene: test_wallside.py"""

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what)


rng = np.random.default_rng(1)
w = os.path.join(HERE, "work", "test_wallside")
shutil.rmtree(w, ignore_errors=True)
for f in ("images", "person", "near", "glass"):
    os.makedirs(f"{w}/{f}")
# the wall is z = 0, the phone at z < 0 looks at +z; the glass leans back by 2 degrees about the horizontal
n = 40
K = np.array([[870.0, 0, 360], [0, 870, 640], [0, 0, 1]])
lean = np.radians(2.0)
m = np.array([0, np.sin(lean), -np.cos(lean)])  # towards the phone
G = np.array([-0.12, -0.10, 0.14, 0.30])  # left, top, right, bottom, metres
paint = cv2.GaussianBlur(rng.integers(0, 255, (1400, 1400), np.uint8), (0, 0), 2)
paint = np.repeat(cv2.normalize(paint, None, 40, 220, cv2.NORM_MINMAX)[..., None], 3, 2)
R = np.array([Ro.from_euler("xyz", [4 * np.sin(i / 5), 6 * np.cos(i / 7), 3 * np.sin(i / 3)], degrees=True).as_matrix() for i in range(n)])
C = np.c_[0.08 * np.sin(np.arange(n) / 4), 0.06 * np.cos(np.arange(n) / 6), -0.45 - 0.05 * np.sin(np.arange(n) / 5)]
screen = np.array([0.0112, 0.0655, 0.0])
wall = np.c_[rng.uniform(-0.3, 0.3, 4000), rng.uniform(-0.3, 0.5, 4000), np.zeros(4000)]
wall = wall[~((wall[:, 0] > G[0]) & (wall[:, 0] < G[2]) & (wall[:, 1] > G[1]) & (wall[:, 1] < G[3]))]
room = np.c_[rng.uniform(-1.5, 1.5, (4000, 2)), rng.uniform(1.0, 3.0, 4000)]  # what stands behind the glass, as reflections do
X = np.r_[wall, room]


def pix(P, i):
    y = (P - C[i]) @ R[i]
    return y[:, :2] / y[:, 2:] * 870 + K[:2, 2], y[:, 2]


see, marks = [], []
GLOW = np.where(np.arange(n)[:, None] % 2, [1.0, 0.7, 0.5], [0.6, 0.8, 1.0])  # the light, red green blue, turn about
CLOTH = (0.10, 0.22, 0.09)  # a round piece of cloth, 8 cm before the lower right of the glass: middle and radius
for i in range(n):
    uv, z = pix(X, i)
    hit = C[i] + (X - C[i]) * ((0 - C[i, 2]) / (X[:, 2] - C[i, 2] + 1e-12))[:, None]
    glass = (hit[:, 0] > G[0]) & (hit[:, 0] < G[2]) & (hit[:, 1] > G[1]) & (hit[:, 1] < G[3])
    ok = (z > 0.1) & (uv > 5).all(1) & (uv < [715, 1275]).all(1) & (glass | (np.arange(len(X)) < len(wall)))
    see += [(0, i, k, *uv[k]) for k in np.flatnonzero(ok)[:: 3]]
    for a, b in ((-15, 50), (15, 50), (-15, 20), (15, 20), (-15, -20), (15, -40)):
        P = C[i] + R[i] @ (np.array([-a, -b, 0]) / 1000 + screen)
        q, z_ = pix((P - 2 * (P @ m) * m)[None], i)
        marks.append((i, *q[0], a, b))
    u, v = np.meshgrid(np.arange(720) + 0.5, np.arange(1280) + 0.5)
    ray = np.stack([(u - 360) / 870, (v - 640) / 870, np.ones_like(u)], -1) @ R[i].T
    at = C[i] + ray * (-C[i, 2] / ray[..., 2])[..., None]
    im = cv2.remap(paint, ((at[..., 0] + 0.7) * 1000).astype(np.float32), ((at[..., 1] + 0.7) * 1000).astype(np.float32), cv2.INTER_LINEAR)
    c8 = C[i] + ray * ((-0.08 - C[i, 2]) / ray[..., 2])[..., None]
    cloth = np.hypot(c8[..., 0] - CLOTH[0], c8[..., 1] - CLOTH[1]) < CLOTH[2]
    im = np.where((np.hypot(at[..., 0] - 0.0, at[..., 1] - 0.12) < 0.07)[..., None], 255, im)  # a lit screen in the glass beside the cloth
    im = np.where(cloth[..., None], 20, im)
    cv2.imwrite(f"{w}/images/f{i:04d}.jpg", (im * GLOW[i][::-1]).clip(0, 255).astype(np.uint8))
    cv2.imwrite(f"{w}/near/f{i:04d}.png", np.zeros((1280, 720), np.uint8))
# the room's own frame: turned and shifted; its mirror is the glass; the reconstruction before the wall has a scale and a turn of its own
Q, t = Ro.from_euler("xyz", [10, 25, -5], degrees=True).as_matrix(), np.array([0.3, -0.2, 1.0])
mr = Q @ m
S, q0 = 7.3, Ro.from_euler("xyz", [50, -20, 80], degrees=True).as_matrix()
np.savez(w + "/poses.npz", R=np.array([[Q @ r for r in R]]), C=(C @ Q.T + t)[None], seen=np.full((1, n), 50), mirror=np.r_[mr, mr @ t], down=Q @ np.array([0, 1.0, 0]), cams=["f"], focal=[1.0], k1=[0.0], screen=screen, sure=0.2)
np.savez(w + "/marks.npz", f_k=K, f_size=[720, 1280])
np.savez(w + "/side.npz", f_direct=np.zeros(n, bool))
np.savez(w + "/times.npz", t=np.arange(n) / 10)
np.savez(w + "/codes.npz", marks=np.array(marks))
np.savez(w + "/wallpath.npz", ids0=np.array([(0, i) for i in range(n)]), R0=np.array([q0 @ r for r in R]), C0=S * C @ q0.T, X0=S * X @ q0.T, see0=np.array(see), n=1)
p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "scene", "wallside.py"), w], capture_output=True, text=True)
check(p.returncode == 0, "it runs" + ("" if p.returncode == 0 else ": " + p.stderr[-300:]))
if p.returncode == 0:
    Z = np.load(w + "/wallside.npz")
    back = lambda P: (P - t) @ Q  # the room's frame back to the wall's
    o, h_, v_ = back(Z["o"]), Z["h"] @ Q, Z["v"] @ Q
    edges = np.array([o[0] + Z["glass"][0], o[1] + Z["glass"][1], o[0] + Z["glass"][2], o[1] + Z["glass"][3]])
    check(np.degrees(np.arccos(np.clip(Z["n"] @ Q @ [0, 0, -1], -1, 1))) < 0.5, "the wall stands as it does, though the glass leans")
    check(abs(o[2]) < 0.008, "and where it does: off by %.1f mm" % (1000 * abs(o[2])))
    print("     edges mm, found and true", np.round(1000 * edges).tolist(), np.round(1000 * G).tolist(), "filmed", Z["found"].tolist())
    check(np.abs(edges - G).max() < 0.012, "the glass's edges within %.0f mm" % (1000 * np.abs(edges - G).max()))
    check(np.linalg.norm(back(Z["C"]) - C, axis=1).max() < 0.008, "the phone before the wall within %.1f mm" % (1000 * np.linalg.norm(back(Z["C"]) - C, axis=1).max()))
    L = Z["light"] / Z["light"].mean(0)
    T_ = GLOW[Z["ids"][Z["lit"]][:, 1]]
    check(np.abs(L - T_ / T_.mean(0)).max() < 0.08, "the light on it is told right, red as red: within %.2f" % np.abs(L - T_ / T_.mean(0)).max())
    check(h_[0] > 0.99 and v_[1] > 0.99, "right is right and down is down")
    W = cv2.imread(w + "/wall.png", 0).astype(float)
    ny, nx = W.shape
    gx, gy = np.meshgrid(o[0] + Z["lo"][0] + float(Z["grain"]) * (np.arange(nx) + 0.5), o[1] + Z["lo"][1] + float(Z["grain"]) * (np.arange(ny) + 0.5))
    true = cv2.remap(paint[..., 0], ((gx + 0.7) * 1000).astype(np.float32), ((gy + 0.7) * 1000).astype(np.float32), cv2.INTER_LINEAR).astype(float)
    M = cv2.imread(w + "/wallmask.png")[..., 1] > 127
    here = lambda x, y_, r: M[np.hypot(gx - x, gy - y_) < r].mean()
    inner = (gx > G[0] + 0.01) & (gx < G[2] - 0.01) & (gy > G[1] + 0.01) & (gy < G[3] - 0.01)
    check(M[inner].mean() > 0.99 and here(CLOTH[0], CLOTH[1], 0.03) > 0.99, "all of the glass is glass, whatever hangs before it")
    k = (gx > -0.28) & (gx < -0.14) & (gy > -0.2) & (gy < 0.2)
    check(np.corrcoef(W[k], true[k])[0, 1] > 0.8, "the picture is the wall: correlation %.2f" % np.corrcoef(W[k], true[k])[0, 1])
# the same after one solve for all: nothing is moved, the wall is placed from the pictures' own places
np.savez(w + "/poses.npz", R=np.array([[Q @ r for r in R]]), C=(C @ Q.T + t)[None], seen=np.full((1, n), 50), mirror=np.r_[mr, mr @ t], down=Q @ np.array([0, 1.0, 0]), cams=["f"], focal=[1.0], k1=[0.0], screen=screen, sure=0.2, joint=True)
p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "scene", "wallside.py"), w], capture_output=True, text=True)
check(p.returncode == 0 and "placed from the one solve" in p.stdout, "it runs after a joint solve" + ("" if p.returncode == 0 else ": " + p.stderr[-300:]))
if p.returncode == 0:
    Z = np.load(w + "/wallside.npz")
    o = back(Z["o"])
    edges = np.array([o[0] + Z["glass"][0], o[1] + Z["glass"][1], o[0] + Z["glass"][2], o[1] + Z["glass"][3]])
    check(abs(o[2]) < 0.002 and np.abs(back(Z["C"]) - C).max() < 1e-6, "the phone stays where it was and the wall is where it is: off by %.1f mm" % (1000 * abs(o[2])))
    check(np.abs(edges - G).max() < 0.008, "the glass's edges within %.0f mm" % (1000 * np.abs(edges - G).max()))


def laid(**new):
    """What comes out when some of the files are others: the wall's picture, its mask, and what was said"""
    for f, v in new.items():
        np.savez(f"{w}/{f}.npz", **v)
    for f in ("wall.png", "wallmask.png"):
        if os.path.exists(f"{w}/{f}"):
            os.remove(f"{w}/{f}")
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "scene", "wallside.py"), w], capture_output=True, text=True)
    return (*(cv2.imread(f"{w}/{f}") for f in ("wall.png", "wallmask.png")), r.stdout + r.stderr[-300:])


same = lambda a, b: a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b)
# every eighth picture, from the fourth on, is kept out: where things are may come from it, colours may not
once = {k: v for k, v in np.load(w + "/poses.npz").items() if k != "joint"}


def tinted(I, by):
    """These pictures in other colours; gives back how they were"""
    had = {i: open(f"{w}/images/f{i:04d}.jpg", "rb").read() for i in I}
    for i in I:
        cv2.imwrite(f"{w}/images/f{i:04d}.jpg", (cv2.imread(f"{w}/images/f{i:04d}.jpg") * by).clip(0, 255).astype(np.uint8))
    return had


for name, P in (("", once), (" after a joint solve", {**once, "joint": True})):
    a, light = laid(poses=P), np.load(w + "/wallside.npz")["light"]
    had = tinted(range(4, n, 8), [0.3, 1.0, 1.6])
    b, light_ = laid(), np.load(w + "/wallside.npz")["light"]
    for i, v in had.items():
        open(f"{w}/images/f{i:04d}.jpg", "wb").write(v)
    check(same(a[0], b[0]) and same(a[1], b[1]) and np.array_equal(light, light_), "other colours in the pictures kept out change neither the wall's picture nor its light" + name)
had = tinted([5], [0.3, 1.0, 1.6])
check(not same(a[0], laid()[0]), "but those of a picture that may teach do")
open(f"{w}/images/f0005.jpg", "wb").write(had[5])
import ast

tree = ast.parse(open(os.path.join(HERE, "scene", "wallside.py")).read())
g_ = dict(np=np, cv2=cv2, gx=np.zeros((2, 2)), gy=np.zeros((2, 2)), G=np.zeros(4))
exec(compile(ast.Module([q for q in tree.body if isinstance(q, ast.FunctionDef) and q.name == "fits"], []), "fits", "exec"), g_)
try:
    r = g_["fits"]((None, np.ones((2, 2), bool)), [])
except ValueError as e:
    r = e
check(r is None, "with none to hold it against it is left out")
# where the wall's own reconstruction has no reflection near an edge of the glass, those of the one solve tell where it ends
S_ = np.array(see)
j_ = S_[:, 1].astype(int)
P_ = X[S_[:, 2].astype(int)]
hit = C[j_] + (P_ - C[j_]) * ((0 - C[j_, 2]) / (P_[:, 2] - C[j_, 2] + 1e-12))[:, None]
behind = S_[:, 2] >= len(wall)
few = S_[~behind | (hit[:, 1] > G[1] + 0.06)]
real = X[len(wall) :] @ Q.T + t
real = real - 2 * (real @ mr - mr @ t)[:, None] * mr  # the points themselves, before the mirror
wallpath, known = dict(np.load(w + "/wallpath.npz")), S_[behind]
top = []
for more in ({}, dict(pts=real, vo=np.c_[known[:, :2], known[:, 3:5], known[:, 2] - len(wall)])):
    _, _, told = laid(poses={**once, "joint": True, **more}, wallpath={**wallpath, "see0": few})
    Z = np.load(w + "/wallside.npz")
    top.append(back(Z["o"])[1] + Z["glass"][1] - G[1])
check(top[0] > 0.02 and abs(top[1]) < 0.012, "the glass ends where the last reflection is, whoever saw it: off by %.0f mm without, %.0f with" % (1000 * top[0], 1000 * top[1]))
# pictures shrunk to even a zoom of 1.08: round the film its last pixel is repeated, and none of that is wall
lo_, hi_ = K[:2, 2] * (1 - 1 / 1.08), K[:2, 2] * (1 - 1 / 1.08) + np.array([720, 1280]) / 1.08
u_, v_ = np.arange(720).clip(np.ceil(lo_[0]), np.floor(hi_[0]) - 1).astype(int), np.arange(1280).clip(np.ceil(lo_[1]), np.floor(hi_[1]) - 1).astype(int)
had = {i: open(f"{w}/images/f{i:04d}.jpg", "rb").read() for i in range(n)}
for i in range(n):
    cv2.imwrite(f"{w}/images/f{i:04d}.jpg", cv2.imread(f"{w}/images/f{i:04d}.jpg")[v_][:, u_])
S_ = np.array(see)
S_ = S_[((S_[:, 3:5] > lo_) & (S_[:, 3:5] < hi_)).all(1)]
_, mask, told = laid(poses={**once, "joint": True, "zoomed": np.array([1.08])}, wallpath={**dict(np.load(w + "/wallpath.npz")), "see0": S_})
Z = np.load(w + "/wallside.npz")
o = back(Z["o"])
gx, gy = np.meshgrid(o[0] + Z["lo"][0] + float(Z["grain"]) * (np.arange(mask.shape[1]) + 0.5), o[1] + Z["lo"][1] + float(Z["grain"]) * (np.arange(mask.shape[0]) + 0.5))
solid = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)][(mask[..., 2].ravel() == 255) & (mask[..., 1].ravel() == 0)]
seen_ = np.zeros(len(solid), bool)
for i in range(n):
    uv, z = pix(solid, i)
    seen_ |= (z > 0) & (uv > lo_ - 2).all(1) & (uv < hi_ + 2).all(1)
check(len(solid) > 300000 and seen_.all(), "wall that is in no picture is not shown: %d of %d spots" % ((~seen_).sum(), len(solid)))
edges = np.array([o[0] + Z["glass"][0], o[1] + Z["glass"][1], o[0] + Z["glass"][2], o[1] + Z["glass"][3]])
off_ = {q: 1000 * abs(edges[q] - G[q]) for q in Z["found"].tolist()}
check(len(off_) >= 3 and max(off_.values()) < 8, "and the glass's edges stay where they are: off by mm " + str({k: round(float(e), 1) for k, e in off_.items()}))
for i, v in had.items():
    open(f"{w}/images/f{i:04d}.jpg", "wb").write(v)
# pictures that slid along the frame's ornament do not take the phone with them (tie.py)
tree = ast.parse(open(os.path.join(HERE, "scene", "tie.py")).read())
g_ = dict(np=np)
exec(compile(ast.Module([q for q in tree.body if isinstance(q, ast.FunctionDef) and q.name == "slipped"], []), "slipped", "exec"), g_)
off, well, all_ = np.abs(rng.normal(0, 0.005, 120)), np.full(120, 100), np.ones(120, bool)
off[20:50] = 0.055
r = g_["slipped"](off, all_, well)
check(r[20:50].all() and r.sum() == 30, "pictures the wall has 5.5 cm from where the room has them are left out, and only those")
well[20:50] = 5
check(not g_["slipped"](off, all_, well).any(), "but not where the room itself hardly tells")
check(not g_["slipped"](np.linspace(0, 0.06, 120), all_, np.full(120, 100)).any(), "nor where the two differ that much everywhere")
check(not g_["slipped"](off, all_, np.zeros(120)).any(), "nor where it tells nothing")
# an ornament that is the same along the frame's top and down its side: matched a quarter turn off, whatever way the phone is held (attempts.py)
import sqlite3

from scene import attempts

turned = {"a": Ro.from_euler("xyz", [5, -8, 10], degrees=True).as_matrix(), "b": Ro.from_euler("xyz", [-6, 12, 95], degrees=True).as_matrix(), "c": Ro.from_euler("xyz", [0, 0, 40], degrees=True).as_matrix()}
ray = np.c_[rng.uniform(-0.25, 0.25, (60, 2)), np.ones(60)]  # in the first picture
way = rng.uniform(0, 2 * np.pi, 60)


def features(c, mixed):
    """x, y and shape of each feature in picture c; the first `mixed` are of another place, turned by a quarter"""
    y = [q @ turned["a"].T @ turned[c] for q in (ray, ray + 1e-3 * np.c_[np.cos(way), np.sin(way), np.zeros(60)])]
    uv = [q[:, :2] / q[:, 2:] * 870 + K[:2, 2] for q in y]
    g = np.arctan2(*(uv[1] - uv[0]).T[::-1]) + np.pi / 2 * (np.arange(60) < mixed) + rng.normal(0, 0.1, 60)
    return np.c_[uv[0], 3 * np.cos(g), -3 * np.sin(g), 3 * np.sin(g), 3 * np.cos(g)].astype(np.float32)


os.makedirs(w, exist_ok=True)
q = sqlite3.connect(w + "/db.db")
q.executescript("create table images (image_id integer, name text); create table keypoints (image_id integer, rows integer, cols integer, data blob); create table two_view_geometries (pair_id integer, rows integer, data blob);")
for i, (c, mixed) in enumerate((("a", 0), ("b", 20), ("c", 55)), 1):
    q.execute("insert into images values (?, ?)", (i, c))
    q.execute("insert into keypoints values (?, 60, 6, ?)", (i, features(c, mixed).tobytes()))
for j in (2, 3):
    q.execute("insert into two_view_geometries values (?, 60, ?)", (2147483647 + j, np.repeat(np.arange(60, dtype=np.uint32), 2).tobytes()))
q.commit()
q.close()
attempts.upright(w + "/db.db", turned, {c: K for c in turned})
left = {j - 2147483647: np.frombuffer(d, np.uint32).reshape(n, 2) for j, n, d in sqlite3.connect(w + "/db.db").execute("select pair_id, rows, data from two_view_geometries")}
check(np.array_equal(left[2][:, 0], np.arange(20, 60)), "matches a quarter turn off are taken out and the others stay, between pictures turned by 85 degrees")
check(len(left[3]) == 0, "a pair with too few left is no pair")
shutil.rmtree(w, ignore_errors=True)
print("WALLSIDE", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
