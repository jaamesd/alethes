"""pick.py and dress.py on made-up joints, pieces and pictures whose answers are known. .venv-scene/bin/python tests/test_person.py"""
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Ro

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "scene")]
from dress import AXES, FINGER, LIMB, bare, finer, joints, own_head, similar
from pick import H, W, fit, outline, spread

from scene.split import believed, tinted

fails = 0


def expect(name, ok, got=""):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", name, got)


rng = np.random.default_rng(0)

# the model's joints: arms straight out, up along y; the body's: arms down and forward, another length, up along z
J = np.zeros((55, 3))
J[[12, 15, 23, 24]] = [[0, 0.3, 0], [0, 0.4, 0], [0.03, 0.45, 0.08], [-0.03, 0.45, 0.08]]
names, rest = ["eye.L", "eye.R"], [[0.03, -0.08, 0.45], [-0.03, -0.08, 0.45]]
for side, g in ((0, 1), (1, -1)):
    J[[16 + side, 18 + side, 20 + side]] = [[g * 0.18, 0.2, 0], [g * 0.45, 0.2, 0], [g * 0.7, 0.2, 0]]
    s = ".LR"[side + 1]
    ends = np.array([[g * 0.18, 0, 0.2], [g * 0.24, -0.05, -0.09], [g * 0.2, -0.27, 0.0]])
    names += [b + "." + s for b in LIMB.values()]
    rest += list(ends)
    out = (ends[2] - ends[1]) / np.linalg.norm(ends[2] - ends[1])
    for n, (j, f) in enumerate(FINGER.items()):
        for k in range(3):
            J[j + 15 * side + k] = [g * (0.8 + 0.03 * k), 0.2, 0.03 - 0.02 * n]
            names.append(f"finger{f}-{k + 1}.{s}")
            rest.append(ends[2] + out * (0.09 + 0.028 * k) + [0.02 * n - 0.03, 0, 0])
rest = np.array(rest)
T, at = joints(dict(joints=J), names, rest), dict(zip(names, rest))
to = np.einsum("jab,jb->ja", T[:, :, :3], J @ AXES.T) + T[:, :, 3]
off = [np.linalg.norm(to[j + side] - at[b + s]) for side, s in ((0, ".L"), (1, ".R")) for j, b in LIMB.items() if j != 20]
expect("each arm bone begins where the body's does", max(off) < 1e-9, max(off))
off = [np.linalg.norm(to[j + 15 * side + k] - at[f"finger{f}-{k + 1}{s}"]) for side, s in ((0, ".L"), (1, ".R")) for j, f in FINGER.items() for k in range(3)]
expect("and each finger bone", max(off) < 1e-9, max(off))
F = [j + 15 * side + k for side in (0, 1) for j in FINGER for k in (0, 1)]
expect("a knuckle is one place for the bones on both its sides", max(np.linalg.norm(T[j, :, :3] @ (J[j + 1] @ AXES.T) + T[j, :, 3] - to[j + 1]) for j in F) < 1e-9)
elbow = [np.linalg.norm(T[16 + i, :, :3] @ (J[18 + i] @ AXES.T) + T[16 + i, :, 3] - to[18 + i]) for i in (0, 1)]
expect("the upper arm ends at the elbow, though the body's is longer", max(elbow) < 1e-9, max(elbow))
expect("no part is turned inside out", (np.linalg.det(T[:, :, :3]) > 0).all())

# a head of another size, turned, with a few marks gone astray
a = rng.normal(size=(300, 3)) * 0.05
R, t = Ro.from_euler("xyz", [0.1, 0.3, -0.2]).as_matrix(), np.array([0.01, -0.02, 0.03])
b = 0.85 * a @ R.T + t
b[:30] += rng.normal(size=(30, 3)) * 0.05
k, r, m, _ = similar(a, b)
expect("size and turn of a head, a tenth of the marks wrong", abs(k - 0.85) < 0.01 and np.abs(r - R).max() < 0.02, round(float(k), 4))
x = np.r_[a, [[0, 0, -0.6]]]
q = np.tile([1.0, 0, 0, 0], (301, 1))
y, _, s, _ = own_head(x, q, np.full((301, 3), 0.004), np.r_[np.ones(300), 0], a, b, np.array([0, 0, -0.15]))
expect("the marks come to lie on the person's own", np.median(np.linalg.norm(y[30:300] - b[30:], axis=1)) < 0.002)
expect("what is far from the head stays", np.linalg.norm(y[300] - x[300]) < 1e-3 and abs(s[300, 0] - 0.004) < 1e-9)

# pieces cut in four cover what the one did
x, s, a_, j = finer(np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)), np.array([[0.010, 0.008, 0.001], [0.002, 0.002, 0.001]]), np.array([0.5, 0.9]), 0.004)
one = x[j == 0]
expect("only the large one is cut", (j == 1).sum() == 1 and len(one) > 1 and np.sort(s, 1)[:, 1].max() < 0.008, len(one))
u = np.stack(np.meshgrid(*[np.linspace(-0.02, 0.02, 41)] * 2), 2).reshape(-1, 2)
through = lambda x, s, a: 1 - np.prod([1 - o * np.exp(-0.5 * (((u - p[:2]) / k[:2]) ** 2).sum(1)) for p, k, o in zip(x, s, a)], 0)
was = through([np.zeros(3)], [np.array([0.010, 0.008])], [0.5])
gone = np.sqrt(((through(one, s[j == 0], a_[j == 0]) - was) ** 2).sum() / (was**2).sum())
expect("they let as much light through as the one did", gone < 0.22 and a_[j == 1] == 0.9, round(float(gone), 3))
expect("its parts lie in its own plane, about its middle", np.abs(one[:, 2]).max() < 1e-9 and np.abs(one.mean(0)).max() < 1e-9)

# a shirt, and none
n = 400
at_ = np.c_[rng.uniform(-0.1, 0.1, n), np.full(n, -0.1), np.r_[np.full(200, 0.5), rng.uniform(0.15, 0.3, 200)]]
skin = lambda chest: dict(x=at_, n=np.tile([0.0, -1, 0], (n, 1)), head=np.arange(n) < 200, tone=np.r_[np.tile([60.0, 45, 36, 1], (200, 1)), np.tile([*chest, 1.0], (200, 1))][:, None])
expect("a shirt is told from a bare chest, in the light and in shade", not bare(skin([30, 90, 60])) and bare(skin([62, 44, 35])) and bare(skin([20, 15, 12])))
two = lambda a, b, dim=1.0: skin(a) | dict(tone=np.concatenate([skin(a)["tone"], skin(b)["tone"] * np.where(at_[:, 2] < 0.4, dim, 1)[:, None, None]], 1))
expect("a camera that saw skin is not outvoted, unless it saw next to no light of it", bare(two([30, 90, 60], [62, 44, 35])) and bare(two([30, 90, 60], [62, 44, 35], 0.125)) and bare(two([30, 90, 60], [62, 44, 35], 0.1)) and not bare(two([30, 90, 60], [62, 44, 35], 0.02)))
edge = two([30, 90, 60], [62, 44, 35])
edge["tone"] = edge["tone"] / edge["tone"][..., 3:] * np.where(at_[:, 2] < 0.4, 1.0, 2.0)[:, None, None] * np.array([10.0, 1.0])[None, :, None]  # whole numbers: the sums are exact
expect("just a tenth of the light is enough", bare(edge))
none = skin([30, 90, 60])
none["tone"][:200] = 0
expect("with no face to go by it counts as bare, and nothing is made up", bare(none))

# colours
skin_, shirt = torch.tensor([[0.45, 0.29, 0.23]]), torch.tensor([[0.8, 0.4, 0.1]])
most = torch.tensor([[0.12]])
hue = lambda c: (c / c.sum(1, keepdim=True))[0]
expect("skin before a shirt keeps its hue", (hue(tinted(shirt, skin_, most)) - hue(skin_)).abs().max() < 0.03, hue(tinted(shirt, skin_, most)).numpy().round(3))
expect("a strap on it may be black", tinted(0.4 * skin_, skin_, most).allclose(0.4 * skin_))
expect("but not a finger", tinted(0.2 * skin_, skin_, most, torch.tensor([[0.1]])).norm() > skin_.norm() - 0.121)
seen = believed(torch.tensor([0.0, 0.3, 3.0, 30.0]))
expect("seen at a slant or not at all it stays as it came, seen squarely the pictures decide", seen[0] == 0 and seen[1] < 0.02 and abs(seen[2] - 0.5) < 1e-6 and seen[3] > 0.98, seen.numpy().round(3))
dim = torch.tensor([[0.0, 0.025, 0.0]])
expect("nor does what is all but black take another", (tinted(dim, skin_, most) - tinted(dim, skin_, most).mean()).abs().max() < 0.015, tinted(dim, skin_, most).numpy().round(3))
expect("and may be lit", torch.allclose(tinted(1.2 * skin_, skin_, most), 1.2 * skin_))

# pictures
im = fit(np.zeros((300, 90, 3), np.uint8))
expect("a picture fits whole on white", im.shape == (H, W, 3) and (im[:, 0] == 255).all() and (im[H // 2, W // 2] == 0).all() and (im[:, W // 2] == 0).all())
rows = [(1.0, np.array([0.0, 0]), "a"), (0.99, np.array([0.01, 0]), "a again"), (0.4, np.array([2.0, 0]), "from the side")]
expect("the second picture is one unlike the first", spread(rows, 2) == ["a", "from the side"], spread(rows, 2))
K = np.array([[500.0, 0, 180], [0, 500, 320], [0, 0, 1]])
ball = rng.normal(size=(500, 3))
ball = 0.1 * ball / np.linalg.norm(ball, axis=1, keepdims=True) + [0, 0, 1]
m = outline(ball, np.eye(3), np.zeros(3), K, (640, 360))
expect("the outline of a ball a metre off", abs((m > 0).sum() / (np.pi * 50**2) - 1) < 0.06, int((m > 0).sum()))
expect("and none for one the camera stands in", outline(ball - [0, 0, 1], np.eye(3), np.zeros(3), K, (640, 360)) is None)
print("failed" if fails else "all passed", fails)
sys.exit(fails > 0)
