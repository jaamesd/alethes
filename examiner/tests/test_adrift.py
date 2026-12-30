"""Whether skin left behind beside the body is found, and a limb with gaps is not, told by made-up pieces.   PYTHONPATH=.:scene .venv-scene/bin/python tests/test_adrift.py"""
import numpy as np

from scene.join import adrift, groups, lone

rng = np.random.default_rng(0)
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", what)


ball = lambda n, at, r: np.array(at) + rng.normal(size=(n, 3)) * r / 3
trunk = np.c_[rng.uniform(-0.2, 0.2, 20000), rng.uniform(-0.3, 0.3, 20000), rng.normal(0, 0.002, 20000)]
arm = np.c_[rng.uniform(0.24, 0.5, 3000), rng.uniform(-0.04, 0.04, 3000), rng.normal(0, 0.002, 3000)]  # 4 cm of air at the shoulder
patch, pile = ball(40, (0.26, 0.2, 0), 0.01), ball(21, (-0.26, 0, 0), 0.006)
bridge = np.c_[np.linspace(-0.2, -0.24, 5), np.zeros((5, 2))]  # a few wisps to the pile
x = np.r_[trunk, arm, patch, pile, bridge]
wide = np.r_[np.full(len(x) - 26, 0.002), np.full(21, 0.01), np.full(5, 0.002)]
of = np.repeat(np.arange(5), [len(trunk), len(arm), len(patch), len(pile), len(bridge)])

g = groups(x, wide)
check("wisps tie the pile to the trunk", g[of == 3][0] == g[0])
check("the pile is still found", lone(x, wide, 2 * np.pi * wide**2)[of == 3].all())
check("nothing of trunk or arm is", not lone(x, wide, 2 * np.pi * wide**2)[of < 2].any())

# the same as a scene file has them: two ways of holding, and the patch lies on the trunk in the first
low, high = x.min(0) - 0.1, x.max(0) + 0.1
rows = np.zeros((len(x), 20), np.uint8)
rows[:, :6] = np.round((x - low) / (high - low) * 65535).astype("<u2").view(np.uint8).reshape(-1, 6)
rows[:, 6:9] = np.round((np.log(np.c_[wide, wide, wide / 10]) + 12) / 16 * 255)
rows[:, 9], rows[:, 17] = 255, 0b1111
rest = np.array([[0.26, 0.2, 0.0], [0, 0, 0], [-0.2, 0, 0], [0.1, -0.2, 0], [0.4, 0, 0]])
path = np.zeros((20, len(rest), 7), "<i2")
path[..., 0] = 32767
to = np.broadcast_to(rest, (20, len(rest), 3)).copy()
to[:10, 0, 0] = 0.15
path[..., 4:] = np.round((to - low) / (high - low) * 65534 - 32767)
s = {"unit_m": 1.0, "body": {"low": low.tolist(), "high": high.tolist(), "count": len(x), "size": 20},
     "nodes": {"rest": rest.ravel().tolist(), "reach": [0.01, 0.05, 0.05, 0.05, 0.05], "times": list(range(20)), "hold": [0] * 10 + [1] * 10, "low": low.tolist(), "high": high.tolist()}}
gone = adrift(rows, s, path.tobytes(), np.zeros(len(x), bool))
check("a patch is kept while it lies on the body", not gone[of == 2, 0].any())
check("and hidden once it is left behind", gone[of == 2, 1].all())
check("trunk and arm stay whole", not gone[of < 2].any())
check("what is spared stays", not adrift(rows, s, path.tobytes(), np.ones(len(x), bool)).any())
print("ADRIFT", "WRONG" if bad else "OK")
raise SystemExit(bad > 0)
