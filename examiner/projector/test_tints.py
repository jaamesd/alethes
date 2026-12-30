"""The patches' maps, on made-up ones: test_tints.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tints

bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", what)


def patches(r, c, h, w):
    m = np.zeros((tints.DOWN, tints.WIDE), bool)
    m[r : r + h, c : c + w] = True
    return m


every = lambda h, w: [patches(r, c, h, w) for r in range(tints.DOWN - h + 1) for c in range(tints.WIDE - w + 1)]
check("a square stays where it is, at the edges too", all(np.array_equal(tints.solid(m), m) for m in every(2, 2)))
check("a missing square counts for all it is", all(tints.block(m) == 4 for m in every(2, 2)) and all(tints.block(m) == 9 for m in every(3, 3)))
check("a missing strip counts for nothing", not any(tints.block(m) for h, w in ((1, 1), (1, 2), (2, 1), (1, 6), (6, 1)) for m in every(h, w)))
rand = np.random.RandomState(3).rand(68, 120)
got = dict(follow=rand, chance=0.5)
check("nothing is called lit that does not follow", not (tints.lit(got) & (rand <= 0.5)).any())
# one patch missing in the middle of the rest, for one camera and for both
full = np.full(tints.DOWN * tints.WIDE, 60.0)
hole = full.copy()
hole[patches(3, 5, 2, 2).ravel()] = 0
on, gone = tints.lost(dict(left=hole, right=full))
check("what one camera misses is told of that one", tints.block(gone["left"]) == 4 and not gone["right"].any() and on.all())
check("and what both miss of both", tints.block(np.logical_and(*tints.lost(dict(left=hole, right=hole))[1].values())) == 4)
ok = np.ones((135, 120), bool)
check("no gap where dots are everywhere", tints.gap(ok) == 0)
ok[50:80, 40:60] = False
check("a gap in the middle of them", 0.02 < tints.gap(ok) < 0.06)
ok[:80, 40:60] = False
check("none where they end at the edge", tints.gap(ok) == 0)
x, y = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-0.6, 0.6, 9))
flat = np.stack([x, y, 2 + 0.2 * x - 0.15 * x * x + 0.1 * y], -1).reshape(-1, 3)
deep = flat.copy()
deep[(np.abs(x) < 0.4).ravel(), 2] -= 0.7
check("a bent print is a sheet, a room is none", tints.sheet_off(flat)["typical"] < 0.001 and tints.sheet_off(deep)["off"] > 0.2)
# a wall three metres off, something 1.4 m off before it, and a camera 12 cm beside the projector: what each place sees, and whether light gets there
K = [[1400.0, 0, 959.5], [0, 1400.0, 539.5], [0, 0, 1]]
G = {c: dict(K=K, dist=[0.0] * 5, R=np.eye(3).tolist(), t=[x, 0.01, 0], size=[1920, 1080]) for c, x in (("left", 0.12), ("right", -0.12))}
box = lambda X: (np.abs(X[..., 0] - 0.05) < 0.22) & (np.abs(X[..., 1]) < 0.3)


def looked(side):
    x, y = np.meshgrid((np.arange(480) * 4 + 1.5 - 959.5) / 1400, (np.arange(272) * 1080 / 272 + 1.5 - 539.5) / 1400)
    d, eye = np.stack([x, y, np.ones_like(x)], -1), np.array(G[side]["t"])
    near, far = d * 1.4 - eye, d * 3.0 - eye
    on = box(near)
    lit = on | ~box(far * 1.4 / 3.0)
    return np.where(on[..., None], near, far), lit.reshape(68, 4, 120, 4).mean((1, 3)) > 0.5


for side in tints.SIDES:
    X, on = looked(side)
    bright = np.ones(on.shape)
    points = np.concatenate([looked(c)[0].reshape(-1, 3) for c in tints.SIDES])
    check(f"the {side} camera sees a shadow", (~on).sum() > 60)
    check("which explains itself", tints.holes(G, side, on, bright, points)[0] == [])
    for name, at in (("on the wall", (8, 20)), ("on what stands before it", (30, 60)), ("beside the shadow", (30, 90))):
        cut = on.copy()
        cut[at[0] : at[0] + 5, at[1] : at[1] + 5] = False
        check(f"a small hole {name} does not", max(tints.holes(G, side, cut, bright, points)[0], default=0) >= 15)
    cut = on.copy()
    cut[8:13, 20:25] = False
    dark = bright.copy()
    dark[8:13, 20:25] = 0.01
    check("unless it is black", tints.holes(G, side, cut, dark, points)[0] == [])
    seen = {c: (cut if c == side else np.ones_like(cut), bright, None) for c in tints.SIDES}
    told = dict(stretches=[dict(at=[0, 1], seen=seen, maps={c: {} for c in tints.SIDES})])
    tints.explain(told, G, [(0.5, points)])
    q = told["stretches"][0]
    check("the viewer is told where, only if it counts", ("missing" in q["maps"][side]) == (q["holes"][side] >= tints.HOLE))
    moved = np.zeros(on.shape, bool)
    moved[8:13, 20:25] = True
    check("or a head passed there", tints.holes(G, side, cut, bright, points, moved)[0] == [])
    check("but not if one passed elsewhere", max(tints.holes(G, side, cut, bright, points, np.roll(moved, 40, 1))[0], default=0) >= 15)
# four patches in turn over 5 s: a wall, a head that comes before it half way, a picture pasted over it that stands still
times = np.arange(0, 5.2, 1 / 60)
starts, rng = np.arange(0, 5.2, 0.2), np.random.RandomState(5)
film = np.ones((len(times), 1, 3, 3)) * (0.3 + 0.1 * rng.rand(len(starts), 3)[np.minimum((times / 0.2).astype(int), len(starts) - 1)])[:, None, None]
film[times > 2.6, 0, 1] *= 0.08
film[:, 0, 2] = 0.3
parts = tints.moved(film.astype(np.float32), times)
check("a place that turns from wall to hair has something moving in it", parts.tolist() == [[False, True, False]])
# a face in the middle of a picture, lit all over, not at all, and on one half
def face(on):
    m = np.ones((68, 120), bool)
    m[20:48, 50:70] = on
    maps = {c: dict(across=120, down=68, bits=np.packbits(m).tobytes().hex()) for c in tints.SIDES}
    seen = (np.arange(0, 5, 0.1), np.tile([960.0, 544.0, 130.0, 180.0], (50, 1)))
    return tints.on_face(dict(stretches=[dict(at=[0, 5], maps=maps), dict(at=[5.2, 9], maps=maps)]), dict(left=seen, right=(np.zeros(0), np.zeros((0, 4)))), 1920)


half = np.zeros((28, 20), bool)
half[:, :10] = True
check("a face that takes the colours, one that does not, one that does by half", [round(face(v)["left"], 1) for v in (True, False, half)] == [1.0, 0.0, 0.5])
check("nothing is said of a face nobody saw", face(True)["right"] is None)
print("TINTS OK" if not bad else f"{bad} WRONG")
sys.exit(bad > 0)
