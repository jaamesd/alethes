"""Whether the light in the glass is told from a picture, burnt-out places and strangers in it or not, and only from what lies in the glass.   PYTHONPATH=.:scene .venv-scene/bin/python tests/test_inglass.py"""
import numpy as np

from scene.inglass import drawn, faces, pane, relit, smooth, tone

rng = np.random.default_rng(0)
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", what)


x = rng.uniform(0.1, 0.9, (4000, 3))
y = x * [0.6, 0.55, 0.5] + rng.normal(0, 0.01, x.shape)
check("a gain for each colour", np.abs(tone(x, y)[:3] - [0.6, 0.55, 0.5]).max() < 0.03 and abs(tone(x, y)[3]) < 0.01)
odd = y.copy()
odd[:400] = 0.9
check("a tenth that is something else changes little", np.abs(tone(x, odd)[:3] - [0.6, 0.55, 0.5]).max() < 0.05)
up = tone(x, np.minimum(x * 1.5, 1.0))
check("burnt-out places do not pull it down", np.abs(up[:3] - 1.5).max() < 0.08)
check("nothing to tell leaves it as it is", np.allclose(tone(np.zeros((500, 3)), np.zeros((500, 3)))[:3], 1))

t = np.arange(60) / 15
v = np.tile([0.6, 0.6, 0.6, 0.0], (60, 1))
v[30] = [2.0, 2, 2, 0]
check("one odd picture does not flicker", smooth(t, v, t)[:, :3].max() < 0.7)

s = dict(unit_m=0.5, wall=dict(corner=[-1, -1, 4], right=[2, 0, 0], down=[0, 2, 0]), glass=dict(front=[[1.0, 0.5, 0, 0.1, 1, 1, 1, 0.9, 1, 1.1]]))
mask = np.zeros((101, 101), np.uint8)
mask[20:81, 20:81] = 255  # a frame a fifth wide
K = np.array([[800.0, 0, 360], [0, 800, 640], [0, 0, 1]])
got = pane(s, mask, np.eye(3), np.zeros(3), K, 90, 160)
check("its middle is glass, its frame and the wall are not", got[80, 45] and not got[80, 45 + 17] and not got[80, 2] and not got[2, 45])

now = relit(s, dict(front=np.array([[0.6, 0.5, 0.4, -0.02]])))["glass"]["front"][0]
check("the room's light is put in and the person's let be", np.allclose(np.array(now[4:7]) * now[0], [0.6, 0.5, 0.4], atol=1e-3) and now[2] == -0.02 and [now[i] for i in (1, 3, 7, 8, 9)] == [0.5, 0.1, 0.9, 1, 1.1])

for _ in range(2):  # joined again it stays as it is
    s = relit(s, {}, {}) if _ else relit(s, dict(front=np.array([[0.6, 0.5, 0.4, -0.02]])), dict(front=np.array([[0.3, 0.2, 0.1, 0.0]])))
check("a body's own light comes after the rest", len(s["glass"]["front"][0]) == 13 and s["glass"]["front"][0][10:] == [0.3, 0.2, 0.1])

alone = relit(dict(glass=dict(front=[[1.0, 0.5, 0, 0.1, 1, 1, 1, 0.9, 1, 1.1]])), {}, dict(front=np.array([[0.3, 0.2, 0.1, 0.0]])))["glass"]["front"][0]
check("and is put in where the room's could not be told", alone[:10] == [1.0, 0.5, 0, 0.1, 1, 1, 1, 0.9, 1, 1.1] and alone[10:] == [0.3, 0.2, 0.1])
none = relit({}, {}, dict(front=np.array([[0.3, 0.2, 0.1, 0.0]] * 3)))["glass"]["front"]
check("also where that camera had no record, or one without tints", none == [[1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0.3, 0.2, 0.1]] * 3 and len(relit(dict(glass=dict(front=[[1.0, 0.5, 0, 0.1]])), {}, dict(front=np.array([[0.3, 0.2, 0.1, 0.0]])))["glass"]["front"][0]) == 13)
seen = relit(dict(own=dict(front=[[0.5, 0.4, 0.3, 0.02, 0.6, 0.6, 0.6, 0.03]])), {}, dict(front=np.array([[0.3, 0.2, 0.1, 0.0]])))["glass"]["front"][0]
check("without a wall the room keeps the light it was seen in", np.allclose(np.array(seen[4:7]) * seen[0], [0.5, 0.4, 0.3], atol=1e-3) and seen[2:4] == [0.02, 0.03])
plain = tone(np.full((900, 3), 0.2), np.full((900, 3), 0.08), shift=False)
check("a gain alone is the whole of it", abs(plain[3]) < 1e-6 and np.abs(plain[:3] * 0.2 - 0.08).max() < 0.01)

two = np.array([[128.0, 128], [255, 128], [128, 1], [0, 0]])
check("sides are read as the viewer reads them", np.allclose(faces(two), [[0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, 0]], atol=0.02))

# a white wall two units away, filmed from this side
g = np.stack(np.meshgrid(np.linspace(-0.9, 0.9, 60), np.linspace(-0.9, 0.9, 60)), -1).reshape(-1, 2)
rows = np.zeros((len(g), 20), np.uint8)
rows[:, :6] = ((np.c_[g, np.full(len(g), 0.5)] + 1) / 2 * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
rows[:, 6:9], rows[:, 9], rows[:, 10], rows[:, 14:17] = round((np.log(0.04) + 12) / 16 * 255), 255, 127, round((0.6 + 0.25) / 1.5 * 255)
p = dict(low=[-1.0, -1, -1], high=[1.0, 1, 1])
for name, side, want in (("a wall seen from its filmed side is there, in its colour", [128, 128], 0.6), ("from behind it is not", None, 0.0)):
    rows[:, 18:] = side or [255, 255]  # 255, 255 folds over to the far side
    colour, solid = next(drawn(rows, p, 1.0, np.array([np.diag([1.0, -1, -1])]), np.array([[0.0, 0, 2.5]]), K[None], 90, 160))
    check(name, abs(colour[80, 45].mean() - want) < 0.03 and abs(np.squeeze(solid)[80, 45] - (want > 0)) < 0.05)
rows[:, 18:] = 0
half = np.sqrt(0.5)
colour, solid = next(drawn(rows, p, 1.0, np.array([np.diag([1.0, -1, -1])]), np.array([[0.0, 0, 2.5]]), K[None], 90, 160, lambda n, x: (x[:, [2, 1, 0]] * [1, 1, -1] - [0.5, 0, 0], np.tile([half, 0, half, 0], (len(x), 1)), np.ones(len(x)))))
check("a body is drawn as it stood: turned a quarter round, the wall is seen edge on", np.squeeze(solid)[80].max() > 0.5 and (np.squeeze(solid)[80] > 0.5).sum() < 25)
rows[:, 18:] = [128, 128]
for turn, want in (([1.0, 0, 0, 0], 1.0), ([0, 0, 1.0, 0], 0.0)):  # its filmed side to the camera, then half round
    _, solid = next(drawn(rows, p, 1.0, np.array([np.diag([1.0, -1, -1])]), np.array([[0.0, 0, 2.5]]), K[None], 90, 160, lambda n, x: (x, np.tile(turn, (len(x), 1)), np.ones(len(x)))))
    check(f"a body's piece turned {'to' if want else 'away from'} the camera is {'there' if want else 'not'}", abs(np.squeeze(solid)[80, 45] - want) < 0.05)
rows[:, 18:] = 0
_, solid = next(drawn(rows, p, 1.0, np.array([np.diag([1.0, -1, -1])]), np.array([[0.0, 0, 2.5]]), K[None], 90, 160, lambda n, x: (x, np.tile([1.0, 0, 0, 0], (len(x), 1)), np.zeros(len(x)))))
check("and what this way of holding does not show is left out", np.squeeze(solid).max() < 0.01)
assert not bad
