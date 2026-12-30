"""Pictures of a quick turn, scene/frame.py. .venv-scene: test_passing.py"""
import os, sys, tempfile
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scene.frame import before_glass, filmed, on_lens, outlined, passing

bad = 0


def expect(what, ok):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what)


t = np.arange(12) / 5
seen = np.array([[40, 40, 5, 0, 0, 30, 0, 0, 0, 0, 0, 0], [0] * 5 + [0, 3] + [0] * 5])
expect("what lies between two fixes is placed, what comes after the last is not", passing(seen, t) == [2, 3, 4])
seen[1, 11] = 20
expect("nor what lies between two far apart", passing(seen, t, gap=1) == [2, 3, 4])
expect("either camera's fix counts", passing(seen, t) == [2, 3, 4, 6, 7, 8, 9, 10])
expect("without a fix there is nothing", passing(np.zeros((2, 12)), t) == [])

# a mirror at z = 0 seen from 0.25 before it, its normal into the room; rays by their depth
m, C = np.array([0, 0, 1.0]), np.array([0, 0, 0.25])
ray = np.array([[0.2, 0, -1.0], [1, 0, -0.25], [1, 0, -0.25], [1, 0, 0], [0.5, 0, 1]])
z = np.array([0.24, 0.6, 1.4, 5, 5.0])
expect("on the glass or behind it may be a reflection, before it or away from it is not", before_glass(z, ray, C, m, 0.0).tolist() == [False, True, False, True, True])
with tempfile.TemporaryDirectory() as w:
    os.mkdir(w + "/person")
    for name, size in (("f0001", 30), ("b0002", 30), ("f0003", 2)):
        cv2.imwrite(f"{w}/person/{name}.png", np.pad(np.full((size, size), 255, np.uint8), (0, 100 - size)))
    expect("the person is there where either camera outlines them, a few stray dots aside", outlined(w, ["f", "b"], 6) == [1, 2])
    cv2.imwrite(w + "/on_lens_f.png", np.pad(np.full((40, 40), 255, np.uint8), (0, 60)))
    expect("a finger on the lens is no person", outlined(w, ["f", "b"], 6) == [2])

# a textured room sliding by under a plain ceiling, with and without a soft fingertip at the lower edge
rng = np.random.default_rng(3)
world = cv2.GaussianBlur(cv2.resize(rng.integers(20, 235, (90, 90, 3), np.uint8), (1440, 1440), interpolation=cv2.INTER_NEAREST), (0, 0), 1.5)
v, u = np.mgrid[0:640, 0:360]
tip = 1 / (1 + np.exp((np.hypot(u - 170, (v - 690) * 1.0) - 130) / 6))[..., None]


def film(finger):
    for k in range(60):
        x = world[(k * 13) % 700 :, (k * 29) % 1000 :][:640, :360].astype(np.float32).copy()
        x[: 200 + int(90 * np.sin(k * 0.7))] = 170  # its edge moves as the phone does
        lit = np.array([150, 160, 235]) * (0.8 + 0.2 * np.sin(k))
        yield (x * (1 - tip) + tip * lit if finger else x).astype(np.uint8)


found, truth = on_lens(film(True)), tip[..., 0] > 0.5
expect("a fingertip on the lens is found, nearly all of it and little else", found is not None and (found & truth).sum() > 0.97 * truth.sum() and (found & (tip[..., 0] < 0.02)).mean() < 0.03)
expect("a plain ceiling is not taken for one", on_lens(film(False)) is None)


def shirt():
    """The same room, and before it a plain shirt that keeps its place in the picture, its edge as sharp as the lens draws it"""
    on = cv2.GaussianBlur((np.hypot(u - 170, v - 690) < 230).astype(np.float32), (0, 0), 1)[..., None]
    for x, k in zip(film(False), range(60)):
        yield (x * (1 - on) + on * np.array([70, 90, 85]) * (0.9 + 0.1 * np.sin(k)) * (1 - 0.0008 * (v - 460))[..., None]).clip(0, 255).astype(np.uint8)


expect("nor a plain shirt with a sharp edge", on_lens(shirt()) is None)
edge = np.full((640, 360, 3), 205, np.uint8)
expect("nor a hard edge, wherever it falls", all(on_lens([np.vstack([edge[:k], edge[k:] // 3])] * 30) is None for k in range(508, 516)))
free = filmed(1, (180, 320), (360, 640), cover=truth)
expect("what is covered was not filmed", (free == ~truth).all())
half = filmed(2, (180, 320), (360, 640), cover=truth)
expect("and shrinks with the picture", half[320, 180] and not half[478, 175] and not half[600, 180])
print("PASSING", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
