"""The small parts that decide what the 3D fits learn from, and the score of what the viewer draws. .venv-scene: test_seen.py"""
import os
import tempfile

import cv2
import numpy as np

import seen
from scene.parts import CHAIR, chair_of, same_place
from scene.split import hands_shown, heads, kept_out, put_aside, write_anew

fails = 0


def expect(name, ok):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", name)


k = kept_out(np.arange(80))
expect("one instant in eight is kept out, and never two in a row", k.sum() == 10 and not (k[1:] & k[:-1]).any())
expect("none when told so", not kept_out(np.arange(80), 0).any())

score = np.zeros((40, 133))
score[:3, 91:112] = 5  # the left hand in three pictures of forty
shown = hands_shown(np.arange(40), score, np.zeros(40, int), 1, 0).tolist(), hands_shown(np.arange(40), score, np.zeros(40, int), 1).tolist()
score[4, 91:112] = score[12, 91:112] = score[20, 112:133] = 9
expect("what is kept out does not decide which hands are shown", hands_shown(np.arange(40), score, np.zeros(40, int), 1).tolist() == shown[1] and hands_shown(np.arange(8), np.full((8, 133), 5.0), np.zeros(8, int), 1).all())
behind = np.zeros((40, 133)), np.repeat([0, 1], 20)  # no point scores: every fingertip is behind the phone
expect("a hand followed on the phone counts as in view, and only that one", hands_shown(np.arange(40), *behind, 2, 8, ["L", ""]).tolist() == [[True, False], [False, False]])
with tempfile.TemporaryDirectory() as d:
    now = d + "/headpose.npz"
    np.savez(now, X=np.arange(3))
    before = np.load(heads(d))["X"].tolist()
    put_aside(now, d + "/headpose0.npz")
    there = os.path.exists(now)
    write_anew(now, X=np.arange(5))
    put_aside(now, d + "/headpose1.npz")
    write_anew(now, X=np.arange(7))
    expect("the rig reads the same head whenever it starts, and none is ever missing", there and before == np.load(heads(d))["X"].tolist() and len(np.load(now)["X"]) == 7)

part = np.zeros((400, 300), np.uint8)
part[50:200, 100:200], part[200:400, 60:240] = 3, 23  # a face over clothes
seat, wall, face = (np.zeros(part.shape, bool) for _ in range(3))
seat[260:400, 0:120], wall[:, :], face[60:180, 90:210] = True, True, True
got = chair_of(np.zeros((3, 4)), [0.4, 0.9, 0.9], [seat, wall, face], part)
expect("a chair is taken out of the clothes, the face or the whole room is no chair", (got == seat).all())
expect("an unsure one is none", not chair_of(np.zeros((1, 4)), [0.2], [seat], part).any())
expect("its number is no part of a body", CHAIR > 28)
chairs, toilets = [[400, 890, 560, 1210], [0, 185, 45, 306]], [[404, 887, 560, 1209], [0, 100, 700, 1200]]
expect("a chair that also goes by toilet is none, one beside a person taken for a toilet stays", same_place(chairs, toilets).tolist() == [True, False])
expect("without a toilet every chair stays", not same_place(chairs, []).any() and len(same_place([], toilets)) == 0)

g = np.random.default_rng(0)
im = cv2.GaussianBlur((g.random((1280, 720, 3)) * 24).astype(np.uint8), (0, 0), 3)  # a very dark picture
who = np.hypot(np.arange(1280)[:, None] - 640, np.arange(720)[None] - 360) < 250
use, hand = np.ones(who.shape, bool), np.zeros(who.shape, bool)
small = lambda a: cv2.resize(a, (360, 640), interpolation=cv2.INTER_AREA)
same, _ = seen.compare(small(im), im, who, use, hand)
half, _ = seen.compare((small(im) * 0.5).astype(np.uint8), im, who, use, hand)
none, _ = seen.compare(np.zeros((640, 360, 3), np.uint8), im, who, use, hand)
raw = -10 * np.log10(((im / 255.0) ** 2).mean())
expect(f"nothing drawn scores nothing, however dark the picture ({raw:.0f} dB as filmed, {none['person'][0]:.0f} here)", raw > 25 and none["person"][0] < 12)
expect("the same picture scores high, and half as bright too", same["person"][0] > 35 and half["person"][0] > 22)
face = np.zeros(who.shape, bool)
face[560:720, 280:440] = True
bright = np.clip(im.astype(float) * 6, 0, 255).astype(np.uint8)
gone, dim = small(bright).copy(), small(bright).copy()
gone[280:360, 140:220] = 0
dim[280:360, 140:220] = (dim[280:360, 140:220] * 0.4).astype(np.uint8)
full, off, dark = (seen.compare(x, bright, who, use, face)[0]["hand"] for x in (small(bright), gone, dim))
expect(f"an erased hand scores worse, and one drawn too dark beside the rest too ({full[0]:.0f}, {off[0]:.0f}, {dark[0]:.0f} dB)", full[0] > 30 and off[0] < full[0] - 15 and dark[0] < full[0] - 10)
expect("and as drawn, half as bright is not the same", half["person"][2] < same["person"][2] - 10)
print("SEEN OK" if not fails else f"{fails} failed")
raise SystemExit(bool(fails))
