"""The Matches view on made-up points: a turned-over mirror image is a second camera, a person who moved between the pictures is not in the same space.

.venv-scene/bin/python -m checks.matches.test_matches"""
import json
import os
import tempfile

import cv2
import numpy as np

from checks.matches import view
from shared import films

bad = 0


def check(ok, says):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", says)


rng = np.random.default_rng(5)
K = np.array([[600.0, 0, 360], [0, 600, 640], [0, 0, 1]])
ROOM = rng.uniform([-1.5, -1.5, 1.5], [1.5, 1.5, 3.0], (500, 3))
PERSON = rng.normal(size=(500, 3)) * [0.25, 0.35, 0.12] + [0, 0.2, 0.8]
MIRROR = 0.9  # the glass is this far behind the phone's front camera, which looks at it along -z


def seen(x, flip):
    """A camera at the origin: the back one looks along +z; the front one, along -z, sees everything in a mirror at z = -MIRROR"""
    if flip:
        x = np.c_[-x[:, 0], x[:, 1], 2 * MIRROR + x[:, 2]]  # behind the glass, in the front camera's own axes
    p = x @ K.T
    p = p[:, :2] / p[:, 2:]
    if flip:
        p[:, 0] = 719 - p[:, 0]
    return p + rng.normal(size=p.shape) * 0.3


def off(moved, turned=0):
    k = K.copy()
    k[0, 2] = 719 - k[0, 2]
    x = np.r_[ROOM, PERSON]
    c, n, mid = np.cos(np.radians(turned)), np.sin(np.radians(turned)), PERSON.mean(0)
    after = (PERSON - mid) @ np.array([[c, 0, -n], [0, 1, 0], [n, 0, c]]) + mid + moved
    a, b = seen(x, True), seen(np.r_[ROOM, after], False)
    inside = ((a > 0) & (a < [720, 1280]) & (b > 0) & (b < [720, 1280])).all(1)
    person = np.r_[np.zeros(500, bool), np.ones(500, bool)][inside]
    a, b = a[inside], b[inside]
    s = view.spread(a, b)
    e = view.fit(a[s], b[s], k, K)
    return e[1::2], person[s][1::2]


e, me = off([0, 0, 0])
check((e < view.FITS).mean() > 0.97 and me.sum() > 20 and (~me).sum() > 20, f"at one instant room and person fit one space: {100 * (e < view.FITS).mean():.0f} %")
e, me = off([0, 0, 0], 25)
check((e[me] < view.FITS).mean() < 0.6 and (e[~me] < view.FITS).mean() > 0.9, f"a person who turned by 25 degrees does not fit together with the room: {100 * (e[me] < view.FITS).mean():.0f} % and {100 * (e[~me] < view.FITS).mean():.0f} %")
e, me = off([0.04, 0.05, 0.0])
check((e < view.FITS).mean() > 0.9, "one who slid by 6 cm does: another place of the camera explains it as well, so the view proves less than it seems (notes/MATCHES.md)")
a = rng.uniform(0, 700, (400, 2))
e = view.fit(a, rng.uniform(0, 700, (400, 2)), K, K)
check(e is None or (e[1::2] < view.FITS).mean() < 0.2, "points that are not the same do not fit")
check(view.fit(a[:20], a[:20], K, K) is None, "a few points tell nothing")
k = K.copy()
k[0, 2] = 300
one, two = view.fit(PERSON[:, :2] * 200 + 300, PERSON[:, :2] * 200 + 300 + rng.normal(size=(500, 2)), K, K), view.fit(PERSON[:, :2] * 200 + 240, PERSON[:, :2] * 200 + 240 + rng.normal(size=(500, 2)), k, k)
check(0.5 < np.median(one) / np.median(two) < 2, "a lens that is not centred does not change what a pixel is")
s = view.spread(np.r_[rng.uniform(0, 48, (500, 2)), a], np.r_[rng.uniform(0, 48, (500, 2)), a])
check((s < 500).sum() <= (48 // view.CELL) ** 2 and len(s) > 150, "a crowd of points in one corner counts as few")
t = np.arange(0, 3, 1 / 60)
got = view.instants(t, np.r_[t[t < 1], t[t > 2]] + 0.007)
check(all(abs(t[i] - (np.r_[t[t < 1], t[t > 2]] + 0.007)[j]) <= view.APART for i, j in got) and 19 <= len(got) <= 23, f"pictures are paired by the time they were taken, and not where one film has a gap: {len(got)}")

with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/work")
    lens = {"intrinsics": {"fx": 600.0, "fy": 600.0, "cx": 360.0, "cy": 640.0}, "width": 720, "height": 1280}
    with open(d + "/capture.json", "w") as f:
        json.dump({"cameras": [{"position": "front", **lens}, {"position": "back", **lens}]}, f)
    for name, late in (("video.mp4", 0), ("video2.mp4", 8)):
        out = cv2.VideoWriter(f"{d}/work/{name}", cv2.VideoWriter_fourcc(*"mp4v"), 60, (720, 1280))
        for i in range(30):
            out.write(np.full((1280, 720, 3), 8 * i, np.uint8))
        out.release()
        films.keep(f"{d}/work/{name}", 1e6 + late + np.arange(30) * 1000 / 60)
    x = np.r_[ROOM, PERSON]
    front, back = seen(x, True), seen(x, False)
    inside = ((front > 0) & (front < [720, 1280]) & (back > 0) & (back < [720, 1280])).all(1)
    turned = np.c_[719 - front[:, 0], front[:, 1]]
    told = view.look(d, lambda p, q: (turned[inside].copy(), back[inside].copy()))
    p = np.array(told["points"][2])
    filmed = np.c_[front, back][inside]
    near = np.abs(p[:, None, :4] * [0.72, 1.28, 0.72, 1.28] - 0.5 - filmed).max(2).min(1)
    check(len(told["n"]) == 5 and near.max() < 1.0, "points come back in the pictures as filmed, not turned over")
    check((p[:, 4] / 10 < view.FITS).mean() > 0.95 and view.fits(d, told), "and belong to these films")
    saved = open(d + "/capture.json").read()
    with open(d + "/capture.json", "w") as f:
        f.write(saved.replace("600.0", "610.0"))
    check(not view.fits(d, told), "another lens needs new matches")
    with open(d + "/capture.json", "w") as f:
        f.write(saved)
    films.keep(d + "/work/video2.mp4", 1e6 + np.arange(30) * 1000 / 60)
    os.utime(d + "/work/video2.mp4", (1, 1))
    check(not view.fits(d, told) and not view.fits(d, {}) and not view.fits(d, {**told, "stats": told["stats"][:1]}) and not view.fits(d, None), "a film made anew needs new matches")
raise SystemExit(bad > 0)
