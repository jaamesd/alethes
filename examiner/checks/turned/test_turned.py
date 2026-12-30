"""The Turn film's rim, its choice of camera and what it belongs to, on made-up pictures; the model itself is not needed.

.venv-scene/bin/python -m checks.turned.test_turned"""
import json
import os
import tempfile

import cv2
import numpy as np

from checks.turned import film as f
from shared import films, made

bad = 0


def check(ok, says):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", says)


rng = np.random.default_rng(1)
picture = np.full((f.HIGH, f.WIDE, 3), 180, np.uint8)
picture[600:, :] = (40, 90, 60)
cover = np.ones((f.HIGH, f.WIDE), np.float32)
for y in range(600):
    cover[y, : int(80 + 15 * np.sin(y / 9) + rng.uniform(0, 8))] = 0
cover[300:330, 260:300] = 0
torn = (picture * cover[..., None]).astype(np.uint8)
out = f.ended(torn, cover)
rows = out[100:500, :, 0].astype(float)
check(np.abs(np.diff(rows[:, :150], axis=0)).max() < 12 and np.abs(np.diff(rows[:, :250], axis=1)).max() < 12, "a torn rim becomes a soft one, without a step in any direction")
check(rows[:, 0].max() < rows[:, 120].min() and rows[:, 150].min() > 170, f"it fades to dark outwards: {rows[:, 0].mean():.0f}, and {rows[:, 150].mean():.0f} where the picture is")
check((out[300:330, 260:300] == torn[300:330, 260:300]).all() and (out[800:] == torn[800:]).all() and (out[:, 250:] == torn[:, 250:]).all(), "a hole inside, and rows with nothing missing, stay as they are")
check(f.ended(picture, np.ones_like(cover)) is picture, "a whole picture is not touched")
mirrored = f.ended(torn[:, ::-1], cover[:, ::-1])
check(np.abs(mirrored[:, ::-1].astype(int) - out).max() <= 1, "either side alike")
t = np.r_[np.arange(0, 1, 1 / 60), np.arange(2, 3, 1 / 60)]
got = t[f.due(t)]
check(len(got) == 20 and np.diff(got).min() > f.STEP - 1e-3, f"ten pictures a second, none for a gap: {len(got)}")

with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/work")
    for name in ("video.mp4", "video2.mp4"):
        w = cv2.VideoWriter(f"{d}/work/{name}", cv2.VideoWriter_fourcc(*"mp4v"), 60, (72, 128))
        [w.write(np.full((128, 72, 3), 9 * i, np.uint8)) for i in range(9)]
        w.release()
        films.keep(f"{d}/work/{name}", 1e6 + np.arange(9) * 1000 / 60)
    def say(*parts):
        with open(d + "/report.json", "w") as q:
            json.dump({"content": {"stretches": [{"situation": k, "from_s": v} for k, v in parts]}}, q)

    say(("undecided", 0.0), ("reflected", 0.02))
    got = f.chosen(d)
    check({c for _, c, _ in got} == {"back"} and [i for _, _, i in got] == [0, 6], "the front camera saw the mirror: the back one's film is turned, ten pictures a second")
    say(("reflected", 0.0), ("undecided", 0.05), ("direct", 0.09))
    check([c for _, c, _ in f.chosen(d)] == ["back", "front"], "a phone turned round halfway: each time the camera that saw the person")
    told = {**f.source(d), "t": [0.0]}
    check(not f.fits(d, told), "without its film a note counts for nothing")
    open(d + "/work/turned.mp4", "w").close()
    check(f.fits(d, told) and not f.fits(d, {}) and f.fits(d, {**f.source(d), "t": [], "why": "x"}), "with it, it counts; so does one that says why there is none")
    say(("direct", 0.0))
    check(not f.fits(d, told) and {c for _, c, _ in f.chosen(d)} == {"front"}, "another finding of who saw the mirror needs another film")
    os.remove(d + "/work/video.mp4")
    check(f.chosen(d) == [], "a camera that saw only the mirror is never turned")
raise SystemExit(bad > 0)
