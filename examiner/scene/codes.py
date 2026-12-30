"""The phone's own marks in the mirror: the finder patterns of its two QR codes for the front camera, its LED for the back one.

.venv: codes.py BUNDLE FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json

import cv2
import numpy as np

from shared import picture
from shared import rigid

d, w = sys.argv[1:3]
capture = json.load(open(d + "/capture.json"))
report = json.load(open(d + "/report.json"))
layout = rigid.Layout(capture)
n = len(np.load(w + "/times.npz")["t"])
which = {text: k for text, (_, k) in picture.symbol_index(sorted(report["structural"]["slots"], key=lambda s: s["index"])).items()}
session = report["session"]


def fits(loc):  # one symbol's corners are rough: only frames that show both, and in a mirror, may say where the mirror is
    if not loc or isinstance(loc, tuple) or not loc["located"] or loc["single"] or not loc["mirrored"]:
        return False
    e = np.linalg.norm(rigid.apply_h(loc["h"], loc["layout_points"]) - loc["image_points"], axis=1)
    return np.sqrt((e**2).mean()) < 1.5


gray, found = {}, {}
read = 0
if layout.metric:
    for i in range(n):
        im = cv2.imread(f"{w}/images/f{i:04d}.jpg")
        gray[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ours = [(which.get(t), q) for t, q in picture.read_qr(im) if picture.is_alethes_qr(t, session)]
        read += bool(ours)
        if ours:
            loc = rigid.locate(gray[i], ours, layout)
            if fits(loc):
                found[i] = loc
    # a code caught between two patterns cannot be read, but its finder patterns stay where they are
    for way in (1, -1):
        for i in range(n)[::way]:
            if i in found and 0 <= i + way < n and i + way not in found:
                loc = picture.follow_screen(gray[i], gray[i + way], found[i]["h"], True, layout)
                if fits(loc):
                    found[i + way] = loc
marks = [(i, *u, *p) for i in sorted(found) for u, p in zip(found[i]["image_points"], found[i]["layout_points"])]



def bright(im):  # every small white spot: which of them is the LED is known only once the mirror's place is
    white = im.min(axis=2)
    _, _, st, at = cv2.connectedComponentsWithStats((white >= 235).astype(np.uint8), 8)
    out = []
    for (x, y, bw, bh, area), c in zip(st[1:], at[1:]):
        if 12 <= area <= 0.01 * white.size and max(bw, bh) < 2.5 * min(bw, bh) and area > 0.45 * bw * bh:
            out.append((*c, area))
    return sorted(out, key=lambda q: -q[2])[:12]


spots = []
if os.path.exists(w + "/images/b0000.jpg"):
    for i in range(n):
        im = cv2.imread(f"{w}/images/b{i:04d}.jpg")
        spots += [(i, *q) for q in bright(im)] if im is not None else []
# what the screen and the LED showed, for the picture of the phone: when, the two codes' squares, the LED's level
t0 = float(np.load(w + "/times.npz")["wall0"])
squares, places = [], {}


def square(text):
    if not text:
        return -1
    if text not in places:
        try:
            a = np.array(picture.zxingcpp.create_barcode(text, picture.zxingcpp.BarcodeFormat.QRCode, ec_level="L").to_image(scale=1, add_quiet_zones=False))
        except Exception:
            return -1
        if a.shape != (21, 21):
            return -1
        places[text] = len(squares)
        squares.append(np.packbits(a < 128).tobytes().hex())
    return places[text]


extra, drawn = capture.get("extra") or {}, None
if extra.get("qr_drawn_spans") is not None and extra.get("first_video_wall_ms"):  # the codes are put away while the screen lights a face
    try:
        drawn = [[extra["first_video_wall_ms"] + 1000 * float(q[k]) for k in ("from_pts_s", "to_pts_s")] for q in extra["qr_drawn_spans"]]
    except (KeyError, TypeError, ValueError):
        print("when codes were drawn is told in no usable way")
emitters = report["structural"].get("emitters", 7)
shown = {"t": [], "codes": [], "led": [], "rgb": []}
now = [-1, -1]
for s in sorted(report["structural"]["slots"], key=lambda s: s["index"]):
    if s.get("qr2"):
        now = [square(s["qr"]), square(s["qr2"])]
    else:
        now[int(s.get("symbol", 0))] = square(s.get("qr"))
    shown["t"].append(round((s["t_ms"] - t0) / 1000, 3))
    out_ = not emitters & 2 or (drawn is not None and not any(a <= s["t_ms"] + 30 < b for a, b in drawn))
    shown["codes"].append([-1, -1] if out_ else list(now))
    shown["rgb"].append([s.get("rgb") or [0, 0, 0], s.get("rgb2") or s.get("rgb") or [0, 0, 0]] if emitters & 1 else [[0, 0, 0], [0, 0, 0]])
    shown["led"].append(round(float(s.get("torch_level") or 0.0), 3) if emitters & 4 else 0.0)
late = (report.get("frame_bounds") or {}).get("display_latency_ms")  # from a pattern's time until a camera has it, as the examiner measured
json.dump({**shown, "squares": squares, "late": 0.005 if late is None else max(0.0, late / 1000)}, open(w + "/shown.json", "w"))
np.savez(
    w + "/codes.npz",
    marks=np.array(marks, float).reshape(-1, 5),
    spots=np.array(spots, float).reshape(-1, 4),
    device=str(capture.get("device_model") or ""),
    screen=[(capture.get("screen") or {}).get(k) or 0.0 for k in ("width_mm", "height_mm")],
)
print("codes read in", read, "pictures, placed in", len(found), "with", len(marks), "marks; bright spots", len(spots))
