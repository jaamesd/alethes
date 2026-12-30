"""checks/solid/solid.py and checks/skin/check.py on gaps, blanks, borderline numbers and missing files, all made up: no footage, no models.

run: .venv-pad/bin/python test_sweep_face.py
"""
import contextlib
import io
import json
import math
import os
import struct
import tempfile
import types
import warnings

import cv2
import numpy as np

from shared import picture
from shared import films
from checks.head import check as head3d
from shared import made
from checks.skin import check as sf
from checks.solid import solid
from checks.solid import check as solid_job

warnings.simplefilter("ignore", RuntimeWarning)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
passed = failed = 0


def check(ok, what):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print("ok  " if ok else "FAIL", what)


# ---------------------------------------------------------------- the phone's sensors

def imu(t, turn=0.0, push=None):
    """Readings at times t: `turn` rad/s about the upright axis, `push` m/s2 sideways as CoreMotion reports it."""
    out = np.zeros((len(t), 14))
    out[:, 0], out[:, 2], out[:, 6] = t, turn, 0.0
    if push is not None:
        out[:, 4] = push / 9.80665
    return out


t = np.r_[np.linspace(0, 1, 60), np.linspace(9, 10, 60)]
g = solid.Gyro(imu(t, turn=1.0))
turned = np.linalg.norm(cv2.Rodrigues(g.r[59].T @ g.r[60])[0])
check(turned < 1e-9, f"no turn is made up for eight seconds without readings ({turned:.2f} rad)")
check(not g.covers(np.array([0.5, 9.5])) and list(g.run_of(np.array([0.5, 5.0, 9.5]))) == [0, -1, 1], "and the two sides of the gap are not taken for one path")
whole = solid.Gyro(imu(np.arange(0, 10, 0.01), turn=0.1))
check(whole.covers(np.array([-0.05, 5.0, 10.0])) and not whole.covers(np.array([0.0, 10.5])), "an unbroken path covers what it did before")

at = np.arange(0, 8, 1 / 15)
swing = np.radians(11.25) * np.sin(2 * np.pi * 0.25 * at)
heads = np.array([cv2.Rodrigues(np.array([0.0, a, 0.0]))[0] for a in swing])
rng = np.random.default_rng(0)
still = solid.Gyro(imu(np.arange(-0.2, 8.2, 0.01), turn=0.001 * np.sin(np.arange(-0.2, 8.2, 0.01))))
fl = solid.follow_gain(heads, np.tile([0.0, 0.0, 350.0], (len(at), 1)) + rng.normal(0, 0.05, (len(at), 3)), at, still)
check(fl["phone_travel_deg"] < 0.5 and not solid.follows(fl), f"a head turning before a still phone does not follow it (travel {fl['phone_travel_deg']:.2f} deg)")


def found(**kw):
    ev = {k: {"status": "cannot_tell", "reason": ""} for k in ("motion", "scale", "light", "glint", "artefacts", "depth", "model")}
    for k, v in kw.items():
        ev[k].update(v)
    return solid.summarise(ev)["status"]


told = lambda gain, corr, travel: found(motion={"status": "pass", "follow": {"gain": gain, "correlation": corr, "phone_travel_deg": travel}})
check(told(1.075, 0.005, 0.1) == "cannot_tell", "a ratio of noises is no reason to call it solid")
check(told(1.075, 0.9, 20.0) == "solid", "a view that follows a phone that moved is")
check(told(1.075, 0.2, 20.0) == "cannot_tell", "one that has little to do with the phone's path is not")
check(told(0.4996, 0.9, 20.0) == "cannot_tell", "a gain of 0.4996 is not 0.5")

sway = lambda t: 0.03 * np.sin(2 * np.pi * 0.6 * t)
fine = np.arange(0, 12, 0.01)
felt = solid.Gyro(imu(fine, push=0.03 * (2 * np.pi * 0.6) ** 2 * np.sin(2 * np.pi * 0.6 * fine)))
place = lambda t: np.c_[1000 * sway(t), np.zeros(len(t)), np.full(len(t), 350.0)]
steady = np.arange(0, 10, 1 / 15)
apart = np.r_[np.linspace(0, 0.5, 10), np.linspace(10, 10.5, 10)]
got = solid.metric_scale(place(steady), steady, felt)
check(got and abs(abs(got["correlation"]) - 1) < 0.05, f"ten seconds of a swaying phone give a size (correlation {got and round(got['correlation'], 2)})")
check(solid.metric_scale(place(apart), apart, felt) is None, "a face seen for two half seconds ten apart does not")
half = steady[(steady < 3.5) | (steady > 6)]
check(solid.metric_scale(place(half), half, felt) is None, "nor for three and a half and four seconds that do not touch")

marks = np.zeros((478, 3))
marks[:468] = solid.CANON
folded = marks[:, :2] * [0.01, 1] + solid._tpl_xy(marks[:1])
blank = types.SimpleNamespace(t=list(np.arange(0, 6, 0.1)), lm=[folded] * 60, h=[np.eye(3)] * 60, tpl=[np.zeros(solid.TPL_SIZE[::-1], np.float32)] * 60)
got = solid.relief_parallax(blank, np.diag([900.0, 900.0, 1.0]), [(np.eye(3), np.array([0, 0, 350.0]))] * 60)
check(got is None, "a face turned so far that no skin shows gives no relief, and stops nothing")


def poses(sizes):
    tape = solid.Tape()
    tape.lm = [marks[:, :2] * s / solid.FACE_MM for s in sizes]
    return tape.face_px


LENS = np.array([[950.0, 0, 540], [0, 950.0, 960], [0, 0, 1]])


def swayed(hz, amp=0.045, along=0.0, size=1.0, noise=0.0, seconds=8.0):
    """What motion_evidence finds of a face 350 mm away while the phone sways; `along`: the metres the face goes with it, 0.1 s behind."""
    path = lambda t, a: a * np.sin(2 * np.pi * hz * t)
    rng, tape = np.random.default_rng(0), solid.Tape()
    tape.t = list(np.arange(0, seconds, 1 / 15))
    for v in tape.t:
        x = marks * size + [0, 0, 350.0 * size] - solid.FRONT.T @ [1000 * (path(v, amp) - path(v - 0.1, along)), 0, 0]
        tape.lm.append(x[:, :2] / x[:, 2:] * 950 + LENS[:2, 2] + rng.normal(0, noise, (478, 2)))
    fine = np.arange(-0.3, seconds + 0.3, 0.01)
    gyro = solid.Gyro(imu(fine, push=path(fine, amp) * (2 * np.pi * hz) ** 2))
    kept = solid.relief_parallax, solid.solve_sheet, solid.background_motion
    solid.relief_parallax, solid.solve_sheet, solid.background_motion = lambda *a: None, lambda *a: None, lambda *a: None
    try:
        return solid.motion_evidence(tape, LENS, "", gyro)[0]
    finally:
        solid.relief_parallax, solid.solve_sheet, solid.background_motion = kept


for hz in (0.6, 1.0, 1.1, 1.2):
    a = swayed(hz)
    check(60 < a["accelerometer"]["eye_spacing_mm"] < 68 and solid.scale_evidence(a)["status"] == "pass", f"eyes 63 mm apart stay so when the phone sways at {hz} Hz ({a['accelerometer']['eye_spacing_mm']:.1f} mm)")
a = swayed(1.1, 0.055, noise=1.0)
check(60 < a["accelerometer"]["eye_spacing_mm"] < 68, f"and with a pixel of noise ({a['accelerometer']['eye_spacing_mm']:.1f} mm)")
a = swayed(0.6, along=0.0135)
b = solid.scale_evidence(a)
check(a["accelerometer"]["eye_spacing_mm"] > 85 and b["status"] == "cannot_tell" == solid.judge_scale(b)["status"], f"a head that sways along with the phone seems {a['accelerometer']['eye_spacing_mm']:.0f} mm wide between the eyes, and is not accused")
eyes = {s: swayed(0.4, 0.09, noise=1.0, seconds=s)["accelerometer"]["eye_spacing_mm"] for s in (5.7, 5.8, 5.9, 6.0, 6.1, 6.2)}
check(all(60 < e < 68 for e in eyes.values()), f"a slow sweep gives the same size however long it is watched ({min(eyes.values()):.1f} to {max(eyes.values()):.1f} mm)")
b = solid.scale_evidence(swayed(0.3, 0.09, noise=1.0))
check(b["status"] != "fail", f"and a slower one does not make a head small ({b['number']:.1f} mm, {b['status']})")
for along in (-0.030, -0.045):
    b = solid.scale_evidence(swayed(0.6, along=along, noise=1.0))
    check(b["number"] < 45 and b["status"] == "cannot_tell" == solid.judge_scale(b)["status"], f"a head that moves {-1000 * along:.0f} mm against a phone's 45 seems {b['number']:.0f} mm between the eyes, and is not accused")
x = np.sin(np.arange(0, 12, 0.02) ** 2 / 3) + 0.4 * np.arange(0, 12, 0.02)
of_pos, of_acc = solid._sway_filters(50.0)
a, b = np.convolve(x, of_pos, "valid"), np.convolve(np.convolve(x, [1, -2, 1], "same") * 2500, of_acc, "valid")
check(np.abs(a - b).max() < 1e-9 * 2500 and np.abs(a).max() > 0.3, "positions and accelerations go through the same filter")
felt = {"correlation": 0.99, "phone_sway_mm": 30.0}
said = lambda e, low, high, **aside: solid.scale_evidence({"accelerometer": {**felt, "eye_spacing_mm": e, "eye_spacing_range_mm": [low, high], "sideways": {**felt, "eye_spacing_mm": e, **aside}}})["status"]
check((said(63, 60, 66), said(63, 44, 66), said(21, 20, 22), said(21, 20, 27), said(40, 39, 41)) == ("pass", "cannot_tell", "fail", "cannot_tell", "cannot_tell"), "a size that a shorter stretch would not give decides nothing")
check([said(21, 20, 22, **q) for q in ({"phone_sway_mm": 2.96}, {"correlation": 0.6}, {"eye_spacing_mm": 40.0}, {"eye_spacing_mm": -5.0})] == ["cannot_tell"] * 4, "nor one that the movement to the side does not give at another time")
b = solid.scale_evidence({"accelerometer": {**felt, "eye_spacing_mm": 21.0, "eye_spacing_range_mm": [20.0, 22.0], "sideways": {**felt, "eye_spacing_mm": 21.0}}})
check(solid.judge_scale(b)["status"] == b["status"] == "fail", "and the stored numbers say the same again")


def reached(seed, times=(4.0,), sweep=0.1, size=1.0, closer=0.055, lean=0.110):
    """The phone comes closer while the head leans to it, 0.12 s behind, at each of `times`; back again at every second."""
    rng, tape = np.random.default_rng(seed), solid.Tape()
    go = lambda t: sum((-1) ** k * (1 + np.tanh((t - at) / 0.16)) / 2 for k, at in enumerate(times))
    phone = lambda t: np.stack([sweep * np.sin(2 * np.pi * t / 8), 0 * t, closer * go(t)], -1)
    tape.t = list(np.arange(0, 8, 1 / 15))
    for v in tape.t:
        x = marks * size + [0, 0, 550.0 * size] + (1000 * ([0, 0, -lean * go(v - 0.12)] - phone(v))) @ solid.FRONT
        tape.lm.append(x[:, :2] / x[:, 2:] * 950 + LENS[:2, 2] + rng.normal(0, 1, (478, 2)))
    fine, h = np.arange(-0.3, 8.3, 0.01), 1e-3
    felt = imu(fine)
    felt[:, 4:7] = -(phone(fine + h) - 2 * phone(fine) + phone(fine - h)) / h ** 2 / 9.80665 + rng.normal(0, 0.003, (len(fine), 3))
    q = solid.metric_scale(np.array([solid.head_pose(l, LENS)[1] for l in tape.lm]), np.array(tape.t), solid.Gyro(felt))
    return solid.scale_evidence({"accelerometer": {**solid._in_mm(q), "eye_spacing_range_mm": [v * solid.IPD_MM for v in q["range"]], "sideways": solid._in_mm(q["sideways"])}})


got = [reached(seed) for seed in range(10)]
check(all(b["number"] < 24 and b["status"] == "cannot_tell" for b in got), f"leaning to the phone as it comes closer accuses nobody ({min(b['number'] for b in got):.1f} to {max(b['number'] for b in got):.1f} mm)")
check(reached(0, times=(2.0, 4.0, 6.0))["status"] == "cannot_tell", "nor in and out and in again")

keep = solid.cv2.solvePnP
solid.cv2.solvePnP = lambda *q, **kw: (False, None, None) if kw.get("flags") == solid.cv2.SOLVEPNP_SQPNP else keep(*q, **kw)
turn, at = solid.head_pose((marks + [0, 0, 550])[:, :2] / (marks + [0, 0, 550])[:, 2:] * 950 + LENS[:2, 2], LENS)
solid.cv2.solvePnP = keep
check(np.abs(at - [0, 0, 550]).max() < 1 and np.abs(turn - np.eye(3)).max() < 0.01, "a picture the first solver gives up on is solved by another and stops nothing")
for hz in (0.6, 1.1):
    a = swayed(hz, size=0.33)
    check(solid.scale_evidence(a)["status"] == "fail", f"a face on a phone's screen is still too small at {hz} Hz ({a['accelerometer']['eye_spacing_mm']:.0f} mm)")
a = swayed(0.8, size=0.33, seconds=5.0)
b = solid.scale_evidence(a)
check(a["accelerometer"]["sideways"] is None and b["number"] < 24 and b["status"] == "cannot_tell" == solid.judge_scale(b)["status"], f"five seconds are too few to say so ({b['number']:.0f} mm)")

check(poses([200.0] * 400 + [70.0] * 200) == poses([70.0] * 200 + [200.0] * 400) > solid.MIN_FACE_PX, "a face's size is that of the whole view, not of its end")

# ---------------------------------------------------------------- the screen's light

COLOURS = [(0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248), (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72)]


def drawn(seed, seconds, every=0.2, start=0.0):
    r, out, a, b = np.random.default_rng(seed), [], 0, 1
    for k in range(int(round(seconds / every))):
        # always another colour, so that every slot is a change
        if k % 2:
            b = (b + int(r.integers(1, 8))) % 8
        else:
            a = (a + int(r.integers(1, 8))) % 8
        out.append({"t_ms": 1000 * (start + every * k), "rgb": COLOURS[a], "rgb2": COLOURS[b]})
    return out


def lit(t, schedule, flat=False, noise=0.0005, share=0.35, seed=0):
    """What a pass over a film leaves of a face before the screen, and its pose."""
    xyz, n = solid._LIGHT_XYZ.copy(), solid._LIGHT_N.copy()
    if flat:
        xyz[:, 2], n[:] = 0, [0, 0, -1]
    r, tr = np.eye(3), np.array([0.0, 0.0, 350.0])
    eu, el = solid.screen_shading(xyz, n, (r, tr), solid.SCREEN_CENTRE_MM)
    up, low = (solid.screen_light(schedule, t, 0.05, key) for key in ("rgb", "rgb2"))
    rng = np.random.default_rng(seed)
    light = 0.5 + share * 350.0 ** 2 * (eu[None, :, None] * up[:, None] + el[None, :, None] * low[:, None])
    skin = 0.3 * light + rng.normal(0, noise, (len(t), len(xyz), 3))
    around = 0.2 + rng.normal(0, noise, (len(t), len(solid._AROUND), 3))
    return types.SimpleNamespace(skin_t=list(t), skin=list(skin), around=list(around)), {"t": t, "r": np.tile(r, (len(t), 1, 1)), "tr": np.tile(tr, (len(t), 1))}


def light(tape, state, schedule, **kw):
    return solid.light_evidence(tape, state, schedule, {"wb_locked": True}, "direct", **kw)


ten, plan = np.arange(0, 10, 1 / 15), drawn(1, 10)
ev = light(*lit(ten, plan), plan)
check(ev["status"] == "pass", f"light on a head ({ev['reason']})")
sheet = light(*lit(ten, plan, flat=True), plan)
check(sheet["status"] == "fail" and "sheet" in sheet["reason"], f"and on a sheet ({sheet['reason']})")

rgb = np.tile(np.array([0.25, 0.15, 0.10]), (120, 1, 1))
rgb[40:46] = -1
ok = solid._measured(rgb, 0.002)
at = np.arange(120) / 15
left = solid._highpass(solid._chroma(rgb, at, ok), at, ok)
check(np.nanmax(np.abs(left)) < 1e-9 and np.isnan(left[40:46]).all(), "a point that leaves the picture for a moment does not change colour")
tape, state = lit(ten, plan)
hole = np.array(tape.skin)
hole[30:36, ::2] = -1
tape.skin = list(hole)
gone = light(tape, state, plan)
check(gone["status"] == "pass" and abs(gone["explained"] - ev["explained"]) < 0.02, f"nor does half a face that does ({gone['explained']:.2f} explained, {ev['explained']:.2f} without)")
corner = solid._sample(np.full((20, 20, 3), 0.4, np.float32), [[-0.3, 5], [19.4, 5], [10, 10]])
check((corner[:2] == -1).all() and np.allclose(corner[2], 0.4), "a colour blended with what lies outside the picture is not a colour")

even = np.concatenate([np.arange(2 * k, 2 * k + 1, 1 / 30) for k in range(5)])
half = light(*lit(even, plan, flat=True), plan)
check(half["status"] == "cannot_tell" and math.isnan(half["map_repeatability"]), "a map that could not be made twice accuses nobody")
judged = lambda **kw: solid.judge_light({"explained": 0.9, "map_repeatability": 0.9, "shading": {"slope": 0.0, "correlation": 0.0}, "screen_share_of_light": 0.3, **kw})[0]
flat = {"slope": 0.0, "range": [-0.02, 0.02], "correlation": 0.0, "slope_in_each_half_of_the_clip": [0.0, 0.0]}
check(judged(halves=flat) == "fail" and judged(halves=flat, map_repeatability=0.5496) == "cannot_tell", "repeatability of 0.5496 is not 0.55")
check(judged(halves={**flat, "range": [-0.1, 0.15]}) == "cannot_tell", "an answer that has a head's shape in some seconds is not a sheet's")
check(judged(shading={"slope": 0.5, "correlation": 0.5}, screen_share_of_light=0.604) == "cannot_tell" and judged(shading={"slope": 0.5, "correlation": 0.5}, screen_share_of_light=0.6) == "pass", "a screen that gives 60.4% of the light is over 60%")

view = np.r_[np.arange(5, 12, 0.1), np.arange(13, 18, 0.1), np.arange(19, 26, 0.1)]
check([(round(float(view[k[0]]), 1), round(float(view[k[-1]]), 1)) for k in solid._settled(view)] == [(5.0, 11.9), (19.0, 25.9)], "a part too short to judge is none")

mine, other = drawn(1, 10, every=0.5), drawn(9, 10, every=0.37, start=0.07)
same = [{**q, "rgb": COLOURS[int(a)], "rgb2": COLOURS[int(b)]} for q, a, b in zip(mine, *np.random.default_rng(4).integers(0, 8, (2, len(mine))))]
wrong = light(*lit(ten, other), mine)
check(wrong["status"] == "cannot_tell" and wrong["steps"]["at_other_times"] >= 3, f"steps at other times are told and accuse nobody ({wrong.get('steps')})")
wrong = light(*lit(ten, same), mine)
check(wrong["status"] == "cannot_tell" and wrong["steps"]["to_other_colours"] >= 3 > wrong["steps"]["at_other_times"], f"nor do those at the right times to other colours ({wrong.get('steps')})")
lags = np.arange(-0.05, 0.301, 0.0167)
near = np.ones(len(ten))
y = sum(solid._drive(mine, ten, 0.05, near))
steps = solid._steps(y, ten, solid._colour_changes(mine), lags, lambda lag: sum(solid._drive(mine, ten, lag, near)))
check(steps[0] > 10 and steps[1:] == (0, 0), f"steps that follow the screen disagree with it nowhere ({steps})")

film = np.arange(0, 10, 1 / 30)
rng, plan, a, b = np.random.default_rng(1), [], 0, 1
for k in range(304):
    a, b = int(rng.integers(8)) if k % 7 == 0 else a, int(rng.integers(8)) if k % 7 == 3 else b
    plan.append({"t_ms": 33 * k, "rgb": COLOURS[a], "rgb2": COLOURS[b]})
above, side = solid._AROUND[:, 1] < -1.05, solid._AROUND[:, 0] < -0.85
rooms = {"a television that lights the room as well": lambda still, lamp: still + lamp,
         "one in a room too dark to be read": lambda still, lamp: 0 * still,
         "one that a steady ceiling does not show": lambda still, lamp: np.where(above[:, None], still, still + 0.5 * lamp + (0.024 * np.sin(2 * np.pi * 0.7 * film))[:, None, None] * [1, 0, -1]),
         "a lamp on one side only": lambda still, lamp: np.where(side[:, None], still + 0.5 * lamp, still),
         "dark walls under a lit ceiling": lambda still, lamp: np.where(above[:, None], still, 0.001 + 0.005 * lamp),
         "light on the face alone": lambda still, lamp: still}
for name, room in rooms.items():
    got = []
    for seed in range(10):
        shows = [{"t_ms": 130 + 700 * k, "rgb": tuple(int(v) for v in c)} for k, c in enumerate(np.random.default_rng(seed).integers(30, 256, (25, 3)))]
        tape, state = lit(film, plan, share=0.005)
        lamp = 0.04 * solid.screen_light(shows, film, 0.05, "rgb")[:, None]
        tape.skin, tape.around = [s + v for s, v in zip(tape.skin, lamp)], list(room(np.array(tape.around), lamp))
        got.append(light(tape, state, plan)["status"])
    check("fail" not in got, f"{name} accuses nobody ({got.count('fail')} of 10)")
shows = [{"t_ms": 9000 + 170 * k, "rgb": tuple(int(v) for v in c)} for k, c in enumerate(np.random.default_rng(15).integers(30, 256, (25, 3)))]
tape, state = lit(film, plan, share=0.005)
lamp = 0.08 * solid.screen_light(shows, film, 0.05, "rgb")[:, None]
room = np.array(tape.around) + np.where(side[:, None], lamp, 0)
room[(film > 9.05)[:, None] & side] = -1
tape.skin, tape.around = [s + v for s, v in zip(tape.skin, lamp)], list(room)
check(light(tape, state, plan)["status"] != "fail", "nor does a side of the room that leaves the picture")
tape, state = lit(film, plan, share=0.005, noise=0.003, seed=1)
lamp = np.zeros((len(film), 1, 3))
lamp[10:-5:10] = [0.10, 0.05, 0.012]
tape.skin, tape.around = list(np.array(tape.skin) + lamp), list(np.array(tape.around) + 0.3 * lamp)
ev = light(tape, state, plan)
check(ev["status"] != "fail" and ev["settled_parts"][0]["seen"] > 20, f"nor a lamp that flashes for one picture ({ev['settled_parts'][0]['seen']} steps)")

four = np.arange(0, 4.5, 1 / 30)
mine = drawn(1, 5)
tape, state = lit(four, mine)
white = [{"t_ms": 1000 * (6 + 0.2 * k), "rgb": (255, 255, 255), "rgb2": (255, 255, 255)} for k in range(60)]
a, b = light(tape, state, mine), light(tape, state, mine + white)
check(abs(a["screen_share_of_light"] - b["screen_share_of_light"]) < 1e-9, "what the screen shows after the view does not make the view darker")
dim = [{**q, "rgb2": tuple(v // 3 for v in q["rgb2"])} for q in mine]
c = light(*lit(four, dim), dim)
check(c["screen_share_of_light"] < 0.85 * a["screen_share_of_light"], f"the lower half of the screen counts too ({c['screen_share_of_light']:.2f} against {a['screen_share_of_light']:.2f})")

late = np.linspace(6, 11, 70)
early = drawn(2, 1.2)
ev = light(*lit(late, early), early)
check(ev["status"] == "cannot_tell" and "seldom" in ev["reason"], "a face seen only after the last colour is no crash")

# a view that follows the screen, but for its last eight seconds, which are lit by something else
thirty = np.arange(0, 30, 1 / 15)
r = np.random.default_rng(1)
mine = [{"t_ms": 1000 * 13 * k / 60, "rgb": COLOURS[int(a)], "rgb2": COLOURS[int(b)]} for k, (a, b) in enumerate(r.integers(0, 8, (139, 2)))]
other = drawn(9, 30, every=0.37, start=0.07)
(tape, state), late = lit(thirty, mine), thirty > 22
foreign = np.array(lit(thirty, other)[0].skin)


def spliced(there=late):
    q = types.SimpleNamespace(skin_t=tape.skin_t, around=tape.around, skin=list(np.where(there[:, None, None], foreign, np.array(tape.skin))))
    ev = light(q, state, mine)
    return ev, found(motion={"status": "pass", "follow": {"gain": 1.0, "correlation": 1.0, "phone_travel_deg": 20.0}}, light=ev)


ev, said = spliced(np.zeros(len(late), bool))
check(ev["status"] == "pass" and said == "solid", "a face that follows the screen throughout is solid")
ev, said = spliced()
check(ev["lit_by_screen"] and ev["status"] == "cannot_tell" and said == "cannot_tell" and ev["steps"]["to_s"] > 22, f"one whose last part shows nothing of it is neither cleared nor accused ({ev['reason']})")
# a lamp comes on and the phone turns its exposure down: the screen's share falls, by a little or to next to nothing
for lamp in (1.0, 5.0, 30.0):
    skin = np.array(tape.skin)
    skin = np.where(late[:, None, None], 0.7 * (skin + lamp * np.array([0.4, 0.3, 0.2])) / (0.7 + 0.4 * lamp), skin)
    skin = skin * (1 + np.random.default_rng(2).normal(0, 0.003, skin.shape))
    ev, said = light(types.SimpleNamespace(skin_t=tape.skin_t, around=tape.around, skin=list(skin)), state, mine), None
    check(ev["status"] != "fail" and not ev.get("contradicted_in_passing"), f"room light {lamp:.0f} times as strong is no contradiction ({ev['reason']})")
ends = [q for q in mine if q["t_ms"] < 21000]
ev = light(tape, state, ends)
check(ev["status"] != "fail", "a part after the last colour is no crash")

# one colour on both halves, and a pair of colours that nobody filmed
short = np.arange(0, 4.6, 1 / 15)
alike = [{"t_ms": 800 * k, "rgb": COLOURS[c], "rgb2": COLOURS[c]} for k, c in enumerate((0, 2, 4, 6, 1, 7))]
after = alike + [{"t_ms": 4800, "rgb": COLOURS[3], "rgb2": COLOURS[5]}]
a, b = (light(*lit(short, q, share=0.15), q) for q in (alike, after))
check(a["status"] == b["status"] == "pass" and "halves" not in b and abs(a["number"] - b["number"]) < 1e-9, f"colours drawn after the last picture change nothing about a head ({a['number']:.3f}, {b['number']:.3f}: {b['reason']})")
a, b = (light(*lit(short, q, flat=True, share=0.15), q) for q in (alike, after))
check(a["status"] == b["status"] == "cannot_tell" and "halves" not in b and abs(a["number"] - b["number"]) < 1e-9 and b["number"] < solid.SHADING_FLAT, f"nor about a sheet, which one colour cannot tell from a face ({b['number']:.3f})")
before = [{"t_ms": -4000, "rgb": COLOURS[3], "rgb2": COLOURS[5]}, {"t_ms": -3000, "rgb": COLOURS[1], "rgb2": COLOURS[1]}] + alike
b = light(*lit(short, before, share=0.15), before)
check(b["status"] == "pass" and "halves" not in b, "nor do those drawn before the first")
once = [{**q, "rgb2": q["rgb"]} for q in drawn(3, 10, every=0.8)]
once[-1]["rgb2"] = COLOURS[2]
b = light(*lit(ten, once, share=0.15), once)
check(b["status"] == "pass" and "halves" not in b, f"one pair in one part of the view does not tell the halves apart ({b['reason']})")
b = light(*lit(ten, plan), plan)
check("halves" in b, "halves that change by themselves are")
fixed = [{**q, "rgb2": COLOURS[0]} for q in drawn(3, 10, every=0.4)]
b, c = light(*lit(ten, fixed), fixed), light(*lit(ten, fixed, flat=True), fixed)
check(b["status"] == "pass" and c["status"] == "cannot_tell" and c["number"] < solid.SHADING_FLAT and "halves" not in b, f"with a lower half that never changes the light is the upper one's, and no shape in it accuses nobody ({b['number']:.2f}, {c['number']:.2f}, {b['reason']}, {c['reason']})")
check(solid._apart(*solid._drive(alike, short, 0.05, np.ones(len(short)))) < 1e-9 < solid.MIN_HALVES_APART < solid._apart(*solid._drive(plan, ten, 0.05, near)), "how far apart the halves are is measured on what they showed")

tape, state = lit(ten, plan)
way = np.radians(40) * np.sin(2 * np.pi * 0.3 * ten)
state["r"] = np.array([cv2.Rodrigues(np.array([0.0, a, 0.0]))[0] for a in way])
up, low = (solid.screen_light(plan, ten, 0.05, key) for key in ("rgb", "rgb2"))
sides = [solid.screen_shading(solid._LIGHT_XYZ, solid._LIGHT_N, (r, tr), solid.SCREEN_CENTRE_MM) for r, tr in zip(state["r"], state["tr"])]
tape.skin = [0.3 * (0.5 + 0.35 * 350.0 ** 2 * (eu[:, None] * a + el[:, None] * b)) for (eu, el), a, b in zip(sides, up, low)]
b = light(tape, state, plan)
check(b["status"] == "pass" and b["halves"]["slope"] > 0.8 and b["shading"]["slope"] > solid.SHADING_SOLID, f"a head that turns 40 degrees each way still shades like one ({b['number']:.2f}, {b['shading']['slope']:.2f})")
told = {"map_repeatability": 0.9, "explained": 0.9, "screen_share_of_light": 0.3, "halves": {"slope": 0.0, "range": [-0.1, 0.05], "correlation": 0.0, "slope_in_each_half_of_the_clip": [0.0, 0.0]}}
says = [solid.judge_light({**told, "shading": {"slope": a, "range": [a - 0.03, a + 0.03], "correlation": 0.5}})[0] for a in (0.0, 0.2)]
check(says == ["fail", "cannot_tell"], "light without a shape accuses only where neither the halves nor their sum show one")

turned = lit(ten, alike)
turned[1]["r"][:] = cv2.Rodrigues(np.array([0.0, 1.0, 0.0]))[0]
single = [{"t_ms": q["t_ms"], "rgb": q["rgb"]} for q in alike]
used = solid._LIGHT_USE & (solid._measured(np.stack(turned[0].skin), 0.002).mean(axis=0) > 0.9)
xyz = solid._LIGHT_XYZ[used]
eu, el = solid.screen_shading(xyz, solid._LIGHT_N[used], (turned[1]["r"][0], turned[1]["tr"][0]), solid.SCREEN_CENTRE_MM)
got = []
keep_partial, solid._partial = solid._partial, lambda y, x, base, w: got.append(x) or keep_partial(y, x, base, w)
light(*turned, single)
solid._partial = keep_partial
check((eu + el).min() < 1e-9 and np.allclose(got[0], solid._spread(xyz, solid.SHADING_SPREAD_MM) @ np.log(np.maximum(eu + el, 1e-9))), "with one colour both halves shade in full, points they cannot reach included")

some = np.arange(62) / 15
for flat in (False, True):
    tape, state = lit(some, plan, flat=flat)
    whole = light(tape, state, plan)["status"]
    blank = np.array(tape.skin)
    blank[:3] = blank[-3:] = -1
    tape.skin = list(blank)
    b = light(tape, state, plan)
    check(whole != "cannot_tell" and b["status"] == "cannot_tell" and "too short" in b["reason"], f"56 usable pictures of 62 are too few, for a {'sheet' if flat else 'head'} ({whole} with all)")
parted = np.r_[np.arange(0, 1.5, 1 / 30), np.arange(5, 6.5, 1 / 30)]
b = light(*lit(parted, plan), plan)
check(b["status"] == "cannot_tell" and "too short" in b["reason"], "three seconds with a pause between them are not six and a half")

# ---------------------------------------------------------------- limits, and what the report shows of them

ev = {"number": 0.9, "interval": [0.8, 1.0], "correlation": 0.9, "picture_explained": 0.9, "face_px": 300.0}
check(solid.judge_motion({**ev, "view_change_deg": 6.96})[0] == "cannot_tell" and solid.judge_motion({**ev, "view_change_deg": 7.0})[0] == "pass", "a change of view of 6.96 degrees is not 7")
check(solid.judge_motion({**ev, "view_change_deg": 30.0, "view_change_aligned_deg": 6.96})[0] == "cannot_tell", "nor is a turn that only pictures without a match show")
sheet = {**ev, "number": 0.05, "interval": [0.0, 0.1], "sheet": {"residual_mm": 0.05, "view_change_deg": 30.0}}
check([solid.judge_motion({**sheet, "view_change_deg": v, "view_change_aligned_deg": 30.0})[0] for v in (35.0, 73.6)] == ["fail", "cannot_tell"], "a turn wider than the sheet's model is good for stays one, however little of it was aligned")
size = {"eye_spacing_mm": 63.0, "correlation": 0.9}
check(solid.scale_evidence({"accelerometer": {**size, "phone_sway_mm": 2.96}})["status"] == "cannot_tell" and solid.scale_evidence({"accelerometer": {**size, "phone_sway_mm": 3.0}})["status"] == "pass", "a sway of 2.96 mm is not 3")
shown = solid.rounded({"face_px": 301.4, "view_change_deg": 6.96, "follow": {"gain": 0.4996}, "interval": [0.12345, 1.0], "halves": {"slope": math.nan}, "edges": {"left": 0.5512}, "eyes": [{"explained": 0.98765}]})
check(shown["face_px"] == 301 and shown["view_change_deg"] == 7.0 and shown["follow"] == {"gain": 0.5} and shown["interval"] == [0.123, 1.0] and shown["edges"] == {"left": 0.55} and shown["eyes"] == [{"explained": 0.988}] and math.isnan(shown["halves"]["slope"]), "the report rounds afterwards")

# ---------------------------------------------------------------- depth

K = np.array([[600.0, 0, 240], [0, 600.0, 320], [0, 0, 1]])
x = marks[:, :] + [0, 0, 350.0]
seen = x[:, :2] / x[:, 2:] * 600 + [240, 320]
maps = [{"t_s": k / 10, "depth_m": np.zeros((640, 480), np.float32), "k": K} for k in range(8)]
tape = types.SimpleNamespace(t=[], lm=[])
ev = solid.depth_evidence(tape, maps, K)
check(ev["status"] == "cannot_tell" and "face" in ev["reason"], "depth maps without a face are no crash")
tape = types.SimpleNamespace(t=[k / 10 for k in range(8)], lm=[seen] * 8)
check(solid.depth_evidence(tape, maps, K)["status"] == "cannot_tell", "zeros are not a measured depth")
holes = [{**m, "depth_m": m["depth_m"].copy()} for m in maps]
for m in holes:
    for tri in solid.TRIS[np.argsort(-x[solid.TRIS][:, :, 2].mean(axis=1))]:
        cv2.fillConvexPoly(m["depth_m"], np.round(seen[tri]).astype(np.int32), float(x[tri, 2].mean() / 1000))
    m["depth_m"][300:312, 200:220] = 0
ev = solid.depth_evidence(tape, holes, K)
check(ev["status"] == "pass", f"a head with a hole in its depth map is still a head ({ev.get('number')})")

# ---------------------------------------------------------------- films and bundles

def film(path, n, fps=30, size=(96, 128)):
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        out.write(np.full((size[1], size[0], 3), 40 + i % 100, np.uint8))
    out.release()


def readings(path, t):
    with open(path, "wb") as f:
        f.write(b"IMU1" + b"".join(struct.pack("<d13f", v, *[0.0] * 13) for v in t))


T0 = 1_800_000_000_000.0
with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "work")) as d:
    work, parts = os.path.join(d, "work"), os.path.join(d, "parts")
    os.makedirs(work), os.makedirs(parts)
    front, back = os.path.join(work, "video.mp4"), os.path.join(work, "video2.mp4")
    film(front, 60), film(back, 40)
    films.keep(front, T0 + 1000 * np.r_[np.arange(30) / 30, 6 + np.arange(30) / 30])
    films.keep(back, T0 + 200 + np.arange(40) * 1000 / 30)
    seen_at = [v for v, _, _ in solid._frames(front)], [v for v, _, _ in solid._frames(back)]
    check(abs(seen_at[0][30] - 6) < 1e-3 and len(seen_at[0]) == 60, "a picture is timed when it was taken, not by its number")
    check(abs(seen_at[1][0] - 0.2) < 1e-3 and seen_at[0][0] == 0, "a rear film that began 200 ms later counts from the front one's start")

    direct = [{"situation": "direct", "from_s": 0.0, "to_s": 7.0}]
    view = solid.longest_view(direct, "direct", front)
    check(view and view[1] - view[0] < 1.01, f"two seconds either side of a pause of five are no view of seven ({view})")
    check(solid_job.main({"dir": d, "slots": [], "stretches": direct, "films": {"front": front, "back": None}}) == {"status": "not_seen"}, "and too short to judge a face by")
    bare = os.path.join(work, "joined.mp4")
    view = solid.longest_view([{"situation": "direct", "from_s": 0.0, "to_s": 3.0, "from": 4.0, "to": 2996.0}], "direct", bare)
    check(view[1] - view[0] < solid_job.MIN_STRETCH_S, "2.992 seconds are not three, however they are written down")
    check(solid.longest_view([{"situation": "direct", "from_s": 1.0, "to_s": 4.0}, {"situation": "reflected", "from_s": 4.0, "to_s": 40.0}], "direct", bare) == (1.0, 4.0), "without times the stretch is taken as told")
    check(solid_job.main({"dir": d, "slots": [], "stretches": direct, "films": {"front": None, "back": back}}) == {"status": "not_seen"}, "no front film, no view, though an old one lies there")

    slots = [{"index": k, "t_ms": T0 + 200 * k, "rgb": [1, 2, 3], "rgb2": [3, 2, 1]} for k in range(3)]
    readings(os.path.join(parts, "imu_000.bin"), np.arange(0, 1, 0.01)), readings(os.path.join(parts, "imu_001.bin"), np.arange(1, 2, 0.01)), readings(os.path.join(parts, "imu_002.bin"), np.arange(50, 51, 0.01))
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"version": 1, "commits": [{"body": {"t_start_ms": T0 - 1000 + 1000 * k, "parts": [{"hash": h, "kind": 3, "len": 1}]}} for k, h in enumerate("ab")], "parts": {"a": "imu_000.bin", "b": "imu_001.bin"}}, f)
    path, kw = solid.load_bundle(d, report={"slots": slots, "emitters": 7})
    check(path == front and len(kw["imu"]) == 200 and abs(kw["imu"][0, 0] + 1) < 1e-6 and [q["t_ms"] for q in kw["schedule"]] == [0, 200, 400], "without capture.json the sensors go by the signed records")
    keep_origin, picture.signed_origin = picture.signed_origin, lambda *a: None
    path, kw = solid.load_bundle(d, report={"slots": slots, "emitters": 7})
    check(path == front and kw["capture"] == {} and len(kw["imu"]) == 0 and [q["t_ms"] for q in kw["schedule"]] == [0, 200, 400], "without those too what needs that clock is left out, the rest stands")
    picture.signed_origin = keep_origin
    none = sf.main({"dir": d, "films": {"front": front, "back": None}})
    check(none["status"] == "unavailable" and none["signals"] == [] and "capture.json" in none["reason"], "skin needs the lens, and says so")
    with open(os.path.join(d, "capture.json"), "w") as f:
        json.dump({"pts_to_wall_ms": T0 - 1000, "extra": {"first_video_wall_ms": T0}, "exposure_events": [{"pts_s": 0.2, "duration_s": 0.01, "iso": 100}, {"pts_s": 1.5, "duration_s": 0.02, "iso": 100}], "intrinsics": {"fx": 700, "fy": 700, "cx": 284, "cy": 504}, "frame": {"width": 568, "height": 1008}}, f)
    _, kw = solid.load_bundle(d, report={"slots": slots, "emitters": 7})
    check(len(kw["imu"]) == 200 and abs(kw["imu"][0, 0] + 1) < 1e-6, "only the sensor parts the manifest lists are read")
    check(solid.load_bundle(d, report={"slots": slots, "emitters": 6})[1]["schedule"] is None and solid.load_bundle(d, report={"slots": slots})[1]["schedule"], "a screen that was off set no colours")

    for wrong_by in (-5000, 700, 5000):
        with open(os.path.join(d, "capture.json")) as f:
            false = {**json.load(f), "pts_to_wall_ms": T0 - 1000 + wrong_by}
        keep_told, made.told = made.told, lambda path: dict(false)
        got = solid.load_bundle(d, report={"slots": slots, "emitters": 7})[1]
        made.told = keep_told
        check(np.allclose(got["imu"], kw["imu"]) and got["capture"]["clock_corrected"], f"a clock told {wrong_by} ms wrong gives way to the signed one")

    # the recorder's zero is the first picture of either camera, the film's its own first one
    with open(os.path.join(d, "capture.json")) as f:
        capture = json.load(f)

    def told_by(**kw):
        with open(os.path.join(d, "capture.json"), "w") as f:
            json.dump({**capture, **kw}, f)
        return solid.load_bundle(d, report={"slots": drawn_at, "emitters": 7})[1]

    for early in (0.0, 0.2):
        drawn_at = [{"index": k, "t_ms": T0 + q["t_ms"] - 1000 * early, "rgb": q["rgb"], "rgb2": q["rgb2"]} for k, q in enumerate(plan)]
        faces = [lit(ten, [{**q, "t_ms": q["t_ms"] - 1000 * early} for q in plan], flat=flat) for flat in (False, True)]
        a, b = (told_by(extra={"first_video_wall_ms": T0 - lead}) for lead in (0, 200))
        check(a["schedule"] == b["schedule"] and (a["imu"] == b["imu"]).all() and abs(a["schedule"][0]["t_ms"] + 1000 * early) < 1e-6, "a rear camera that began 200 ms earlier moves neither colours nor sensors")
        got = [light(*q, b["schedule"])["status"] for q in faces]
        check(got == ["pass", "fail"], f"nor what they say of a head and a sheet ({got})")
    keep_walls, films.walls = films.walls, lambda path: None
    a = told_by(extra={"first_video_wall_ms": T0 - 200})
    films.walls = keep_walls
    check(abs(a["schedule"][0]["t_ms"]) < 1e-6, "where the film's own first picture is not timed, the recorder's zero is all there is")

    # the light is another schedule's
    mine, other = drawn(1, 10, every=0.5), drawn(9, 10, every=0.37, start=0.07)
    drawn_at = [{"index": k, "t_ms": T0 + q["t_ms"], "rgb": q["rgb"], "rgb2": q["rgb2"]} for k, q in enumerate(mine)]
    kw = told_by()
    foreign, own = (solid.light_evidence(*lit(ten, q), kw["schedule"], kw["capture"], "direct") for q in (other, mine))
    check(foreign["status"] == "cannot_tell" and not foreign["lit_by_screen"] and own["status"] == "pass", f"another session's light neither clears nor accuses ({foreign['reason']})")

    drawn_at = [{"index": k, "t_ms": T0 + q["t_ms"], "rgb": q["rgb"], "rgb2": q["rgb2"]} for k, q in enumerate(plan)]
    whole = told_by()
    for broken, lost in (({"extra": ["bad"]}, ()), ({"extra": {"first_video_wall_ms": "1000"}}, ()), ({"exposure_events": [None]}, ()), ({"pts_to_wall_ms": "x"}, ()),
                         ({"screen": {"centre_from_front_camera_mm": "low"}}, ()), ({"back": 3}, ()), ({"intrinsics": {"fx": 500}}, ()), ({"cameras": [7, {"position": "back", "intrinsics": [1]}]}, ())):
        for timed in (True, False):
            films.walls = keep_walls if timed else lambda path: None
            got = told_by(**broken)
            same = timed is False or all(np.array_equal(got[k], whole[k]) for k in ("schedule", "imu") if k not in lost)
            k = solid.intrinsics(got["capture"], 568, 1008)[0], solid.back_intrinsics(got["capture"], 568, 1008)
            check(same and np.isfinite(k).all() and light(*lit(ten, plan), plan)["status"] == "pass", f"{json.dumps(broken)} costs only itself{'' if timed else ', film not timed'}")
    films.walls = keep_walls
    told_by()

    looked, keep_read = [], sf.read
    sf.read = lambda path, k_of: looked.append(path)
    none = sf.main({"dir": d, "films": {"front": front, "back": None}})
    check(looked == [front] and none["cameras"] == {}, "a rear film the job does not name is not looked at")
    looked.clear()
    told_by(cameras=[{"position": "back", "width": 568, "height": 1008, "intrinsics": capture["intrinsics"]}])
    sf.main({"dir": d})
    check(looked == [front, back], "without the key both are, as before")

    # one camera's trouble is its own
    keep_clip, sf.clip = sf.clip, lambda c: ([{"t": np.arange(76) / 15, "seconds": 5.0, "noise": 0.05, "size": dict.fromkeys(sf.JUDGED, 0.6), "held": dict.fromkeys(sf.JUDGED, 5.0), "series": {}}], [])

    def seen_by(path, k_of):
        if path == broken_film:
            raise np.linalg.LinAlgError("Singular matrix")
        looked.append(path)
        return {"clock": None}

    sf.read, broken_film = seen_by, None
    for part in ({"fx": 500}, {"fx": 500, "fy": 500, "cx": "a", "cy": 1}, [1]):
        looked.clear()
        told_by(cameras=[{"position": "back", "width": 600, "intrinsics": part}])
        got = sf.main({"dir": d})
        check(looked == [front] and got["status"] == "ok" and got["signals"][0]["result"] == "supports" and list(got["left_out"]) == ["back"], f"a rear lens of {json.dumps(part)} leaves the front camera's skin")
    told_by(cameras=[{"position": "back", "width": 568, "height": 1008, "intrinsics": capture["intrinsics"]}])

    def quietly(job):
        with contextlib.redirect_stderr(io.StringIO()):
            return sf.main(job)

    for broken_film, other in ((back, "front"), (front, "back")):
        got = quietly({"dir": d})
        check(got["status"] == "ok" and list(got["cameras"]) == [other] and got["signals"][0]["result"] == "supports" and "Singular" in str(got["left_out"]), f"a crash on one film leaves the {other} camera's")
    broken_film = front
    got = quietly({"dir": d, "films": {"front": front, "back": None}})
    check(got["status"] == "error" and got["signals"] == [], "a crash on the only one is said")
    sf.read, sf.clip = keep_read, keep_clip

    # ---------------------------------------------------------------- the skin
    face = np.zeros((478, 2))
    face[:468] = head3d.C[:, :2] * 300 + [284, 504]
    face[468:] = face[33]

    class Finder:
        def __call__(self, frame):
            return face

    keep_finder, solid.FaceFinder = solid.FaceFinder, Finder
    film(front, 60, size=(568, 1008))
    films.keep(front, T0 + 1000 * np.r_[np.arange(30) / 30, 2 + np.arange(30) / 30])
    c = sf.read(front, lambda w, h: K)
    check(c["clock"] == "capture" and len(sf.stretches(c["t"])) == 2, "a second without pictures parts two stretches of skin")
    films.forget(front)
    film(front, 60, size=(568, 1008))
    c = sf.read(front, lambda w, h: K)
    check(c["clock"] is None and np.allclose(c["t"], np.arange(30) / 15), "where nothing is known of it, picture number by rate")
    solid.FaceFinder = keep_finder

reg = np.repeat([2, 3, 4, 5, 6], 12)
hold = np.isin(reg, sf.HOLD)
noise = lambda n, seed=0: np.random.default_rng(seed).normal(0, 0.03, (n, len(reg), 2))
islands = np.concatenate([[k * (1 + 1 / 15), k * (1 + 1 / 15) + 1 / 15] for k in range(9)])
check(sf.measure(islands, noise(18), np.ones((18, len(reg)), bool), reg, hold) is None, "nine glimpses of two pictures are not two seconds of skin")
gap = np.r_[np.arange(20) / 15, 3 + np.arange(20) / 15]
got = sf.measure(gap, noise(40), np.ones((40, len(reg)), bool), reg, hold)
check(abs(got["seconds"] - 2 * 19 / 15) < 1e-9, f"a gap is not time in view ({got['seconds']:.2f} s)")
there = np.ones((60, len(reg)), bool)
there[42:, reg == 2] = False
got = sf.measure(np.arange(60) / 15, noise(60), there, reg, hold)
check(got["held"]["mouth"] < 3.0 < got["held"]["cheeks"] and np.isnan(got["series"]["mouth"][-10:]).all(), "a mouth out of sight is unknown, not still")

part = lambda seconds, **size: {"t": np.arange(9.0), "seconds": seconds, "noise": 0.05, "size": size, "held": {n: seconds for n in size}, "series": {}}
got = sf.pool([part(0.6, mouth=1.2, cheeks=0.05, chin=0.05), part(9.4, cheeks=0.05, chin=0.05)])
check(sf.judge(got)[0] == "not_enough_evidence" and abs(got["size"]["mouth"] - 1.2) < 1e-9 and got["held"]["mouth"] == 0.6, "a mouth seen for 0.6 s has not been seen for ten")
check(sf.judge(sf.pool([part(5.0, mouth=1.2, cheeks=0.05, chin=0.05)]))[0] == "supports", "one seen for five is judged")
check(sf.judge(sf.pool([part(1.96, mouth=1.2, cheeks=0.05, chin=0.05)]))[0] == "not_enough_evidence", "1.96 seconds are not two")
check(sf.judge(sf.pool([part(5.0, mouth=0.2796, cheeks=0.05, chin=0.05)]))[0] == "not_enough_evidence", "0.2796% is not 0.28%")
quiet, loud = sf.told(sf.pool([part(5.0, mouth=0.3, cheeks=0.05, chin=0.05)])), sf.told(sf.pool([{**part(5.0, mouth=0.3, cheeks=0.05, chin=0.05), "noise": 0.2}]))
check(quiet["regions"]["mouth"] == {"rms": 0.3, "limit": 0.28, "seconds": 5.0} and loud["regions"]["mouth"]["limit"] == 0.32, "the limit told is the one that applied")

# a head that holds still, tracked without error
k = np.array([[700.0, 0, 284], [0, 700.0, 504], [0, 0, 1]])
n = 60
solid_points = np.zeros((478, 3))
solid_points[:468], solid_points[468:] = head3d.C, head3d.C[33]
c = solid_points + [0.05, 0.03, 3.4]
m = c[:, :2] / c[:, 2:] * 700 + [284, 504]
warp = sf.steady(np.zeros((1008, 568, 3), np.uint8), m)[1]
clip = {"t": np.arange(n) / 15, "img": np.zeros((n, sf.BOX, sf.BOX, 3), np.uint8), "A": np.array([warp] * n), "m": np.array([m] * n), "k": k}
rot, tr = np.array([np.eye(3)] * n), np.array([[0.05, 0.03, 3.4]] * n)


def lid_tracks(mid, q):
    reg = sf.lay_out_lids(m @ warp[:, :2].T + warp[:, 2])[1]
    v = np.ones((n, len(q)), bool)
    v[40, reg == 1] = False
    return np.tile(q, (n, 1, 1)) + np.random.default_rng(0).normal(0, 0.3, (n, len(q), 2)), v


got = sf.lids({**clip, "lid_tracks": lid_tracks}, rot, tr, 1.0)
check(got and np.isnan(got["gap"][40]) and np.isfinite(np.delete(got["gap"], 40)).all(), "a lid that cannot be seen leaves a blank")
got = sf.pool([], [got])
check(math.isfinite(got["lids"]["gap"]) and got["lids"]["seconds"] < 58 / 15, "which counts neither as movement nor as time")

tracks = lambda start, q: (np.tile(q, (n, 1, 1)) + np.random.default_rng(1).normal(0, 0.1, (n, len(q), 2)), np.ones((n, len(q)), bool))
check(sf.study({**clip, "tracks": tracks}, rot, tr, 1.0) is not None, "a still head is measured")
real = sf.flatten
sf.flatten = lambda p, seen, start, hold: np.full(p.shape, np.nan)
check(sf.study({**clip, "tracks": tracks}, rot, tr, 1.0) is None, "but not where only one of the two explanations could be tried")
sf.flatten = real
real, ways = sf.measure, [{"noise": 0.05, "seconds": 4.0, "size": {"mouth": 0.9}, "series": {"mouth": "head"}, "held": {"mouth": 4.0}}, {"noise": 0.07, "seconds": 4.0, "size": {"mouth": 0.3}, "series": {"mouth": "sheet"}, "held": {"mouth": 3.0}}]
given = iter(ways)
sf.measure = lambda *a, **kw: next(given)
got = sf.study({**clip, "tracks": tracks}, rot, tr, 1.0)
sf.measure = real
check((got["noise"], got["size"], got["series"], got["held"]) == (0.05, {"mouth": 0.3}, {"mouth": "sheet"}, {"mouth": 3.0}), "the trace shown is the one the size was taken from")
trace = [{"t": np.array([0, 0.1, 0.2, 1.2]), "g": np.array([0.1, np.nan, 0.3, 0.4])}]
check(sf.line(trace, lambda p: p["g"]) == [0.1, None, 0.3, None, 0.4, None] and sf.line(trace, lambda p: p["t"], lambda v: v + 0.01) == [0, 0.1, 0.2, 0.21, 1.2, 1.21], "and it is broken wherever nothing was measured")

print(f"{passed}/{passed + failed} passed")
raise SystemExit(failed > 0)
