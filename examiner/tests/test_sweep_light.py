"""Interrupted, sparse, unusual and boundary recordings in rigid, facelight, ledlight, glasses, camnoise, grain and ambient. Synthetic input only.

.venv-vitals/bin/python test_sweep_light.py"""
import base64
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
TMP = tempfile.mkdtemp(dir=os.path.join(HERE, "work"))
os.environ["ALETHES_FINGERPRINTS"] = os.path.join(TMP, "store")
from checks.actions import check as A
from shared import align
from checks.surroundings import check as ambient
from checks.noise import check as C
from shared import picture
from checks.light import check as F
from shared import films
from checks.glasses import check as G
from checks.noise import grain
from checks.led import check as L
from shared import made
from shared import rigid
from checks.detector import tamper
import test_rigid as T

results = []
np.seterr(all="ignore")


def check(name, ok, said=""):
    results.append(bool(ok))
    print("ok  " if ok else "FAIL", name, said)


@contextlib.contextmanager
def put(where, **new):
    old = {k: getattr(where, k) for k in new}
    for k, v in new.items():
        setattr(where, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(where, k, v)


def run(module, job):
    with put(sys, stdin=io.StringIO(json.dumps(job))):
        return module.main()


def folder(name, **files):
    d = os.path.join(TMP, name)
    os.makedirs(os.path.join(d, "work"))
    for n, v in files.items():
        with open(os.path.join(d, n + ".json"), "w") as f:
            json.dump(v, f)
    return d


# ---------------------------------------------------------------- rigid
imu = T.imu_rows(np.arange(0, 12, 0.01))
quiet = np.r_[imu[imu[:, 0] <= 0.99], imu[imu[:, 0] >= 9]]
track = rigid.ImuTrack(quiet, 0.0)
g, rot = track.at(np.array([0.5, 0.985, 5.0, 9.5, 12.5]))
check("no attitude and no gravity where the sensor was silent or had ended", [bool(np.isfinite(a).all() and np.isfinite(b).all()) for a, b in zip(g, rot)] == [True, True, False, True, False])
mixed = T.imu_rows(np.r_[np.arange(0, 6, 0.01), np.arange(6, 12, 0.04)])
track, at = rigid.ImuTrack(mixed, 0.0), np.arange(2.5, 11.5, 0.1)
check("a displacement is the same time everywhere, whatever the sampling rate", np.allclose(track.at(at, 2.0)[1], track.at(at - 2.0)[1], atol=1e-9))
track = rigid.ImuTrack(imu, 0.0)
rolled = np.array([rigid.quat_to_rot(np.roll(imu[:, 10:14], 300, axis=0))[k] for k in range(400, 1100, 50)])
check("and in an even recording the one that moving the samples gave", np.allclose(track.at(imu[400:1100:50, 0], 3.0)[1], rolled, atol=1e-6) and len(track.shifts()) == rigid.NULL_SHIFTS)
honest = lambda **k: T.collect([T.honest_points(T.motion(t)) for t in T.TIMES], **k)
ev = honest().evidence(mixed[mixed[:, 0] < 10], 0.0)
check("a true reflection passes at a changing sampling rate", ev["pass"] is True, str(ev["attitude"].get("p_value")))
ev = honest().evidence(imu[(imu[:, 0] < 4) | (imu[:, 0] > 6)], 0.0)
check("and with the sensor silent for two seconds, on the pictures it was measured for", ev["pass"] is True and ev["attitude"]["spread_deg"] < 0.1, f"{ev['attitude']['spread_deg']} deg")
col = honest()
col.poses = [p for p in col.poses if 4200 < p[0] < 7800]
ev = col.evidence(imu[(imu[:, 0] < 4) | (imu[:, 0] > 8)], 0.0)
check("poses from within the silence say nothing, for or against", ev["status"] == "insufficient" and ev["pass"] is None, ev.get("reason", ""))
bad = imu.copy()
bad[-1, 10:14] = 0
ev = honest().evidence(bad, 0.0)
check("one bad attitude after the mirror was gone does not cost the others", "spread_deg" in ev["attitude"] and ev["pass"] is True)
bad = imu.copy()
bad[300:500, 10:14] = 0
track = rigid.ImuTrack(bad, 0.0)
check("a run of bad attitudes is a gap", not np.isfinite(track.at(np.array([4.0]))[1]).any() and np.isfinite(track.at(np.array([2.0, 6.0]))[1]).all() and np.isfinite(track.at(np.array([4.0]))[0]).all())
bad[:, 10:14] = 0
ev = honest().evidence(bad, 0.0)
check("without any attitude gravity still speaks", ev["attitude"] == {"status": "no_quaternion"} and ev["gravity"]["p_value"] <= 0.05)
col = honest()
col.poses = [(t, s, k >= 40, a, b) for k, (t, s, _, a, b) in enumerate(col.poses)]
ev = col.evidence(imu[imu[:, 0] >= 1.6], 0.0)
check("poses on both symbols from before the sensor started do not displace the usable ones", ev["status"] == "ok" and ev["frames_used"] == len(col.poses) and ev["pass"] is True)
swing = lambda t: T.Phone(0.11 * np.sin(1.3 * t) + 0.055 * np.sin(2.8 * t), 0.035 * np.sin(0.8 * t), 0.03 * np.sin(2 * t))
col = T.collect([T.honest_points(swing(t)) for t in T.TIMES])
turned_ = np.array([[t, *[0] * 6, *swing(t).in_device(-T.UP), *swing(t).quaternion()] for t in np.arange(0, 10, 0.01)])
some = lambda every: np.where((np.arange(len(turned_)) % every == 0)[:, None] | (np.arange(14) < 10), turned_, 0.0)
ev = [col.evidence(some(n), 0.0) for n in (1, 5, 40)]
check("attitudes 0.4 seconds apart do not make up what lies between", [q["pass"] for q in ev] == [True, True, None] and ev[2]["status"] == "insufficient", str([q.get("reason") for q in ev]))
bad = imu.copy()
bad[300:500, 7:10] = 0
check("a gravity of nothing is no reading either", not np.isfinite(rigid.ImuTrack(bad, 0.0).at(np.array([4.0]))[0]).any() and np.isfinite(rigid.ImuTrack(bad, 0.0).at(np.array([2.0]))[0]).all())
for turn, status in ((7.96, "insufficient"), (8.0, "ok")):
    with put(rigid, tilt_range=lambda *_: turn):
        ev = honest().evidence(imu, 0.0)
    check(f"a turn of {turn} degrees is {'enough' if status == 'ok' else 'not eight'}", ev["status"] == status and ev["tilt_range_deg"] == 8.0)


def turned(t):
    """The screen toward the mirror for three seconds, then the phone's back"""
    way = np.clip((t - 3) / 1.5, 0, 1)
    return T.Phone(2.6 * way + 0.14 * np.sin(1.3 * t) + 0.08 * np.sin(3.1 * t + 1), 0.1 * np.sin(1.7 * t + 2), 0.08 * np.sin(2.1 * t))


rows = np.array([[t, *[0] * 6, *turned(t).in_device(-T.UP), *turned(t).quaternion()] for t in np.arange(0, 14, 0.01)])
early, late = np.arange(0.2, 2, 1 / 30), np.arange(5, 11, 1 / 30)
front = 1000 * early, np.array([turned(t).in_device(T.MIRROR.n) for t in early])
K = np.array([[900.0, 0, 540], [0, 900.0, 960], [0, 0, 1]])
ray = np.array([turned(t).in_device(T.MIRROR.n) for t in late]) @ rigid.BACK
spot = np.c_[900 * ray[:, 0] / ray[:, 2] + 540, 900 * ray[:, 1] / ray[:, 2] + 960]
every = np.arange(5, 11, 1 / 60)  # the LED is dark in every third draw of a fifth of a second
toward = np.array([turned(t).in_device(T.MIRROR.n) for t in every]) @ rigid.BACK
toward = np.c_[900 * toward[:, 0] / toward[:, 2] + 540, 900 * toward[:, 1] / toward[:, 2] + 960]
rear = lambda shines, until=99: [(1000 * t, tuple(p) if shines(int(t * 5) % 3 > 0, t) else None, int(t * 5), int(t * 5) % 3 > 0) for t, p in zip(every, toward) if t < until]
seen = lambda rows, front=front, pictures=rear(lambda lit, t: lit): rigid.spot_reflection(1000 * late, spot, K, rows, {"pts_to_wall_ms": 0}, 0.0, front, pictures=pictures, size=(1080, 1920))
check("the LED in the mirror that the front camera saw", seen(rows)["pass"] is True, str(seen(rows).get("p_value")))
ev = seen(rows, pictures=rear(lambda lit, t: True))
check("a lamp there that never goes off is not the LED", ev["pass"] is None and ev["on_off"]["same_light"] is False and "may be another light" in ev["reason"], str(ev["on_off"]))
ev = seen(rows, pictures=rear(lambda lit, t: lit or t % 1 < 0.6))
check("nor is one mostly there while the LED is dark", ev["pass"] is None and ev["on_off"]["same_light"] is False, str(ev["on_off"]))
ev = [seen(rows, pictures=q) for q in (rear(lambda lit, t: lit, 5.7), None, [])]
check("too few draws, or none told, cannot say which light it is", all(q["pass"] is None and q["status"] == "insufficient" and "too few pictures" in q["reason"] for q in ev))
ev = seen(rows, pictures=[(t, p, 1 + lit, lit) for t, p, _, lit in rear(lambda lit, t: lit)])["on_off"]
check("many pictures of one draw are one draw", ev["dark_draws"] == 1 and ev["dark_frames"] > 30 and ev["same_light"] is None, str(ev))
i = int(np.abs(toward / [1080, 1920] - 0.5).max(axis=1).argmin())  # one moment that looks at the mirror, taken as often as needed
some = lambda lit, dark: [(1000 * every[i], tuple(toward[i]) if k % 10 < n else None, 100 * on + k // 10, on) for on, of in ((True, lit), (False, dark)) for k, n in ((10 * a + b, v) for a, v in enumerate(of) for b in range(10))]
ev = seen(rows, pictures=some([7] * 7, [2] * 4))
check("49 of 70 against 8 of 40 is fifty points apart, which is enough", ev["pass"] is True and [ev["on_off"][k] for k in ("lit_seen", "lit_frames", "dark_seen", "dark_frames", "lit_draws_seen", "dark_draws_seen")] == [49, 70, 8, 40, 7, 0], str(ev["on_off"]))
ev = seen(rows, pictures=some([7] * 6 + [6], [2] * 4))
check("48 of 70 is not", ev["pass"] is None and ev["on_off"]["same_light"] is False)
away = [(1000 * t, None, n, n % 3 > 0) for n, t in enumerate(np.arange(0.2, 2, 1 / 60))]
check("nor do pictures that look elsewhere count", seen(rows, pictures=rear(lambda lit, t: lit) + away)["on_off"] == seen(rows)["on_off"])
back = [(10000.0 + v, None, {"x": 0.5, "y": 0.5} if v % 200 else None) for v in (-20, 0, 60, 100, 300, 420, 500, 590, 700)]
draws = [{"t_ms": 10000 + 200 * k, "torch_level": q} for k, q in enumerate((0.4, 0.1, 0.0))]
check("a picture just after the LED's level went to or from nothing counts for neither", [(t - 10000, n, on) for t, _, n, on in picture.led_pictures(back, draws)] == [(100, 0, True), (300, 1, True), (500, 2, False), (590, 2, False)] and picture.led_pictures(back, []) == [], str(picture.led_pictures(back, draws)))
ev = seen(rows[rows[:, 0] >= 3])
check("no mirror to compare with from before the sensor started", ev["pass"] is None and ev["status"] == "insufficient", ev.get("reason", ""))
ev = seen(rows[(rows[:, 0] < 7) | (rows[:, 0] > 7.6)])
check("sightings on both sides of a silence of the sensor count", ev["pass"] is True and ev["sightings"] == 2 and ev["frames"] < len(late), f"{ev['frames']} of {len(late)}")

# ---------------------------------------------------------------- facelight
LIN = F.LIN.astype(float)


def lit(rng, start=0.0, hold=6, n=150, brightness=0.9, two=True):
    """slots, times, skin and pose of a face lit by the screen, as test_facelight.py makes them"""
    many, half = n // hold, hold // 2
    up, down = rng.integers(0, 8, many + 1), rng.integers(0, 8, many + 2)
    slots = [{"index": i, "t_ms": start + i * 1000 / 30, "epoch": i // hold, "color_index": int(up[i // hold]), "rgb": picture.PALETTE_2[up[i // hold]],
              **({"epoch2": (i + half) // hold, "color2_index": int(down[(i + half) // hold])} if two else {})} for i in range(n)]
    pal, skin = LIN[np.array(picture.PALETTE_2)], F.SKIN / np.linalg.norm(F.SKIN)
    light = (pal[[s["color_index"] for s in slots]] + (pal[[s["color2_index"] for s in slots]] if two else 0)) @ skin.T * brightness
    drift = np.cumsum(rng.normal(0, 0.012, (n, 1)), 0) + np.cumsum(rng.normal(0, 0.004, (n, 3)), 0)
    return slots, start + np.arange(n) * 1000 / 30 + 60, light + drift + rng.normal(0, 0.012, (n, 3)), np.cumsum(rng.normal(0, 0.02, (n, 8)), 0)


rng = np.random.default_rng(3)
direct = lambda a, b: {"situation": "direct", "from_s": round(a / 1000, 2), "to_s": round(b / 1000, 2), "from": a, "to": b}
walls = 5000 + np.r_[np.arange(0, 1000, 1000 / 30), np.arange(6000, 7000, 1000 / 30)]
check("two views of a second with five between them are not one of seven", F.pieces([direct(0, 7000)], walls) == [])
walls = 5000 + np.arange(0, 7000, 1000 / 30)
check("a view of 2.992 seconds is not one of three", F.pieces([direct(4, 2996)], np.r_[5000, 5004, 5004 + np.linspace(0, 2992, 91)]) == [] and len(F.pieces([direct(0, 3000)], 5000 + np.linspace(0, 3000, 91))) == 1)
check("nor is one lost whose ends were only rounded", len(F.pieces([{"situation": "direct", "from_s": 0.0, "to_s": 6.9}, {"situation": "reflected", "from_s": 0, "to_s": 9}], walls)) == 1)
slots, t, skin, pose = lit(rng)
few = [s for s in slots if s["t_ms"] <= 2000]
later = 10000 + np.arange(120) * 1000 / 30
check("no draw in view is too little, not an error", F.judge(few, later, skin[:120], pose[:120]) is None)
one = [dict(s, epoch=int(s["t_ms"] > 1000), epoch2=0) for s in slots]
check("nor is a single one", F.judge(one, t, skin, pose) is None)
sparse = np.concatenate([t[0] + 500 * k + np.arange(3) * 33 for k in range(20)])
check("sixty faces of which no two moments can be compared are too little", F.judge(slots, sparse, skin[:60], pose[:60]) is None)
good, again = lit(rng, 0.0), lit(rng, 7000.0)
two = good[0] + [dict(s, index=s["index"] + 150, epoch=s["epoch"] + 1000, epoch2=s["epoch2"] + 1000) for s in again[0]]
check("faces half a second apart are not the camera's pace", F.judge(slots, 500.0 * np.arange(60), skin[:60], pose[:60], step=1000 / 30) is None)
gap = np.concatenate([again[1][0] + 500 * k + np.arange(3) * 1000 / 30 for k in range(50)])  # a face in three pictures of fifteen
walls = np.r_[good[1], np.arange(again[1][0], gap[-1] + 1, 1000 / 30)]
whole = [direct(0, good[1][-1] - walls[0]), direct(again[1][0] - walls[0], gap[-1] - walls[0])]
alone = F.judge_all(two, whole[:1], walls, *good[1:])
both = F.judge_all(two, whole, walls, *(np.concatenate([a, b]) for a, b in zip(good[1:], (gap, *again[2:]))))
check("a stretch that cannot be judged does not cost the good one", both["status"] == "ok" and both["bits"] == alone["bits"] > 30 and len(both["unread"]) == 1, f"{both['bits']:.1f} bits")


def broken(*_):
    raise np.linalg.LinAlgError("made to fail")


with put(F.Reading, read=broken):
    check("nor one whose estimate fails", F.judge_all(two, whole[:1], walls, *good[1:]) == {"status": "not_seen", "unread": [{"from_ms": 0.0, "to_ms": float(good[1][-1] - walls[0])}]})
walls = np.r_[good[1], again[1]]
ok = F.judge_all(two, [direct(0, good[1][-1] - walls[0]), direct(again[1][0] - walls[0], again[1][-1] - walls[0])], walls, *(np.concatenate([a, b]) for a, b in zip(good[1:], again[1:])))
far = [q["so_far_bits"] for q in ok["reads"]]
check("the odds so far end at the total", len(ok["parts"]) == 2 and abs(far[-1] - ok["bits"]) < 1e-9 and any(abs(v - ok["parts"][0]["bits"]) < 1e-9 for v in far) and min(far) < 0.3 * far[-1], f"{far[0]:.1f} ... {far[-1]:.1f}")
part = F.judge_all(good[0], [direct(0, 5000)], good[1], *good[1:])
check("the total is the sum of the parts, unrounded", ok["bits"] == sum(p["bits"] for p in ok["parts"]) and part["bits"] != round(part["bits"], 1))
r = F.Reading(good[0], good[1][20:], *(v[20:] for v in good[2:]), since=good[1][30])
check("a draw judged before a break is not judged again after it", min(v[0] for v in r.ev) > good[1][30])
slow = [dict(s, epoch2=0 if s["t_ms"] < 2500 else 1, color2_index=2 if s["t_ms"] < 2500 else 5) for s in good[0]]
r = F.Reading(slow, good[1][60:], *(v[60:] for v in good[2:]))
code = np.array([v[2] for v in r.ev])
check("a colour that has stood for two seconds is the one that was drawn, not the next", (r.screen(60, code)[0, 1] == r.pal[2]).all() and any(v[1] == 1 and v[0] == 0 for v in r.ev))
r = F.Reading([s for s in good[0] if s["t_ms"] > 400], *good[1:])
places = r.told(r.prepare(60)[0])
check("before the first draw nothing is taken for known", good[1][places[0] - r.n - 1] - F.LAGS[-1] >= r.ev[0][0] and len(places) < len(r.prepare(60)[0]))
random = [F.judge(*lit(np.random.default_rng(k), brightness=0.0))["bits"] for k in range(3)]
check("an unlit face still says nothing", max(random) < 3, str(random))

oval = np.zeros((478, 3), np.float32)
turn = np.linspace(0, 2 * np.pi, 478, endpoint=False)
oval[:, :2] = np.c_[0.5 + 0.2 * np.cos(turn), 0.5 + 0.15625 * np.sin(turn)]


class Oval:
    """A face over five sixteenths of the picture's height"""

    def __call__(self, im):
        return oval[:, :2] * [im.shape[1], im.shape[0]]


with put(F.solid, FaceFinder=Oval):
    big, less = (F.faces([(0.0, np.full((h, w, 3), 120, np.uint8))])[2][0] for h, w in ((1280, 720), (640, 360)))
    check("a face's size does not depend on how large the film was delivered", np.allclose(big, less, atol=1e-6) and abs(np.exp(big[2]) - 400) < 1, f"{np.exp(big[2]):.0f} and {np.exp(less[2]):.0f}")

# ---------------------------------------------------------------- ledlight
check("a face that got brighter while nothing was filmed is not measured", L.jump(np.array([-100.0, -90, 90, 100]), np.array([0.0, 0, 1, 1]), 0) is None)
t = np.arange(-1000, 1000, 1000 / 30)
check("one whose change was filmed is", abs(L.jump(t, (t > 0).astype(float), 0) - 1) < 1e-9 and L.jump(np.delete(t, 31), np.delete((t > 0).astype(float), 31), 0) is not None)
hole = (t < -95) | (t > 60)
check("a break anywhere in what is compared counts", L.jump(t[hole], (t[hole] > 0).astype(float), 0) is None)
check("nor for the LED", L.score(np.arange(0, 9000, 150.0), np.zeros(60), [(200.0 * k, [0, 0.4][k % 2]) for k in range(45)], [0, 0.4], usual=1 / 30) is None)
rng = np.random.default_rng(3)
level = rng.integers(3, size=40)
slots = [{"index": k, "t_ms": 1000 + 231 * k, "torch_level": [0, 0.1, 0.2][v]} for k, v in enumerate(level)]
t = np.arange(1000, 1000 + 40 * 231, 1000 / 30)
y = np.log1p(np.array([0, 0.25, 0.5])[level[np.clip(((t - 1008) // 231).astype(int), 0, 39)]] * 2) + rng.normal(0, 0.02, len(t))
starts = []
d = folder("led", manifest={"commits": [], "parts": {}})
with put(picture, part_files=lambda d, m, kind: [({"t_start_ms": 1000.0}, "x")] if kind == 2 else [], _decode=lambda p, t0: (starts.append(t0), iter([(t0, None)]))[1]), put(F, faces=lambda film: (list(film), (t, np.c_[y, y, y], np.full((len(t), 8), 6.0)))[1]):
    got = run(L, {"dir": d, "slots": slots, "segments": None})
check("the palette's full power is told although it was never drawn", got["status"] == "ok" and got["full"] == 0.4)
check("the LED's odds are not rounded before they are judged", got["bits"] > 10 and got["bits"] != round(got["bits"], 1), f"{got['bits']:.2f}")
check("parts of the back camera that play alone start where they do everywhere", starts == [1000.0 - align.BACK_LEAD_MS])

# ---------------------------------------------------------------- glasses
film_ = np.random.default_rng(1).integers(0, 255, (1200, 900, 3), np.uint8)


def eyes(a, b):
    m = np.zeros((478, 2))
    m[33], m[263] = a, b
    return m


check("a glass outside the picture shows nothing", all(G.lens(film_, eyes(a, b), s) is None for a, b in (((-620, 600), (-20, 600)), ((200, -500), (800, -500)), ((1000, 600), (1600, 600)), ((200, 1600), (800, 1600))) for s in (0, 1)))
check("and one inside it does, also over its edge", G.lens(film_, eyes((100, 600), (700, 600)), 0).shape == (240, 276) and G.lens(film_, eyes((-100, 600), (500, 600)), 0).shape == (240, 188))
rng = np.random.default_rng(5)
head = rng.bytes(4)
text = lambda i: base64.b32encode(head + int(i).to_bytes(4, "big") + rng.bytes(7)).decode()
turns = [{"index": i, "t_ms": 250 * i, "qr": text(i), "symbol": i % 2} for i in range(24)]
codes = G.Codes(turns)
strong = lambda s, k: np.r_[12.0 * (np.arange(len(codes.at[s])) == k), np.zeros(G.DECOYS)]
short = types.SimpleNamespace(at=[np.array([0.0, 500.0])] * 2, end=[np.array([500.0, 1000.0])] * 2, drawn=None)
short.shown = lambda s, t: G.Codes.shown(short, s, t)
z = np.r_[0.0, 12.0, np.zeros(G.DECOYS)]
check("a code seen a hundred seconds after the last one is none of these", G.read([(100000.0, 0, 0, 1.0, z), (100000.0, 0, 1, 1.0, z)], short) is None)
check("the last code counts for as long as the others stood", codes.shown(1, 5750 + 499) == 11 and codes.shown(1, 5750 + 501) is None and codes.shown(0, 5750) == 11)
late = [{"index": i, "t_ms": 16 * i if i < 17 else 756, "qr": text(i), "symbol": i % 2} for i in range(18)]
slow = G.Codes(late)
both_ = [(500.0, 0, s, 1.0, np.r_[12.0 * (np.arange(len(slow.at[s])) == k), np.zeros(G.DECOYS)]) for s, k in ((0, 8), (1, 7))]
check("a code stays while the next slot is late, as in the mirror", picture.shown_until(late)[16] == 772 and slow.end[0][-1] == 772 and slow.shown(0, 500) == 8 and slow.shown(1, 500) == 7)
bits_, _, reads_, _ = G.read(both_, slow)
check("and both that were up are read", len(reads_) == 2 and abs(bits_ - 18) < 0.05, f"{bits_:.2f} bits")
kept = G.Codes(turns, [(0.0, 3000.0), (5000.0, 6000.0)])
check("no code is seen while the screen showed none", kept.shown(0, 2990) is not None and kept.shown(0, 4000) is None and kept.shown(0, 5100) is not None and G.Codes(turns, []).shown(0, 10) is None)
check("the recorder's word on that is read, and may be missing", picture.drawn_spans({"extra": {"first_video_wall_ms": 100, "qr_drawn_spans": [{"from_pts_s": 0, "to_pts_s": 3}]}}) == [(100.0, 3100.0)] and picture.drawn_spans({}) is None and picture.drawn_spans(picture.usable({"extra": {"qr_drawn_spans": [{}], "first_video_wall_ms": 1}})[0]) is None)
sure = [(250.0 * k + 120, 0, 1, 1.0, strong(1, k // 2)) for k in range(1, 12, 2)]
either = [(t, side, -1, c, (np.zeros(len(codes.at[0]) + G.DECOYS), z)) for t, side, _, c, z in sure]
a, b = G.read(sure, codes)[0], G.read(either, codes)[0]
check("a look that could be either code is tried as both, and pays for it", a > 10 and a - 1.01 < b < a, f"{a:.2f} and {b:.2f} bits")
luck = []
for k in range(300):
    r = np.random.default_rng(k)
    luck.append(2.0 ** G.read([(t, side, -1, c, tuple(r.normal(0, 1, len(codes.at[s]) + G.DECOYS) for s in (0, 1))) for t, side, _, c, _ in sure], codes)[0])
check("and chance still gives odds of about one", 0.3 < np.mean(luck) < 2.0 and np.mean(np.array(luck) >= 8) <= 1 / 8, f"mean {np.mean(luck):.2f}")
fits = iter([(0.6, np.eye(3, dtype=np.float32)), (-1, None), (-1, None), (0.6, np.eye(3, dtype=np.float32)), (0.5, np.eye(3, dtype=np.float32)), (-1, None), (0.6, np.eye(3, dtype=np.float32)), (0.3, np.eye(3, dtype=np.float32)), (-1, None)])
finder = lambda: lambda frame: np.c_[eyes((100, 600), (800, 600)), np.zeros(478)]
with put(G.solid, FaceFinder=finder), put(G, fit=lambda *a, **k: next(fits), lens=lambda f, m, side: np.zeros((300, 300), np.float32) if side == 0 else None, SMALL=100), put(G.Codes, corners=lambda s, x: 1.0):
    found, _ = G.looks([(0.0, film_), (33.0, film_), (66.0, film_)], codes, 1.2)
check("only a look with the other code beside it is told apart", [q[2] for q in found] == [-1, 1, 0, -1], str([q[2] for q in found]))
held = []


def fit(g, tpl, h, *a):
    held.append(h)
    return 0.6, np.eye(3, dtype=np.float32)


inside = iter([True, False, True])
with put(G.solid, FaceFinder=finder), put(G, fit=fit, lens=lambda f, m, side: np.zeros((300, 300), np.float32) if side == 0 and next(inside) else None, SMALL=100), put(G.Codes, corners=lambda s, x: -1.0):
    G.looks([(0.0, film_), (33.0, film_), (66.0, film_)], codes, 1.2)
check("a glass that left the picture is searched anew", held[0] is None and held[3] is None)
near = {"status": "ok", "bits": 9.96, "codes": 3, "right": 3}
check("9.96 bits are not ten", G.signal(near) == [] and G.signal(near | {"bits": 10.04})[0]["strength"]["bits"] == 10.0)
d = folder("nocapture", manifest={"commits": [], "parts": {}})
got = run(G, {"dir": d, "slots": turns, "segments": None})
check("without the screen's layout the glasses are not read, and it says why", got["status"] == "no_capture_info" and got["signals"] == [] and got["reason"])
broken_ = folder("broken", manifest={"commits": [], "parts": {}}, capture={"layout": {"qrs": [{"center_mm": 5, "side_mm": 0}] * 2}, "extra": {"qr_drawn_spans": 7}})
check("nor with a broken one", run(G, {"dir": broken_, "slots": turns, "segments": None})["status"] == "no_capture_info")

# ---------------------------------------------------------------- camnoise and grain
SHAPE = (640, 360)
sensor = np.random.default_rng(2).normal(0, 1, SHAPE).astype(np.float32)


def learnt(seed, by=sensor, n=12):
    r = np.random.default_rng(seed)
    base = 120 + 1400 * cv2.GaussianBlur(r.normal(0, 1, SHAPE).astype(np.float32), (0, 0), 40)
    num, den = np.zeros(SHAPE, np.float32), np.zeros(SHAPE, np.float32)
    for _ in range(n):
        g = np.clip(base * (1 + 0.012 * by) + r.normal(0, 9, SHAPE), 0, 255).astype(np.float32)
        num, den = num + C.residual(g) * g, den + g * g
    return num, den


mine, other = learnt(10), learnt(11)
C.keep("", "good", "P", other)
C.accept("good")
for k in range(36):
    time.sleep(0.002)
    C.keep("", f"no{k}", "P", (np.ones((8, 4), np.float32) * np.arange(4), np.ones((8, 4), np.float32)))
    if k % 2:
        C.accept(f"no{k}")
check("newer recordings that cannot be used do not hide an older one that can", len(list(C.earlier("me", "P", SHAPE))) == 1)
light = np.full(SHAPE, 1e4, np.float32)
flat = np.zeros(SHAPE, np.float32), light
check("a reference without a pattern is no match", C.same_camera(C.pattern(*mine), [flat, (light, light)])[0] == [] and len(C.same_camera(C.pattern(*mine), [flat, other])[0]) == 1)
check("nor does a recording without one match", C.same_camera(C.pattern(*flat), [other, flat])[0] == [])
C.keep("", "black", "Q", (np.zeros(SHAPE, np.float32), np.zeros(SHAPE, np.float32)))
C.keep("", "flat", "Q", flat)
check("neither a black nor a flat film is kept", not [f for _, _, fs in os.walk(C.STORE) for f in fs if f.startswith(("black", "flat"))])

now = np.r_[np.arange(60) / 30, 3 + np.arange(60) / 30]  # a second of nothing after two
one = [{"t": v, "run": int(v >= 3), "outline": [[0, 0]], "head": [0] * 6, "face": [1.0]} for v in now]
n = C.ACROSS * C.DOWN + 16
sums = np.zeros((len(now), n, 4))
sums[:, :, 1], sums[:, :, 3] = 1.0, 1.0
sums[:, :, 0] = sums[:, :, 2] = np.where(now < 3, 2.0, 0.0)[:, None]
told = C.series(one, sums, (4, 4))
i = {v: k for k, v in enumerate(told["t"])}
check("seconds are not pooled across a break in the film", "f" in told["states"][i[1.5]] and "f" not in told["states"][i[3.0]] and told["rest"][i[3.0]] is None)
check("and nothing is said of the time in between", set(told["states"][i[2.5]]) == {"."} and told["outline"][i[2.5]] is None and told["head"][i[2.5]] is None and len(told["t"]) == len(told["states"]))
rows = [{"t": k / 10, "face": [1.0] if k < 20 else None} for k in range(220)]
near = C.with_face(rows)
check("the face is compared with the picture around its own time", near[:39].all() and not near[41:].any() and C.with_face([dict(r, face=None) for r in rows]).all())
check("not with what was filmed after a break", not C.with_face([dict(r, run=int(k >= 20)) for k, r in enumerate(rows)])[20:].any())

d = folder("film", capture={"device_model": "P 1"})
path = os.path.join(d, "work", "other.mp4")


def film(path, noisy):
    r, out = np.random.default_rng(7), cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, SHAPE[::-1])
    base = 120 + 1400 * cv2.GaussianBlur(r.normal(0, 1, SHAPE).astype(np.float32), (0, 0), 40)
    for has in noisy:
        out.write(np.repeat(np.clip(base * (1 + 0.05 * sensor * has) + r.normal(0, 1.6, SHAPE), 0, 255).astype(np.uint8)[..., None], 3, 2))
    out.release()


film(path, [1] * 120)
check("without kept times the frame rate tells them", [round(t * 30) for t, _ in C.film(path, 3)] == list(range(120)) and len(C.interruptions(path)) == 0)
films.keep(path, 1e6 + 1000 * now)
check("with them the camera does", np.allclose([t for t, _ in C.film(path, 3)], now) and C.interruptions(path).tolist() == [3.0] and np.allclose([t for t, _ in C.film(path, 3, False)], np.arange(120) / 30))
befores = []


class Seen:
    calls = 0

    def __call__(self, im):
        Seen.calls += 1
        m = np.zeros((478, 3))
        m[:, :2] = np.c_[180 + 70 * np.cos(turn), 320 + 100 * np.sin(turn)]
        m[C.OVAL, :2] = np.c_[180 + 70 * np.sin(np.linspace(0, 2 * np.pi, 36, endpoint=False)), 320 - 100 * np.cos(np.linspace(0, 2 * np.pi, 36, endpoint=False))]
        m[33, :2], m[263, :2] = (150, 300), (210, 300)
        return m if Seen.calls <= Seen.until else None


looks = C.looks
k = C.pattern(*C.learn(path))
Seen.until = 1000
with put(C.solid, FaceFinder=Seen), put(C, looks=lambda g, before: (befores.append(before is None), looks(g, before))[1]):
    rows, sums, grid = C.measure(path, k)
check("movement is not measured across a break", [i for i, v in enumerate(befores) if v] == [0, 1, 2, 60, 61, 62] and [r["run"] for r in rows] == [0] * 60 + [1] * 60, str([i for i, v in enumerate(befores) if v]))
# the same start of a film, then twenty seconds in which the pattern is not to be seen and no face either
long_ = os.path.join(d, "work", "long.mp4")
film(long_, [1] * 120 + [0] * 200)
gains = []
for p in (path, long_):
    Seen.calls, Seen.until = 0, 60
    films.forget(p + "none")
    with put(C.solid, FaceFinder=Seen), put(films, walls=lambda _: None):
        gains.append(C.measure(p, k)[1][:60, :, 2].sum())
check("how much of the pattern is due is learnt while the face was there", abs(gains[1] / gains[0] - 1) < 0.1, f"{gains[1] / gains[0]:.2f}")
Seen.calls, Seen.until = 0, 1000
# nearly as unlike as two real films of one phone are, or they would pass for copies
veiled = lambda q, seed: (q[0] + (q[1] + 1) * np.random.default_rng(seed).normal(0, 4 * (q[0] / (q[1] + 1)).std(), SHAPE).astype(np.float32), q[1])
refs = {f"ref{k}": veiled(learnt(20 + k), 30 + k) for k in (1, 2)}
for model in ("P-1", "P-1-back", "unknown"):
    C.keep("", "ref1", model, refs["ref1"])
C.accept("ref1")


def reported(q):
    with open(os.path.join(d, "report.json"), "w") as f:
        json.dump({"noise": q}, f)
    return made.told(os.path.join(d, "report.json"))


with put(C.solid, FaceFinder=Seen):
    got = run(C, {"dir": d, "film": path})
    report = reported(got)
    check("grain that was never made is not current", not grain.current(d))
    grain.main(d)
    check("made, it is", grain.current(d))
    maps = made.told(os.path.join(d, "work", "grain.json"))
    since = time.perf_counter()
    asked_ = [grain.fits(report, maps) for _ in range(100)]
    took = 10 * (time.perf_counter() - since)
    check("which the report and the file tell without a look at the film", all(asked_) and took < 1 and not grain.fits(report, {}) and not grain.fits(None, maps) and not grain.fits({"noise": {"status": "first"}}, maps), f"{took:.3f} ms")
    source = got["made_from"]
    check("the report names what it compared with", [q["id"] for q in source["references"]] == ["ref1"] and got["recordings"] == 1 and len(source["references"][0]["sha256"]) == 64 and source["film"] == made.of(path))
    parts, who = C.stored(os.path.join(C.STORE, "P-1", "ref1.npz"), SHAPE), []
    sums_ = C.same_camera(C.pattern(*C.learn(path)), [parts], who)[1:]
    check("and the map is made with just that", who == source["references"] and all(np.array_equal(a, b) for a, b in zip(sums_, C.together_from(source["references"], "P-1", SHAPE))))
    for model in ("P-1", "P-1-back", "unknown"):
        C.keep("", "ref2", model, refs["ref2"])
    C.accept("ref2")
    two_ = run(C, {"dir": d, "film": path})
    report = reported(two_)
    check("one more recording to compare with makes the map an old one", two_["recordings"] == 2 and [q["id"] for q in two_["made_from"]["references"]] == ["ref1", "ref2"] and not grain.fits(report, maps) and not grain.current(d))
    grain.main(d)
    newer = made.told(os.path.join(d, "work", "grain.json"))
    check("until it is made anew, with both", grain.current(d) and grain.fits(report, newer) and newer["match"] != maps["match"])
    C.keep("", "ref2", "P-1", refs["ref1"])
    C.accept("ref2")
    other_ = run(C, {"dir": d, "film": path})
    check("a recording kept with another content is another one", not grain.fits({"noise": other_}, newer))
    try:
        grain.main(d)
        made_it = True
    except SystemExit:
        made_it = False
    check("and no map is made for a report that was compared with the former", not made_it and not os.path.exists(os.path.join(d, "work", "grain.json")) and grain.current(d) is False)
    report = reported(got)
    grain.main(d)
    films.keep(path, 1e6 + 1000 * np.r_[now[:30], now[30] + 0.01, now[31:]])
    check("nor is one of a film whose pictures were taken at other times between the same ends", not grain.current(d) and made.timeline(path) != source["times"])
    films.keep(path, 1e6 + 1000 * now)
    check("with the former times it is right again", grain.current(d))
    with open(os.path.join(d, "work", "grain.json")) as f:
        grains = json.load(f)
    check("the film it is told to look at is the one it looks at", got["film"] == "other.mp4" and got["status"] == "ok" and got["series"]["clock"] == "capture" and got["series"]["until"] == round(now[-1], 3) and abs(got["series"]["t"][-1] - 5.0) < 0.26, str(got["series"]["t"][-1]))
    check("the grain's pictures are as many as the moments told of, and none is matched in the break", grains["pictures"] == len(got["series"]["t"]) == len(os.listdir(os.path.join(d, "work", "grain"))) == len(grains["match"]) and not any(grains["match"][10]) and any(grains["match"][4]))
    old = got | {"series": C.series([dict(r, t=i / 30, run=0) for i, r in enumerate(rows)], sums, grid)}
    reported(old)
    check("after a report on another clock it no longer is", not grain.current(d))
    grain.main(d)
    with open(os.path.join(d, "work", "grain.json")) as f:
        grains = json.load(f)
    check("also for a report from before the times were kept", grain.current(d) and grains["pictures"] == len(old["series"]["t"]) and all(any(q) for q in grains["match"]))
    os.utime(path)
    films.keep(path, 1e6 + 1000 * now)  # an examination writes both
    same = grain.current(d)
    with open(path, "ab") as f:
        f.write(b"\0")
    check("the same film written again is the same, another is not", same and not grain.current(d))
    reported({"status": "first"})
    stale = grain.current(d)
    try:
        grain.main(d)
    except SystemExit:
        pass
    check("without a series the old pictures go", not stale and grain.current(d) and not os.path.exists(os.path.join(d, "work", "grain.json")))
    films.keep(path, 1e6 + 1000 * now)
    # the rear camera's film, with the front's first picture at one time and another
    rears = []
    for origin in (0.0, 0.047, -0.6, 2.4):
        open(os.path.join(d, "work", "video.mp4"), "w").close()
        np.save(os.path.join(d, "work", "video.mp4.times.npy"), 1e6 + 1000 * (origin + np.arange(3)))
        Seen.calls = 0
        rears.append((origin, run(C, {"dir": d, "film": path, "camera": "back"})))
    os.remove(os.path.join(d, "work", "video.mp4.times.npy"))
    os.remove(os.path.join(d, "work", "video.mp4"))
    flat_ = lambda q: json.dumps({k: v for k, v in q.items() if k != "series"} | {k: v for k, v in q["series"].items() if k not in ("t", "seen", "until")})
    check("when the front camera started changes nothing in the rear one", len({flat_(q) for _, q in rears}) == 1 and all(abs(q["series"]["t"][0] + o) < 1e-9 and abs(q["series"]["until"] + o - now[-1]) < 1e-3 for o, q in rears), str([q["series"]["t"][0] for _, q in rears]))
    os.remove(os.path.join(d, "capture.json"))
    check("without capture.json the camera is compared as one of an unknown model", C.model_of(d) == "unknown" and run(C, {"dir": d, "film": path})["status"] == "ok")

d = folder("tall")
tall, at = os.path.join(d, "work", "video.mp4"), np.r_[np.arange(16) / 30, 1.533]
out = cv2.VideoWriter(tall, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1152, 2048))
for k in range(17):
    out.write(np.full((2048, 1152, 3), 100 + k, np.uint8))
out.release()
films.keep(tall, 1e6 + 1000 * at)
looked = [t for t, _ in C.film(tall, C.EVERY)]
check("a last picture after a break is looked at", np.allclose(looked, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.533]), str(looked))
one = [{"t": t, "run": int(t > 1), "outline": None, "head": None, "face": None} for t in looked]
told = C.series(one, np.ones((7, C.ACROSS * C.DOWN + 16, 4)), (4, 4))
check("and the series goes on to it", told["t"][-1] == 1.5 and len(told["states"]) == len(told["t"]) == 7 and set(told["states"][4]) == {"."})


class Bright:
    name, licence = "bright", "none"

    def map(self, picture):
        return (picture[::8, ::8, 0] > 128).astype(np.float32)


with put(tamper, MODELS={"sparsevit": Bright}, USED="sparsevit"):
    never = tamper.current(d)
    tamper.run(tall, os.path.join(d, "work"), Bright())
    fits_ = tamper.current(d)
    maps = made.told(os.path.join(d, "work", "tamper.json"))
    since = time.perf_counter()
    asked_ = [tamper.fits(d, maps) for _ in range(100)]
    took = 10 * (time.perf_counter() - since)
    check("whether the detector's maps fit is told quickly", all(asked_) and took < 5 and not tamper.fits(d, {}) and not tamper.fits(d, None) and not tamper.fits(d, maps | {"model": "other"}), f"{took:.3f} ms")
    os.utime(tall, ns=(1, 1 + os.stat(tall).st_mtime_ns))
    made.drop(tall + ".id.json")
    unknown_ = tamper.fits(d, maps)
    again_ = tamper.current(d)
    check("of a film written anew too, once it was read", not unknown_ and again_ and tamper.fits(d, maps))
    with open(os.path.join(d, "work", "tamper2.json"), "w") as f:
        f.write("{}")
    leftover = tamper.current(d)
    made.drop(os.path.join(d, "work", "tamper2.json"))
    with open(tall, "ab") as f:
        f.write(b"\0")
    check("but not of another film", not tamper.fits(d, maps))
    check("the detector's maps are current for their own film only", (never, fits_, leftover, tamper.current(d)) == (False, True, False, False), str((never, fits_, leftover)))

# ---------------------------------------------------------------- actions
asked = [{"slot": 188 * k, "t_ms": 3133.0 * k, "index": 2, "name": A.NAMES[2]} for k in range(3)]
t = np.arange(0, 9500, 1000 / 30)
touch = np.zeros((len(t), 16))
gone = np.zeros(len(t), bool)
for a in asked:
    k = int(np.searchsorted(t, a["t_ms"] + 600))
    touch[k:k + 3, 2] = touch[k + 30:k + 32, 2] = 1  # three pictures, 0.9 s of nothing, two more
    gone[k + 3:k + 30] = True
got = A.judge(asked, t[~gone], touch[~gone], t[-1])
check("three pictures of a touch and two after a gap are not five", [q["done"] for q in got["asked"]] == [False] * 3 and got["signals"][0]["result"] != "supports", f"{got['bits']} bits")
touch[:] = 0
for a in asked:
    k = int(np.searchsorted(t, a["t_ms"] + 600))
    touch[k:k + 5, 2] = 1
check("five running are", [q["done"] for q in A.judge(asked, t[~gone | (touch[:, 2] > 0)], touch[~gone | (touch[:, 2] > 0)], t[-1])["asked"]] == [True] * 3)
swapped = A.in_mirror([{"situation": "reflected", "from_s": 0.1 + 0.2, "to_s": 0.6 + 0.1}])
swapped(1.8e12)
check("a stretch includes its first and last pictures", swapped(1.8e12 + 300) and swapped(1.8e12 + 700) and not swapped(1.8e12 + 716))

# ---------------------------------------------------------------- ambient
x, t0, _ = ambient.whole([(0.0, np.full(100, 1)), (50.0, np.full(100, 2))], 1000)
check("a block that overlaps the last one adds what is new in it", len(x) == 150 and (x[:100] == 1).all() and (x[100:] == 2).all())
check("one that lies within it adds nothing", len(ambient.whole([(0.0, np.full(100, 1)), (30.0, np.full(50, 2))], 1000)[0]) == 100)
T0 = 1_798_300_000_000
fix = lambda s, **k: dict(at=[1.0, 2.0], error_m=5, time_ms=T0 + 1000 * s, **k)
got, _ = ambient.fix_of([fix(-10, simulated=True), fix(5, simulated=False), fix(6, simulated=False)], T0, T0 + 10000)
check("a simulated place from before the recording is not this recording's", got["simulated"] is False and len(got["times_ms"]) == 3 and len(got["track"]) == 2)
check("one from the recording is", ambient.fix_of([fix(-10), fix(5, simulated=True), fix(6)], T0, T0 + 10000)[0]["simulated"] is True)
used = {}
with put(ambient, grids=lambda a, b: used.update(at=(a, b)) or {"g": (np.zeros(10), 0, 60)}), put(ambient.hum, odds=lambda x, *a: used.update(n=len(x)) or 0.001):
    hum_ = [(T0 + 200.0 * k, np.ones(480, "<i2")) for k in range(50)]
    got = ambient.follows({(0, 2400): hum_ + [(T0 - 60000.0, np.ones(480, "<i2"))]}, T0, T0 + 10000)
check("one block from another time does not cost the hum of all the others", got == {"g": 0.001} and used["n"] == 50 * 480, str(used))
made = [{"index": k, "t_ms": T0 - 2000 + 200 * k - 10, "seed": "00" * 32} for k in range(70)]
played = [(k, T0 - 2000.0 + 200 * k) for k in range(70)]
silence = {(1, ambient.echo.FS): [(T0 - 1900.0, np.zeros(int(13.8 * ambient.echo.FS), "<i2"))]}
inside = lambda t: T0 <= t <= T0 + 10000
with put(ambient.echo, listen=lambda x, t0, fresh, seeds: [(s, True, 20.0 if inside(t) else 90.0) for s, t in fresh]):
    got = ambient.heard(silence, played, made, T0, T0 + 10000)
    check("the microphone's delay is that of the proven interval", got["delay_ms"] == 20.0 and got["told"] == 51 and got["outside"] == 19, str(got))
    check("sounds outside it do not make up the ten that are needed", ambient.heard(silence, played[:10] + played[20:25], made, T0, T0 + 10000) is None)
    few = ambient.heard(silence, [q for q in played if inside(q[1])][:40], made, T0, T0 + 10000)
said = ambient.signals([], {}, few)[0]["detail"]
check("sounds played, heard and expected are told apart", (few["told"], few["heard"], few["due"]) == (40, 40, 48) and "played 40" in said and "about 48" in said, said)

# the map's one factor comes from the pictures the examiner learns his from
speck = np.array([(90 + 7 * np.cos(a), 160 + 10 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 36)], np.float32)  # a face in a far mirror, too small to be judged
gains = []
for longer, far_face in ((False, None), (True, None), (True, speck)):
    r, fine, face = np.random.default_rng(13), grain.Fine(), np.array([(90 + 35 * np.cos(a), 160 + 50 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)], np.float32)
    inside_ = grain.Fine.oval(face, (320, 180)) > 0
    for k in range(60 + 180 * longer):
        late_, due_ = k >= 60, np.full((320, 180), 0.03, np.float32)
        got_ = due_ * (1.5 if late_ else np.where(inside_, 0.7, 1.0)) + r.normal(size=due_.shape)
        fine.rows.append((k / 30 + late_, got_.astype(np.float32), np.ones_like(due_), due_, far_face if late_ else face, int(late_), got_.astype(np.float32), np.ones_like(due_), not late_))
    fine.done()
    gains.append((fine.gain, float((fine.at(0.5)[inside_] < -3).mean())))
check("a later stretch without the face, or with one too small to be judged, changes nothing of the map on it", all(abs(gains[0][0] - g) < 0.02 and gone_ < 0.02 for g, gone_ in gains), [tuple(round(v, 3) for v in g) for g in gains])

from checks.noise import check as camnoise
check("a face is large enough by the film's own size", not camnoise.enough(6543, (1920, 1080)) and camnoise.enough(10500, (1920, 1080)) and not camnoise.enough(39000, (3840, 2160)))

shutil.rmtree(TMP)
print(f"{sum(results)}/{len(results)} passed")
raise SystemExit(not all(results))
