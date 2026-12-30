"""Interruptions, lights that were off, limits and delays in shared/picture.py, shared/align.py, checks/detector/check.py and shared/films.py, on made-up input.

run: .venv/bin/python test_sweep_checks.py
"""
import base64
import inspect
import itertools
import json
import os
import sys
import tempfile

import cv2
import numpy as np

from shared import align
from shared import picture
from checks.detector import check as detectors
from shared import films
from shared import rigid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION, T0, FRAME = "5a17c0de" + "00" * 28, 1_800_000_000_000, 1000 / 30
try:
    import test_rigid
except ImportError:
    test_rigid = None
results = []


def test(f):
    """Runs it at once; an exception is a failure of that test, not of the rest"""
    try:
        got = f()
        ok, said = got if isinstance(got, tuple) else (got, "")
    except Exception as e:
        ok, said = False, f"{type(e).__name__}: {e}"
    results.append(bool(ok))
    print("ok  " if ok else "FAIL", f.__doc__, f" [{said}]" if said != "" else "")


def code(rng):
    return base64.b32encode(bytes.fromhex(SESSION)[:4] + bytes(rng.integers(0, 256, 11, dtype=np.uint8))).decode()


def make_slots(rng, starts, hold=1, rev2=True):
    """Slots at these times from T0; a fresh colour for the upper half every `hold`, for the lower one in between"""
    out, up, down, starts = [], None, None, np.asarray(starts).tolist()
    for k, t in enumerate(starts):
        up = picture.PALETTE_2[rng.integers(8)] if k % hold == 0 else up
        down = picture.PALETTE_2[rng.integers(8)] if k % hold == hold // 2 or k == 0 else down
        out.append({"index": k, "t_ms": T0 + t, "rgb": list(up), "qr": code(rng), **({"rgb2": list(down), "symbol": k % 2} if rev2 else {})})
    return out


def plain(wall, **kw):
    """What observe() says of a picture that shows nothing"""
    return {"wall": wall, "ours": 0, "full_view": False, "loc": None, "texts": [], "screen": None, "spill": None, "lower": None, "face": False,
            "tint": np.array([80.0, 80, 80]), "centre": np.array([80.0, 80, 80]), "shape": (64, 48), "codes": [], "squares": None, **kw}


def judged(frames, slots, capture=None, back=(), imu=(), **report):
    return picture.evaluate({"frames": frames, "flow": [], "back": list(back)}, np.array(imu), {"slots": slots, "session": SESSION, "mode": 0, **report}, capture)


UNPLACED = {"located": False, "symbols": 1}
said = lambda got, name: next((q["result"] for q in got["signals"] if q["name"] == name), None)
texture = lambda h=360, w=202, seed=1: cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 255, (h, w, 3), np.uint8), (0, 0), 2)

# ---- motion ----
gt = np.arange(0, 12, 0.01)
wave = np.sin(7 * gt ** 1.2) + 0.5 * np.sin(23 * gt)


def imu_of(t, pan):
    out = np.zeros((len(t), 14))
    out[:, 0], out[:, 2] = 100 + t, pan
    return out


def rows_of(t, pan):
    return [(T0 / 1000 + a, 0.01 * np.sin(a), float(b), 0.02 * np.cos(3 * a)) for a, b in zip(t, pan)]


CLOCK = {"pts_to_wall_ms": T0 - 100e3}
moves = lambda rows, imu: picture.motion_evidence(rows, imu, CLOCK, T0)
at30 = np.arange(0.05, 11.9, 1 / 30)


@test
def t():
    """gyro missing while the picture was followed: nothing is said, and why"""
    keep = (gt < 4) | (gt >= 8)
    at = np.linspace(4.25, 7.75, 105)
    got = moves(rows_of(at, np.sin(20 * at)), imu_of(gt[keep], np.sin(8 * gt[keep])))
    return got["status"] == "insufficient" and "not read" in got["reason"], got.get("reason", got.get("best"))


@test
def t():
    """a gap in the gyro costs only itself: the rest still matches, compared on what was measured"""
    keep = (gt < 4) | (gt >= 6)
    got = moves(rows_of(at30, np.interp(at30, gt, wave)), imu_of(gt[keep], wave[keep]))
    return got["pass"] and got["best"] > 0.99 and got["frames_compared"] < 0.87 * len(at30), (got["best"], got["frames_compared"], len(at30))


@test
def t():
    """no picture motion is made up across an outage of the camera"""
    flow = picture.Flow()
    for ms in (0, 33, 66, 2066, 2099):
        flow.push(T0 + ms, texture())
    return [round(1000 * r[0] - T0) for r in flow.rows] == [16, 50, 2082] or [round(1000 * r[0] - T0) for r in flow.rows] == [16, 49, 2082], [round(1000 * r[0] - T0) for r in flow.rows]


@test
def t():
    """a slow camera is still followed"""
    flow = picture.Flow()
    for k in range(12):
        flow.push(T0 + 200 * k, texture())
    return len(flow.rows) >= 10, len(flow.rows)


@test
def t():
    """a picture of another size starts afresh"""
    flow = picture.Flow()
    for k, size in enumerate([(720, 1280)] * 3 + [(960, 1280)] * 3):
        flow.push(T0 + 33 * k, texture(*size))
    return len(flow.rows) == 4, len(flow.rows)


@test
def t():
    """four seconds of matching motion: too short to rule out luck, so no point"""
    k, at = gt < 4, at30[at30 < 3.95]
    got = moves(rows_of(at, np.interp(at, gt, wave)), imu_of(gt[k], wave[k]))
    told = picture.signals({"pattern": {}, "situation": "direct", "motion": got})[0]
    return got["p_value"] is None and not got["pass"] and told["result"] == "not_enough_evidence" and "Too little" in told["detail"], (got["best"], told["detail"])


@test
def t():
    """gyro at 100 Hz, then at 25: displaced by seconds and not by readings, matching motion passes and unrelated motion does not"""
    keep = (gt < 4) | (np.arange(len(gt)) % 4 == 0)
    asked, real = [], films.sample

    def spy(t, at, v):
        asked.append(np.asarray(t))
        return real(t, at, v)
    films.sample = spy
    try:
        good = moves(rows_of(at30, np.interp(at30, gt, wave)), imu_of(gt[keep], wave[keep]))
    finally:
        films.sample = real
    # how far every reading was displaced in each comparison, round the 12 seconds
    base = 100 + at30 - 0.15
    slid = [(q - base) % (len(gt) * 0.01) for q in asked[1 + 37 : 1 + 41 * 37 : 37]]
    even = [np.ptp(q[np.isfinite(q)][20:-20]) for q in slid]
    bad = moves(rows_of(at30, np.sin(17 * at30)), imu_of(gt[keep], wave[keep]))
    return good["pass"] and not bad["pass"] and len(slid) == 40, (good["p_value"], bad["best"], bad["p_value"])


@test
def t():
    """the picture has to roll as the phone rolls: another roll is another phone's, a still phone or one that only pans accuses nobody"""
    rng = np.random.default_rng(3)
    def of(z, pan, c, shift):
        imu = imu_of(gt, pan)
        imu[:, 3] = z
        return moves([(T0 / 1000 + x, a, b, 0.0) for x, a, b in zip(at30, c, shift)], imu)
    roll = np.interp(gt, np.arange(0, gt[-1] + 1, 0.4), rng.normal(size=int((gt[-1] + 1) / 0.4) + 1))[: len(gt)]
    other = np.interp(at30, np.arange(0, gt[-1] + 1, 0.4), rng.normal(size=int((gt[-1] + 1) / 0.4) + 1))
    still, own = 0 * gt, -np.interp(at30, gt, roll)
    noise = rng.normal(size=len(at30)) * 0.3
    got = {"own": of(roll, still, own + noise, 0 * at30), "another's": of(roll, still, other, 0 * at30), "still phone": of(0.06 * roll, still, 0.06 * own + noise, 0 * at30),
           "only pans": of(0.001 * roll, wave, 0 * at30, np.interp(at30, gt, wave))}
    say = {k: (v.get("pass"), v.get("unrelated"), v.get("roll_share"), v.get("roll_share_by_chance")) for k, v in got.items()}
    return say["own"][:2] == (True, False) and say["another's"][:2] == (False, True) and not say["still phone"][1] and say["only pans"][:2] == (True, False), say


LENS = {"intrinsics": {"fx": 240.0, "fy": 240.0, "cx": 101.0, "cy": 180.0}, "frame": {"width": 202, "height": 360}}
patch = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (90, 90, 3), np.uint8), (5, 5), 0.8)[:60, :60]


def filmed(turn, seconds=8.0, at=(101, 180), through=None):
    """A still scene, one patch of texture on grey, filmed by a camera that turns: `turn(t)` is its rotation vector about the picture's axes (x right, y down);
    or seen as the matrix `through(t)` says"""
    k = np.array([[240.0, 0, 101], [0, 240, 180], [0, 0, 1]])
    base = np.full((360, 202, 3), 127, np.uint8)
    patch = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (90, 90, 3), np.uint8), (5, 5), 0.8)
    base[at[1] - 45 : at[1] + 45, at[0] - 45 : at[0] + 45] = patch
    flow = picture.Flow({"intrinsics": {"fx": 240.0, "fy": 240.0, "cx": 101.0, "cy": 180.0}, "frame": {"width": 202, "height": 360}})
    for i in range(int(60 * seconds)):
        m = through(i / 60) if through else k @ cv2.Rodrigues(-np.asarray(turn(i / 60), float))[0] @ np.linalg.inv(k)
        flow.push(T0 + 1000 * i / 60, cv2.warpPerspective(base, m, (202, 360), borderValue=(127, 127, 127)))
    return flow.rows


def turned(rate, seconds=8.0, noise=0.0):
    """The gyro beside it, about the phone's own axes"""
    t = np.arange(0, seconds, 0.01)
    imu = np.zeros((len(t), 14))
    imu[:, 0], imu[:, 1:4] = 100 + t, np.array([rate(x) for x in t]) + np.random.default_rng(1).normal(0, noise, (len(t), 3))
    return imu


swing = lambda t: 0.011 * np.sin(6 * t) + 0.008 * np.sin(10.3 * t) + 0.004 * np.sin(19 * t)
swung = lambda t: 0.066 * np.cos(6 * t) + 0.0824 * np.cos(10.3 * t) + 0.076 * np.cos(19 * t)
speech = lambda m: (m.get("pass"), m.get("unrelated"), m.get("roll_rms"), m.get("roll_share"), m.get("roll_share_by_chance"))


@test
def t():
    """a pan turns the picture too where it is followed off the middle: it cannot hide the phone's roll and so accuse it"""
    got = [moves(filmed(lambda t: np.array([0, 4, 1]) * swing(t), at=(101, y)), turned(lambda t: np.array([0, -4, 1]) * swung(t))) for y in (180, 60)]
    return all(m["pass"] and not m["unrelated"] for m in got), [speech(m) for m in got]


@test
def t():
    """a steady roll has nothing to be compared by, with or without noise in the gyro"""
    got = [moves(filmed(lambda t: (0, 0, 0.08 * t)), turned(lambda t: (0, 0, 0.08), noise=n)) for n in (0, 0.001, 0.004)]
    return not any(m.get("unrelated") for m in got), [speech(m) for m in got]


@test
def t():
    """a roll the other way round earns nothing"""
    rows = filmed(lambda t: (0, 0, swing(t)))
    own, other = moves(rows, turned(lambda t: (0, 0, swung(t)))), moves(rows, turned(lambda t: (0, 0, -swung(t))))
    return own["pass"] and not other["pass"], (speech(own), speech(other))


shaken = lambda t: 0.12 * np.sin(7 * t ** 1.2) + 0.06 * np.sin(23 * t)


def file_with(imu, starts_ms, kinds=(3,), late=0.0):
    """A folder with these readings in stretches of a second, each signed as begun at `starts_ms` plus its first time, and its manifest"""
    d = tempfile.mkdtemp()
    os.makedirs(d + "/parts")
    commits, parts = [], {}
    for k in range(0, len(imu), 100):
        with open(f"{d}/parts/{k}.imu", "wb") as f:
            f.write(b"IMU1" + b"".join(picture.IMU_RECORD.pack(*r) for r in imu[k : k + 100]))
        parts[str(k)] = f"{k}.imu"
        commits.append({"body": {"t_start_ms": starts_ms + 1000 * k / 100 + late, "parts": [{"kind": n, "hash": str(k)} for n in kinds]}})
    return d, {"commits": commits, "parts": parts}


def shown(rows, imu, told, origin=None, back=()):
    """The whole judgement of a recording with this movement, whose phone tells this clock"""
    walls = [T0 + 1000 * i / 30 for i in range(300)]
    seen = [plain(w) for w in walls]
    return picture.evaluate({"frames": seen, "flow": rows, "back": list(back), "origin": origin}, imu, {"slots": make_slots(np.random.default_rng(3), np.arange(0, 10000, 100), hold=4), "session": SESSION, "mode": 0}, {"pts_to_wall_ms": told})


@test
def t():
    """a clock that is not the signed records' is theirs: moved by two seconds, by five or by none, the same is said of the movement"""
    imu, at = turned(lambda t: (0, 0, shaken(t))), np.arange(1, 240) / 30 - 1 / 60
    imu[:, 0] -= 100
    rows = [(T0 / 1000 + a, -0.6 * shaken(abs(a - 2)), 0.0, 0.0) for a in at]
    origin = picture.signed_origin(*file_with(imu, T0))
    got = [shown(rows, imu, T0 + off, o) for off in (0, 2000, 5000, -3000) for o in ((origin, None) if off >= 0 else (origin,))]
    return origin == (T0 + 0.5, 3) and all(said(q, "motion") == "contradicts" for q in got) and [bool(q.get("clock_corrected")) for q in got] == [False, False, True, True, True, True, True], [speech(q["motion"]) for q in got]


@test
def t():
    """a false time costs its reading and no other"""
    imu, at = turned(lambda t: (0, 0, shaken(t))), np.arange(1, 240) / 30 - 1 / 60
    imu[:, 0] -= 100
    rows, out = [(T0 / 1000 + a, 0.025 * np.sin(27 * a), 0.0, 0.0) for a in at], []
    for k, v in ((-1, 7.99), (-1, 4.0), (-1, 1e18), (-1, np.nan), (400, 1e18), (400, -5.0), (0, 1e9), (400, 4.9), (400, 3.1)):
        bad = imu.copy()
        bad[k, 0] = v
        out.append(shown(rows, bad, T0))
    return all(said(q, "motion") == "contradicts" for q in out) and [q["motion"]["imu_samples"] for q in out] == [800] + 8 * [799], [(q["motion"].get("imu_samples"), speech(q["motion"])) for q in out]


@test
def t():
    """a clock told a little wrong is put right to the millisecond where motion was signed by itself, and to a tenth of a second where it was not"""
    imu, at = turned(lambda t: (0, 0, shaken(t))), (np.arange(1, 240) - 0.5) / 30
    imu[:, 0] -= 100
    alone, beside = picture.signed_origin(*file_with(imu, T0)), picture.signed_origin(*file_with(imu, T0, kinds=(1, 3), late=-20))
    out = [shown([(T0 / 1000 + t, -0.6 * shaken(abs(t + d)), 0.0, 0.0) for t in at], imu, T0 + off, alone) for d in (-0.28, 0.28) for off in (0, 90, -90, 101)]
    keeps = [picture.clocked({"pts_to_wall_ms": T0 + off}, o)["pts_to_wall_ms"] - T0 for o, off in ((alone, 1), (alone, 5), (beside, 60), (beside, 90), (None, 60))]
    return all(said(q, "motion") != "supports" and speech(q["motion"])[:3] == speech(out[0]["motion"])[:3] for q in out) and keeps == [1, 0.5, 60, -20, 60], ([speech(q["motion"]) for q in out], keeps)


@test
def t():
    """a screen too big for its codes hides nothing of the picture"""
    lay = rigid.Layout(test_rigid.CAPTURE) if test_rigid else None
    if lay is None:
        return True, "not run here"
    told = test_rigid.CAPTURE["screen"]
    big = {**test_rigid.CAPTURE, "screen": {**told, "width_mm": 10 * told["width_mm"], "height_mm": 10 * told["height_mm"]}}
    return picture.fits_its_codes(lay, test_rigid.CAPTURE) and not picture.fits_its_codes(rigid.Layout(big), big)


@test
def t():
    """a sensor that began late is compared from there on, by the right clock; with nothing in common there is nothing to say"""
    t60, out = (np.arange(180) + 0.5) / 60, []
    rows = [(T0 / 1000 + a, -shaken(a), 0.0, 0.0) for a in t60]
    imu = turned(lambda t: (0, 0, shaken(t)), seconds=12)
    imu[:, 0] -= 100
    for late in (1.6, 3.0):
        out.append(shown(rows, imu[imu[:, 0] >= late], T0, (T0, 3)))
    return not any(q["motion"].get("unrelated") or q["motion"].get("pass") is False and "roll_share" in q["motion"] and q["motion"]["roll_share"] < 0.9 for q in out) and out[1]["motion"]["status"] == "insufficient", [(q["motion"].get("frames_compared"), speech(q["motion"])) for q in out]


@test
def t():
    """fast shaking the wrong way round earns nothing for fitting half a swing later"""
    out = []
    for f in (1, 25 / 21, 30 / 21):
        parts = [(0.006, 21 * f), (0.003, 24.57 * f), (0.002, 18.48 * f)]
        rows = filmed(lambda t: (0, 0, sum(a * np.sin(w * t) for a, w in parts)))
        out += [moves(rows, turned(lambda t: (0, 0, sign * sum(a * w * np.cos(w * t) for a, w in parts)))) for sign in (1, -1)]
    return [m["pass"] for m in out] == 3 * [True, False], [(m["best"], m["lag_s"], m["pass"]) for m in out]


@test
def t():
    """moving sideways before something slanted takes the roll out of the picture; the phone is not accused of it"""
    k = np.array([[240.0, 0, 101], [0, 240, 180], [0, 0, 1]])
    out = []
    for lever in (0, 0.3, 0.35, 0.45, 0.55):
        def seen(t):
            a = swing(t)
            step = lever * np.array([np.sin(a), 1 - np.cos(a), 0.0])
            return k @ cv2.Rodrigues(np.array([0.0, 0.0, -a]))[0] @ (np.eye(3) - np.outer(step, [0.0, 1.5, 1.0]) / 0.3) @ np.linalg.inv(k)
        out.append(moves(filmed(None, through=seen), turned(lambda t: (0, 0, swung(t)), noise=0.002)))
    return not any(m["unrelated"] for m in out), [speech(m) for m in out]


@test
def t():
    """the phone's own screen in a mirror does not turn with the room, and is not asked: alone it says nothing, beside a wall the wall decides"""
    k, rng = np.array([[240.0, 0, 101], [0, 240, 180], [0, 0, 1]]), np.random.default_rng(5)
    wall = np.full((360, 202, 3), 127, np.uint8)
    wall[20:80, 20:80] = patch
    out = []
    for behind in (np.full((360, 202, 3), 127, np.uint8), wall):
        flow, bare = picture.Flow(LENS), picture.Flow(LENS)
        for i in range(480):
            t = i / 60
            r = cv2.Rodrigues(np.array([0.0, 0.0, -swing(t)]))[0]
            frame = cv2.warpPerspective(behind, k @ r @ np.linalg.inv(k), (202, 360), borderValue=(127, 127, 127))
            frame[137:224, 81:121] = 20
            for top in (145, 183):
                frame[top : top + 32, 85:117] = cv2.resize(rng.integers(0, 2, (16, 16), np.uint8) * 235, (32, 32), interpolation=cv2.INTER_NEAREST)[..., None]
            for f in (flow, bare):
                f.push(T0 + 1000 * t, frame)
            flow.leave_out(np.array([(81, 137), (121, 137), (121, 224), (81, 224)]) if i % 3 else None)
        out.append((moves(flow.rows, turned(lambda t: (0, 0, swung(t)))), len(flow.rows), len(bare.rows)))
    return out[0][0]["status"] == "insufficient" and out[1][0]["pass"] and not out[1][0]["unrelated"], [(speech(m), a, b) for m, a, b in out]


@test
def t():
    """broken parts of the phone's description cost themselves alone"""
    c, bad = picture.usable({"device_model": 1, "cameras": [{"position": "front", "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0}}, {"position": "back", "width": 600, "intrinsics": {"fx": 500}}]})
    return "device_model" not in c and c["cameras"][0]["intrinsics"] and "intrinsics" not in c["cameras"][1] and sorted(bad) == ["device_model", "intrinsics"], (c, bad)


@test
def t():
    """a correlation just under the limit is under it, however it is printed"""
    f = {"status": "ok", "best": 0.3, "p_value": 0.9, "pass": False, "unrelated": True}
    old = {k: v for k, v in f.items() if k != "unrelated"}
    r = lambda m: picture.signals({"pattern": {}, "situation": "direct", "motion": m})[0]["result"]
    got = moves(rows_of(at30, np.sin(17 * at30)), imu_of(gt, wave))
    return r(f) == "contradicts" and r(old) == "not_enough_evidence" and isinstance(got["unrelated"], bool), r(f)


@test
def t():
    """too few pictures, no sensor readings and no movement are told apart"""
    tell = lambda rows, imu: picture.signals({"pattern": {}, "situation": "direct", "motion": moves(rows, imu)})[0]["detail"]
    turn = rows_of(at30, np.interp(at30, gt, wave))
    a, b, c = tell(turn[:29], imu_of(gt, wave)), tell(turn, imu_of(gt + 500, wave)), tell(turn, imu_of(gt, 0 * wave))
    return "followed" in a and "not read" in b and "moved too little" in c, (a, b, c)


# ---- films put together ----
def film(path, count=20, size=(320, 240), level=lambda k: 5 * k):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for k in range(count):
        w.write(np.full((size[1], size[0], 3), level(k), np.uint8))
    w.release()


def bundle(d, parts):
    """parts: [(kind, start ms, bytes)]"""
    os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    os.makedirs(os.path.join(d, "work"), exist_ok=True)
    commits, names = [], {}
    for n, (kind, start, data) in enumerate(parts):
        names[f"h{n}"] = f"p{n}_{len(data)}"
        with open(os.path.join(d, "parts", names[f"h{n}"]), "wb") as f:
            f.write(data)
        commits.append({"body": {"index": n, "t_start_ms": start, "t_end_ms": start + 500, "parts": [{"hash": f"h{n}", "kind": kind}]}})
    return {"commits": commits, "parts": names}


def whole(tmp, **kw):
    film(p := os.path.join(tmp, "one.mp4"), **kw)
    with open(p, "rb") as f:
        return f.read()


with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    one = whole(tmp)

    @test
    def t():
        """times are kept beside a film only when it was decoded to its end"""
        d = os.path.join(tmp, "a")
        m, work = bundle(d, [(0, T0, one[:200]), (1, T0, one[200:])]), os.path.join(d, "work")
        list(itertools.islice(picture.iter_frames(d, m, work), 5))
        early = films.walls(os.path.join(work, "video.mp4"))
        n = len(list(picture.iter_frames(d, m, work)))
        return early is None and len(films.walls(os.path.join(work, "video.mp4"))) == n == 20, n

    @test
    def t():
        """a film of the parts as they are now, never one left from before; none for a camera that is not there"""
        d = os.path.join(tmp, "b")
        two = whole(tmp, count=12)
        m, work = bundle(d, [(0, T0, one[:200]), (1, T0, one[200:]), (4, T0, one[:200]), (2, T0, one[200:])]), os.path.join(d, "work")
        a, b = picture.combined_video(d, m, work), picture.combined_video(d, m, work, 2)
        m = bundle(d, [(0, T0, two[:200]), (1, T0, two[200:])])
        c, none = picture.combined_video(d, m, work), picture.combined_video(d, m, work, 2)
        return a.endswith("/video.mp4") and b.endswith("/video2.mp4") and len(films.walls(c)) == 12 and none is None and not os.path.exists(b), none

    @test
    def t():
        """parts that play by themselves become a film for either camera, pictures of another size and all, with their times"""
        d = os.path.join(tmp, "c")
        small, work = whole(tmp, count=10, size=(160, 120)), os.path.join(d, "work")
        m = bundle(d, [(1, T0, one), (1, T0 + 2000, small), (2, T0, one)])
        open(os.path.join(work, "video.mp4"), "wb").write(b"old")
        a, b = picture.combined_video(d, m, work), picture.combined_video(d, m, work, 2)
        s, r = films.seconds(a), films.seconds(b)
        count = len(list(picture._decode(a, 0)))
        return (count == len(s) == 30 and abs(s[20] - 2) < 1e-6 and not os.path.exists(os.path.join(work, "video.mp4")) and len(r) == 20
                and abs(1000 * r[0] + picture.BACK_LEAD_MS) < 0.01), (count, round(float(r[0]), 4))

    @test
    def t():
        """the back camera's own start is one number everywhere"""
        d = os.path.join(tmp, "c")
        m = bundle(d, [(1, T0, one), (2, T0, one)])
        wall, _ = next(picture.iter_frames(d, m, os.path.join(d, "work"), 2, 4, "video2.mp4"))
        return wall == T0 - align.BACK_LEAD_MS == T0 - picture.BACK_LEAD_MS, round(T0 - wall, 1)

    @test
    def t():
        """detector readings say when their pictures were taken, by the pictures there are"""
        p = os.path.join(tmp, "d.mp4")
        film(p, 40)
        row = np.r_[120, 60, 80, 100, 145, 95, 175, 95, 160, 115, 148, 135, 172, 135, 0.9].astype(np.float32)

        class Stub(detectors._Detector):
            name = label = repo = "stub"
            revision = "0"

            def _load(self, device):
                pass

            def predict(self, images, device):
                return [0.5] * len(images)
        kept, seen = detectors._CANDIDATES, detectors._CROPPER.detect
        detectors._CANDIDATES, detectors._CROPPER.detect = {n: Stub() for n in detectors.list_detectors()}, lambda im: row
        try:
            by_rate = detectors.score_video(p, 8)
            films.keep(p, T0 + np.where(np.arange(40) < 20, 0, 3000) + FRAME * np.arange(40))
            by_clock = detectors.score_video(p, 8)
        finally:
            detectors._CANDIDATES, detectors._CROPPER.detect = kept, seen
        a, b = by_rate["combined"], by_clock["combined"]
        places = np.round(np.linspace(0, 39, 8)).astype(int)
        one_ = next(iter(by_clock["detectors"].values()))
        return ("clock" not in a and np.allclose(a["at_s"], places / 30, atol=1e-3) and b["clock"] == one_["clock"] == "capture" and one_["at_s"] == b["at_s"]
                and np.allclose(b["at_s"], places * FRAME / 1000 + 3 * (places >= 20), atol=1e-3) and by_clock["frames_in_film"] == 40 and len(a["at"]) == 8), b["at_s"]

    @test
    def t():
        """a header that counts too many pictures does not move the readings"""
        p, real = os.path.join(tmp, "d.mp4"), cv2.VideoCapture
        films.forget(p)
        film(p, 40)

        class Lying:
            def __init__(self, *a):
                self.cap = real(*a)

            def get(self, what):
                return 400 if what == cv2.CAP_PROP_FRAME_COUNT else self.cap.get(what)

            def __getattr__(self, name):
                return getattr(self.cap, name)
        cv2.VideoCapture = Lying
        try:
            frames, places, total, fps = detectors._sample_placed(p, 8)
        finally:
            cv2.VideoCapture = real
        return places == np.round(np.linspace(0, 39, 8)).astype(int).tolist() and total == 40 and len(detectors._sample_frames(p, 8)) == 8, (places, total)

    @test
    def t():
        """the alignment command reads a recording of either revision"""
        from shared import fast
        d, slots = os.path.join(tmp, "e"), make_slots(np.random.default_rng(1), np.arange(0, 700, 16))
        m = bundle(d, [(0, T0, one[:200]), (1, T0, one[200:]), (4, T0, one[:200]), (2, T0, one[200:])])
        for name, got in (("manifest.json", {"version": 2, "blocks": []}), ("report.json", {"structural": {"slots": slots, "session": SESSION, "segments": []}})):
            with open(os.path.join(d, name), "w") as f:
                json.dump(got, f)
        kept, fast.common = fast.common, lambda manifest, report, blocks=None: m
        try:
            return align.from_bundle(d) == []
        finally:
            fast.common = kept


# ---- the screen followed from picture to picture ----
@test
def t():
    """the screen is not followed across an interruption, forwards or backwards"""
    capture = {"layout": {"qrs": [{"center_mm": [0, 30], "side_mm": 50}, {"center_mm": [0, -30], "side_mm": 50}]}, "screen": {"width_mm": 64, "height_mm": 140}}
    slots = make_slots(np.random.default_rng(1), np.arange(0, 5000, 100))
    times = [0, 33, 66, 2066, 2099, 4000, 4033]
    asked, names = [], ("iter_frames", "read_qr", "follow_screen", "face_colour", "half_colour", "code_colour")
    kept, locate, find = {n: getattr(picture, n) for n in names}, rigid.locate, picture.newest.sample
    now = {}

    def films_(*a, **k):
        for n, ms in enumerate(times if len(a) < 4 else []):
            now["n"] = n
            yield T0 + ms, np.full((120, 90, 3), n, np.uint8)
    picture.iter_frames, picture.read_qr = films_, lambda f: [(slots[0]["qr"], np.zeros((4, 2)))] if now["n"] in (2, 5) else []
    picture.follow_screen = lambda a, b, h, m, lay: asked.append((int(a[0, 0]), int(b[0, 0]))) or {"located": True, "h": h, "mirrored": m, "tracked": True}
    picture.face_colour, picture.half_colour, picture.code_colour = lambda f: (np.zeros(3), False), lambda *a: None, lambda *a: None
    rigid.locate, picture.newest.sample = lambda *a: {"located": True, "h": np.eye(3), "mirrored": True, "symbols": 2, "single": False}, lambda *a: None
    try:
        picture.observe("", {}, {"slots": slots, "session": SESSION}, "", capture)
    finally:
        for n, f in kept.items():
            setattr(picture, n, f)
        rigid.locate, picture.newest.sample = locate, find
    # 3 comes after a break and 5 after another: neither is reached from the other side
    return sorted(asked) == [(1, 0), (2, 1), (5, 6)], sorted(asked)


# ---- lights that were off ----
rng = np.random.default_rng(7)
slots10 = make_slots(rng, np.arange(0, 10000, 100), hold=4)


def lit_face(slots, seconds=10):
    out = []
    for ms in np.arange(40, 1000 * seconds, FRAME):
        s = [q for q in slots if q["t_ms"] <= T0 + ms - 30][-1:] or slots[:1]
        light = (picture.lin(s[0]["rgb"]) + picture.lin(s[0]["rgb2"])) / 2
        out.append(plain(T0 + ms, face=True, tint=255 * (0.05 + 0.4 * light) ** (1 / 2.2)))
    return out


def mirrored(slots, every=1):
    """Pictures of a mirror in which every code is read on time"""
    text = {}
    out = []
    for ms in np.arange(5, 10000, FRAME):
        k = [n for n, s in enumerate(slots) if s["t_ms"] <= T0 + ms][-1]
        out.append(plain(T0 + ms, ours=1, texts=[slots[k]["qr"]], full_view=True, loc={"located": True, "h": np.eye(3), "mirrored": True, "layout_points": [], "image_points": [], "single": False, "symbols": 1}))
    return out


@test
def t():
    """colours count when the screen showed them, and not at all when it did not"""
    on, off = judged(lit_face(slots10), slots10, emitters=7), judged(lit_face(slots10), slots10, emitters=6)
    legacy = judged(lit_face(slots10), slots10)
    return said(on, "light_on_face") == said(legacy, "light_on_face") == "supports" and said(off, "light_on_face") is None and "colour" not in off["pattern"] and off["pattern"]["frames_with_face"] > 200


@test
def t():
    """codes that were never enabled are reported and not credited"""
    planar, rigid.planar_poses = rigid.planar_poses, lambda *a: []
    try:
        on, off = judged(mirrored(slots10), slots10, emitters=7), judged(mirrored(slots10), slots10, emitters=5)
    finally:
        rigid.planar_poses = planar
    return (said(on, "qr") == "supports" and all(said(off, n) is None for n in ("qr", "screen_colour", "own_reflection")) and off["pattern"]["qr_not_enabled"]["decodes"] == 300
            and off["pattern"]["pass"] is None and "rigid" not in off), (said(on, "qr"), off["pattern"].get("qr_not_enabled"))


spans = lambda *s: {"extra": {"first_video_wall_ms": T0, "qr_drawn_spans": [{"from_pts_s": a, "to_pts_s": b, "situation": "unknown"} for a, b in s]}}


@test
def t():
    """codes are owed only while they were drawn"""
    reads = [(f["wall"], x) for f in mirrored(slots10) for x in f["texts"] if not 3000 < f["wall"] - T0 < 8000]
    whole_, drawn = (picture.qr_evidence(reads, slots10, SESSION, FRAME, None, None, q) for q in (None, picture.drawn_spans(spans((0, 1.5), (1.5, 3), (8, 10)))))
    return not whole_["coverage_ok"] and drawn["coverage_ok"] and 45 <= drawn["slots_owed"] <= 51, (whole_["slots_owed"], drawn["slots_owed"])


@test
def t():
    """a code read while the phone says it drew none is told, not credited and not held against it"""
    reads = [(f["wall"], x) for f in mirrored(slots10) for x in f["texts"]]
    got = picture.qr_evidence(reads, slots10, SESSION, FRAME, None, None, picture.drawn_spans(spans((0, 3))))
    never = picture.qr_evidence(reads, slots10, SESSION, FRAME, None, None, [])
    late = picture.qr_evidence([(w + 700, x) for w, x in reads], slots10, SESSION, FRAME, None, None, [])
    return (got["timing_ok"] and got["mistimed"] == 0 and got["read_while_not_drawn"] == 180 and got["slots_seen"] < 45 and not never["coverage_ok"] and never["slots_seen"] == 0
            and not late["timing_ok"]), (got["read_while_not_drawn"], got["slots_seen"])


SPOT = {"area": 0.001, "halo": 0.002, "x": 0.5, "y": 0.5}
CAM = {"cameras": [{"position": "back", "width": 1000, "height": 1000, "intrinsics": {"fx": 900, "fy": 900, "cx": 500, "cy": 500}}]}
led_slots10 = [{**s, "torch_level": (0.0, 0.2, 0.0, 0.4)[k // 4 % 4], "epoch": k // 4} for k, s in enumerate(slots10)]


def rear(shows):
    """Back pictures; shows(level, ms) says whether a spot is in them"""
    return [(T0 + ms, (50.0, 50, 50), SPOT if shows(led_slots10[min(99, int(max(0, ms - 40) // 100))]["torch_level"], ms) else None) for ms in np.arange(0, 10000, FRAME)]


def passed_on(back, slots, **report):
    """The sightings the reflection check is given"""
    got, kept, planar = [], rigid.spot_reflection, rigid.planar_poses
    rigid.spot_reflection, rigid.planar_poses = lambda times, *a, **k: got.extend(np.array(times) - T0) or {"status": "insufficient", "pass": None}, lambda *a: []
    try:
        judged(mirrored(slots), slots, CAM, back, **report)
    finally:
        rigid.spot_reflection, rigid.planar_poses = kept, planar
    return np.array(got)


@test
def t():
    """spots in the back camera are not the LED's when it was not used"""
    back = rear(lambda level, ms: level > 0)
    n = [len(passed_on(back, q, emitters=e)) for q, e in ((led_slots10, 7), (led_slots10, 3), (slots10, 7))]
    return n[0] > 100 and n[1:] == [0, 0], n


@test
def t():
    """nor when they shine while it is dark"""
    wrong_way = passed_on(rear(lambda level, ms: level == 0), led_slots10)
    lamp = passed_on(rear(lambda level, ms: True), led_slots10)
    dark = lambda at: ((at % 1600 < 400) & (at % 1600 > 100) | (at % 1600 > 900) & (at % 1600 < 1200)).sum()
    return len(wrong_way) < 40 and dark(wrong_way) == dark(lamp) == 0 and len(lamp) > 150, (len(wrong_way), len(lamp))


@test
def t():
    """a spot seen well after the LED went dark is left out, one the picture shows late is not"""
    draws = picture.led_slots(led_slots10)
    b = [(T0 + ms, None, SPOT) for ms in (300, 420, 600, 860, 1000, 1190)]  # lit from 400 to 800 ms, then dark to 1200
    return [round(q[0] - T0) for q in picture.lit_sightings(b, draws)] == [420, 600, 860], [round(q[0] - T0) for q in picture.lit_sightings(b, draws)]


# ---- codes ----
@test
def t():
    """codes are not owed for pictures the camera never took"""
    slots = make_slots(np.random.default_rng(2), 16 * np.arange(60))
    full = {"located": True}
    frames = [plain(T0 + 16 * k + 3, ours=1, full_view=True, loc=full, texts=[slots[k]["qr"]]) for k in (0, 1, 2, 3, 4, 30, 31, 32, 33, 34)]
    walls = np.array([f["wall"] for f in frames])
    _, windows = picture.split_stretches(frames)
    got = picture.qr_evidence([(f["wall"], f["texts"][0]) for f in frames], slots, SESSION, 16.0, windows, walls)
    return len(windows) == 2 and got["slots_owed"] <= 12 and got["coverage"] > 0.8, (got["slots_owed"], got["coverage"])


@test
def t():
    """a screen known to be cut off interrupts what is owed; a picture that was merely not read does not"""
    f = lambda k, qr, full, **loc: plain(T0 + 33 * k, ours=int(qr), full_view=full, loc={"located": True, **loc} if qr or loc else None)
    cut = picture.split_stretches([f(k, True, not 20 <= k < 32) for k in range(60)])
    unread = picture.split_stretches([f(k, not 20 <= k < 32, not 20 <= k < 32) for k in range(60)])
    followed = picture.split_stretches([f(k, not 20 <= k < 32, not 20 <= k < 32, tracked=True) if 20 <= k < 32 else f(k, True, True) for k in range(60)])
    return len(cut[1]) == 2 and set(cut[0]) == {"reflected"} and len(unread[1]) == len(followed[1]) == 1, (len(cut[1]), len(unread[1]), len(followed[1]))


@test
def t():
    """a code stays until the next one is really drawn"""
    slots = make_slots(np.random.default_rng(2), [0, 16, 32, 48, 564])
    reads = [(T0 + ms, slots[k]["qr"]) for ms, k in ((10, 0), (20, 1), (40, 2), (60, 3), (300, 3), (500, 3))]
    got = picture.qr_evidence(reads, slots, SESSION, 1000 / 60)
    return got["timing_ok"] and got["mistimed"] == 0 and picture.shown_until(slots)[3] > slots[4]["t_ms"], (got["max_time_error_ms"], got["mistimed"])


@test
def t():
    """how late a code may be depends on the camera's pace there, not on the rest of the film"""
    slots = make_slots(np.random.default_rng(2), 100 * np.arange(200), rev2=False)
    fast_ = T0 + 5000 + np.arange(0, 1000, 1000 / 60)
    walls = np.r_[T0 + np.arange(0, 5000, 50), fast_, T0 + 6000 + np.arange(0, 14000, 50)]  # mostly 20 pictures a second
    # a code is up for 100 ms: right for most, and 85 milliseconds past its end for some, which a delay explains at 20 pictures a second and not at 60
    reads = [(w, slots[int((w - T0) // 100)]["qr"]) for w in fast_] + [(T0 + 5585, slots[54]["qr"])] * 8
    whole_, local = picture.qr_evidence(reads, slots, SESSION, 50.0), picture.qr_evidence(reads, slots, SESSION, 50.0, None, walls)
    pace = picture.pace_at(walls, [fast_[20], T0 + 15000], 50.0)
    return whole_["mistimed"] == 0 and local["mistimed"] == 8 and np.allclose(pace, [1000 / 60, 50]), (whole_["mistimed"], local["mistimed"], np.round(pace, 1).tolist())


@test
def t():
    """how many codes must be read depends on the pictures there were to read them in"""
    slots = make_slots(np.random.default_rng(2), 100 * np.arange(200), rev2=False)
    walls = np.r_[T0 + np.arange(0, 5000, 1000 / 60), T0 + 5000 + np.arange(0, 15000, FRAME)]
    reads = [(s["t_ms"] + 50, s["qr"]) for k, s in enumerate(slots[:48]) if k % 2]  # half of what was shown at 60 a second
    got = picture.qr_evidence(reads, slots, SESSION, FRAME, [(T0, T0 + 4800)], walls)
    return got["coverage_required"] == picture.QR_MIN_COVERAGE and not got["coverage_ok"], (got["coverage"], got["coverage_required"])


@test
def t():
    """every code read comes with the examiner's own decision on it"""
    slots = make_slots(np.random.default_rng(2), 100 * np.arange(100), rev2=False)
    reads = [(s["t_ms"] + 60, s["qr"]) for s in slots] + [(T0 + 5000, slots[2]["qr"]), (T0 + 6000, code(np.random.default_rng(99)))]
    got = picture.qr_evidence(reads, slots, SESSION, FRAME)
    j = got["judged"]
    return len(j) == 102 == got["decodes"] and j[7] == [T0 + 760, 7, True] and j[100] == [T0 + 5000, 2, False] and j[101] == [T0 + 6000, -1, False] and got["delay_used_ms"] == got["latency_ms"] and json.dumps(got) != "", j[100:]


@test
def t():
    """a single slot ends when the examiner says so, on the page too"""
    slots = make_slots(np.random.default_rng(2), [0], rev2=False)
    walls = T0 + np.arange(0, 500, FRAME)
    got = align.compare(T0, slots, [], [], np.zeros((0, 14)), None, walls, [None] * len(walls), [None] * len(walls), [[0]] + [[]] * (len(walls) - 1))
    return got[0]["shown"] == [[0.0, 500.0]] and picture.shown_until(slots)[0] == T0 + 500, got[0]["shown"]


@test
def t():
    """a lower code that stays is held against its own time on the page, not that of the slot that put it there"""
    slots = make_slots(np.random.default_rng(2), [1000 * k / 60 for k in range(120)])
    for s in slots:
        s["symbol"] = 0
        if s["index"] == 0 or s["index"] % 12 == 6:
            s["qr2"] = "LOWER%d" % s["index"]
    walls, (row, starts, ends) = T0 + np.arange(3, 1990, 1000 / 60), align.code_spans(slots)
    held = lambda w: row[[s["qr2"] for s in slots if s.get("qr2") and s["t_ms"] <= w][-1]]
    got = align.compare(T0, slots, [], [], np.zeros((0, 14)), None, walls, [None] * len(walls), [None] * len(walls), [[held(w)] for w in walls])
    qr = next(q for q in got if q["key"] == "qr")
    return len(qr["shown"]) == 131 and min(k for _, k in qr["reads"]) >= 120 and qr["aligned"] > 0.95 and all(starts[r] <= w < ends[r] for w, r in ((w, held(w)) for w in walls)), (qr["aligned"], qr["state"])


# ---- stretches ----
@test
def t():
    """five seconds without a picture end a stretch, and its ends are the pictures' own times"""
    ms = np.r_[np.arange(4, 1000, FRAME), 6000 + np.arange(0, 1000, FRAME)]
    frames = [plain(T0 + q) for q in np.r_[0, ms]]
    got = picture.stretch_list(frames, np.array(["undecided"] + ["direct"] * len(ms), dtype=object))
    direct = [q for q in got if q["situation"] == "direct"]
    return len(direct) == 2 and max(q["to_s"] - q["from_s"] for q in direct) < 1.001 and direct[0]["from_s"] == 0.004, [(q["from_s"], round(q["to_s"], 3)) for q in direct]


@test
def t():
    """a few mirror pictures in a long recording are still a mirror"""
    frames = [plain(T0 + 16 * k) for k in range(12000)]
    for k in range(100, 105):
        frames[k].update(ours=1, texts=[slots10[16 * k // 100]["qr"]], full_view=True, loc=UNPLACED)
    got = judged(frames, slots10)
    return got["time_share"]["reflected"] == 0.0 and got["situation"] == "mixed" and "qr" in got["pattern"], got["situation"]


@test
def t():
    """shares of the time are of time, not of pictures"""
    ms = np.r_[np.arange(0, 5000, 1000 / 60), np.arange(5000, 10000, FRAME)]
    frames = [plain(T0 + q, ours=int(q < 5000), full_view=q < 5000, loc=UNPLACED if q < 5000 else None) for q in ms]
    share = judged(frames, slots10)["time_share"]
    return abs(share["reflected"] - 0.5) < 0.01 and abs(share["direct"] + share["undecided"] - 0.5) < 0.01, share


# ---- light ----
@test
def t():
    """the spot's match is weighed against levels that may choose their delay too"""
    r = np.random.default_rng(49)
    levels = r.choice([.1, .2, .4], 12)
    slots = [{"index": k, "t_ms": T0 + 400 * k, "torch_level": float(v)} for k, v in enumerate(levels)]
    back = [(T0 + 33 * i, None, {**SPOT, "area": float(a)}) for i, a in enumerate(r.uniform(0.0002, 0.002, 147))]
    got = picture.spot_evidence(back, slots, np.random.default_rng(0))
    # of all orders of these levels 1.96 % do as well with a delay of their own, 0.4 % at this one
    return abs(got["p_value"] - 0.0196) < 0.012 and got["p_value"] > 0.01 and got["pass"] is None, (got["correlation"], got["latency_ms"], got["p_value"])


@test
def t():
    """without an off interval nothing is said of the spot going dark"""
    tell = lambda off: picture.signals({"pattern": {"led": {"pass": True, "light": None, "spot": {"status": "ok", "pass": True, "p_value": 0.001, "off_slots_in_view": off}}}, "situation": "direct"})[0]["detail"]
    return "goes dark" in tell(3) and "goes dark" not in tell(0), tell(0)


@test
def t():
    """a picture that brightens while nothing was filmed says nothing of the LED"""
    slots = [{"index": k, "t_ms": T0 + 1000 * k, "torch_level": (0.0, 0.4, 0.2, 0.4)[k % 4]} for k in range(24)]
    level = lambda ms: slots[min(23, int(max(0, ms) // 1000))]["torch_level"]
    make = lambda hole: [(T0 + ms, np.full(3, 60 + 200 * level(ms)), None) for ms in np.arange(0, 24000, 10.0) if not hole or abs((ms + 500) % 1000 - 500) >= 89]
    whole_, holed = (picture.torch_evidence(make(h), slots, np.random.default_rng(1)) for h in (False, True))
    return whole_["pass"] is True and holed["changes_used"] == 0, (whole_["changes_used"], holed["changes_used"])


@test
def t():
    """measured on the middle of the picture, it is the middle in every picture"""
    wall_, faces_ = np.array([90.0, 90, 90]), np.array([200.0, 120, 100])
    frames = [plain(T0 + FRAME * k, face=k % 100 < 49, tint=faces_ if k % 100 < 49 else wall_, centre=wall_) for k in range(300)]
    got, kept = [], picture.colour_evidence
    picture.colour_evidence = lambda samples, *a, **k: got.extend(samples) or kept(samples, *a, **k)
    try:
        r = judged(frames, slots10)
    finally:
        picture.colour_evidence = kept
    im = np.zeros((100, 100, 3), np.uint8)
    im[30:70, 30:70] = 50
    return len(got) == 300 and all(np.array_equal(q[1], wall_) for q in got) and r["pattern"]["colour"]["sampled_on"] == "frame centre" and picture.centre_colour(im).tolist() == [50, 50, 50]


@test
def t():
    """two codes read in one picture are one look at the colour"""
    slots = make_slots(np.random.default_rng(7), 400 * np.arange(25), rev2=False)
    once = [(s["t_ms"] + 200, picture.lin(s["rgb"]) / picture.lin(s["rgb"]).sum()) for s in slots]
    got = picture.colour_evidence([q for q in once for _ in range(2)], slots, np.random.default_rng(0), chroma=True)
    more = picture.colour_evidence([(w + d, c) for w, c in once for d in (0, 40)], slots, np.random.default_rng(0), chroma=True)
    return got["status"] == "insufficient" and more["status"] == "ok" and more["p_value"] < 0.01, (got["status"], more["p_value"])


@test
def t():
    """both halves of the screen are measured by the same rules"""
    frames = mirrored(slots10)
    for f in frames:
        f.update(screen=np.array([250.0, 250, 250]), lower=np.array([250.0, 250, 250]))
    got, kept, planar = [], picture.colour_evidence, rigid.planar_poses
    picture.colour_evidence, rigid.planar_poses = lambda samples, slots, rng, keys=("rgb",), **k: got.append((keys, len(samples), k.get("capture"))) or kept(samples, slots, rng, keys, **k), lambda *a: []
    try:
        r = judged(frames, slots10, {"exposure_events": []})
    finally:
        picture.colour_evidence, rigid.planar_poses = kept, planar
    halves = [q for q in got if len(q[0]) == 1 and q[2] is not None]
    return [q[:2] for q in halves] == [(("rgb",), 0), (("rgb2",), 0)] and r["pattern"]["colour2"]["overexposed_fraction"] == 1.0, halves


@test
def t():
    """the halves swapping their colours is no change of the light they make together"""
    a, b = list(picture.PALETTE_2[1]), list(picture.PALETTE_2[4])
    swap = [{"t_ms": T0 + 400 * k, "rgb": a if k % 2 else b, "rgb2": b if k % 2 else a} for k in range(6)]
    return len(picture.colour_runs(swap, ("rgb", "rgb2"))) == 1 and len(picture.colour_runs(swap)) == 6


def tinted(slots, rng, strength=60.0, at=None, noise=0.6, late=30):
    out = []
    for ms in np.arange(0, 10000, FRAME) if at is None else at:
        s = [q for q in slots if q["t_ms"] <= T0 + ms - late][-1:] or slots[:1]
        out.append((T0 + ms, np.array([120.0, 100, 90]) + strength * picture.lin(s[0]["rgb"]) + rng.normal(0, noise, 3)))
    return out


@test
def t():
    """a wrong schedule is named only where one delay explains both its steps and its jumps"""
    base = {"status": "ok", "p_value": 0.5, "accuracy": 0.1, "chance": 0.125, "r2": 0.05, "runs_used": 20}
    both = picture.colour_verdict({**base, "changes_seen": 10, "changes_with_jump": 8, "steps_explained": 0.8})
    neither = picture.colour_verdict({**base, "changes_seen": 10, "changes_with_jump": 2, "steps_explained": 0.8})
    r = np.random.default_rng(5)
    slots = [{"index": k, "t_ms": T0 + 800 * k, "rgb": list(picture.PALETTE_2[r.integers(8)]), "qr": "x"} for k in range(50)]
    # another schedule's colours fade in some 400 ms after the draws, with no jump; at the draws there is only a flash, just before them
    at, other = np.arange(0, 40000, FRAME), r.integers(60, 255, (50, 3)).astype(float)
    knots = np.ravel([[800 * k + 340, 800 * k + 460] for k in range(1, 50)])
    fade = np.stack([np.interp(at, knots, np.ravel([[a, b] for a, b in zip(c, c[1:])])) for c in other.T], axis=1)
    near = np.abs((at + 430) % 800 - 400) < 17
    seen = [(T0 + w, c * 0.6 + 110 * n + r.normal(0, 12, 3)) for w, c, n in zip(at, fade, near)]
    ev = picture.colour_evidence(seen, slots, np.random.default_rng(0))
    return both is False and neither is None and picture.colour_verdict(ev) is None, {k: ev[k] for k in ("steps_explained", "changes_seen", "changes_with_jump", "r2")}


@test
def t():
    """one light that flickers is no pattern of other colours, however short the film and whatever the light's colour"""
    said = []
    cases = [(180, (30, 28, 20)), (300, (30, 28, 20)), (180, (34, 26, 14)), (240, (18, 26, 36))]
    for seed, (frames, light, pan, bright) in enumerate([(*c, p, b) for c in cases for p, b in ((0, 1), (1, 1), (0, 5))]):  # still; moved to another surface; bright enough to clip
        r = np.random.default_rng(seed)
        slots = [{"index": k, "t_ms": T0 + 110 * k, "rgb": list(picture.PALETTE_2[r.integers(8)]), "qr": "x"} for k in range(60)]
        at = np.arange(frames) * 1000 / 60
        on = np.searchsorted(np.cumsum(96 * r.uniform(0.9, 1.1, 90)), at) % 2
        back = lambda x: 255 * (1.055 * x ** (1 / 2.4) - 0.055)
        seen = [(T0 + a, back(np.clip(bright * (np.array([42, 27, 20]) + o * np.array(light)) / 255 * (1 + pan * np.clip((a - 1250) / 500, 0, 1) * np.array([-0.5, 0, 1])), 0, 1)) + r.normal(0, 0.15, 3)) for a, o in zip(at, on)]
        ev = picture.colour_evidence(seen, slots, np.random.default_rng(0))
        said.append((picture.colour_verdict(ev), ev["changes_with_jump"], ev["swaps"]))
    return all(v is not False for v, _, _ in said) and min(n for _, n, _ in said) >= 15 and max(k / n for _, n, k in said) < picture.TINT_SWAPS / 2, said


@test
def t():
    """one jump of one does not push out eight of ten"""
    slots = make_slots(np.random.default_rng(6), 800 * np.arange(12), rev2=False)
    for k, q in enumerate(slots):
        q["rgb"] = list(picture.PALETTE_2[k % 8])
    seen, colour, r = [], np.array([100.0, 100, 100]), np.random.default_rng(1)
    for k in range(1, 11):
        # looked at around 100 ms after each draw, where eight of ten jump; once also around 400 ms, where something else does
        for ms in np.r_[np.arange(-160, 160, 10), np.arange(360, 440, 10) if k == 3 else []]:
            other = 40 if k == 3 and ms >= 400 else 0
            seen.append((slots[k]["t_ms"] + (ms + 100 if ms < 300 else ms), colour + 30 * (k % 2 if ms < 0 or k in (5, 8) else (k + 1) % 2) + other + r.normal(0, 0.05, 3)))
    ev = picture.colour_evidence(sorted(seen, key=lambda q: q[0]), slots, np.random.default_rng(0))
    return ev["changes_seen"] == 10 and ev["changes_with_jump"] == 8, {k: ev[k] for k in ("steps_explained", "changes_seen", "changes_with_jump")}


@test
def t():
    """a change of exposure is no change of colour"""
    slots = make_slots(np.random.default_rng(6), 400 * np.arange(25), rev2=False)
    events = [{"pts_s": 0.4 * k, "duration_s": 0.01 * (1 + k % 2), "iso": 100} for k in range(25)]
    keep, picture.EXPOSURE_SETTLE_MS = picture.EXPOSURE_SETTLE_MS, 0.0  # every picture stays, so the jumps are there to be counted
    try:
        flat = [(T0 + ms, np.array([100.0, 100, 100]) + np.random.default_rng(int(ms)).normal(0, 0.2, 3)) for ms in np.arange(0, 10000, FRAME)]
        ev = picture.colour_evidence(flat, slots, np.random.default_rng(0), capture={"exposure_events": events, "pts_to_wall_ms": T0})
    finally:
        picture.EXPOSURE_SETTLE_MS = keep
    return ev["changes_with_jump"] == 0, (ev["changes_seen"], ev["changes_with_jump"])


@test
def t():
    """colours of a part that was never filmed do not change what the rest is worth"""
    r = np.random.default_rng(8)
    seen = make_slots(r, 400 * np.arange(16), rev2=False)
    after = [dict(s, index=16 + k, t_ms=T0 + 6400 + 400 * k, rgb=list(picture.PALETTE_2[k % 2])) for k, s in enumerate(make_slots(r, range(300), rev2=False))]
    look = tinted(seen, r, 8.0, at=np.arange(0, 6100, FRAME), noise=2.0)
    pool = []

    class Rng:
        def permutation(self, x):
            pool.append(np.array(x))
            return np.random.default_rng(len(pool)).permutation(x)
    picture.colour_evidence(look, seen + after, Rng())
    return len(pool[0]) <= 18, f"{len(pool[0])} runs dealt out of {len(seen) + len(after)}"


@test
def t():
    """just under a limit is under it, whatever the report prints"""
    exact = {"status": "ok", "p_value": 0.5, "accuracy": 0.1, "chance": 0.125, "r2": 0.05, "runs_used": 20, "changes_seen": 10, "changes_with_jump": 8, "steps_explained": 0.4996}
    printed = {**exact, "steps_explained": 0.5}
    return picture.colour_verdict(exact) is None and picture.colour_verdict(printed) is False and picture.colour_verdict({**printed, "verdict": None}) is None and "colour_verdict(exact)" in inspect.getsource(picture.colour_evidence)


# ---- what was read while no code was drawn, and what an interruption separates ----
def shown_at(reads, times, **kw):
    """Pictures at these ms and at those of the reads [(ms, text)], which find no place for the screen"""
    texts = {}
    for ms, x in reads:
        texts.setdefault(ms, []).append(x)
    return [plain(T0 + ms, **({"ours": len(texts[ms]), "texts": texts[ms], "full_view": True, "loc": UNPLACED} if ms in texts else {}), **kw) for ms in sorted({*texts, *np.asarray(times).tolist()})]


slots33 = make_slots(np.random.default_rng(4), 33 * np.arange(120))
of33 = lambda k: slots33[k]["qr"]


@test
def t():
    """right codes read while none was drawn do not make up for a late one"""
    reads = [(33 * k + 5, of33(k)) for k in range(6)] + [(203, of33(0))]
    more = reads + [(2975 + 33 * j, of33(90 + j)) for j in range(10)]
    got = [judged(shown_at(q, 33 * np.arange(110) + 5), slots33, spans((0, 0.25))) for q in (reads, more)]
    ev = [g["pattern"]["qr"] for g in got]
    return ([said(g, "qr") for g in got] == ["contradicts"] * 2 and [e["mistimed"] for e in ev] == [1, 1] and [e["decodes_while_drawn"] for e in ev] == [7, 7]
            and ev[0]["latency_ms"] == ev[1]["latency_ms"] and ev[1]["read_while_not_drawn"] == 10), [(e["mistimed"], e["decodes_while_drawn"], e["decodes"]) for e in ev]


@test
def t():
    """nor do they fit the delay, and late or unissued ones still speak against it"""
    good = [(T0 + 33 * k + 5, of33(k)) for k in range(6)]
    slow = [(T0 + 33 * k + 95, of33(k)) for k in range(80, 110)]  # by themselves they would put the delay at 60 ms or more
    drawn = picture.drawn_spans(spans((0, 0.25)))
    ev = lambda reads: picture.qr_evidence(reads, slots33, SESSION, 33.0, None, None, drawn)
    late, foreign, only = ev(good + [(T0 + 3300, of33(80))]), ev(good + [(T0 + 3300, code(np.random.default_rng(98)))]), ev(slow)
    return (ev(good + slow)["latency_ms"] == ev(good)["latency_ms"] == 0 and late["mistimed"] == 1 and not late["timing_ok"] and foreign["wrong"] == 1
            and only["timing_ok"] and only["latency_ms"] is None and only["slots_seen"] == 0), (late["mistimed"], foreign["wrong"], only["mistimed"])


@test
def t():
    """codes read while none was drawn do not make a mirror out of a glimpse, and are told"""
    reads = [(33 * k + 5, of33(k)) for k in range(3)]
    more = reads + [(2975, of33(90)), (3008, of33(91))]
    a, b = (judged(shown_at(q, 33 * np.arange(110) + 5), slots33, spans((0, 0.15))) for q in (reads, more))
    without = judged(shown_at(more, 33 * np.arange(110) + 5), slots33)
    return (all(said(g, "qr") is None and "qr_glimpsed" in g["pattern"] and g["situation"] == "direct" and "rigid" not in g for g in (a, b)) and said(without, "qr") == "supports"
            and b["frames_with_qr"] == 5 and "3 of them while it was drawn" in b["situation_basis"] and "undecided" in {q["situation"] for q in b["stretches"]}), b["situation_basis"]


@test
def t():
    """nor does the screen found by such codes give its colours or its movement, but a movement that contradicts stays"""
    frames = mirrored(slots10)
    for f in frames:
        k = int((f["wall"] - T0) // 100)
        f.update(screen=0.8 * np.array(slots10[k]["rgb"], float), lower=0.8 * np.array(slots10[k]["rgb2"], float))
    given, kept = [], rigid.Collector

    class Watching:
        def __init__(self, capture):
            self.poses, self.located = [], 0

        def push(self, wall, frame, loc):
            self.poses.append((wall, [], False))
            self.located += 1

        def evidence(self, imu, first):
            given.append(len(self.poses))
            return {"status": "ok", "pass": False if len(self.poses) > 150 else None, "failed": ["unrelated_to_imu"] if len(self.poses) > 150 else []}
    rigid.Collector, front, rigid.front_normals = Watching, rigid.front_normals, lambda *a: None
    try:
        whole_, part = judged(frames, slots10), judged(frames, slots10, spans((0, 0.1)))
    finally:
        rigid.Collector, rigid.front_normals = kept, front
    return (said(whole_, "screen_colour") == "supports" and said(part, "screen_colour") != "supports" and "colour_codes" not in part["pattern"] and "colour2" not in part["pattern"]
            and given == [300, 300] and said(part, "own_reflection") == "contradicts"), (given, said(part, "screen_colour"))


@test
def t():
    """the camera's pace after an interruption is its pace there"""
    slots = make_slots(np.random.default_rng(3), 16 * np.arange(160))
    reads = [(1600, slots[93]["qr"])] + [(1616 + 16 * j, slots[101 + j]["qr"]) for j in range(7)]
    film_ = 1600 + 16 * np.arange(40)
    got = [judged(shown_at(reads, q), slots) for q in (film_, np.r_[100 * np.arange(9), film_])]
    pace = picture.pace_at(T0 + np.r_[100.0 * np.arange(9), film_], [T0 + 1600, T0 + 1590, T0 + 800], 7.0)
    return [said(g, "qr") for g in got] == ["contradicts"] * 2 and [g["pattern"]["qr"]["latency_ms"] for g in got] == [0, 0] and np.allclose(pace, [16, 16, 100]), pace.tolist()


def lit_slots():
    return make_slots(np.random.default_rng(7), 16 * np.arange(625), hold=24)


@test
def t():
    """with no code read while they were drawn, one delay has to explain all that were read, not each its own"""
    slots, got = lit_slots(), []
    frames = lit_face(slots)
    for i in range(30, 50):
        k = int((frames[i]["wall"] - T0) // 16) - (1 if i < 40 else 11)
        frames[i].update(ours=1, texts=[slots[k]["qr"]], loc=UNPLACED)
    for c in (None, spans((4, 8))):
        got.append(judged(frames, slots, c, emitters=3))
    ev = [g["pattern"]["qr"] for g in got]
    return [said(g, "qr") for g in got] == ["contradicts"] * 2 and ev[1]["decodes_while_drawn"] == 0 and [e["mistimed"] for e in ev] == [10, 10], [(e["latency_ms"], e["delay_used_ms"], e["mistimed"]) for e in ev]


@test
def t():
    """no drawing history takes away what the codes contradict without it, and one that fits them all accuses nobody"""
    slots = make_slots(np.random.default_rng(3), 33 * np.arange(300))
    read = lambda late, ks: [(T0 + 33 * k + late, slots[k]["qr"]) for k in ks]
    cases = {"on time": read(100, range(100, 130)), "all 270 ms late": read(270, range(100, 130)), "one of five late": read(20, range(100, 116)) + read(600, range(120, 124)), "early": read(-180, range(100, 130))}
    histories = (None, [], [(T0, T0 + 1000.0)], [(T0 + 3300.0, T0 + 3310.0)], [(T0 + 5200.0, T0 + 5300.0)])
    got = {n: [picture.qr_evidence(q, slots, SESSION, 33.0, None, None, h)["timing_ok"] for h in histories] for n, q in cases.items()}
    return all(got["on time"]) and not any(v for n in cases if n != "on time" for v in got[n]), got


@test
def t():
    """five pictures of an upright screen speak against the reflection, whatever was drawn when and whether or not they make a stretch"""
    def seen(n, reads, capture):
        frames = lit_face(slots10)
        for i in range(n):
            frames[i].update(full_view=True, loc={"located": True, "mirrored": False, "symbols": 1, **({} if i < reads else {"tracked": True})})
            if i < reads:
                frames[i].update(ours=1, texts=[slots10[i // 3]["qr"]])
        return said(judged(frames, slots10, capture, emitters=3), "own_reflection")
    got = [seen(5, 5, None), seen(5, 5, spans((3, 9))), seen(5, 5, spans()), seen(5, 3, None), seen(4, 4, spans((3, 9)))]
    return got == ["contradicts"] * 4 + [None], got


def codes_seen(h):
    """The two codes' corners through h, as the decoder may report them: with the two sides of a mirrored one exchanged or not"""
    layout = rigid.Layout()
    quads = [rigid.apply_h(h, layout.qr_corners(w)) for w in (0, 1)]
    return [[(w, q[order]) for w, q in enumerate(quads)] for order in ([0, 1, 2, 3], [0, 3, 2, 1])]


@test
def t():
    """which way round the codes are is told by their corners, at any tilt, without the phone's layout"""
    turn = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    for a in np.radians([0, 20, 90, 180, 300]):
        for lean in (0.0, 0.15, -0.2):
            for side in (1.0, -1.0):  # the picture's y runs down, the layout's up
                h = np.array([[1, 0, 500.0], [0, 1, 500], [0, 0, 1]]) @ turn(a) @ np.array([[1, 0, 0], [0.1, 1, 0], [lean / 200, lean / 150, 1]]) @ np.diag([200.0 * side, -200, 1])
                for symbols in codes_seen(h):
                    assert picture.seen_mirrored(symbols) is (side < 0), (a, lean, side)
                    assert picture.seen_mirrored(symbols[:1]) is None
    return picture.seen_mirrored([(0, np.zeros((4, 2))), (1, np.zeros((4, 2)))]) is None and picture.seen_mirrored([(None, np.eye(4)[:, :2]), (1, np.eye(4)[:, :2])]) is None


@test
def t():
    """a layout that fits nothing does not hide an upright screen"""
    frames = lit_face(slots10)
    for i in range(8):
        frames[i].update(ours=2, texts=[slots10[i // 3]["qr"]], loc=UNPLACED, mirrored=i == 0)
    upright = judged(frames, slots10, spans((3, 9)), emitters=3)
    for i in range(8):
        frames[i].update(mirrored=i != 0)
    return said(upright, "own_reflection") == "contradicts" and "not look mirror-reversed" in str(upright["signals"]) and said(judged(frames, slots10, emitters=3), "own_reflection") != "contradicts"


@test
def t():
    """an exposure log cannot take away that the colours are wrong, nor make them right"""
    r = np.random.default_rng(11)
    slots = make_slots(r, 400 * np.arange(25), rev2=False)
    other = [dict(q, rgb=list(r.integers(60, 255, 3))) for q in slots]
    look = lambda from_: [plain(w, face=True, tint=c) for w, c in tinted(from_, r)]
    log = lambda every, high: {"pts_to_wall_ms": T0, "exposure_events": [{"pts_s": every * k, "duration_s": 0.01, "iso": 100 + high * (k % 2)} for k in range(int(10 / every))]}
    wrong, right, logs = look(other), look(slots), (None, log(0.2, 0), log(0.1, 300), log(3.0, 5))
    got = [[said(judged(f, slots, c), "light_on_face") for c in logs] for f in (wrong, right)]
    kept, picture.colour_evidence = picture.colour_evidence, lambda *a, **k: {"status": "ok", "p_value": 0.001, "accuracy": 1.0, "chance": 0.1, "verdict": True if k.get("capture") else False}
    try:
        forged = judged(right, slots, logs[1])
    finally:
        picture.colour_evidence = kept
    return got[0] == ["contradicts"] * 4 and got[1][0] == got[1][3] == "supports" and "contradicts" not in got[1] and said(forged, "light_on_face") == "not_enough_evidence", got


@test
def t():
    """a clock that is not the signed records' does not take away what the reflection says against the recording, however little else could be followed"""
    if test_rigid is None:
        return True, "not run here"
    seen = [np.asarray(test_rigid.honest_points(test_rigid.motion(i / 30))) for i in range(300)]
    pictures = [plain(q["wall"], **{k: v for k, v in q.items() if k != "wall"}) for q in mirrored(slots10)][:300]
    for i, (q, at) in enumerate(zip(pictures, seen)):
        q.update(wall=T0 + 1000 * i / 30, shape=(test_rigid.SIZE[1], test_rigid.SIZE[0]))
        q["loc"] = {**q["loc"], "layout_points": test_rigid.FIDUCIALS, "image_points": at, "symbols": 2}
    imu = np.asarray(test_rigid.imu_rows(np.arange(0, 10, 0.01), seed=1.9), float)
    got = []
    for off in (0, 12000):
        for origin in (T0, None):
            q = picture.evaluate({"frames": pictures, "flow": [], "back": [], "origin": origin and (origin, 3)}, imu, {"slots": slots10, "session": SESSION, "mode": 0}, {**test_rigid.CAPTURE, "pts_to_wall_ms": T0 + off})
            got.append((said(q, "own_reflection"), (q.get("rigid") or {}).get("reason") or (q.get("rigid") or {}).get("failed")))
    return all(a == "contradicts" for a, _ in got), got


@test
def t():
    """the light on the face is weighed on the same pictures whatever was said to be drawn"""
    given, kept = [], picture.colour_evidence
    picture.colour_evidence = lambda samples, *a, **k: (given.append([q[0] for q in samples]) if k.get("diagonal") else None) or kept(samples, *a, **k)
    frames = lit_face(slots10)
    for i in [*range(100, 140, 4)]:
        frames[i].update(ours=1, texts=[slots10[int((frames[i]["wall"] - T0) // 100)]["qr"]], loc=UNPLACED)
    try:
        for c in (None, spans((8, 9)), spans()):
            judged(frames, slots10, c)
    finally:
        picture.colour_evidence = kept
    return given[0] == given[1] == given[2] and len(given[0]) < 270, len(given[0])


def sixty(reads):
    """A film at 60 pictures a second of codes drawn as often. reads: [(slot, how many pictures later it is read)]"""
    slots = make_slots(np.random.default_rng(7), np.round(1000 * np.arange(60) / 60), hold=24)
    at = lambda i: round(1000 * i / 60) + 5
    return shown_at([(at(k + n), slots[k]["qr"]) for k, n in reads], [at(i) for i in range(70)]), slots


@test
def t():
    """of delays that fit equally well the one that explains the most reads counts, with a drawing history and without"""
    frames, slots = sixty([(k, 1) for k in range(20, 28)] + [(28, 4), (29, 4)])
    ev = [(g := judged(frames, slots, c))["pattern"].get("qr") or g["pattern"]["qr_glimpsed"] for c in (None, spans(), spans((0.3, 0.6)))]
    # one that no delay explains is still late
    frames, slots = sixty([(k, 1) for k in range(20, 28)] + [(28, 10), (29, 10)])
    late = judged(frames, slots)["pattern"]["qr"]
    return (all(e["timing_ok"] and e["mistimed"] == 0 and e["delay_used_ms"] == 2 for e in ev) and ev[0]["latency_ms"] == ev[2]["latency_ms"] == 2 and ev[1]["timing_ok_without_history"] is True
            and late["mistimed"] == 2 and not late["timing_ok"]), [(e["latency_ms"], e["delay_used_ms"], e["mistimed"], e["timing_ok"]) for e in [*ev, late]]


@test
def t():
    """a drawing history without room for codes that were read excuses none that were not"""
    frames, slots = sixty([(k, 1) for k in (0, 1, 6, 12, 18, 24, 30, 36, 42, 48, 54)])
    got = [judged(frames, slots, c) for c in (None, spans((0, 0.05)), spans((0, 0.45)), spans((0, 0.2), (0.6, 1)), spans((0, 1)), spans(*((k / 60 - 0.001, k / 60 + 0.015) for k in (0, 6, 12, 18, 24, 30, 36, 42, 48, 54))))]
    ev = [g["pattern"]["qr"] for g in got]
    # an honest one, whose last code is read a little after it was put away, still does
    late = [(T0 + round(1000 * (k + 1) / 60) + 5, slots[k]["qr"]) for k in range(20)]
    honest = picture.qr_evidence(late, slots, SESSION, 1000 / 60, None, None, [(T0, T0 + 330.0)])
    return (all(said(g, "qr") == "not_enough_evidence" and e["coverage"] == ev[0]["coverage"] < 0.2 and e["slots_owed"] == ev[0]["slots_owed"] for g, e in zip(got, ev))
            and [e["drawing_history_fits"] for e in ev] == [None, False, False, False, True, False] and honest["drawing_history_fits"] and honest["coverage_ok"] and honest["slots_owed"] < 22), [(e["coverage"], e["slots_owed"]) for e in [*ev, honest]]


@test
def t():
    """a delay that explains every code within what is allowed is no contradiction, though another fits more of them exactly"""
    frames, slots = sixty([(20, 1)] + [(k, 2) for k in range(21, 28)] + [(28, 6), (29, 6)])
    ev = [(g := judged(frames, slots, c))["pattern"].get("qr") or g["pattern"]["qr_glimpsed"] for c in (None, spans((0, 1.1)), spans())]
    # one that lies beyond what a display can be late is one, though the last allowed delay would nearly do
    late = make_slots(np.random.default_rng(3), 33 * np.arange(200))
    beyond = picture.qr_evidence([(T0 + 33 * k + 275, late[k]["qr"]) for k in range(50, 80)], late, SESSION, 33.0)
    return (all(e["timing_ok"] and e["mistimed"] == 0 and e["delay_used_ms"] <= 40 for e in ev) and all(e["timing_ok_without_history"] for e in ev[1:])
            and not beyond["timing_ok"] and beyond["mistimed"] == 0), [(e["delay_used_ms"], e["mistimed"]) for e in [*ev, beyond]]


def later(keys, count=260, hold=13):
    """Pictures and slots 60 times a second; one code of each of these slots is read a picture later"""
    slots = make_slots(np.random.default_rng(7), np.round(1000 * np.arange(count) / 60), hold=hold)
    at = [round(1000 * k / 60) + 5 for k in range(count)]
    return shown_at([(at[k + 1], slots[k]["qr"]) for k in keys], at), slots


@test
def t():
    """a drawing history that the codes contradict leaves all owed that was owed without it"""
    frames, slots = later([*range(12), *range(120, 235, 6)])
    a, b = (judged(frames, slots, c, emitters=2) for c in (None, spans((0, 0.25))))
    qa, qb = a["pattern"]["qr"], b["pattern"]["qr_glimpsed"]
    return (said(a, "qr") == "not_enough_evidence" and said(b, "qr") != "supports" and qb["drawing_history_fits"] is False and (qa["slots_owed"], qa["coverage"]) == (qb["slots_owed"], qb["coverage"]) == (125, 0.24)), (qa["slots_owed"], qb["slots_owed"], qb["coverage"])


@test
def t():
    """nor does one the app cannot have drawn excuse any: every stretch counts, but for the one the film ends in"""
    frames, slots = sixty([(k, 1) for k in (*range(8), 30, 54)])
    got = [judged(frames, slots, c, emitters=2)["pattern"]["qr"] for c in (None, spans((0, 0.25), (0.499, 0.515), (0.899, 1.18)), spans((0, 0.25), (0.499, 0.76), (0.899, 1.18)))]
    can = lambda *q, end=10.0: picture.drawn_by_app([(1000.0 * a, 1000.0 * b) for a, b in q], 0.0, 1000.0 * end)
    real = [([(-.05, 7.66), (11.92, 16.18)], 17.35), ([(-.07, .19), (4.78, 12.67)], 12.81), ([(-.05, .22), (3.31, 3.84), (5.71, 8.62), (10.02, 16.56)], 16.84), ([(-.06, 3.11), (6.9, 10.33)], 12.31),
            ([(-.06, 2.06), (5.95, 7.98), (19.83, 21.86), (22.03, 24.12), (24.34, 25.36)], 25.81), ([(-.05, .3), (5, 9.9)], 10), ([(-.05, .3), (9.9, 9.95)], 10), ([(-.05, .1)], .12)]
    odd = [can(), can((1, 5)), can((0, .1), (5, 9)), can((0, 1), (2, 2.3), (5, 9)), can((0, 1), (1.06, 9)), can((0, 1), (2, 2.1), (11, 12)), can((0, 1), (5, 5.1))]
    return (all(e["coverage"] == got[0]["coverage"] and e["slots_owed"] == got[0]["slots_owed"] == 54 and not e["coverage_ok"] for e in got) and [e["drawing_history_fits"] for e in got] == [None, False, False]
            and all(can(*q, end=e) for q, e in real) and not any(odd)), [e["slots_owed"] for e in got]


@test
def t():
    """no made-up drawing history out of hundreds makes a verdict better, unless the app can have drawn it and it has room for every code read"""
    import server
    r, order, worse, raised, tried = np.random.default_rng(12), ["rejected", "suspect", "not_enough_evidence", "live"], [], 0, 0
    face = [{"name": "solid_face", "result": "supports", "strength": None, "detail": ""}, {"name": "light_on_face", "result": "not_enough_evidence", "on": "face", "strength": {"bits": 60}, "detail": ""}]
    kept = picture.colour_evidence, rigid.Collector, rigid.front_normals

    class Seen:  # as the real one: too few say nothing, most of them wrong speak against it, all right speak for it
        def __init__(self, capture):
            self.poses, self.located, self.good = [], 0, []

        def push(self, wall, frame, loc):
            self.located += 1
            self.good.append(loc["good"])

        def evidence(self, imu, first):
            verdict = None if len(self.good) < 8 else True if np.mean(self.good) > 0.95 else False if np.mean(self.good) < 0.4 else None
            return {"status": "ok", "pass": verdict, "failed": ["unrelated_to_imu"] if verdict is False else []}

    def light(samples, *a, **k):
        good = [q[1][0] > 0.5 for q in samples]
        return {"status": "insufficient"} if len(good) < 8 else {"status": "ok", "p_value": 0.001 if all(good) else 0.5, "accuracy": 1.0, "chance": 0.1, "verdict": None}
    picture.colour_evidence, rigid.Collector, rigid.front_normals = light, Seen, lambda *a: None
    try:
        for n in range(24):
            keys = sorted(set(r.choice(255, int(r.integers(4, 90)), replace=False).tolist())) if n % 3 else [*range(int(r.integers(5, 60))), *range(120, 250, int(r.integers(2, 9)))]
            frames, slots = later(keys)
            good = r.random() < 0.3
            for f in frames:
                f["face"] = True
                if f["ours"]:
                    right = float(good or r.random() < 0.6)
                    f.update(loc={"located": True, "mirrored": True, "symbols": 1, "good": right}, screen=np.full(3, right), lower=np.full(3, right), spill=np.full(3, right), codes=[(0, np.full(3, right), False)])
            if n % 4 == 1:  # some codes far from their time
                for i in r.choice(len(keys), max(1, len(keys) // 6), replace=False):
                    next(f for f in frames if f["texts"] == [slots[keys[i]]["qr"]])["texts"] = [slots[(keys[i] + 60) % 260]["qr"]]
            rank = lambda c: (lambda g: (order.index(server.judge(True, [], {**g, "signals": [q for q in g["signals"] if q["name"] != "light_on_face"] + face})[0]), g))(judged(frames, slots, c, emitters=3))
            without = rank(None)[0]
            for m in range(16):
                at = np.sort(r.uniform(0, 4.3, 2 * int(r.integers(1, 6))))
                if m % 4 == 0:
                    q = at.reshape(-1, 2).tolist()
                elif m % 4 == 1:  # moments around codes that were read
                    some = sorted(r.choice(keys, int(r.integers(1, len(keys) + 1)), replace=False).tolist())
                    q = [(k / 60 - 0.001, k / 60 + float(r.uniform(0.005, 0.1))) for k in some]
                elif m % 4 == 2:  # one stretch, padded outside the film
                    q = [(-9, -8), (0, float(r.uniform(0.02, 4))), (5, 6), (7, 9)][int(r.integers(2)):]
                else:  # what the app could have drawn
                    q, t0 = [], -0.05
                    while t0 < 4.3:
                        t1 = t0 + float(r.uniform(0.4, 2.0))
                        q, t0 = [*q, (t0, min(t1, 4.33))], t1 + float(r.uniform(0.15, 1.5))
                now, g = rank(spans(*q))
                tried += 1
                if now > without:
                    raised += 1
                    if not (g["pattern"].get("qr") or g["pattern"].get("qr_glimpsed") or {}).get("drawing_history_fits"):
                        worse.append((n, q, order[without], order[now]))
    finally:
        picture.colour_evidence, rigid.Collector, rigid.front_normals = kept
    return tried == 384 and not worse, (tried, "better with one the app could have drawn:", raised, worse[:2])


apart = 2000 + np.ravel([[500 * k + 160, 500 * k + 340] for k in range(16)])  # two looks at every draw, the camera stopped between them


@test
def t():
    """two pictures with the camera stopped between them are not two looks at a colour"""
    slots = make_slots(np.random.default_rng(7), 2000 + 500 * np.arange(16), rev2=False)
    seen = lambda ms: 0.7 * np.array(slots[int(np.clip((ms - 2000) // 500, 0, 15))]["rgb"], float)
    run = lambda times: judged([plain(T0 + ms, tint=seen(ms), centre=seen(ms)) for ms in times], slots)
    broken_, whole_ = run(np.r_[np.arange(0, 1500, 1000 / 60), apart]), run(np.r_[np.arange(0, 10000, 1000 / 60)])
    return said(broken_, "light_on_face") == "not_enough_evidence" and broken_["pattern"]["colour"]["status"] == "insufficient" and said(whole_, "light_on_face") == "supports", len(broken_["stretches"])


@test
def t():
    """nor two sightings of the LED's spot, nor is one before the stop a sighting around what comes after"""
    levels = np.random.default_rng(7).permutation([0.1] * 5 + [0.2] * 6 + [0.4] * 5)
    slots = [{"index": k, "t_ms": T0 + 2000 + 500 * k, "torch_level": float(v)} for k, v in enumerate(levels)]
    look = lambda ms: (T0 + ms, (50.0, 50, 50), {**SPOT, "area": 0.004 * levels[int(np.clip((ms - 2000) // 500, 0, 15))]} if ms >= 2000 else None)
    broken_ = picture.spot_evidence([look(ms) for ms in np.r_[np.arange(0, 1500, 1000 / 60), apart]], slots, np.random.default_rng(0))
    whole_ = picture.spot_evidence([look(ms) for ms in np.arange(0, 10000, 1000 / 60)], slots, np.random.default_rng(0))
    # another place after a stop is where the spot is now, not a second light
    moved = picture.tracked_spot([(T0 + 33 * k + (400 if k >= 10 else 0), None, {**SPOT, "x": 0.2 if k < 10 else 0.8}) for k in range(20)])
    return broken_["pass"] is None and broken_["status"] == "insufficient" and whole_["pass"] is True and len(moved) == 20, (broken_["status"], whole_["p_value"], len(moved))


@test
def t():
    """a mirror stretch ends where the camera stopped"""
    frames = [plain(T0 + 33 * k + (450 if k >= 20 else 0), ours=int(k < 20 or k >= 35), full_view=True, loc=UNPLACED) for k in range(60)]
    labels, windows = picture.split_stretches(frames)
    return set(labels[:20]) == {"reflected"} and "reflected" not in labels[20:35] and set(labels[35:]) == {"reflected"} and len(windows) == 2, len(windows)


@test
def t():
    """levels drawn after the back camera stopped do not change what its pictures are worth"""
    ms = np.arange(0, 4400, FRAME)
    back = [(T0 + q, np.full(3, 140.0 if (q // 500) % 2 else 100.0), None) for q in ms]
    head = [0.4 * (k % 2) for k in range(9)]
    ps = []
    for tail in ([0.0] * 14, list(np.random.default_rng(1).choice([0.1, 0.2, 0.4], 14))):
        slots = [{"index": k, "t_ms": T0 + 500 * k, "torch_level": float(v)} for k, v in enumerate(head + tail)]
        ps.append(picture.torch_evidence(back, slots, np.random.default_rng(0)))
    return ps[0]["p_value"] == ps[1]["p_value"] > 0.01 and ps[0]["pass"] is ps[1]["pass"] is None and ps[0]["changes_used"] == ps[1]["changes_used"] == 8, [q["p_value"] for q in ps]


@test
def t():
    """draws after the film do not change how a wrong schedule is recognized"""
    r = np.random.default_rng(6)
    slots = make_slots(r, 400 * np.arange(20), rev2=False)
    look = tinted([dict(s, rgb=list(r.integers(60, 255, 3))) for s in slots], r, at=np.arange(0, 7900, FRAME))
    tail = [dict(s, t_ms=T0 + 8000 + 30 * k) for k, s in enumerate(make_slots(r, range(200), rev2=False))]
    a, b = (picture.colour_evidence(look, q, np.random.default_rng(0)) for q in (slots, slots + tail))
    return a["steps_explained"] == b["steps_explained"] and (a["changes_seen"], a["changes_with_jump"]) == (b["changes_seen"], b["changes_with_jump"]), [(q["steps_explained"], q["changes_seen"]) for q in (a, b)]


# ---- what the phone says of itself ----
@test
def t():
    """a drawing history that cannot be used is told and taken for none"""
    reads = [(33 * k + 5, of33(k)) for k in range(10)]
    frames = shown_at(reads, 33 * np.arange(60) + 5)
    none = judged(frames, slots33, {"extra": {"first_video_wall_ms": T0}})
    row = {"from_pts_s": 0, "to_pts_s": 1}
    bad = [[None], [{"from_pts_s": 0, "to_pts_s": None}], [{**row, "to_pts_s": "1"}], [{**row, "to_pts_s": float("nan")}], [{**row, "from_pts_s": 2}], [{}], {}, "x", 3]
    got = [judged(frames, slots33, {"extra": {"first_video_wall_ms": T0, "qr_drawn_spans": q}}) for q in bad]
    got += [judged(frames, slots33, {"extra": {"first_video_wall_ms": z, "qr_drawn_spans": [row]}}) for z in (None, "now", [1])]
    fine = judged(frames, slots33, spans((0, 1)))
    # a start of the film that is no time is named too, and the history cannot be placed without it
    told = [["qr_drawn_spans"]] * (len(bad) + 1) + [["first_video_wall_ms", "qr_drawn_spans"]] * 2
    return (all(g["capture_unusable"] == n and g["pattern"]["qr"] == none["pattern"]["qr"] and g["signals"] == none["signals"] for g, n in zip(got, told))
            and "capture_unusable" not in none and "capture_unusable" not in fine and said(none, "qr") == "supports"), len(got)


@test
def t():
    """so is any other part of its description, and the rest is used"""
    layout = {"qrs": [{"center_mm": [0, 30], "side_mm": 50}, {"center_mm": [0, -30], "side_mm": 50}]}
    good = {"pts_to_wall_ms": T0 - 100e3, "exposure_events": [{"pts_s": 100, "duration_s": 0.01, "iso": 100}, {"pts_s": 105, "duration_s": 0.02, "iso": 100}], "screen": {"width_mm": 64, "height_mm": 140},
            "layout": layout, "frame": {"width": 48, "height": 64}, "intrinsics": {"fx": 50, "fy": 50, "cx": 24, "cy": 32}, "hfov_deg": 60, "cameras": CAM["cameras"], "extra": {"imu_available": True}}
    junk = [3, "x", [None], [3], {"a": None}, True]
    also = {"pts_to_wall_ms": [float("inf")], "exposure_events": [[{"pts_s": None, "duration_s": 1, "iso": 1}], [{"pts_s": 1, "duration_s": 0, "iso": 1}], [{"pts_s": 1}]], "screen": [{"width_mm": "wide"}, {"height_mm": -1}],
            "layout": [{"qrs": [{"center_mm": None, "side_mm": 1}] * 2}, {"qrs": [{"center_mm": [0, 1], "side_mm": 0}] * 2}, {**layout, "colour_patches_mm": [[1, 2]]}, {**layout, "fiducials_mm": [None] * 6}, {**layout, "colour_split_mm": "mid"}],
            "frame": [{"width": "x"}], "intrinsics": [{"fx": 0, "fy": 1, "cx": 1, "cy": 1}, {"fx": None, "fy": 1, "cx": 1, "cy": 1}], "hfov_deg": [180, -5],
            "cameras": [[{"position": "back", "intrinsics": 3}], [{**CAM["cameras"][0], "width": "x"}], [{**CAM["cameras"][0], "intrinsics": {"fx": "a", "fy": 1, "cx": 1, "cy": 1}}]], "extra": []}
    frames, back, told, quiet = mirrored(slots10), rear(lambda level, ms: level > 0), 0, []
    planar, rigid.planar_poses = rigid.planar_poses, lambda *a: []
    turn = np.c_[100 + gt, np.zeros((len(gt), 13))]
    names = ("iter_frames", "read_qr", "face_colour")
    kept = {n: getattr(picture, n) for n in names}
    picture.iter_frames, picture.read_qr, picture.face_colour = lambda *a, **k: iter([(T0, np.zeros((64, 48, 3), np.uint8))]), lambda f: [], lambda f: (np.zeros(3), False)
    try:
        whole_ = judged(frames, led_slots10, good, back, turn)
        for name in good:
            for value in junk + also[name]:
                c = {**good, name: value}
                got = judged(frames, led_slots10, c, back, turn)
                picture.observe("", {}, {"slots": slots10, "session": SESSION}, "", c)
                told += got.get("capture_unusable") == [name]
                quiet += [] if got.get("capture_unusable") == [name] else [(name, value)]
                assert said(got, "qr") == "supports"
        for c in (3, "x", [1]):
            assert judged(frames, led_slots10, c, back, turn)["capture_unusable"] == ["capture"]
    finally:
        rigid.planar_poses = planar
        for n, f in kept.items():
            setattr(picture, n, f)
    # what is left holds nothing that is asked for, so it is as good as absent
    return "capture_unusable" not in whole_ and told > 60, (told, quiet)


@test
def t():
    """no share of overexposed pictures where the screen was measured in none"""
    got = judged(shown_at([(33 * k + 5, of33(k)) for k in range(10)], 33 * np.arange(60) + 5), slots33)
    return got["situation"] == "mixed" and "overexposed_fraction" not in got["pattern"]["colour"] and "overexposed_fraction" not in got["pattern"]["colour2"], got["pattern"]["colour"]["status"]


# ---- alignment ----
walls60 = T0 + np.arange(0, 5000, 1000 / 60)
turning = imu_of(gt, wave)
turning[:, 1], turning[:, 3] = np.sin(5 * gt), np.cos(9 * gt)
blank = lambda walls: ([None] * len(walls), [None] * len(walls), [[]] * len(walls))
sane = lambda got: all(q is None or np.isfinite(q) for c in got for q in (c["local"] or []) + c["curve"] + [c["aligned"]])
np.seterr(divide="raise", invalid="ignore")


@test
def t():
    """a picture that never moves and a gyro that stops: nothing is claimed and nothing breaks"""
    still = [(w / 1000, 0.0, 0.0, 0.0) for w in walls60]
    short = turning[gt < 3.5]
    got = align.compare(T0, slots10, still, [], short, T0 + 1000 * gt[gt < 3.5], walls60, *blank(walls60))
    part = [(w / 1000, 0.0, 0.0 if w - T0 > 2500 else float(np.interp((w - T0) / 1000, gt, wave)), 0.0) for w in walls60]
    some = align.compare(T0, slots10, part, [], turning, T0 + 1000 * gt, walls60, *blank(walls60))
    return got == [] and len(some) == 1 and sane(some) and some[0]["local"][-20] is None, len(some)


@test
def t():
    """pictures without any pattern still have their motion compared"""
    rows = rows_of(walls60 / 1000 - T0 / 1000, np.interp((walls60 - T0) / 1000, gt, wave))
    got = align.compare(T0, [], rows, [], turning, T0 + 1000 * gt, walls60, [[90, 90, 90]] * len(walls60), *blank(walls60)[1:])
    return [c["key"] for c in got] == ["front_gyro"]


@test
def t():
    """streams that only overlap when shifted far agree on nothing"""
    curve = np.where(align.SHIFTS < -400, 0.4, np.nan)
    return align.judge(curve) is None


@test
def t():
    """the graph shows an axis that moved"""
    at = np.arange(0, 5, 1 / 60)
    y = np.c_[np.zeros(len(at)), np.sin(5 * at) + np.random.default_rng(1).normal(0, 0.05, len(at)), np.random.default_rng(2).normal(0, 1, len(at))]
    got = align.overlay(1000 * at, y, align.follow(1000 * gt, np.c_[np.sin(5 * gt), np.cos(5 * gt)]), 0, ("roll", "pan", "tilt"))
    return got["part"] == "pan", got["part"]


@test
def t():
    """nothing is smoothed across an interruption"""
    at = np.r_[np.arange(0, 2, 1 / 30), 4 + np.arange(0, 2, 1 / 30)]
    _, v = align.rates([(a, *[1.0 if a < 3 else -1.0] * 3) for a in at])
    gyro = align.smooth(1000 * at, np.where(at < 3, 1.0, -1.0)[:, None], 7)
    return set(np.unique(np.round(v, 6))) == set(np.unique(np.round(gyro, 6))) == {-1.0, 1.0}


@test
def t():
    """the first reading after a gap is a reading; only what lies strictly inside it is unknown"""
    at = align.follow(np.array([0.0, 20, 40, 400, 420]), np.arange(5.0)[:, None])
    got = at(np.array([0.0, 40, 41, 200, 399, 400, 410, 421]))[:, 0]
    return np.allclose(got[[0, 1, 5, 6]], [0, 2, 3, 3.5]) and np.isnan(got[[2, 3, 4, 7]]).all(), got.tolist()


@test
def t():
    """agreement is unknown at a moment one side did not measure, however much there is around it"""
    at = np.arange(0, 6, 1 / 60)
    source = align.follow(1000 * gt[(gt < 3) | (gt > 3.6)], np.sin(5 * gt[(gt < 3) | (gt > 3.6)])[:, None])
    got = align.local(1000 * at, np.sin(5 * at)[:, None], source, 0)
    # nor is the average taken over what lies beyond a stop of the camera
    late = np.r_[at[at < 2], at[at < 2] + 2.2]
    y = np.where(late < 2, np.sin(5 * late), np.random.default_rng(1).normal(0, 1, len(late)))
    split = align.local(1000 * late, y[:, None], align.follow(1000 * gt, np.sin(5 * gt)[:, None]), 0)
    alone = align.local(1000 * late, np.where(late < 2, y, 0.0)[:, None], align.follow(1000 * gt, np.sin(5 * gt)[:, None]), 0)
    return got[int(3.3 * 60)] is None and got[60] > 0.99 and align.imu_wall(turning, {"pts_to_wall_ms": [None]}, 5.0)[0] == 5.0 and split[119] > 0.5 and alone[121] is None, (got[int(3.3 * 60)], got[60], split[119], split[121])


np.seterr(all="warn")


# ---- times ----
@test
def t():
    """repeated times do not make a rate"""
    frames = [plain(T0 + q) for q in (0, 33, 33, 33)]
    out = align.compare(T0, slots10, [], [], np.zeros((0, 14)), None, [f["wall"] for f in frames], *blank(frames))
    return films.interval([0, 33, 33, 33], 7) == 33 and films.interval([5, 5, np.nan, 5], 7) == 7 and films.interval([1], 7) == 7 and judged(frames, slots10)["status"] == "ok" and out == []


@test
def t():
    """an interruption noticed as the pictures come in is the one found afterwards"""
    at = np.cumsum(np.r_[np.full(40, 1 / 30), 0.14, np.full(20, 1 / 30), 0.12, np.full(20, 1 / 30), 3.0, np.full(5, 1 / 30)])
    pace = films.Pace()
    return [i for i, q in enumerate(at) if pace.broke(q)] == films.breaks(at).tolist() == [40, 82]


print(f"{sum(results)}/{len(results)} passed")
sys.exit(not all(results))
