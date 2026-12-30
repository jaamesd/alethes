"""Deterministic tests for checks/actions/vitals.py.

Trace-level tests build synthetic landmark and colour traces (no video, no models). Video-level tests render short clips
from one sample clip and are skipped when the sample set or ffmpeg is missing.

run: .venv-vitals/bin/python test_vitals.py
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from checks.actions import vitals

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CARRIER = os.path.join(HERE, "work", "samples", "real", "th1kh__EGGsK7po68c_0007_S1_E1024_L786_T50_R1598_B862.mp4")
OUT = os.path.join(HERE, "work", "vitals", "test")
SKIN = np.array([150.0, 105.0, 90.0])
PBV = np.array([0.43, 1.0, 0.69])
NAMES = ["_neutral", "eyeBlinkLeft", "eyeBlinkRight", *vitals._MOUTH_SHAPES, *vitals._BROW_SHAPES]
NAMES += [f"other{i}" for i in range(52 - len(NAMES))]


def base_shape(rng) -> np.ndarray:
    """478 points on a face-sized blob with the indices the module measures from put where a face has them."""
    p = rng.normal(0, 1, (478, 3)) * [45, 60, 20]
    fixed = {234: (-80, 0, 30), 454: (80, 0, 30), 10: (0, -100, 0), 152: (0, 100, 0), 33: (-50, -30, 0), 263: (50, -30, 0),
             133: (-20, -30, 0), 362: (20, -30, 0), 160: (-40, -36, 0), 158: (-30, -36, 0), 153: (-30, -24, 0), 144: (-40, -24, 0),
             385: (30, -36, 0), 387: (40, -36, 0), 373: (40, -24, 0), 380: (30, -24, 0), 13: (0, 45, -5), 14: (0, 50, -5)}
    for k, v in fixed.items():
        p[k] = v
    return p


def make_traces(seconds=15.0, fps=30.0, bpm=None, amp=0.004, noise=0.0015, face_gain=None, bg_gain=None, blinks=(), mouth=0.0,
                head=1.0, seed=0) -> vitals.Traces:
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    t = np.arange(n) / fps
    base = base_shape(rng)
    yaw, pitch, roll = (np.radians(head * a * np.sin(2 * np.pi * f * t + ph)) for a, f, ph in ((6, 0.23, 0.3), (4, 0.31, 1.1), (3, 0.17, 2.0)))
    lm = np.empty((n, 478, 3))
    lower = [i for i in vitals._GROUPS["mouth"] if i != 13 and (i == 14 or base[i, 1] > base[vitals._GROUPS["mouth"]].mean(0)[1])]
    lids = [160, 158, 385, 387]
    blink = np.zeros(n)
    for b in blinks:
        blink += np.exp(-0.5 * ((t - b) / 0.06) ** 2)
    for i in range(n):
        s = base.copy()
        s[lower, 1] += mouth * 100 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t[i]))
        s[lids, 1] += 10 * blink[i]
        cy, sy, cp, sp, cr, sr = np.cos(yaw[i]), np.sin(yaw[i]), np.cos(pitch[i]), np.sin(pitch[i]), np.cos(roll[i]), np.sin(roll[i])
        r = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        lm[i] = (1 + 0.03 * head * np.sin(0.4 * t[i])) * s @ r.T + [320 + 8 * head * np.sin(0.5 * t[i]), 240 + 5 * head * np.cos(0.4 * t[i]), 0]
    lm += rng.normal(0, 0.12, lm.shape)
    blend = np.abs(rng.normal(0, 0.01, (n, 52)))
    blend[:, 1] = blend[:, 2] = 0.08 + 0.75 * blink
    if mouth:
        blend[:, NAMES.index("jawOpen")] = 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t))
    rgb = np.empty((n, 5, 3))
    wave = np.zeros(n) if bpm is None else np.cos(2 * np.pi * bpm / 60 * t) + 0.3 * np.cos(4 * np.pi * bpm / 60 * t + 0.6)
    for k in range(5):
        v = np.tile(SKIN if k < 4 else np.array([120.0, 120.0, 125.0]), (n, 1))
        if k < 4:
            v = v * (1 + amp * wave[:, None] * PBV)
            if face_gain is not None:
                v = v * face_gain
        elif bg_gain is not None:
            v = v * bg_gain
        rgb[:, k] = v * (1 + rng.normal(0, noise, (n, 3)))
    px = np.tile([3000.0, 1500.0, 1500.0, 4000.0, 150000.0], (n, 1))
    pose = np.degrees(np.column_stack([yaw, pitch, roll]))
    meta = {"width": 640, "height": 480, "rotation": 0.0, "nominal_fps": fps, "decimation": 1, "bitrate_kbps": 4000.0}
    return vitals.Traces(t, np.ones(n, bool), lm, blend, pose, rgb, px, np.full(n, 0.9), np.full(n, 0.5), list(NAMES), meta)


def screen_gain(schedule, t, strength, lag=0.08):
    """Per-channel skin gain from a screen whose light reaches the face `lag` seconds after the schedule says."""
    return 1 + strength * vitals.schedule_light(schedule, t - lag, fade_ms=60)


def test_pulse_recovered_from_traces():
    for bpm in (54, 72, 96):
        p = vitals.estimate_pulse(make_traces(bpm=bpm, seed=bpm))
        assert p["status"] == "found", (bpm, p["status"], p["reasons"])
        assert abs(p["bpm"] - bpm) <= 3, (bpm, p["bpm"])
        assert p["agreement"]["regions_agreeing"] == 3
        assert not p["control"]["carries_face_peak"]
        assert 0.5 <= p["confidence"] <= 1


def test_noise_is_not_a_pulse():
    for seed in range(8):
        p = vitals.estimate_pulse(make_traces(bpm=None, seed=seed))
        assert p["status"] != "found", (seed, p["bpm"], p["snr_db"])
        assert p["confidence"] < 0.5


def test_short_clip_cannot_tell():
    p = vitals.estimate_pulse(make_traces(seconds=6, bpm=72))
    assert p["status"] == "cannot_tell" and any(r.startswith("too_short") for r in p["reasons"]), p["reasons"]


def test_schedule_regression_removes_illumination_periodicity():
    # Three colours, not two: POS cancels any disturbance that moves along a single direction in RGB.
    cycle = ([255, 214, 102], [102, 230, 255], [204, 153, 255])
    sched = [{"t_ms": 400 * k, "rgb": cycle[k % 3]} for k in range(45)]
    t = np.arange(int(15 * 30)) / 30
    tr = make_traces(bpm=None, face_gain=screen_gain(sched, t, 0.04))
    blind = vitals.estimate_pulse(tr)
    assert blind["status"] == "found" and abs(blind["bpm"] - 50) <= 3, (blind["status"], blind["bpm"], blind["reasons"])
    aware = vitals.estimate_pulse(tr, sched)
    assert aware["status"] != "found", (aware["bpm"], aware["snr_db"])
    assert aware["snr_db"] < blind["snr_db"] - 6
    assert abs(aware["illumination"]["lag_ms"] - 80) <= 40, aware["illumination"]


PALETTE = ([255, 255, 255], [255, 214, 102], [102, 255, 153], [102, 230, 255], [128, 170, 255], [204, 153, 255], [255, 153, 221], [255, 178, 128])


def test_schedule_regression_keeps_real_pulse():
    # Once with the app's eight colours (one response fitted per colour), once with a colour never repeated (linear-light model).
    for palette, model in ((True, "palette"), (False, "linear")):
        rng = np.random.default_rng(3)
        sched, ms = [], 0
        while ms < 16000:
            rgb = PALETTE[int(rng.integers(8))] if palette else [int(v) for v in rng.integers(100, 256, 3)]
            sched.append({"t_ms": ms, "rgb": rgb})
            ms += int(rng.integers(400, 1000))
        t = np.arange(int(15 * 30)) / 30
        tr = make_traces(bpm=84, face_gain=screen_gain(sched, t, 0.06), bg_gain=screen_gain(sched, t, 0.01), seed=4)
        aware = vitals.estimate_pulse(tr, sched)
        assert aware["illumination"]["model"] == model, aware["illumination"]
        assert aware["bpm"] is not None and abs(aware["bpm"] - 84) <= 3, (model, aware["bpm"], aware["snr_db"])
        blind = vitals.estimate_pulse(tr)
        assert aware["snr_db"] > blind["snr_db"] + 3, (model, aware["snr_db"], blind["snr_db"])


def test_background_flicker_is_not_a_pulse():
    t = np.arange(int(15 * 30)) / 30
    flick = 1 + 0.01 * np.sin(2 * np.pi * 1.3 * t[:, None] + np.array([0.0, 1.0, 2.5]))
    p = vitals.estimate_pulse(make_traces(bpm=None, face_gain=flick, bg_gain=flick))
    assert p["status"] != "found", p["reasons"]
    assert p["control"]["carries_face_peak"], p["control"]


def test_blinks_counted():
    times = (2.0, 5.5, 9.1, 12.4)
    b = vitals.detect_blinks(make_traces(blinks=times))
    assert b["status"] == "found" and b["count"] == 4, b
    assert all(abs(e["t_s"] - x) < 0.07 for e, x in zip(b["events"], times))
    assert all(60 <= e["duration_ms"] <= 300 for e in b["events"]), b["events"]
    assert vitals.detect_blinks(make_traces())["status"] == "not_found"


def test_rigid_head_is_frozen_and_talking_is_not():
    still = vitals.nonrigid_motion(make_traces(head=1.5))
    assert still["frozen_face"] and still["status"] == "frozen", still
    talk = vitals.nonrigid_motion(make_traces(head=1.5, mouth=0.06))
    assert talk["status"] == "articulating" and not talk["frozen_face"], talk
    assert talk["mouth_open_fast_pct_iod"] > 5 * still["mouth_open_fast_pct_iod"], (talk, still)


def test_life_summary_is_conservative():
    frozen = vitals.analyze_traces(make_traces())
    assert frozen["life"]["status"] == "none_found", frozen["life"]
    assert "frozen_face" in frozen["life"]["flags"]
    alive = vitals.analyze_traces(make_traces(bpm=66, blinks=(3.0, 8.0), mouth=0.05))
    assert alive["life"]["status"] == "signs_found", alive["life"]
    eyes = vitals.analyze_traces(make_traces(blinks=(3.0, 8.0, 12.0)))
    assert eyes["life"]["status"] == "inconclusive" and "eyes_move_face_frozen" in eyes["life"]["flags"], eyes["life"]
    json.dumps(alive)


def _have_video_deps() -> bool:
    return os.path.isfile(CARRIER) and shutil.which("ffmpeg") is not None


def test_looped_still_has_no_signs_of_life():
    import vitals_bench as vb
    path = vb.render({"src": CARRIER, "still": True, "seconds": 12, "scale": 0.5, "bpp": 0.25, "noise": 1.0, "seed": 0, "keep": True})
    r = vitals.analyze_video(path)
    assert r["motion"]["frozen_face"], r["motion"]
    assert r["blink"]["status"] == "not_found", r["blink"]
    assert r["pulse"]["status"] != "found", r["pulse"]
    assert r["life"]["status"] == "none_found", r["life"]


def test_injected_pulse_recovered_from_video():
    import vitals_bench as vb
    for bpm in (54, 72, 96):
        path = vb.render({"src": CARRIER, "still": True, "seconds": 15, "pulse_bpm": bpm, "pulse_amp": 0.005, "scale": 0.5, "bpp": 0.25,
                          "noise": 1.0, "seed": 0, "keep": True})
        p = vitals.analyze_video(path)["pulse"]
        assert p["bpm"] is not None and abs(p["bpm"] - bpm) <= 3, (bpm, p["bpm"], p["snr_db"])
        assert p["status"] == "found", (bpm, p["status"], p["reasons"])


def test_variable_frame_rate_and_rotation():
    os.makedirs(OUT, exist_ok=True)
    vfr, rot = os.path.join(OUT, "vfr.mp4"), os.path.join(OUT, "rot.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-t", "4", "-i", CARRIER, "-vf", "scale=448:448,setpts=N/25/TB+0.012*mod(N\\,2)/TB",
                    "-fps_mode", "passthrough", "-enc_time_base", "1/90000", "-video_track_timescale", "90000", "-an", "-c:v", "libx264", vfr], check=True)
    pts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", vfr],
                         check=True, capture_output=True, text=True).stdout.split()
    want = np.sort(np.array([float(x.strip(",")) for x in pts if x.strip(",")]))
    tr = vitals.extract_traces(vfr)
    assert len(tr.t) == len(want) and np.abs((tr.t - tr.t[0]) - (want - want[0])).max() < 0.002, (len(tr.t), len(want))
    d = np.diff(tr.t)
    assert d.max() - d.min() > 0.015, (d.min(), d.max())
    assert vitals._quality(tr)["variable_frame_rate"]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-t", "2", "-i", CARRIER, "-vf", "scale=640:448,transpose=1", "-an", "-c:v", "libx264",
                    rot + ".tmp.mp4"], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-display_rotation:v:0", "90", "-i", rot + ".tmp.mp4", "-c", "copy", rot], check=True)
    os.remove(rot + ".tmp.mp4")
    tr = vitals.extract_traces(rot)
    assert (tr.meta["width"], tr.meta["height"]) == (640, 448), tr.meta
    assert tr.ok.mean() > 0.9, tr.ok.mean()


TRACE_TESTS = [test_pulse_recovered_from_traces, test_noise_is_not_a_pulse, test_short_clip_cannot_tell,
               test_schedule_regression_removes_illumination_periodicity, test_schedule_regression_keeps_real_pulse,
               test_background_flicker_is_not_a_pulse, test_blinks_counted, test_rigid_head_is_frozen_and_talking_is_not,
               test_life_summary_is_conservative]
VIDEO_TESTS = [test_looped_still_has_no_signs_of_life, test_injected_pulse_recovered_from_video, test_variable_frame_rate_and_rotation]

if __name__ == "__main__":
    failed = 0
    tests = TRACE_TESTS + (VIDEO_TESTS if _have_video_deps() else [])
    for fn in tests:
        try:
            fn()
            print(f"ok    {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    if not _have_video_deps():
        print(f"skipped {len(VIDEO_TESTS)} video tests: sample clip or ffmpeg missing")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
