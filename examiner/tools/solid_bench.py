"""Benchmarks for checks/solid/solid.py.

    solid_bench.py gen SET [--jobs 3]     render the simulated clips of a set
    solid_bench.py score SET [--jobs 3]   run solid.analyze on them, one JSON per clip
    solid_bench.py table SET              detection and false-alarm tables

Sets: `dev` was used to choose the thresholds, `test` and the sweeps only to report.
"""

from __future__ import annotations

import os

# before numpy: one thread per worker, or a few workers swamp the machine
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("ALETHES_SOLID_WORK", os.path.join(HERE, "work", "pad"))
MAIN = ["live", "live_still", "live_follow", "print", "print_bent", "cutout", "replay", "replay_moire", "replay_phone", "mask", "mask_paper", "swap_flat", "swap_lit"]
SWEEP = ["live", "print_bent", "replay"]
MIRROR = ["live", "print", "print_bent", "replay", "mask", "swap_flat", "swap_one"]


def cases(name):
    """clip name -> Spec fields"""
    out = {}
    if name in ("dev", "test"):
        first, count = (0, 3) if name == "dev" else (103, 4)
        for a in MAIN:
            for s in range(first, first + count):
                out[f"{a}__s{s}"] = dict(attack=a, seed=s, head=s, seconds=10.0, equal_luminance=name == "test", face_px=0.0 if name == "dev" else 400.0)
    elif name == "single":
        for a in SWEEP:
            for s in range(200, 204):
                out[f"{a}__s{s}"] = dict(attack=a, seed=s, head=s, seconds=10.0, halves=False, face_px=400.0)
    elif name == "sweep":
        axes = {"travel_mm": [5, 20, 40, 80, 120], "face_px": [150, 250, 500, 700], "seconds": [5, 15], "noise": [2.0, 4.0], "screen_ratio": [0.03, 0.1, 1.0], "distance_mm": [250, 450]}
        for axis, values in axes.items():
            for v in values:
                for a in SWEEP:
                    for s in range(300, 303):
                        case = dict(attack=a, seed=s, head=s, seconds=10.0, face_px=350.0, equal_luminance=True)
                        case[axis] = float(v)
                        if axis == "noise":
                            case["bitrate"] = 1.0 / v
                        if axis == "distance_mm":
                            case["face_px"] = 350.0 * 350.0 / v
                        out[f"{axis}={v}__{a}__s{s}"] = case
    elif name == "still":
        # after the sweep let still-phone replays through; these seeds had no part in the fix
        for a in ("live", "print", "replay", "replay_moire", "replay_phone"):
            for i, v in enumerate((5, 20, 40)):
                for s in (600 + i, 610 + i):
                    out[f"{a}__s{s}"] = dict(attack=a, seed=s, head=s, seconds=10.0, face_px=350.0, equal_luminance=True, travel_mm=float(v))
    elif name == "schedule":
        for s in range(400, 404):
            out[f"live__s{s}"] = dict(attack="live", seed=s, head=s, seconds=10.0, face_px=350.0, equal_luminance=True, wrong_schedule=True)
    elif name == "mirror":
        for a in MIRROR:
            for s in range(500, 503):
                out[f"{a}__s{s}"] = dict(attack=a, seed=s, head=s, seconds=10.0, situation="reflected", face_px=175.0)
    else:
        raise SystemExit(f"unknown set {name}")
    return out


def _one_thread():
    import cv2

    cv2.setNumThreads(1)


def _gen(job):
    import solid_sim

    name, spec, d = job
    if os.path.exists(os.path.join(d, "truth.json")):
        return name, 0.0
    t = time.time()
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    solid_sim.render_clip(solid_sim.Spec(**spec), tmp)
    shutil.rmtree(d, ignore_errors=True)
    os.rename(tmp, d)
    return name, time.time() - t


def load_inputs(d):
    """The keyword arguments of solid.analyze for a simulated clip."""
    from checks.solid import solid

    def read(name):
        p = os.path.join(d, name)
        return json.load(open(p)) if os.path.exists(p) else None

    truth = read("truth.json")
    spec = truth["spec"]
    depth, back = os.path.join(d, "depth.bin"), os.path.join(d, "back.mp4")
    kw = dict(imu=solid.read_imu(os.path.join(d, "imu.bin")), schedule=read("schedule.json"), capture=read("capture.json"), situation=spec["situation"])
    if os.path.exists(depth):
        kw["depth"] = solid.read_depth(depth)
    if os.path.exists(back):
        kw["video2"] = back
        kw["mirror"] = [{"t_ms": f["t"] * 1000, "n": f["mirror_n"], "d_mm": f["mirror_d"]} for f in truth["frames"]]
    return kw


def _score(job):
    from checks.solid import solid

    name, d, out = job
    t = time.time()
    try:
        r = solid.analyze(os.path.join(d, "video.mp4"), **load_inputs(d))
    except Exception:
        r = {"error": traceback.format_exc()[-1500:]}
    r["wall_s"] = round(time.time() - t, 2)
    with open(out, "w") as f:
        json.dump(r, f)
    return name, r["wall_s"]


def run(fn, jobs, n):
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(n, initializer=_one_thread) as pool:
        for i, (name, s) in enumerate(pool.imap_unordered(fn, jobs)):
            print(f"{i + 1}/{len(jobs)} {name} {s:.1f}s  total {time.time() - t0:.0f}s", flush=True)


CHECKS = ["motion", "scale", "light", "glint", "artefacts", "depth", "model", "mirror_stereo"]


def table(name, c, scores, without=()):
    """Per group: pass / fail / cannot_tell of every check, then the summary's verdicts,
    judged again without the checks named in `without`."""
    from checks.solid import solid

    groups = {}
    for clip in c:
        path = os.path.join(scores, clip + ".json")
        if os.path.exists(path):
            with open(path) as f:
                groups.setdefault(clip.rsplit("__s", 1)[0], []).append(json.load(f))
    print("| clips | n | " + " | ".join(CHECKS) + " | solid | flat | inconsistent | cannot_tell |")
    print("|---" * (len(CHECKS) + 6) + "|")
    for g, rs in groups.items():
        good = [r for r in rs if "error" not in r]
        cells = []
        for r in good:
            m = r["evidence"]["motion"]
            if m.get("interval"):
                m["status"], m["reason"] = solid.judge_motion(m)
            r["evidence"]["scale"] = solid.judge_scale(r["evidence"]["scale"])
            l = r["evidence"]["light"]
            if l.get("lit_by_screen") and "mirror_stereo" not in r["evidence"]:
                l["status"], l["reason"] = solid.judge_light(l)
        for k in CHECKS:
            st = [r["evidence"][k]["status"] for r in good if k in r["evidence"]]
            cells.append("/".join(str(st.count(q)) for q in ("pass", "fail", "cannot_tell")) if st else "")
        for r in good:
            for k in without:
                if k in r["evidence"]:
                    r["evidence"][k]["status"] = "cannot_tell"
        v = [solid.summarise(r["evidence"])["status"] for r in good]
        print(f"| {g} | {len(rs)} | " + " | ".join(cells + [str(v.count(q)) for q in ("solid", "flat", "inconsistent", "cannot_tell")]) + " |")
        for r in rs:
            if "error" in r:
                print("error:", r["error"].strip().splitlines()[-1], file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["gen", "score", "table"])
    ap.add_argument("set")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--without", nargs="*", default=[], help="checks to leave out of the verdict in `table`")
    a = ap.parse_args()
    # workers inherit it
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.setpriority(os.PRIO_PROCESS, 0, 15)
    sys.path.insert(0, HERE)
    clips, scores = os.path.join(ROOT, "sim", a.set), os.path.join(ROOT, "scores", a.set)
    os.makedirs(clips, exist_ok=True)
    os.makedirs(scores, exist_ok=True)
    c = cases(a.set)
    if a.command == "gen":
        run(_gen, [(n, s, os.path.join(clips, n)) for n, s in c.items()], a.jobs)
    elif a.command == "score":
        run(_score, [(n, os.path.join(clips, n), os.path.join(scores, n + ".json")) for n in c if os.path.exists(os.path.join(clips, n, "truth.json"))], a.jobs)
    else:
        table(a.set, c, scores, a.without)


if __name__ == "__main__":
    main()
