"""Offline harness for the rigid check: virtual phone -> checks.analyze, with
no prover or witnesses, plus ground-truth diagnostics the server never sees.

usage: rigid_sweep.py [--attack NAME] [--noise X] [--jitter PX] [--blur PX]
                      [--pixel-noise X] [--size WxH] [--fx F] [--mirror MM]
                      [--seconds N] [--tag NAME] [--no-capture] [--cycle-palette]
                      [--mode DECLARED] [--render-mode SHOWN]
                      [--slot-ms N] [--colour-ms N] [--shift-ms N]
                      [--exposure MS] [--readout MS] [--latency MS]
                      [--rev2] [--layout iphone16] [--segment-ms N] [--mirror-from-to A-B]
--mirror-from-to renders only segments A to B-1 facing the mirror (and with the
attack), the rest as a direct recording: a recording that moves between the two.
--rev2 writes revision 2 slots: one text per slot for alternating symbols, and
a colour for each half of the screen, changing alternately.
--shift-ms shows every slot that much later than committed (replayed footage).
Prints one JSON line. Bundles go to work/sweep/.
"""
import argparse
import base64
import json
import math
import os
import shutil
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--attack", default="")
ap.add_argument("--noise", default="1")
ap.add_argument("--jitter", default="")
ap.add_argument("--blur", default="")
ap.add_argument("--pixel-noise", default="")
ap.add_argument("--size", default="540x960")
ap.add_argument("--fx", default="")
ap.add_argument("--mirror", default="400")
ap.add_argument("--seconds", type=int, default=10)
ap.add_argument("--tag", default="")
ap.add_argument("--no-capture", action="store_true")
ap.add_argument("--cycle-palette", action="store_true")
ap.add_argument("--mode", type=int, default=2)
ap.add_argument("--render-mode", type=int, default=2)
ap.add_argument("--slot-ms", type=float, default=500.0)
ap.add_argument("--colour-ms", type=float, default=400.0)
ap.add_argument("--shift-ms", type=float, default=0.0)
ap.add_argument("--exposure", default="")
ap.add_argument("--readout", default="")
ap.add_argument("--latency", default="")
ap.add_argument("--rev2", action="store_true")
ap.add_argument("--segment-ms", type=int, default=1000)
ap.add_argument("--mirror-from-to", default="")
ap.add_argument("--wrong", action="store_true")
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--layout", default="")
args = ap.parse_args()

# the renderer reads its knobs from the environment at import
os.environ.update({"VP_ATTACK": args.attack, "VP_NOISE": args.noise, "VP_SIZE": args.size, "VP_MIRROR_MM": args.mirror, "VP_TRUTH": "1"})
for name, value in (("VP_FX", args.fx), ("VP_JITTER", args.jitter), ("VP_BLUR", args.blur), ("VP_PIXEL_NOISE", args.pixel_noise),
                    ("VP_EXPOSURE_MS", args.exposure), ("VP_READOUT_MS", args.readout), ("VP_DISPLAY_LATENCY_MS", args.latency), ("VP_LAYOUT", args.layout)):
    if value:
        os.environ[name] = value

import numpy as np

from shared import picture
from shared import rigid
import virtual_phone as vp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def select_branches_greedy(solutions, tie_ratio=1.2):
    """The frame-by-frame rule the sequence selection replaced, kept to compare:
    the lower reprojection error, or within tie_ratio the pose nearer the previous choice."""
    chosen, prev = [], None
    for sols in solutions:
        sols = sorted(sols, key=lambda s: s[2])
        pick = sols[0]
        if len(sols) > 1 and prev is not None and sols[1][2] <= tie_ratio * max(sols[0][2], 1e-6):
            pick = min(sols[:2], key=lambda s: rigid.rot_angle_deg(prev[0], s[0]))
        chosen.append(pick)
        prev = pick
    return chosen


def main():
    tag = args.tag or f"{args.attack or 'honest'}-d{args.mode}r{args.render_mode}{'-nocap' if args.no_capture else ''}-n{args.noise}-j{args.jitter or 'd'}-b{args.blur or "d"}-p{args.pixel_noise or "d"}-{args.size}-m{args.mirror}-s{args.slot_ms:g}-sh{args.shift_ms:g}-e{args.exposure or "d"}-l{args.latency or "d"}{"-rev2" if args.rev2 else ""}{f"-g{args.segment_ms}" if args.segment_ms != 1000 else ""}{"-mix" + args.mirror_from_to if args.mirror_from_to else ""}{"-wrong" if args.wrong else ""}{f"-seed{args.seed}" if args.seed != 11 else ""}{"-" + args.layout if args.layout else ""}"
    bundle = os.path.join(HERE, "work", "sweep", tag)
    shutil.rmtree(bundle, ignore_errors=True)
    os.makedirs(os.path.join(bundle, "parts"))
    os.makedirs(os.path.join(bundle, "work"))
    rng = np.random.default_rng(args.seed)
    session = bytes(rng.integers(0, 256, 32, dtype=np.uint8)).hex()
    t0 = 1_800_000_000_000
    commits, parts = [], {}
    hold = max(1, math.ceil(args.colour_ms / args.slot_ms))
    slots = []
    for k in range(int(round(1000 * args.seconds / args.slot_ms))):
        texts = [base64.b32encode(bytes.fromhex(session)[:4] + bytes(rng.integers(0, 256, 11, dtype=np.uint8))).decode() for _ in range(2)]
        if k % hold == 0:
            colour = picture.PALETTE[(k // hold) % 8] if args.cycle_palette else picture.PALETTE[int(rng.integers(0, 8))]
        # the lower half changes midway through the upper half's hold
        if k % hold == hold // 2 or k == 0:
            colour2 = picture.PALETTE[int(rng.integers(0, 8))]
        slot = {"index": k, "qr": texts[0], "qr2": texts[1], "rgb": list(colour), "t_ms": int(round(t0 + k * args.slot_ms))}
        if args.rev2:
            del slot["qr2"]
            slot.update({"symbol": k % 2, "rgb2": list(colour2)})
        slots.append(slot)
    seg = args.segment_ms
    for i in range(1000 * args.seconds // seg):
        start = t0 + seg * i
        shown = [dict(s, t_ms=s["t_ms"] + args.shift_ms) for s in slots]
        # the slot still on screen when the segment starts, then those that start within it
        mine = [s for s in shown if s["t_ms"] < start][-2 if args.rev2 else -1:] + [s for s in shown if start <= s["t_ms"] < start + seg]
        facing = args.render_mode
        if args.mirror_from_to:
            lo, hi = (int(v) for v in args.mirror_from_to.split("-"))
            facing = 2 if lo <= i < hi else 1
        req = {"index": i, "mode": facing, "wrong": args.wrong, "session": session, "slots": mine or shown[:1], "t0_ms": t0, "t_start_ms": start, "t_end_ms": start + seg}
        vp.render(req, os.path.join(bundle, "parts", f"seg_{i:05d}.mp4"), os.path.join(bundle, "parts", f"imu_{i:05d}.bin"), bundle)
        commits.append({"body": {"t_start_ms": start, "parts": [{"kind": 1, "hash": f"v{i}"}, {"kind": 3, "hash": f"m{i}"}]}})
        parts[f"v{i}"], parts[f"m{i}"] = f"seg_{i:05d}.mp4", f"imu_{i:05d}.bin"
    manifest = {"commits": commits, "parts": parts}
    report = {"slots": slots, "session": session, "mode": args.mode, "emitters": 3}
    capture_path = os.path.join(bundle, "capture.json")
    capture = json.load(open(capture_path)) if os.path.exists(capture_path) and not args.no_capture else None

    kept = {}
    original = rigid.Collector.evidence

    def spy(self, imu, first):
        kept["col"] = self
        return original(self, imu, first)

    rigid.Collector.evidence = spy
    result = picture.analyze(bundle, manifest, report, os.path.join(bundle, "work"), capture)
    by_colour = None
    if args.cycle_palette:
        # per palette colour: fraction of frames in which both / one / neither symbol decoded
        by_colour = {}
        for wall, frame in picture.iter_frames(bundle, manifest, os.path.join(bundle, "work")):
            slot = [s for s in slots if s["t_ms"] <= wall + 1][-1]
            texts = {t for t, _ in picture.read_qr(frame)}
            n = (slot["qr"] in texts) + (slot.get("qr2") in texts)
            by_colour.setdefault(picture.PALETTE.index(tuple(slot["rgb"])), [0, 0, 0])[2 - n] += 1
        by_colour = {k: [round(x / sum(v), 2) for x in v] for k, v in sorted(by_colour.items())}
    qr = result["pattern"].get("qr", {})
    import server
    verdict = list(server.judge(True, [], result))
    out = {
        "tag": tag,
        "verdict": verdict,
        "screen_px": round(vp.FX * vp.SCREEN_MM[0] / (2 * vp.MIRROR_MM), 1),
        "declared_mode": result["mode"],
        "situation": result["situation"],
        "frames_with_qr": result["frames_with_qr"],
        "pattern": result["pattern"]["pass"],
        "qr_coverage": qr.get("coverage"),
        "colour": {k: result["pattern"]["colour"].get(k) for k in ("status", "runs_total", "runs_used", "accuracy", "chance", "r2", "p_value")},
        "colour2": result["pattern"].get("colour2"),
        "tint": result["pattern"].get("tint", result["pattern"]["colour"] if "qr" not in result["pattern"] else None),
        "time_share": result.get("time_share"),
        "spill": result["pattern"].get("spill"),
        "colour_acc": result["pattern"]["colour"].get("accuracy"),
        "spill_lit": result["pattern"].get("spill", {}).get("lit_by_screen"),
        "motion": result["motion"].get("pass"),
        "qr": qr,
        "decode_by_colour_both_one_none": by_colour,
        "rigid": result.get("rigid"),
    }
    col = kept.get("col")
    if col is not None and col.solutions and not args.attack.startswith("second-screen") and args.attack != "overlay":
        truth = {round(r["wall_ms"]): np.array(r["n_c"]) for r in map(json.loads, open(os.path.join(bundle, "truth.jsonl")))}
        keys = np.array(sorted(truth))
        chosen = rigid.select_branches(col.solutions)
        err_chosen, err_best, wrong = [], [], 0
        for wall, sols, pick in zip(col.times, col.solutions, chosen):
            n_true = truth[int(keys[np.argmin(np.abs(keys - wall))])]
            errs = [math.degrees(math.acos(min(1.0, abs(float(rigid.reflection_of(r)[0] @ n_true))))) for r, _, _ in sols]
            e = math.degrees(math.acos(min(1.0, abs(float(rigid.reflection_of(pick[0])[0] @ n_true)))))
            err_chosen.append(e)
            err_best.append(min(errs))
            wrong += e > min(errs) + 1.0
        greedy = select_branches_greedy(col.solutions)
        wrong_greedy = 0
        for wall, sols, pick in zip(col.times, col.solutions, greedy):
            n_true = truth[int(keys[np.argmin(np.abs(keys - wall))])]
            errs = [math.degrees(math.acos(min(1.0, abs(float(rigid.reflection_of(r)[0] @ n_true))))) for r, _, _ in sols]
            wrong_greedy += math.degrees(math.acos(min(1.0, abs(float(rigid.reflection_of(pick[0])[0] @ n_true))))) > min(errs) + 1.0
        out["truth"] = {
            "normal_error_deg_chosen_rms": round(float(np.sqrt(np.mean(np.square(err_chosen)))), 2),
            "normal_error_deg_chosen_median": round(float(np.median(err_chosen)), 2),
            "normal_error_deg_best_branch_rms": round(float(np.sqrt(np.mean(np.square(err_best)))), 2),
            "wrong_branch_fraction": round(wrong / len(chosen), 3),
            "wrong_branch_fraction_greedy": round(wrong_greedy / len(chosen), 3),
        }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
