"""Time series of the signs of life and of face solidity, for the web viewer.

  .venv-vitals/bin/python signals.py <bundle dir> <out.json>

Runs in the vitals environment, so the viewer calls it as a separate process.
"""
import json
import os
import sys

import cv2
import numpy as np

from shared import fast
from checks.actions import vitals

# points that expression barely moves: nose bridge, forehead, temples, cheekbones, outer eye corners
RIGID = [6, 168, 197, 195, 5, 9, 8, 151, 10, 67, 109, 338, 297, 103, 332, 54, 284, 21, 251, 127, 356, 234, 454, 33, 263, 133, 362, 116, 345, 50, 280]


def smooth(x, n):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return x
    x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.ones(n) / n, mode="valid")[: len(ok)]


def solidity(lm, ok):
    """How much of the face's motion needs a third dimension.

    Under a weak-perspective camera the centred tracks of a rigid body have rank 3,
    those of a flat picture rank 2, so the third singular value separates them."""
    pts = lm[ok][:, RIGID, :2]
    if len(pts) < 30:
        return None
    centred = pts - pts.mean(axis=1, keepdims=True)
    # one scale for the whole clip would hide zoom; per frame it leaves shape only
    scale = np.sqrt((centred ** 2).sum(axis=(1, 2)) / len(RIGID))[:, None, None]
    w = (centred / scale).transpose(0, 2, 1).reshape(-1, len(RIGID))
    s = np.linalg.svd(w, compute_uv=False)
    return {"third": float(s[2] / s[1]), "noise": float(s[3] / s[1]), "frames": int(len(pts))}


def flat_control(path, tr, out_dir):
    """The same clip with the person replaced by a still photo of them: one frame,
    held as a flat print that turns, moves and scales as the head did."""
    good = np.flatnonzero(tr.ok)
    if len(good) < 30:
        return None
    still = good[np.argmin(np.abs(tr.pose[good]).sum(axis=1))]
    cap = cv2.VideoCapture(path)
    frame = None
    for _ in range(int(still) + 1):
        okay, f = cap.read()
        if not okay:
            break
        frame = f
    cap.release()
    if frame is None:
        return None
    k = 720.0 / max(frame.shape[:2])
    frame = cv2.resize(frame, None, fx=k, fy=k)
    h, w = frame.shape[:2]
    video = os.path.join(out_dir, "flat.mp4")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    c0 = tr.lm[still, RIGID, :2].mean(axis=0) * k
    f = 1.2 * w
    size0 = np.linalg.norm(tr.lm[still, 33, :2] - tr.lm[still, 263, :2])
    for i in good[:: max(1, len(good) // 150)]:
        yaw, pitch = np.radians(tr.pose[i][:2] - tr.pose[still][:2])
        ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
        zoom = np.linalg.norm(tr.lm[i, 33, :2] - tr.lm[i, 263, :2]) / size0
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        p = np.c_[corners - c0, np.zeros(4)] @ (rx @ ry).T
        z = f / zoom + p[:, 2]
        centre = np.clip(tr.lm[i, RIGID, :2].mean(axis=0) * k, [0.3 * w, 0.3 * h], [0.7 * w, 0.7 * h])
        dst = p[:, :2] * (f / z)[:, None] + centre
        m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32))
        writer.write(cv2.warpPerspective(frame, m, (w, h), borderMode=cv2.BORDER_REPLICATE))
    writer.release()
    t2 = vitals.extract_traces(video)
    os.remove(video)
    return solidity(t2.lm, t2.ok)


def main(bundle, out):
    video = os.path.join(bundle, "work", "video.mp4")
    if not os.path.exists(video):
        video = os.path.join(bundle, "work", "joined.mp4")
    with open(os.path.join(bundle, "report.json")) as f:
        report = json.load(f)
    with open(os.path.join(bundle, "manifest.json")) as f:
        manifest = json.load(f)
    t0 = (fast.common(manifest, report["structural"]) if fast.is_fast(manifest) else manifest)["commits"][0]["body"]["t_start_ms"]
    schedule = [{"t_ms": s["t_ms"] - t0, "rgb": s["rgb"]} for s in report["structural"]["slots"]]
    tr = vitals.extract_traces(video)
    life = vitals.analyze_traces(tr, schedule)
    names = {n: i for i, n in enumerate(tr.blend_names)}
    ok = tr.ok.astype(bool)

    def blend(*which):
        v = np.mean([tr.blend[:, names[n]] for n in which], axis=0).astype(float)
        v[~ok] = np.nan
        return v

    def track(values, n=1, digits=3):
        v = smooth(values, n) if n > 1 else np.asarray(values, float)
        return [None if not o or not np.isfinite(x) else round(float(x), digits) for x, o in zip(v, ok)]

    t = np.asarray(tr.t, float)
    wave = None
    if ok.mean() > 0.6 and t[-1] - t[0] > 6:
        fs = 30.0
        tu = np.arange(t[0], t[-1], 1 / fs)
        rgb = {i: np.stack([np.interp(tu, t[ok], tr.rgb[ok, i, c]) for c in range(3)], axis=1) for i in range(3)}
        light = vitals.schedule_light(schedule, tu)
        skin = np.mean([rgb[i] for i in range(3)], axis=0)
        x = np.column_stack([light, np.ones(len(tu)), tu])
        clean = np.log(np.maximum(skin, 1.0))
        clean = clean - x @ np.linalg.lstsq(x, clean, rcond=None)[0] + clean.mean(axis=0)
        p = vitals.pos(np.exp(clean), fs)
        spec = np.fft.rfft(p - p.mean())
        fr = np.fft.rfftfreq(len(p), 1 / fs)
        spec[(fr < 0.8) | (fr > 2.6)] = 0
        band = np.fft.irfft(spec, len(p))
        band = band / (np.abs(band).max() + 1e-9)
        wave = {"t": [round(float(v - t[0]), 3) for v in tu[::2]], "v": [round(float(v), 3) for v in band[::2]]}
    data = {
        "t": [round(float(v - t[0]), 3) for v in t],
        "eyes": track(1 - blend("eyeBlinkLeft", "eyeBlinkRight")),
        "mouth": track(blend("jawOpen"), 3),
        "smile": track(blend("mouthSmileLeft", "mouthSmileRight"), 3),
        "brows": track(blend("browInnerUp"), 3),
        "yaw": track(tr.pose[:, 0], 3, 1),
        "pitch": track(tr.pose[:, 1], 3, 1),
        "pulse_wave": wave,
        "life": {k: life[k] for k in ("pulse", "blink", "motion", "life", "quality") if k in life},
        "solid": solidity(tr.lm, ok),
        "flat": flat_control(video, tr, os.path.dirname(os.path.abspath(out))),
    }
    tmp = out + ".part"
    with open(tmp, "w") as f:
        json.dump(data, f, default=float)
    os.replace(tmp, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
