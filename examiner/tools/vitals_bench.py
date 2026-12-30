"""Evaluation harness for checks/actions/vitals.py: sample-set benchmark, ground-truth heart rate, synthetic stress tests, attacks.

    python vitals_bench.py samples|gt|inject|flash|limits|attacks|runtime [--jobs N]

Results are cached as JSON under work/vitals/bench/. See VITALS.md for what each experiment shows.
"""

from __future__ import annotations

import os

# The benchmark shares its machine: one thread per worker, set before the numeric libraries load.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ALETHES_VITALS_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from checks.actions import vitals

cv2.setNumThreads(1)
MAX_JOBS = 3

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(HERE, "work", "vitals")
SAMPLES = os.path.join(HERE, "work", "samples")
BENCH = os.path.join(WORK, "bench")
SYNTH = os.path.join(WORK, "synth")
TRACES = os.path.join(WORK, "traces")

PALETTE = [(255, 255, 255), (255, 214, 102), (102, 255, 153), (102, 230, 255),
           (128, 170, 255), (204, 153, 255), (255, 153, 221), (255, 178, 128)]
# Relative pulsatile amplitude per channel (R, G, B), green strongest, as in the PBV signature of skin.
PULSE_RGB = np.array([0.43, 1.0, 0.69])
BPP_1080P_16M = 16e6 / (1920 * 1080 * 30)


def _ensure(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def cached_traces(path: str, max_seconds: float | None = None) -> vitals.Traces:
    """Traces for a video, cached by path, size and mtime."""
    _ensure(TRACES)
    path = os.path.abspath(path)
    st = os.stat(path)
    key = hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{max_seconds}|{vitals.VERSION}".encode()).hexdigest()[:16]
    f = os.path.join(TRACES, key + ".npz")
    if os.path.isfile(f):
        return vitals.Traces.load(f)
    tr = vitals.extract_traces(path, max_seconds)
    tr.save(f)
    return tr


def _warm_one(a):
    cached_traces(*a)


def warm(paths: list, jobs: int, max_seconds: float | None = None) -> None:
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(_warm_one, [(p, max_seconds) for p in paths], chunksize=1))


def slice_traces(tr: vitals.Traces, t0: float, t1: float) -> vitals.Traces:
    m = (tr.t >= tr.t[0] + t0) & (tr.t < tr.t[0] + t1)
    return vitals.Traces(tr.t[m], tr.ok[m], tr.lm[m], tr.blend[m], tr.pose[m], tr.rgb[m], tr.px[m], tr.neck_skin[m],
                         tr.bg_frac[m], tr.blend_names, dict(tr.meta))


# ---------------------------------------------------------------- synthesis


def pulse_wave(t: np.ndarray, bpm: float, seed: int = 0) -> np.ndarray:
    """Quasi-periodic unit-amplitude pulse: slow 2% rate wander and a second harmonic."""
    rng = np.random.default_rng(seed)
    f = bpm / 60 * (1 + 0.02 * np.sin(2 * np.pi * 0.1 * t + rng.uniform(0, 6.28)))
    ph = 2 * np.pi * np.cumsum(f * np.gradient(t)) + rng.uniform(0, 6.28)
    w = np.cos(ph) + 0.3 * np.cos(2 * ph + 0.6)
    return w / np.abs(w).max()


def make_schedule(seconds: float, seed: int = 0, slot_ms: tuple = (400, 1000)) -> list:
    """Pseudo-random palette sequence as the examiner knows it: slot start (video ms) and colour."""
    rng = np.random.default_rng(seed)
    out, t, last = [], 0.0, -1
    while t < seconds * 1000:
        k = int(rng.integers(len(PALETTE)))
        if k == last:
            continue
        out.append({"t_ms": int(round(t)), "rgb": list(PALETTE[k])})
        last = k
        t += float(rng.uniform(*slot_ms))
    return out


def true_screen_light(schedule: list, t: np.ndarray, seed: int) -> np.ndarray:
    """What the simulated screen really emits: unknown latency, per-slot jitter, smoothstep fade of unknown length, gamma 2.4."""
    rng = np.random.default_rng(seed + 7)
    latency = rng.uniform(0.03, 0.12)
    st = np.array([s["t_ms"] for s in schedule], float) / 1000 + latency + rng.normal(0, 0.012, len(schedule))
    col = np.array([s["rgb"] for s in schedule], float) / 255
    fade = rng.uniform(0.04, 0.1, len(schedule))
    i = np.clip(np.searchsorted(st, t, side="right") - 1, 0, len(st) - 1)
    a = np.clip((t - st[i]) / fade[i], 0, 1)
    a = (a * a * (3 - 2 * a))[:, None]
    prev = col[np.maximum(i - 1, 0)]
    return (prev + (col[i] - prev) * a) ** 2.4


def _smooth_noise(n: int, fs: float, lo: float, hi: float, rng) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / (x.std() + 1e-12)


def handheld(n: int, fs: float, level: float, seed: int) -> dict:
    """Handheld-style camera path: slow drift plus tremor. level 1 ~ steady selfie, 2 ~ moving the phone around."""
    rng = np.random.default_rng(seed + 13)
    def mix(slow, fast):
        return level * (slow * _smooth_noise(n, fs, 0.1, 1.5, rng) + fast * _smooth_noise(n, fs, 4, 9, rng))
    return {"tx": mix(0.02, 0.0015), "ty": mix(0.02, 0.0015), "rot": mix(1.0, 0.05), "zoom": 1 + mix(0.025, 0.001),
            "px": mix(0.012, 0.0), "py": mix(0.012, 0.0)}


def _camera_matrix(w: int, h: int, m: dict, i: int, perspective: bool) -> np.ndarray:
    a = cv2.getRotationMatrix2D((w / 2, h / 2), float(m["rot"][i]), float(m["zoom"][i]))
    a[0, 2] += m["tx"][i] * w
    a[1, 2] += m["ty"][i] * w
    hmat = np.vstack([a, [0, 0, 1]])
    if perspective:
        p = np.eye(3)
        p[2, 0], p[2, 1] = m["px"][i] / w * 8, m["py"][i] / w * 8
        c = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])
        hmat = hmat @ c @ p @ np.linalg.inv(c)
    return hmat


def skin_mask(frame: np.ndarray) -> np.ndarray:
    """Soft mask of skin-coloured pixels (face, neck, ears, hands), spatially smooth."""
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    m = ((ycc[..., 1] >= 135) & (ycc[..., 1] <= 180) & (ycc[..., 2] >= 85) & (ycc[..., 2] <= 135)).astype(np.float32)
    k = max(3, int(frame.shape[1] * 0.012) | 1)
    return cv2.GaussianBlur(m, (k, k), 0)


_LIN = (np.arange(256) / 255.0) ** 2.2
_ENC = (np.linspace(0, 1, 4097) ** (1 / 2.2) * 255).astype(np.float32)


def _encode_gamma(lin: np.ndarray) -> np.ndarray:
    return _ENC[np.clip(lin * 4096, 0, 4096).astype(np.int32)]


class Encoder:
    def __init__(self, path: str, w: int, h: int, fps: float, bpp: float, codec: str = "libx264"):
        kbps = max(40, int(bpp * w * h * fps / 1000))
        cmd = ["nice", "-n", "15", "ffmpeg", "-loglevel", "error", "-y", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}",
               "-i", "-", "-an", "-c:v", codec, "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.5)}k", "-bufsize", f"{kbps * 2}k",
               "-pix_fmt", "yuv420p"]
        cmd += ["-preset", "veryfast", "-threads", "1"] if codec.startswith("lib") else ["-tag:v", "hvc1"]
        self.p = subprocess.Popen(cmd + [path], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def _face_reference(tr: vitals.Traces, i: int):
    j = i if tr.ok[i] else int(np.flatnonzero(tr.ok)[np.argmin(np.abs(np.flatnonzero(tr.ok) - i))])
    return tr.lm[j]


def _delaunay(pts: np.ndarray) -> np.ndarray:
    """Triangle index triples over 2D points."""
    lo, hi = pts.min(0) - 2, pts.max(0) + 2
    sub = cv2.Subdiv2D((float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])))
    index = {}
    for i, p in enumerate(pts.astype(np.float32)):
        index.setdefault((float(p[0]), float(p[1])), i)
        sub.insert((float(p[0]), float(p[1])))
    out = []
    for t in sub.getTriangleList():
        tri = [index.get((float(t[k]), float(t[k + 1]))) for k in (0, 2, 4)]
        if None not in tri:
            out.append(tri)
    return np.array(out, np.int32)


def _area2(p: np.ndarray) -> float:
    return float((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0]))


def _rigid_mask(frame0: np.ndarray, ref: np.ndarray, cur: np.ndarray, tri: np.ndarray):
    """Frame-0 face texture moved by the head's rigid 3D motion only: a mask that cannot change expression."""
    h, w = frame0.shape[:2]
    pred = vitals._align(ref[None], cur)[0][:, :2].astype(np.float32)
    src = ref[:, :2].astype(np.float32)
    label = np.full((h, w), -1, np.int32)
    mats = np.zeros((len(tri), 2, 3), np.float32)
    for k, t in enumerate(tri):
        d = pred[t]
        # Triangles that flip over are on the far side of the turned head.
        if _area2(d) * _area2(src[t]) <= 0:
            continue
        mats[k] = cv2.getAffineTransform(d, src[t])
        cv2.fillConvexPoly(label, np.round(d).astype(np.int32), k)
    ys, xs = np.nonzero(label >= 0)
    mm = mats[label[ys, xs]]
    mapx = np.full((h, w), -1, np.float32)
    mapy = np.full((h, w), -1, np.float32)
    mapx[ys, xs] = mm[:, 0, 0] * xs + mm[:, 0, 1] * ys + mm[:, 0, 2]
    mapy[ys, xs] = mm[:, 1, 0] * xs + mm[:, 1, 1] * ys + mm[:, 1, 2]
    return cv2.remap(frame0, mapx, mapy, cv2.INTER_LINEAR), (label >= 0).astype(np.float32)


_EYE_HOLES = ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
              [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249])


def render(spec: dict) -> str:
    """Render one synthetic clip from a real one; returns the output path. spec keys are documented in VITALS.md."""
    _ensure(SYNTH)
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    out = os.path.join(SYNTH, key + ".mp4")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out
    src = spec["src"]
    seed = int(spec.get("seed", 0))
    rng = np.random.default_rng(seed)
    seconds = float(spec.get("seconds", 15))
    start = float(spec.get("start", 0))
    attack = spec.get("attack")
    still = bool(spec.get("still")) or attack in ("photo", "bent_photo")
    need_lm = attack in ("mask", "mask_eyes") or spec.get("screen")
    tr = cached_traces(src) if need_lm else None

    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(round(seconds * fps))
    first = int(round(start * fps))
    for _ in range(first):
        cap.grab()
    ok, frame0 = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read {src}")
    h, w = frame0.shape[:2]
    t = np.arange(n) / fps
    scale = float(spec.get("scale", 1.0))
    canvas = spec.get("canvas")
    ow, oh = (int(canvas[0]), int(canvas[1])) if canvas else (int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2)
    motion = handheld(n, fps, float(spec.get("motion", 0)), seed)
    pulse = pulse_wave(t, spec["pulse_bpm"], seed) * float(spec.get("pulse_amp", 0.005)) if spec.get("pulse_bpm") else None
    light = true_screen_light(spec["schedule"], t, seed) if spec.get("screen") else None
    ae = np.ones(1)
    awb = np.ones(3)
    ref_lm = _face_reference(tr, first) if tr is not None else None
    tri = _delaunay(ref_lm[:, :2]) if attack in ("mask", "mask_eyes") else None
    falloff = None
    enc = Encoder(out + ".tmp.mp4", ow, oh, fps, float(spec.get("bpp", BPP_1080P_16M)), spec.get("codec", "libx264"))
    frame = frame0
    try:
        for i in range(n):
            if i > 0 and not still:
                ok, nxt = cap.read()
                if not ok:
                    break
                frame = nxt
            img = frame.astype(np.float32)
            if pulse is not None:
                sm = skin_mask(frame)[..., None]
                img *= 1 + sm * pulse[i] * PULSE_RGB[::-1]
            if attack in ("mask", "mask_eyes"):
                cur = _face_reference(tr, first + i)
                tex, m = _rigid_mask(frame0, ref_lm, cur, tri)
                m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), max(1.0, w * 0.004))
                if attack == "mask_eyes":
                    holes = np.zeros(frame.shape[:2], np.float32)
                    for e in _EYE_HOLES:
                        cv2.fillPoly(holes, [np.round(cur[e, :2]).astype(np.int32)], 1.0)
                    k = max(3, int(w * 0.006) | 1)
                    holes = cv2.GaussianBlur(cv2.dilate(holes, np.ones((k, k), np.uint8)), (k, k), 0)
                    m = m * (1 - holes)
                img = img * (1 - m[..., None]) + tex.astype(np.float32) * m[..., None]
            if attack == "bent_photo":
                theta = 0.5 + 0.35 * np.sin(2 * np.pi * 0.35 * t[i] + seed)
                xs = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
                mx = (w / 2 + (w / 2) * np.arcsin(np.clip(xs * np.sin(theta), -1, 1)) / theta).astype(np.float32)
                mapx = np.repeat(mx[None, :], h, 0)
                mapy = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, 1)
                img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                img *= (1 - 0.15 * np.abs(xs) * np.sin(theta))[None, :, None]
            if attack == "replay":
                img = 255 * (img / 255) ** 1.2
                img = cv2.GaussianBlur(img, (0, 0), max(0.6, w / 1600))
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                moire = 1 + 0.03 * np.sin(2 * np.pi * (xx * 0.93 + yy * 0.37) / 5.3 + 1.7 * t[i])
                band = 1 + 0.04 * np.sin(2 * np.pi * (yy / h * 3 + 7.3 * t[i]))
                img *= (moire * band)[..., None]
                img = img * 0.92 + 8
            if light is not None:
                if falloff is None:
                    c = ref_lm[:, :2].mean(0)
                    fw = np.linalg.norm(ref_lm[vitals._R_SIDE, :2] - ref_lm[vitals._L_SIDE, :2])
                    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                    d2 = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (1.5 * fw) ** 2
                    falloff = (0.2 + 0.8 * np.exp(-d2 / 2) * (1 + 0.25 * (xx - c[0]) / fw))[..., None].astype(np.float32)
                lin = _LIN[np.clip(img, 0, 255).astype(np.uint8)].astype(np.float32)
                g = float(spec["screen"]) * motion["zoom"][i] ** 2
                unlit = float(lin[::8, ::8].mean())
                lin *= 1 + g * falloff * light[i][::-1].astype(np.float32)
                if spec.get("auto_exposure", True):
                    ratio = float(lin[::8, ::8].mean()) / (unlit + 1e-9)
                    ch = lin[::8, ::8].reshape(-1, 3).mean(0) / (lin[::8, ::8].mean() + 1e-9)
                    ae += (1 - np.exp(-1 / (0.4 * fps))) * (ratio - ae)
                    awb += (1 - np.exp(-1 / (1.0 * fps))) * (ch / ch.mean() - awb)
                    lin *= (1 / ae) ** 0.5 * (1 / awb) ** 0.3
                img = _encode_gamma(lin)
            if spec.get("brightness", 1.0) != 1.0:
                lin = _LIN[np.clip(img, 0, 255).astype(np.uint8)].astype(np.float32) * float(spec["brightness"])
                img = _encode_gamma(lin)
            if spec.get("motion", 0) or attack in ("photo", "bent_photo", "replay"):
                hm = _camera_matrix(w, h, motion, i, perspective=attack in ("photo", "bent_photo", "replay"))
                img = cv2.warpPerspective(img, hm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if canvas:
                small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
                big = cv2.resize(cv2.GaussianBlur(small, (0, 0), 8), (ow, oh), interpolation=cv2.INTER_LINEAR) * 0.6
                y0, x0 = (oh - small.shape[0]) // 2, (ow - small.shape[1]) // 2
                big[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
                img = big
            elif scale != 1.0:
                img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
            noise = float(spec.get("noise", 1.0))
            if noise > 0:
                img = img + rng.normal(0, noise, img.shape).astype(np.float32)
            enc.write(np.clip(img + 0.5, 0, 255).astype(np.uint8))
    finally:
        cap.release()
        enc.close()
    os.replace(out + ".tmp.mp4", out)
    return out


def spec_traces(spec: dict) -> vitals.Traces:
    """Traces of a rendered spec, cached by spec; the rendered video is deleted unless spec["keep"]."""
    _ensure(SYNTH)
    key = hashlib.sha1((json.dumps(spec, sort_keys=True) + vitals.VERSION).encode()).hexdigest()[:16]
    cache = os.path.join(SYNTH, key + ".npz")
    if os.path.isfile(cache):
        return vitals.Traces.load(cache)
    path = render(spec)
    tr = vitals.extract_traces(path)
    tr.save(cache)
    if not spec.get("keep"):
        os.remove(path)
    return tr


def run_spec(spec: dict) -> dict:
    """Render and extract (cached), then analyse with and without the schedule."""
    tr = spec_traces(spec)
    sched = spec.get("schedule") if spec.get("screen") else None
    res = {"spec": {k: v for k, v in spec.items() if k != "schedule"}}
    res["plain"] = vitals.analyze_traces(tr)
    if sched:
        res["corrected"] = {m: vitals.estimate_pulse(tr, sched, correction=m) for m in ("schedule", "schedule-linear", "background", "schedule+background")}
        # Same regression with the screen-light guard off, to show what the regression alone recovers.
        guard = vitals.MAX_REMOVED_LIGHT_DB
        vitals.MAX_REMOVED_LIGHT_DB = float("inf")
        res["corrected"]["schedule, no guard"] = vitals.estimate_pulse(tr, sched, correction="schedule")
        vitals.MAX_REMOVED_LIGHT_DB = guard
    return res


def run_specs(specs: list, jobs: int) -> list:
    if jobs <= 1:
        return [run_spec(s) for s in specs]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(run_spec, specs, chunksize=1))


# ---------------------------------------------------------------- statistics


def auc(scores_pos, scores_neg) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    p, n = np.asarray(scores_pos, float), np.asarray(scores_neg, float)
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def auc_bootstrap(pos, neg, groups_pos=None, groups_neg=None, n_boot: int = 2000, seed: int = 0):
    """AUC with a 95% bootstrap interval; resamples whole groups when given (clips sharing a source identity)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gp = np.arange(len(pos)) if groups_pos is None else np.asarray(groups_pos)
    gn = np.arange(len(neg)) if groups_neg is None else np.asarray(groups_neg)
    up, un = np.unique(gp), np.unique(gn)
    vals = []
    for _ in range(n_boot):
        sp = np.concatenate([pos[gp == g] for g in rng.choice(up, len(up))])
        sn = np.concatenate([neg[gn == g] for g in rng.choice(un, len(un))])
        vals.append(auc(sp, sn))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(auc(pos, neg), 3), round(float(lo), 3), round(float(hi), 3)


def _fmt(v, nd=1):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _table(rows: list, cols: list) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def _save(name: str, obj) -> None:
    _ensure(BENCH)
    with open(os.path.join(BENCH, name), "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------- experiments


def _analyze_sample(item: dict) -> dict:
    path = os.path.join(SAMPLES, item["file"])
    t0 = time.perf_counter()
    try:
        tr = cached_traces(path)
        res = vitals.analyze_traces(tr)
    except Exception as e:
        return {**item, "error": f"{type(e).__name__}: {e}"}
    return {**item, "result": res, "seconds": round(time.perf_counter() - t0, 2)}


def source_identity(item: dict) -> str:
    """Clips cut from the same source video or showing the same Celeb-DF/DF40 target share an identity."""
    f = os.path.basename(item["file"])
    stem = f.split("__", 1)[1] if "__" in f else f
    cat = item["category"]
    if cat in ("celebdf_real", "df40_inswap", "df40_simswap", "df40_wav2lip", "df40_sadtalker"):
        return "celebdf_" + stem.split("_")[0]
    if cat.startswith("ffpp") or cat in ("uadfv", "df40_deepfacelab"):
        return cat.split("_")[0] + "_" + stem.split("_")[0].split(".")[0]
    if cat in ("dfd", "dfd_actors"):
        return "dfd_" + stem.split("_")[0]
    if cat.startswith("commons") or cat == "th1kh":
        return cat + "_" + stem[:12]
    return cat + "_" + stem


def cmd_samples(args) -> None:
    with open(os.path.join(SAMPLES, "manifest.json")) as f:
        manifest = json.load(f)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        rows = list(ex.map(_analyze_sample, manifest, chunksize=1))
    _save("samples.json", rows)
    flat = []
    for r in rows:
        if "error" in r:
            print("ERROR", r["file"], r["error"])
            continue
        x = r["result"]
        flat.append({
            "file": r["file"], "label": r["label"], "group": r["group"], "category": r["category"], "id": source_identity(r),
            "pulse": x["pulse"]["status"], "snr": x["pulse"]["snr_db"], "dom": x["pulse"]["dominance_db"], "bpm": x["pulse"]["bpm"],
            "conf": x["pulse"]["confidence"],
            "blink": x["blink"]["status"], "blink_rate": x["blink"]["rate_per_min"], "blinks": x["blink"]["count"],
            "motion": x["motion"]["status"], "mouth": x["motion"].get("mouth_pct_iod"), "brows": x["motion"].get("brows_pct_iod"),
            "lids": x["motion"].get("eyelids_pct_iod"), "mo_fast": x["motion"].get("mouth_open_fast_pct_iod"), "life": x["life"]["status"],
            "dur": x["quality"]["duration_s"], "face_px": x["quality"]["face_width_px"], "bpp": x["quality"]["bits_per_pixel"],
        })
    _save("samples_flat.json", flat)
    cats = sorted({(f["label"], f["group"], f["category"]) for f in flat})
    table = []
    for label, group, cat in cats:
        g = [f for f in flat if f["category"] == cat and f["label"] == label]
        num = lambda k: [f[k] for f in g if f[k] is not None]
        table.append({
            "label": label, "category": cat, "n": len(g),
            "pulse found/not/unk": "/".join(str(sum(f["pulse"] == s for f in g)) for s in ("found", "not_found", "cannot_tell")),
            "snr dB med": float(np.median(num("snr"))) if num("snr") else None,
            "peak dB med": float(np.median(num("dom"))) if num("dom") else None,
            "blink found/not/unk": "/".join(str(sum(f["blink"] == s for f in g)) for s in ("found", "not_found", "cannot_tell")),
            "blinks/min med": float(np.median(num("blink_rate"))) if num("blink_rate") else None,
            "mouth open 1-6Hz med": float(np.median(num("mo_fast"))) if num("mo_fast") else None,
            "brows %iod med": float(np.median(num("brows"))) if num("brows") else None,
            "motion": "/".join(f"{s[:3]}{sum(f['motion'] == s for f in g)}" for s in ("articulating", "some_motion", "frozen", "jitter", "cannot_tell") if any(f["motion"] == s for f in g)),
            "life found/none/inc": "/".join(str(sum(f["life"] == s for f in g)) for s in ("signs_found", "none_found", "inconclusive")),
        })
    print(_table(table, list(table[0].keys())))
    print()
    sep = []
    for name, key, sign in (("pulse snr", "snr", 1), ("pulse peak dominance", "dom", 1), ("pulse confidence", "conf", 1),
                            ("blink rate", "blink_rate", 1), ("mouth opening 1-6 Hz", "mo_fast", 1), ("mouth motion", "mouth", 1),
                            ("brow motion", "brows", 1), ("eyelid motion", "lids", 1)):
        for scope in ("all fakes", "swap", "generated"):
            real = [f for f in flat if f["label"] == "real" and f[key] is not None]
            fake = [f for f in flat if f["label"] == "fake" and f[key] is not None and (scope == "all fakes" or f["group"] == scope)]
            a = auc_bootstrap([sign * f[key] for f in real], [sign * f[key] for f in fake], [f["id"] for f in real], [f["id"] for f in fake])
            sep.append({"score (higher = real)": name, "fakes": scope, "n real": len(real), "n fake": len(fake), "AUC": a[0], "lo95": a[1], "hi95": a[2]})
    _save("samples_separation.json", sep)
    for r in sep:
        r.update(AUC=f"{r['AUC']:.3f}", lo95=f"{r['lo95']:.3f}", hi95=f"{r['hi95']:.3f}")
    print(_table(sep, list(sep[0].keys())))


def _mcd_reference(stem: str, n_frames: int):
    """Per-frame reference PPG and frame times for an MCD-rPPG clip (row i of ppg_sync pairs with frame i)."""
    from datetime import datetime
    base = os.path.join(WORK, "gt", "mcd")
    ppg = np.array([float(l.split()[0]) for l in open(os.path.join(base, "ppg_sync", stem + ".txt")) if l.strip()])
    times = []
    for l in open(os.path.join(base, "meta", stem + ".txt")):
        p = l.split()
        if len(p) >= 3:
            times.append(datetime.strptime(p[1] + " " + p[2], "%Y-%m-%d %H:%M:%S.%f").timestamp())
    n = min(n_frames, len(ppg), len(times))
    tt = np.array(times[:n])
    return ppg[:n], tt - tt[0]


def reference_bpm(ppg: np.ndarray, t: np.ndarray) -> dict:
    tu = np.arange(t[0], t[-1], 1 / vitals.FS)
    return vitals.spectral_peak(np.interp(tu, t, ppg), vitals.FS)


def cmd_gt(args) -> None:
    base = os.path.join(WORK, "gt", "mcd", "video")
    warm(_mcd_clips(99), args.jobs, args.max_seconds)
    rows = []
    for f in sorted(os.listdir(base)):
        if not f.endswith(".avi"):
            continue
        stem = f[:-4]
        tr = cached_traces(os.path.join(base, f), max_seconds=args.max_seconds)
        ppg, tt = _mcd_reference(stem, len(tr.t))
        n = len(ppg)
        tr = vitals.Traces(tt, tr.ok[:n], tr.lm[:n], tr.blend[:n], tr.pose[:n], tr.rgb[:n], tr.px[:n], tr.neck_skin[:n], tr.bg_frac[:n],
                           tr.blend_names, tr.meta)
        for win in args.windows:
            for s in np.arange(0, tt[-1] - win + 1e-6, win):
                m = (tt >= s) & (tt < s + win)
                ref = reference_bpm(ppg[m], tt[m])
                if ref["bpm"] is None or ref["snr_db"] < 3:
                    continue
                sub = slice_traces(tr, s, s + win)
                row = {"clip": stem, "window_s": win, "start": float(s), "ref_bpm": ref["bpm"]}
                for method in ("pos", "chrom"):
                    p = vitals.estimate_pulse(sub, method=method)
                    row[method] = {k: p.get(k) for k in ("status", "bpm", "snr_db", "confidence")}
                    row[method]["green_bpm"] = p.get("methods", {}).get("green", {}).get("bpm")
                    row[method]["bg_snr"] = p.get("control", {}).get("snr_db")
                rows.append(row)
    vl = os.path.join(WORK, "gt", "vitallens", "sample_video_1.mp4")
    if os.path.isfile(vl):
        import csv
        tr = cached_traces(vl)
        ppg = np.array([float(r["ppg"]) for r in csv.DictReader(open(vl.replace("video_1.mp4", "vitals_1.csv")))])
        n = min(len(ppg), len(tr.t))
        ref = reference_bpm(ppg[:n], tr.t[:n])
        row = {"clip": "vitallens_sample_1", "window_s": round(float(tr.t[-1]), 1), "start": 0.0, "ref_bpm": ref["bpm"]}
        for method in ("pos", "chrom"):
            p = vitals.estimate_pulse(tr, method=method)
            row[method] = {k: p.get(k) for k in ("status", "bpm", "snr_db", "confidence")}
        rows.append(row)
    _save("gt.json", rows)
    summ = []
    for win in sorted({r["window_s"] for r in rows}):
        g = [r for r in rows if r["window_s"] == win]
        for method in ("pos", "chrom"):
            err = np.array([abs(r[method]["bpm"] - r["ref_bpm"]) if r[method]["bpm"] is not None else np.nan for r in g])
            st = [r[method]["status"] for r in g]
            found = np.array([s == "found" for s in st])
            summ.append({
                "window s": win, "method": method, "windows": len(g), "MAE bpm": float(np.nanmean(err)), "median err": float(np.nanmedian(err)),
                "within 3 bpm %": float(np.nanmean(err <= 3) * 100), "found %": float(found.mean() * 100),
                "found & within 3 %": float((found & (err <= 3)).mean() * 100), "found but wrong %": float((found & ~(err <= 3)).mean() * 100),
                "not_found %": float(np.mean([s == "not_found" for s in st]) * 100),
            })
    _save("gt_summary.json", summ)
    print(_table(summ, list(summ[0].keys())))


def _carriers() -> dict:
    s = lambda f: os.path.join(SAMPLES, "real", f)
    return {
        "th1kh_a": s("th1kh__3y6Vjr45I34_0004_S288_E1254_L568_T0_R1464_B896.mp4"),
        "th1kh_b": s("th1kh__EGGsK7po68c_0007_S1_E1024_L786_T50_R1598_B862.mp4"),
        "th1kh_c": s("th1kh__5crEV5DbRyc_0009_S209_E1152_L1058_T102_R1712_B756.mp4"),
        "th1kh_d": s("th1kh__85UEFVcmIjI_0014_S628_E1162_L558_T134_R1294_B870.mp4"),
        "th1kh_e": s("th1kh__A2800grpOzU_0002_S813_E1407_L227_T7_R1139_B919.mp4"),
        "ffpp_750": s("ffpp_youtube__750.mp4"),
        "selfie_b": s("commons_selfie__VOA_OurVoices_Selfie_Videos__Refugees_in__t3.mp4"),
        "selfie_c": s("commons_selfie__Our_Voices_Selfie_Videos__China_in_Afric__t3.mp4"),
    }


def _row(res: dict, which: str = "plain") -> dict:
    p = res["plain"]["pulse"] if which == "plain" else res["corrected"][which]
    spec = res["spec"]
    true = spec.get("pulse_bpm")
    err = abs(p["bpm"] - true) if (true and p.get("bpm") is not None) else None
    return {"status": p["status"], "bpm": p.get("bpm"), "snr": p.get("snr_db"), "err": err, "conf": p.get("confidence"),
            "ok": bool(err is not None and err <= 3), "found_ok": bool(p["status"] == "found" and err is not None and err <= 3),
            "false_found": bool(p["status"] == "found" and (err is None or err > 3))}


def inject_specs() -> list:
    car = _carriers()
    specs = []
    # Carriers are limited to faces the colour-threshold skin mask covers; th1kh_a is not one (mask weight <= 0.01).
    for name in ("th1kh_b", "th1kh_d", "th1kh_e"):
        for still in (True, False):
            for bpm in ((None, 54, 72, 96) if still else (None, 72)):
                for bpp_scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    specs.append({"src": car[name], "carrier": name, "still": still, "seconds": 15, "pulse_bpm": bpm, "pulse_amp": 0.005 if bpm else 0.0,
                                  "bpp": BPP_1080P_16M * bpp_scale, "noise": 1.0, "seed": 1})
    for name in ("th1kh_b", "th1kh_d"):
        for amp in (0.0025, 0.01):
            for bpp_scale in (1.0, 0.25):
                specs.append({"src": car[name], "carrier": name, "still": True, "seconds": 15, "pulse_bpm": 72, "pulse_amp": amp,
                              "bpp": BPP_1080P_16M * bpp_scale, "noise": 1.0, "seed": 1})
    return specs


def cmd_inject(args) -> None:
    """Known pulse injected into still (pulse-free) and live carriers, re-encoded at phone-like bitrates."""
    specs = inject_specs()
    res = run_specs(specs, args.jobs)
    rows = [{**r["spec"], **_row(r)} for r in res]
    _save("inject.json", rows)
    summ = []
    for still in (True, False):
        for amp in sorted({r["pulse_amp"] for r in rows}):
            for bpp in sorted({r["bpp"] for r in rows}, reverse=True):
                g = [r for r in rows if r["still"] == still and r["pulse_amp"] == amp and abs(r["bpp"] - bpp) < 1e-9]
                if not g:
                    continue
                inj = [r for r in g if r["pulse_bpm"]]
                summ.append({
                    "carrier": "still" if still else "live", "amp %": amp * 100, "Mbps@1080p30": bpp * 1920 * 1080 * 30 / 1e6, "clips": len(g),
                    "within 3 bpm": f"{sum(r['ok'] for r in inj)}/{len(inj)}" if inj else "-",
                    "found & right": f"{sum(r['found_ok'] for r in inj)}/{len(inj)}" if inj else "-",
                    "found but wrong": sum(r["false_found"] for r in g),
                    "median snr dB": float(np.median([r["snr"] for r in g if r["snr"] is not None])),
                    "max err bpm": float(max([r["err"] for r in inj if r["err"] is not None], default=float("nan"))),
                })
    _save("inject_summary.json", summ)
    print(_table(summ, list(summ[0].keys())))


def _mcd_clips(k: int) -> list:
    base = os.path.join(WORK, "gt", "mcd", "video")
    return [os.path.join(base, f) for f in sorted(os.listdir(base)) if f.endswith(".avi")][:k]


def flash_specs() -> list:
    car = _carriers()
    specs = []
    for seed in (1, 2):
        sched = make_schedule(20, seed)
        for name in ("th1kh_b", "th1kh_d"):
            for bpm in (None, 54, 72, 96):
                for screen in ((0.0, 0.03, 0.08, 0.2) if seed == 1 else (0.08,)):
                    for motion in (0, 1, 2):
                        specs.append({"src": car[name], "carrier": name, "still": True, "seconds": 15, "pulse_bpm": bpm, "pulse_amp": 0.005,
                                      "screen": screen, "schedule": sched, "motion": motion, "bpp": BPP_1080P_16M, "noise": 1.0, "seed": seed})
    # Real physiology under synthetic flashing: MCD-rPPG clips with their own reference pulse.
    for path in _mcd_clips(6):
        for screen in (0.0, 0.03, 0.08, 0.2):
            for motion in (0, 1, 2):
                specs.append({"src": path, "carrier": "mcd:" + os.path.basename(path)[:-4], "seconds": 20, "start": 5, "screen": screen,
                              "schedule": make_schedule(25, 3), "motion": motion, "bpp": 0.5, "noise": 0.0, "seed": 3})
    return specs


def cmd_flash(args) -> None:
    """Colour-flash + handheld-motion stress, with and without schedule-aware correction."""
    specs = flash_specs()
    res = run_specs(specs, args.jobs)
    rows = []
    for r in res:
        spec = r["spec"]
        true = spec.get("pulse_bpm")
        if spec["carrier"].startswith("mcd:"):
            stem = spec["carrier"][4:]
            ppg, tt = _mcd_reference(stem, 10 ** 9)
            m = (tt >= spec["start"]) & (tt < spec["start"] + spec["seconds"])
            true = reference_bpm(ppg[m], tt[m])["bpm"]
        r["spec"]["pulse_bpm"] = true
        modes = ["plain"] + (list(r["corrected"]) if "corrected" in r else [])
        for mode in modes:
            rows.append({**{k: v for k, v in spec.items() if k != "schedule"}, "true_bpm": true, "correction": "none" if mode == "plain" else mode,
                         **_row(r, mode), "real_pulse": spec["carrier"].startswith("mcd:")})
    _save("flash.json", rows)
    summ = []
    for real in (False, True):
        for screen in (0.0, 0.03, 0.08, 0.2):
            for motion in (0, 1, 2):
                for corr in ("none", "schedule", "schedule, no guard", "schedule-linear", "background", "schedule+background"):
                    g = [r for r in rows if r["real_pulse"] == real and r["screen"] == screen and r["motion"] == motion and r["correction"] == corr]
                    if not g:
                        continue
                    inj = [r for r in g if r["true_bpm"]]
                    none = [r for r in g if not r["true_bpm"]]
                    summ.append({
                        "pulse": "real (MCD)" if real else "injected 0.5%", "screen %": screen * 100, "motion": motion, "correction": corr,
                        "within 3 bpm": f"{sum(r['ok'] for r in inj)}/{len(inj)}", "found & right": f"{sum(r['found_ok'] for r in inj)}/{len(inj)}",
                        "found but wrong": f"{sum(r['false_found'] for r in inj)}/{len(inj)}",
                        "false found, no pulse": f"{sum(r['status'] == 'found' for r in none)}/{len(none)}" if none else "-",
                        "median snr dB": float(np.median([r["snr"] for r in inj if r["snr"] is not None])) if inj else None,
                    })
    _save("flash_summary.json", summ)
    print(_table(summ, list(summ[0].keys())))
    total = []
    for real in (False, True):
        for corr in ("none", "schedule", "schedule, no guard", "schedule-linear", "background", "schedule+background"):
            g = [r for r in rows if r["real_pulse"] == real and r["screen"] > 0 and r["correction"] == corr]
            inj = [r for r in g if r["true_bpm"]]
            none = [r for r in g if not r["true_bpm"]]
            total.append({"pulse": "real (MCD)" if real else "injected 0.5%", "correction": corr, "clips with pulse": len(inj),
                          "within 3 bpm": sum(r["ok"] for r in inj), "found & right": sum(r["found_ok"] for r in inj),
                          "found but wrong": sum(r["false_found"] for r in inj),
                          "false found, no pulse": f"{sum(r['status'] == 'found' for r in none)}/{len(none)}" if none else "-"})
    _save("flash_total.json", total)
    print()
    print(_table(total, list(total[0].keys())))


def limits_specs():
    specs, tags = [], []
    for path in _mcd_clips(4):
        for scale in (1.0, 0.75, 0.5, 0.35, 0.25, 0.18):
            specs.append({"src": path, "seconds": 20, "start": 5, "scale": scale, "bpp": 0.5, "noise": 0.0, "seed": 0})
            tags.append(("size", scale))
        for bpp in (0.26, 0.13, 0.065, 0.032, 0.016):
            specs.append({"src": path, "seconds": 20, "start": 5, "bpp": bpp, "noise": 0.0, "seed": 0})
            tags.append(("bitrate", bpp))
        for b in (0.5, 0.25, 0.12, 0.06):
            specs.append({"src": path, "seconds": 20, "start": 5, "brightness": b, "bpp": 0.26, "noise": 1.5, "seed": 0})
            tags.append(("brightness", b))
        for mo in (1, 2, 3):
            specs.append({"src": path, "seconds": 20, "start": 5, "motion": mo, "bpp": 0.26, "noise": 0.0, "seed": 0})
            tags.append(("motion", mo))
    car = _carriers()
    for name in ("th1kh_b", "th1kh_d"):
        for scale in (1.0, 0.5, 0.25, 0.15, 0.1):
            specs.append({"src": car[name], "carrier": name, "still": True, "seconds": 15, "pulse_bpm": 72, "pulse_amp": 0.005, "scale": scale,
                          "bpp": BPP_1080P_16M, "noise": 1.0, "seed": 4})
            tags.append(("injected size", scale))
    # Mirror mode: a small face inside a 4K portrait HEVC frame at the bitrate the phone records.
    face = float(np.median(np.linalg.norm(cached_traces(car["th1kh_b"]).lm[:, vitals._R_SIDE, :2] - cached_traces(car["th1kh_b"]).lm[:, vitals._L_SIDE, :2], axis=1)))
    for target in (300, 200, 150):
        for mo in (0, 1):
            specs.append({"src": car["th1kh_b"], "carrier": "th1kh_b", "still": True, "seconds": 15, "pulse_bpm": 72, "pulse_amp": 0.005,
                          "scale": round(target / face, 4), "canvas": [2160, 3840], "motion": mo, "bpp": 24e6 / (3840 * 2160 * 30),
                          "codec": "hevc_videotoolbox", "noise": 1.0, "seed": 4})
            tags.append(("injected 4K", (target, mo)))
    return specs, tags


def cmd_limits(args) -> None:
    """Clip length (from cached MCD traces), face size, bitrate and darkness (re-rendered MCD clips with real pulse)."""
    out = {}
    base = os.path.join(WORK, "gt", "mcd", "video")
    warm(_mcd_clips(99), args.jobs, args.max_seconds)
    rows = []
    for f in sorted(os.listdir(base)):
        if not f.endswith(".avi"):
            continue
        tr = cached_traces(os.path.join(base, f), max_seconds=args.max_seconds)
        ppg, tt = _mcd_reference(f[:-4], len(tr.t))
        n = len(ppg)
        tr = vitals.Traces(tt, tr.ok[:n], tr.lm[:n], tr.blend[:n], tr.pose[:n], tr.rgb[:n], tr.px[:n], tr.neck_skin[:n], tr.bg_frac[:n],
                           tr.blend_names, tr.meta)
        for win in (5, 8, 10, 12, 15, 20, 30):
            for s in np.arange(0, min(tt[-1], 150) - 30, 15):
                # Short windows are scored against the 15 s of reference they sit in; long ones against their own span.
                mref = (tt >= s) & (tt < s + max(win, 15))
                ref = reference_bpm(ppg[mref], tt[mref])
                if ref["bpm"] is None or ref["snr_db"] < 3:
                    continue
                p = vitals.estimate_pulse(slice_traces(tr, s, s + win))
                err = abs(p["bpm"] - ref["bpm"]) if p.get("bpm") is not None else np.nan
                rows.append({"win": win, "err": float(err), "status": p["status"], "snr": p.get("snr_db")})
    summ = []
    for win in sorted({r["win"] for r in rows}):
        g = [r for r in rows if r["win"] == win]
        e = np.array([r["err"] for r in g])
        f_ = np.array([r["status"] == "found" for r in g])
        summ.append({"length s": win, "windows": len(g), "within 3 bpm %": float(np.mean(e <= 3) * 100), "within 6 bpm %": float(np.mean(e <= 6) * 100),
                     "found %": float(f_.mean() * 100), "found but wrong %": float((f_ & ~(e <= 3)).mean() * 100),
                     "median snr dB": float(np.nanmedian([r["snr"] for r in g if r["snr"] is not None]))})
    out["length"] = summ
    print(_table(summ, list(summ[0].keys())))

    clips = _mcd_clips(4)
    specs, tags = limits_specs()
    res = run_specs(specs, args.jobs)
    refs = {}
    for path in clips:
        ppg, tt = _mcd_reference(os.path.basename(path)[:-4], 10 ** 9)
        m = (tt >= 5) & (tt < 25)
        refs[path] = reference_bpm(ppg[m], tt[m])["bpm"]
    for kind in ("size", "bitrate", "brightness", "motion"):
        summ = []
        for val in sorted({v for k, v in tags if k == kind}, reverse=True):
            g = [r for r, (k, v) in zip(res, tags) if k == kind and v == val]
            p = [r["plain"]["pulse"] for r in g]
            q = [r["plain"]["quality"] for r in g]
            e = np.array([abs(x["bpm"] - refs[r["spec"]["src"]]) if x.get("bpm") is not None else np.nan for x, r in zip(p, g)])
            f_ = np.array([x["status"] == "found" for x in p])
            summ.append({kind: val, "clips": len(g), "face px": float(np.median([x["face_width_px"] for x in q])),
                         "skin luma": float(np.median([x["skin_luma"] or 0 for x in q])),
                         "bits/px": float(np.median([x["bits_per_pixel"] or 0 for x in q])),
                         "head iod/s": float(np.median([x["head_speed_iod_per_s"] or 0 for x in q])),
                         "within 3 bpm %": float(np.mean(e <= 3) * 100), "found %": float(f_.mean() * 100),
                         "found but wrong %": float((f_ & ~(e <= 3)).mean() * 100),
                         "cannot_tell %": float(np.mean([x["status"] == "cannot_tell" for x in p]) * 100),
                         "median snr dB": float(np.nanmedian([x["snr_db"] for x in p if x.get("snr_db") is not None] or [np.nan])),
                         "blinks": int(sum(r["plain"]["blink"]["count"] or 0 for r in g))})
        out[kind] = summ
        print()
        print(_table(summ, list(summ[0].keys())))
    for kind in ("injected size", "injected 4K"):
        summ = []
        for val in sorted({v for k, v in tags if k == kind}, reverse=True):
            for r in [r for r, (k, v) in zip(res, tags) if k == kind and v == val]:
                p, q = r["plain"]["pulse"], r["plain"]["quality"]
                row = {"carrier": r["spec"]["carrier"], "face px": q["face_width_px"], "bits/px": q["bits_per_pixel"], "true bpm": r["spec"]["pulse_bpm"],
                       "bpm": p.get("bpm"), "snr dB": p.get("snr_db"), "status": p["status"], "reason": p["reasons"][0].split(":")[0]}
                if kind == "injected 4K":
                    row = {"motion": val[1], "frame": f"{r['plain']['video']['width']}x{r['plain']['video']['height']}", **row}
                summ.append(row)
        out[kind] = summ
        print()
        print(_table(summ, list(summ[0].keys())))
    _save("limits.json", out)


def _count_flags(rows: list) -> dict:
    out: dict = {}
    for r in rows:
        for f in r["flags"]:
            out[f] = out.get(f, 0) + 1
    return out


ATTACKS = ("live", "photo", "bent_photo", "replay", "mask", "mask_eyes")


def attack_specs() -> list:
    car = _carriers()
    specs = []
    for name, src in car.items():
        long = name.startswith("th1kh")
        for attack in ATTACKS:
            for seed, start in ((1, 0.0),):
                spec = {"src": src, "carrier": name, "seconds": 15 if long else 10, "start": start, "motion": 1.0 if attack == "live" else 1.5,
                        "bpp": BPP_1080P_16M / 2, "noise": 1.0, "seed": seed}
                if attack != "live":
                    spec["attack"] = attack
                specs.append(spec)
    # Masks on a carrier whose whole skin carries an injected pulse: the neck keeps it, the frozen face cannot.
    for name in ("th1kh_b", "th1kh_c", "th1kh_e"):
        for attack in ("live", "mask", "mask_eyes"):
            spec = {"src": car[name], "carrier": name, "seconds": 15, "motion": 0.5, "bpp": BPP_1080P_16M, "noise": 1.0, "seed": 5,
                    "pulse_bpm": 72, "pulse_amp": 0.01, "tag": "neck"}
            if attack != "live":
                spec["attack"] = attack
            specs.append(spec)
    return specs


def cmd_attacks(args) -> None:
    """Presentation attacks built from real clips, against the same clips passed through the same camera path."""
    specs = attack_specs()
    res = run_specs(specs, args.jobs)
    rows = []
    for r in res:
        x = r["plain"]
        rows.append({"carrier": r["spec"]["carrier"], "attack": r["spec"].get("attack", "live"), "tag": r["spec"].get("tag", ""),
                     "life": x["life"]["status"], "flags": x["life"]["flags"], "pulse": x["pulse"]["status"], "snr": x["pulse"]["snr_db"],
                     "neck_snr": (x["pulse"].get("regions", {}).get("neck") or {}).get("snr_db"),
                     "neck_bpm": (x["pulse"].get("regions", {}).get("neck") or {}).get("bpm"),
                     "blink": x["blink"]["status"], "blinks": x["blink"]["count"], "motion": x["motion"]["status"],
                     "mouth": x["motion"].get("mouth_pct_iod"), "brows": x["motion"].get("brows_pct_iod"), "lids": x["motion"].get("eyelids_pct_iod"),
                     "mo_fast": x["motion"].get("mouth_open_fast_pct_iod"), "neck_found": (x["pulse"].get("regions", {}).get("neck") or {}).get("found"),
                     "noise_mouth": (x["motion"].get("noise_ratio") or {}).get("mouth")})
    _save("attacks.json", rows)
    summ = []
    for attack in ATTACKS:
        g = [r for r in rows if r["attack"] == attack and not r["tag"]]
        med = lambda k: float(np.median([r[k] for r in g if r[k] is not None] or [np.nan]))
        mx = lambda k: float(np.max([r[k] for r in g if r[k] is not None] or [np.nan]))
        summ.append({"attack": attack, "n": len(g),
                     "life found/none/inc": "/".join(str(sum(r["life"] == s for r in g)) for s in ("signs_found", "none_found", "inconclusive")),
                     "blink found": sum(r["blink"] == "found" for r in g), "pulse found": sum(r["pulse"] == "found" for r in g),
                     "motion": "/".join(f"{s[:3]}{sum(r['motion'] == s for r in g)}" for s in ("articulating", "some_motion", "frozen", "jitter", "cannot_tell") if any(r["motion"] == s for r in g)),
                     "flags": ", ".join(f"{k} x{v}" for k, v in sorted(_count_flags(g).items())) or "-",
                     "mouth open 1-6Hz med": med("mo_fast"), "max": mx("mo_fast"), "mouth med": med("mouth"), "mouth max": mx("mouth"),
                     "brows med": med("brows"), "lids med": med("lids")})
    print(_table(summ, list(summ[0].keys())))
    live = [r for r in rows if r["attack"] == "live" and not r["tag"]]
    sep = []
    for attack in ATTACKS[1:]:
        att = [r for r in rows if r["attack"] == attack and not r["tag"]]
        for name, key in (("mouth opening 1-6 Hz", "mo_fast"), ("mouth motion", "mouth"), ("brow motion", "brows"), ("eyelid motion", "lids"),
                          ("blink count", "blinks")):
            a = auc_bootstrap([r[key] or 0 for r in live], [r[key] or 0 for r in att], [r["carrier"] for r in live], [r["carrier"] for r in att])
            sep.append({"attack": attack, "score (higher = live)": name, "AUC": f"{a[0]:.3f}", "lo95": f"{a[1]:.3f}", "hi95": f"{a[2]:.3f}"})
    print()
    print(_table(sep, list(sep[0].keys())))
    neck = [r for r in rows if r["tag"] == "neck"]
    print()
    for r in neck:
        r["flags"] = ", ".join(r["flags"]) or "-"
    print(_table(neck, ["carrier", "attack", "pulse", "snr", "neck_snr", "neck_bpm", "neck_found", "flags", "life"]))
    _save("attacks_summary.json", {"by_attack": summ, "separation": sep, "neck": neck})


PAD_DATA = os.path.join(HERE, "work", "pad", "dl", "data")


def _analyze_pad(item: dict) -> dict:
    path = os.path.join(PAD_DATA, item["file"])
    try:
        res = vitals.analyze_traces(cached_traces(path, 20.0))
    except Exception as e:
        return {**item, "error": f"{type(e).__name__}: {e}"}
    return {**item, "result": res}


def _flat(r: dict) -> dict:
    x = r["result"]
    reg = x["pulse"].get("regions", {})
    return {
        "file": r["file"], "label": r["label"], "category": r.get("category"), "set": r["file"].split("/")[0],
        "pulse": x["pulse"]["status"], "snr": x["pulse"]["snr_db"], "dom": x["pulse"]["dominance_db"], "bpm": x["pulse"]["bpm"],
        "conf": x["pulse"]["confidence"], "mo_fast": x["motion"].get("mouth_open_fast_pct_iod"),
        "neck_snr": (reg.get("neck") or {}).get("snr_db"), "pulse_reason": x["pulse"]["reasons"][0].split(":")[0] if x["pulse"]["reasons"] else "",
        "blink": x["blink"]["status"], "blink_rate": x["blink"]["rate_per_min"], "blinks": x["blink"]["count"],
        "motion": x["motion"]["status"], "mouth": x["motion"].get("mouth_pct_iod"), "brows": x["motion"].get("brows_pct_iod"),
        "lids": x["motion"].get("eyelids_pct_iod"), "jaw": x["motion"].get("jaw_pct_iod"),
        "noise": (x["motion"].get("noise_ratio") or {}).get("mouth"),
        "life": x["life"]["status"], "flags": x["life"]["flags"], "dur": x["quality"]["duration_s"], "face_px": x["quality"]["face_width_px"],
        "bpp": x["quality"]["bits_per_pixel"], "cov": x["quality"]["face_coverage"], "speed": x["quality"]["head_speed_iod_per_s"],
    }


def cmd_pad(args) -> None:
    """Real presentation attacks (the anti-spoofing sets another module downloaded) vs live phone recordings."""
    with open(os.path.join(PAD_DATA, "manifest.json")) as f:
        manifest = [m for m in json.load(f) if os.path.isfile(os.path.join(PAD_DATA, m["file"]))]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        rows = list(ex.map(_analyze_pad, manifest, chunksize=1))
    _save("pad.json", rows)
    for r in rows:
        if "error" in r:
            print("ERROR", r["file"], r["error"])
    flat = [_flat(r) for r in rows if "result" in r]
    _save("pad_flat.json", flat)
    labels = ["live"] + sorted({f["label"] for f in flat} - {"live"})
    table = []
    for label in labels:
        g = [f for f in flat if f["label"] == label]
        num = lambda k: [f[k] for f in g if f[k] is not None]
        med = lambda k: float(np.median(num(k))) if num(k) else None
        table.append({
            "label": label, "n": len(g),
            "life found/none/inc": "/".join(str(sum(f["life"] == s for f in g)) for s in ("signs_found", "none_found", "inconclusive")),
            "pulse found/not/unk": "/".join(str(sum(f["pulse"] == s for f in g)) for s in ("found", "not_found", "cannot_tell")),
            "snr dB med": med("snr"),
            "blink found/not/unk": "/".join(str(sum(f["blink"] == s for f in g)) for s in ("found", "not_found", "cannot_tell")),
            "motion": "/".join(f"{s[:3]}{sum(f['motion'] == s for f in g)}" for s in ("articulating", "some_motion", "frozen", "jitter", "cannot_tell") if any(f["motion"] == s for f in g)),
            "flags": ", ".join(f"{k} x{v}" for k, v in sorted(_count_flags(g).items())) or "-",
            "mouth open 1-6Hz med": med("mo_fast"), "mouth med": med("mouth"), "brows med": med("brows"), "lids med": med("lids"),
            "face px med": med("face_px"), "dur med": med("dur"),
        })
    print(_table(table, list(table[0].keys())))
    live = [f for f in flat if f["label"] == "live"]
    sep = []
    for label in labels[1:] + ["all attacks"]:
        att = [f for f in flat if (f["label"] != "live" if label == "all attacks" else f["label"] == label)]
        for name, key in (("pulse peak dominance", "dom"), ("pulse confidence", "conf"), ("blink count", "blinks"),
                          ("mouth opening 1-6 Hz", "mo_fast"), ("mouth motion", "mouth"), ("brow motion", "brows"), ("eyelid motion", "lids")):
            lp = [f for f in live if f[key] is not None]
            ap_ = [f for f in att if f[key] is not None]
            if len(lp) < 3 or len(ap_) < 3:
                continue
            a = auc_bootstrap([f[key] for f in lp], [f[key] for f in ap_], [os.path.dirname(f["file"]) for f in lp], [os.path.dirname(f["file"]) for f in ap_])
            sep.append({"attack": label, "score (higher = live)": name, "n live": len(lp), "n attack": len(ap_), "AUC": f"{a[0]:.3f}", "lo95": f"{a[1]:.3f}", "hi95": f"{a[2]:.3f}"})
    _save("pad_separation.json", sep)
    print()
    print(_table(sep, list(sep[0].keys())))


def cmd_runtime(args) -> None:
    """Wall time for 15 s clips: 1080p H.264 and 4K portrait HEVC with rotation metadata."""
    src = os.path.join(SAMPLES, "real", "dfd_actors__24__outside_talking_still_laughing.mp4")
    base = render({"src": src, "seconds": 15, "bpp": BPP_1080P_16M, "noise": 0.0, "seed": 0, "keep": True})
    out4k = os.path.join(SYNTH, "runtime_4k_portrait_hevc_rot.mov")
    if not os.path.isfile(out4k):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", base, "-vf", "scale=3840:2160:flags=lanczos,transpose=1", "-c:v", "hevc_videotoolbox",
                        "-b:v", "24M", "-tag:v", "hvc1", "-an", out4k + ".tmp.mov"], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-display_rotation:v:0", "90", "-i", out4k + ".tmp.mov", "-c", "copy", out4k], check=True)
        os.remove(out4k + ".tmp.mov")
    rows = []
    vitals.analyze_video(base, max_seconds=1)
    for name, path in (("1080p30 H.264 16 Mbps", base), ("4K portrait HEVC 24 Mbps, rotation tag", out4k)):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = vitals.analyze_video(path)
            ts.append(time.perf_counter() - t0)
        rows.append({"clip": name, "frame": f"{r['video']['width']}x{r['video']['height']}", "rotation": r["video"]["rotation"], "frames": r["quality"]["frames"],
                     "seconds (best of 3)": float(min(ts)), "seconds (worst)": float(max(ts)), "face px": r["quality"]["face_width_px"],
                     "blinks": r["blink"]["count"], "life": r["life"]["status"], "file": os.path.relpath(path, HERE)})
    _save("runtime.json", rows)
    print(_table(rows, list(rows[0].keys())))


def cmd_prepare(args) -> None:
    """Render and extract every synthetic clip the experiments need, so the experiments themselves only analyse."""
    specs = inject_specs() + flash_specs() + limits_specs()[0] + attack_specs()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, _ in enumerate(ex.map(spec_traces, specs, chunksize=1)):
            if i % 25 == 0:
                print(f"{i}/{len(specs)}", flush=True)
    print("prepared", len(specs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["samples", "gt", "inject", "flash", "limits", "attacks", "pad", "runtime", "prepare"])
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--windows", type=float, nargs="+", default=[15.0, 30.0])
    args = ap.parse_args(argv)
    args.jobs = max(1, min(args.jobs, MAX_JOBS))
    try:
        os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
    except OSError:
        pass
    globals()["cmd_" + args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
