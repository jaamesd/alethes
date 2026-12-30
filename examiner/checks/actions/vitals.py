"""Signs of life in a selfie video: pulse (remote PPG), blinking, non-rigid face motion.

    analyze_video(path, schedule=None, max_seconds=None) -> dict

Evidence for a human reviewer, not a verdict. See VITALS.md for provenance and measured results.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("GLOG_minloglevel", "2")

import argparse
import atexit
import hashlib
import json
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

VERSION = "vitals-2"

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_REV = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# Processing rate cap; faster recordings are decimated by an integer factor.
TARGET_FPS = 30.0
FS = 30.0
_REDETECT_EVERY = 15
_DETECT_MAX_SIDES = (640, 320, 160)

# Pulse band: 39-180 bpm for the peak, harmonics kept up to 4 Hz for the SNR.
HR_LO, HR_HI, BVP_HI = 0.65, 3.0, 4.0

# Thresholds below were set on the positives, negatives and sweeps described in VITALS.md.
SNR_FOUND_DB = -2.0
DOM_FOUND_DB = 6.0
DOM_ABSENT_DB = 3.0
CONTROL_SNR_DB = 0.0
MIN_PULSE_SECONDS = 10.0
MIN_PULSE_FACE_PX = 70.0
MIN_PULSE_FPS = 12.0
MIN_PULSE_BPP = 0.03
MIN_LUMA = 40.0
MAX_MOTION_IOD_S = 1.5
# With screen light regressed out, a peak weaker than the removed light by this much may be regression residue.
MAX_REMOVED_LIGHT_DB = 6.0
# Peaks this close to the bottom of the band are mostly the tail of slow motion or lighting drift.
MIN_TRUSTED_BPM = 45.0
# Face regions this weak at the neck's pulse frequency count as carrying none of it.
NECK_FACE_ABSENT_DB = 0.0
MIN_BLINK_IOD_PX = 40.0
MIN_BLINK_FPS = 15.0
MIN_BLINK_SECONDS = 5.0
# A blink is only counted with the head near frontal and not mid-turn: a tilting photo mimics eyelid closure.
BLINK_MAX_YAW, BLINK_MAX_PITCH, BLINK_MAX_TURN = 35.0, 25.0, 10.0
MIN_NONE_SECONDS = 10.0
MIN_SEGMENT_SECONDS = 1.0
MIN_COVERAGE = 0.8
# Mouth opening in the 1-6 Hz band, % of inter-ocular distance: above = speech-like articulation.
ARTICULATION_PCT = 2.0
FROZEN_MOUTH_OPEN_PCT = 0.5
FROZEN_MOUTH_PCT = 1.0
FROZEN_BROW_PCT = 0.7
JITTER_RATIO = 0.5
MIN_MOTION_SECONDS = 3.0
MIN_MOTION_FACE_PX = 60.0

REGIONS = ("forehead", "cheek_l", "cheek_r", "neck", "background")
FACE_REGIONS = ("forehead", "cheek_l", "cheek_r")

# MediaPipe face-mesh indices.
_POLY = {
    "forehead": [104, 67, 109, 10, 338, 297, 333, 299, 337, 151, 108, 69],
    "cheek_l": [117, 118, 101, 36, 205, 187, 123],
    "cheek_r": [346, 347, 330, 266, 425, 411, 352],
}
_L_SIDE, _R_SIDE, _TOP, _CHIN = 234, 454, 10, 152
_EYE_OUT_L, _EYE_OUT_R = 33, 263
_EAR_L = (33, 160, 158, 133, 153, 144)
_EAR_R = (362, 385, 387, 263, 373, 380)
# Landmarks that barely move with expression; the rigid fit uses only these.
_ANCHOR = [6, 168, 197, 195, 5, 4, 33, 133, 362, 263, 127, 356, 10, 151, 9, 234, 454, 93, 323]
_GROUPS = {
    "mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
              78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
    "brows": [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 46, 53, 52, 65, 55, 285, 295, 282, 283, 276],
    "eyelids": [159, 158, 160, 161, 145, 153, 144, 386, 385, 387, 388, 374, 380, 373],
    "jaw": [152, 148, 176, 377, 400, 175, 199],
}
_MOUTH_SHAPES = ("jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthSmileLeft", "mouthSmileRight",
                 "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
                 "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight")
_BROW_SHAPES = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")

# MediaPipe and cv2.dnn objects are not safe to share between threads.
_LOCK = threading.Lock()
_MODELS: dict = {}


def _cache_dir() -> str:
    d = os.environ.get("ALETHES_VITALS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "boreal-vitals")
    os.makedirs(d, exist_ok=True)
    return d


def _landmarker_path() -> str:
    path = os.environ.get("ALETHES_FACE_LANDMARKER") or os.path.join(_cache_dir(), "face_landmarker.task")
    if not os.path.isfile(path):
        tmp = path + ".part"
        with urllib.request.urlopen(LANDMARKER_URL, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != LANDMARKER_SHA256:
        raise RuntimeError(f"face_landmarker.task sha256 mismatch: {digest}")
    return path


def _models():
    if not _MODELS:
        import mediapipe as mp
        from huggingface_hub import hf_hub_download
        from mediapipe.tasks.python import BaseOptions, vision

        yunet = cv2.FaceDetectorYN.create(hf_hub_download(YUNET_REPO, YUNET_FILE, revision=YUNET_REV), "", (320, 320), 0.6, 0.3, 50)
        threads = int(os.environ.get("ALETHES_VITALS_THREADS", "0"))
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_landmarker_path(), **({"cpu_num_threads": threads} if threads > 0 else {})),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        lm = vision.FaceLandmarker.create_from_options(opts)
        atexit.register(lm.close)
        _MODELS.update(mp=mp, yunet=yunet, landmarker=lm, names=None)
    return _MODELS


def _detect_face(frame: np.ndarray) -> np.ndarray | None:
    """Largest YuNet face as (x, y, w, h) in frame pixels; YuNet needs faces of roughly 10-300 px."""
    det = _models()["yunet"]
    h, w = frame.shape[:2]
    for side in _DETECT_MAX_SIDES:
        s = min(1.0, side / max(h, w))
        small = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        if faces is not None and len(faces):
            return max(faces, key=lambda f: f[2] * f[3])[:4].astype(np.float64) / s
        if s == 1.0:
            break
    return None


def _crop_square(frame: np.ndarray, cx: float, cy: float, side: float):
    """Square crop around the face from full-resolution pixels, zero-padded at the frame edge."""
    h, w = frame.shape[:2]
    n = max(16, int(round(side)))
    x0, y0 = int(round(cx - n / 2)), int(round(cy - n / 2))
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + n, w), min(y0 + n, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return None, x0, y0, n
    patch = frame[sy0:sy1, sx0:sx1]
    if patch.shape[0] != n or patch.shape[1] != n:
        patch = cv2.copyMakeBorder(patch, sy0 - y0, y0 + n - sy1, sx0 - x0, x0 + n - sx1, cv2.BORDER_CONSTANT)
    out = int(np.clip(n, 256, 448))
    if out != n:
        patch = cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA if out < n else cv2.INTER_LINEAR)
    return patch, x0, y0, n


def _pose_angles(m: np.ndarray) -> tuple[float, float, float]:
    r = m[:3, :3] / (np.linalg.norm(m[:3, :3], axis=0, keepdims=True) + 1e-9)
    yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1)))
    roll = np.degrees(np.arctan2(r[1, 0], r[1, 1]))
    return float(yaw), float(pitch), float(roll)


def _region_polys(lm: np.ndarray) -> dict[str, np.ndarray]:
    p = lm[:, :2]
    polys = {k: p[v] for k, v in _POLY.items()}
    fw = np.linalg.norm(p[_R_SIDE] - p[_L_SIDE]) + 1e-6
    fh = np.linalg.norm(p[_CHIN] - p[_TOP]) + 1e-6
    u, v = (p[_R_SIDE] - p[_L_SIDE]) / fw, (p[_CHIN] - p[_TOP]) / fh
    c = p[_CHIN]
    polys["neck"] = np.array([
        c + v * 0.06 * fh - u * 0.20 * fw,
        c + v * 0.06 * fh + u * 0.20 * fw,
        c + v * 0.28 * fh + u * 0.20 * fw,
        c + v * 0.28 * fh - u * 0.20 * fw,
    ])
    return polys


def _region_means(frame: np.ndarray, lm: np.ndarray, want_skin: bool):
    """Mean R,G,B and pixel count for each skin region, taken from source pixels (area-averaged if large)."""
    h, w = frame.shape[:2]
    polys = _region_polys(lm)
    allp = np.concatenate(list(polys.values()))
    x0, y0 = np.floor(allp.min(0)).astype(int) - 2
    x1, y1 = np.ceil(allp.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    rgb = np.full((4, 3), np.nan)
    px = np.zeros(4)
    skin = np.nan
    if x1 - x0 < 4 or y1 - y0 < 4:
        return rgb, px, skin
    fw = float(np.linalg.norm(lm[_R_SIDE, :2] - lm[_L_SIDE, :2]))
    d = max(1, int(fw // 200))
    sub = frame[y0:y1, x0:x1]
    if d > 1:
        sub = cv2.resize(sub, (max(1, (x1 - x0) // d), max(1, (y1 - y0) // d)), interpolation=cv2.INTER_AREA)
    sx, sy = sub.shape[1] / (x1 - x0), sub.shape[0] / (y1 - y0)
    label = np.zeros(sub.shape[:2], np.uint8)
    for i, name in enumerate(REGIONS[:4]):
        pts = (polys[name] - [x0, y0]) * [sx, sy]
        cv2.fillPoly(label, [np.round(pts).astype(np.int32)], i + 1)
    for i in range(4):
        m = label == i + 1
        n = int(m.sum())
        if n:
            rgb[i] = sub[m].mean(0)[::-1]
            px[i] = n / (sx * sy)
    if want_skin and px[3] > 0:
        ycc = cv2.cvtColor(sub, cv2.COLOR_BGR2YCrCb)[label == 4]
        skin = float(np.mean((ycc[:, 1] >= 135) & (ycc[:, 1] <= 180) & (ycc[:, 2] >= 85) & (ycc[:, 2] <= 135)))
    return rgb, px, skin


def _background_mean(frame: np.ndarray, lm: np.ndarray):
    """Mean R,G,B of the frame outside a generous head-and-torso column: the off-face control."""
    h, w = frame.shape[:2]
    s = 96.0 / max(h, w)
    small = cv2.resize(frame, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    p = lm[:, :2] * s
    fw = np.linalg.norm(p[_R_SIDE] - p[_L_SIDE])
    fh = np.linalg.norm(p[_CHIN] - p[_TOP])
    cx = (p[_R_SIDE, 0] + p[_L_SIDE, 0]) / 2
    xa, xb = int(max(0, np.floor(cx - 1.25 * fw))), int(min(small.shape[1], np.ceil(cx + 1.25 * fw)))
    ya = int(max(0, np.floor(p[_TOP, 1] - 0.5 * fh)))
    mask = np.ones(small.shape[:2], bool)
    mask[ya:, xa:xb] = False
    frac = float(mask.mean())
    if frac < 0.08:
        return np.full(3, np.nan), frac
    return small[mask].mean(0)[::-1], frac


@dataclass
class Traces:
    """Everything the analysis needs from one decode pass; rows are processed frames."""

    t: np.ndarray
    ok: np.ndarray
    lm: np.ndarray
    blend: np.ndarray
    pose: np.ndarray
    rgb: np.ndarray
    px: np.ndarray
    neck_skin: np.ndarray
    bg_frac: np.ndarray
    blend_names: list
    meta: dict = field(default_factory=dict)

    def save(self, path: str) -> None:
        np.savez_compressed(path, t=self.t, ok=self.ok, lm=self.lm.astype(np.float32), blend=self.blend.astype(np.float32),
                            pose=self.pose, rgb=self.rgb, px=self.px, neck_skin=self.neck_skin, bg_frac=self.bg_frac,
                            blend_names=np.array(self.blend_names), meta=json.dumps(self.meta))

    @staticmethod
    def load(path: str) -> "Traces":
        z = np.load(path, allow_pickle=False)
        return Traces(z["t"], z["ok"], z["lm"].astype(np.float64), z["blend"].astype(np.float64), z["pose"], z["rgb"], z["px"],
                      z["neck_skin"], z["bg_frac"], [str(s) for s in z["blend_names"]], json.loads(str(z["meta"])))


def face_segments(tr: Traces, max_gap: float = 0.5) -> list:
    """(first, last) frame index of each stretch where the face is tracked without a gap longer than max_gap seconds."""
    idx = np.flatnonzero(tr.ok)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(tr.t[idx]) > max_gap)
    return [(int(idx[a]), int(idx[b])) for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(idx) - 1])]


def slice_frames(tr: Traces, first: int, last: int) -> Traces:
    s = slice(first, last + 1)
    return Traces(tr.t[s], tr.ok[s], tr.lm[s], tr.blend[s], tr.pose[s], tr.rgb[s], tr.px[s], tr.neck_skin[s], tr.bg_frac[s],
                  tr.blend_names, dict(tr.meta))


def _is_video_container(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(12)
    return head[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip") or head[:4] in (b"\x1a\x45\xdf\xa3", b"RIFF")


def extract_traces(path: str, max_seconds: float | None = None) -> Traces:
    """One decode pass: real frame timestamps, landmarks, blendshapes, pose and per-region mean colour."""
    if not os.path.isfile(path) or not _is_video_container(path):
        raise ValueError(f"not an mp4/mov/mkv/webm/avi file: {path}")
    with _LOCK:
        return _extract_locked(path, max_seconds)


def _extract_locked(path: str, max_seconds: float | None) -> Traces:
    t_start = time.perf_counter()
    models = _models()
    mp, landmarker = models["mp"], models["landmarker"]
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    nominal = cap.get(cv2.CAP_PROP_FPS) or 0.0
    step = max(1, int(round(nominal / TARGET_FPS))) if 0 < nominal < 1000 else 1
    ts, oks, lms, blends, poses, rgbs, pxs, skins, bgfs = [], [], [], [], [], [], [], [], []
    names = models["names"]
    box = None
    idx, used, last_t, size = -1, 0, None, (0, 0)
    truncated = False
    try:
        while cap.grab():
            idx += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if idx % step:
                continue
            # Containers without usable timestamps report 0 or go backwards; fall back to the nominal rate.
            if last_t is not None and t <= last_t:
                t = last_t + (step / nominal if nominal > 0 else 1 / TARGET_FPS)
            if max_seconds is not None and ts and t - ts[0] > max_seconds:
                truncated = True
                break
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            last_t = t
            size = (frame.shape[1], frame.shape[0])
            if box is None or used % _REDETECT_EVERY == 0:
                det = _detect_face(frame)
                if det is not None:
                    dcx, dcy = det[0] + det[2] / 2, det[1] + det[3] / 2
                    if box is None or abs(dcx - box[0]) > box[2] / 4 or abs(dcy - box[1]) > box[2] / 4:
                        box = (dcx, dcy, 2.0 * max(det[2], det[3]))
            used += 1
            lm = None
            if box is not None:
                crop, x0, y0, n = _crop_square(frame, *box)
                if crop is not None:
                    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop[:, :, ::-1])))
                    if res.face_landmarks:
                        lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], np.float64) * n
                        lm[:, 0] += x0
                        lm[:, 1] += y0
                        if names is None:
                            names = models["names"] = [c.category_name for c in res.face_blendshapes[0]]
                        blend = np.array([c.score for c in res.face_blendshapes[0]])
                        pose = _pose_angles(np.array(res.facial_transformation_matrixes[0]))
            ts.append(t)
            if lm is None:
                box = None
                oks.append(False)
                lms.append(np.full((478, 3), np.nan))
                blends.append(np.full(52, np.nan))
                poses.append((np.nan,) * 3)
                rgbs.append(np.full((5, 3), np.nan))
                pxs.append(np.zeros(5))
                skins.append(np.nan)
                bgfs.append(np.nan)
                continue
            lo, hi = lm[:, :2].min(0), lm[:, :2].max(0)
            box = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 2.0 * max(hi[0] - lo[0], hi[1] - lo[1]))
            reg, px, skin = _region_means(frame, lm, want_skin=(used % 5 == 1))
            bg, bgf = _background_mean(frame, lm)
            oks.append(True)
            lms.append(lm)
            blends.append(blend)
            poses.append(pose)
            rgbs.append(np.vstack([reg, bg]))
            pxs.append(np.append(px, bgf * size[0] * size[1]))
            skins.append(skin)
            bgfs.append(bgf)
        bitrate = cap.get(cv2.CAP_PROP_BITRATE) or 0.0
        rotation = cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0.0
    finally:
        cap.release()
    if not ts:
        raise ValueError(f"no decodable frames: {path}")
    t_arr = np.array(ts)
    dur = float(t_arr[-1] - t_arr[0]) if len(t_arr) > 1 else 0.0
    # Joined or fragmented recordings can carry a container duration far from the real one, which skews the reported bitrate.
    by_size = os.path.getsize(path) * 8 / 1000.0 / dur if dur > 0 else 0.0
    if by_size > 0 and not truncated and not (by_size / 3 <= bitrate <= by_size * 1.5):
        bitrate = by_size
    meta = {
        "width": size[0], "height": size[1], "rotation": float(rotation), "nominal_fps": float(nominal),
        "decimation": step, "bitrate_kbps": float(bitrate), "extract_seconds": round(time.perf_counter() - t_start, 3),
    }
    return Traces(t_arr, np.array(oks, bool), np.array(lms), np.array(blends), np.array(poses), np.array(rgbs),
                  np.array(pxs), np.array(skins), np.array(bgfs), list(names or []), meta)


# ---------------------------------------------------------------- signal helpers


def _movmean(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k)) | 1
    pad = min(k // 2, len(x) - 1)
    k = 2 * pad + 1
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="reflect")
    c = np.cumsum(np.concatenate([np.zeros_like(xp[:1]), xp]), axis=0)
    return (c[k:] - c[:-k]) / k


def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    n = len(x)
    ramp = np.linspace(0, 1, n).reshape((n,) + (1,) * (x.ndim - 1))
    x = x - (x[:1] + (x[-1:] - x[:1]) * ramp)
    spec = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, n, axis=0)


def _uniform(t: np.ndarray, x: np.ndarray, tu: np.ndarray) -> np.ndarray:
    flat = x.reshape(len(t), -1)
    out = np.stack([np.interp(tu, t, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape((len(tu),) + x.shape[1:])


def pos(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """Plane-orthogonal-to-skin pulse signal (Wang et al. 2017)."""
    n, l = len(rgb), max(8, int(round(win_s * fs)))
    h = np.zeros(n)
    if n < l:
        return h
    w = np.lib.stride_tricks.sliding_window_view(rgb, l, axis=0)
    cn = w / (w.mean(-1, keepdims=True) + 1e-12)
    s1 = cn[:, 1] - cn[:, 2]
    s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    p = s1 + (s1.std(-1, keepdims=True) / (s2.std(-1, keepdims=True) + 1e-12)) * s2
    p = p - p.mean(-1, keepdims=True)
    for i in range(n - l + 1):
        h[i:i + l] += p[i]
    return h


def chrom(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """Chrominance pulse signal (de Haan & Jeanne 2013)."""
    n, l = len(rgb), max(8, int(round(win_s * fs)))
    h = np.zeros(n)
    if n < l:
        return h
    cn = rgb / (_movmean(rgb, l) + 1e-12) - 1
    xs = _bandpass(3 * cn[:, 0] - 2 * cn[:, 1], fs, HR_LO, BVP_HI)
    ys = _bandpass(1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2], fs, HR_LO, BVP_HI)
    win = np.hanning(l)
    for s in range(0, n - l + 1, max(1, l // 2)):
        a, b = xs[s:s + l], ys[s:s + l]
        h[s:s + l] += (a - (a.std() / (b.std() + 1e-12)) * b) * win
    return h


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    return rgb[:, 1] / (_movmean(rgb[:, 1], int(1.6 * fs)) + 1e-12) - 1


_METHODS = {"pos": pos, "chrom": chrom}


def _spectrum(x: np.ndarray, fs: float):
    n = len(x)
    nfft = max(8192, 1 << int(np.ceil(np.log2(max(n, 2) * 8))))
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n), nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / fs), p


def _snr_at(f: np.ndarray, p: np.ndarray, f0: float, seconds: float) -> float:
    """de Haan SNR: power at f0 and 2*f0 over the rest of the 0.65-4 Hz band, in dB."""
    hw = max(0.1, 1.2 / max(seconds, 1e-6))
    band = (f >= HR_LO) & (f <= BVP_HI)
    sig = band & ((np.abs(f - f0) <= hw) | (np.abs(f - 2 * f0) <= hw))
    s, nz = p[sig].sum(), p[band & ~sig].sum()
    return float(10 * np.log10((s + 1e-30) / (nz + 1e-30)))


def _dominance_at(f: np.ndarray, p: np.ndarray, f0: float, seconds: float) -> float:
    """Peak power at f0 over the strongest unrelated peak in the heart-rate band, in dB."""
    hw = max(0.1, 1.2 / max(seconds, 1e-6))
    band = (f >= HR_LO) & (f <= HR_HI)
    near = np.abs(f - f0) <= hw
    other = band & (np.abs(f - f0) > 2.5 * hw) & (np.abs(f - 2 * f0) > 2.5 * hw) & (np.abs(f - f0 / 2) > 2.5 * hw)
    if not (band & near).any() or not other.any():
        return 0.0
    return float(10 * np.log10((p[band & near].max() + 1e-30) / (p[other].max() + 1e-30)))


def spectral_peak(bvp: np.ndarray, fs: float, f0: float | None = None) -> dict:
    """Peak frequency in the heart-rate band with its SNR and dominance; with f0 given, both at that frequency."""
    if len(bvp) < 2 * fs or not np.isfinite(bvp).all() or bvp.std() < 1e-12:
        return {"bpm": None, "snr_db": None, "dominance_db": None}
    f, p = _spectrum(_bandpass(bvp, fs, HR_LO, BVP_HI), fs)
    if f0 is None:
        band = (f >= HR_LO) & (f <= HR_HI)
        f0 = float(f[band][np.argmax(p[band])])
    secs = len(bvp) / fs
    return {"bpm": round(f0 * 60, 1), "snr_db": round(_snr_at(f, p, f0, secs), 2), "dominance_db": round(_dominance_at(f, p, f0, secs), 2)}


# ---------------------------------------------------------------- illumination


def schedule_light(schedule: list, t: np.ndarray, fade_ms: float = 100.0) -> np.ndarray:
    """Linear-light screen colour (N,3) at times t (seconds, video time), with a linear cross-fade into each slot."""
    slots = sorted(schedule, key=lambda s: s["t_ms"])
    st = np.array([s["t_ms"] for s in slots], float) / 1000.0
    col = np.array([s["rgb"] for s in slots], float) / 255.0
    i = np.clip(np.searchsorted(st, t, side="right") - 1, 0, len(st) - 1)
    cur, prev = col[i], col[np.maximum(i - 1, 0)]
    a = np.clip((t - st[i]) / (fade_ms / 1000.0), 0, 1)[:, None] if fade_ms > 0 else np.ones((len(t), 1))
    return (prev + (cur - prev) * a) ** 2.2


def schedule_palette(schedule: list, t: np.ndarray, fade_ms: float = 100.0) -> np.ndarray:
    """Share of each distinct schedule colour on screen at times t, (N,K), cross-fading like schedule_light."""
    slots = sorted(schedule, key=lambda s: s["t_ms"])
    st = np.array([s["t_ms"] for s in slots], float) / 1000.0
    colours = sorted({tuple(int(c) for c in s["rgb"]) for s in slots})
    which = np.array([colours.index(tuple(int(c) for c in s["rgb"])) for s in slots])
    i = np.clip(np.searchsorted(st, t, side="right") - 1, 0, len(st) - 1)
    a = np.clip((t - st[i]) / (fade_ms / 1000.0), 0, 1) if fade_ms > 0 else np.ones(len(t))
    w = np.zeros((len(t), len(colours)))
    rows = np.arange(len(t))
    np.add.at(w, (rows, which[i]), a)
    np.add.at(w, (rows, which[np.maximum(i - 1, 0)]), 1 - a)
    return w


def schedule_torch(schedule: list, t: np.ndarray) -> np.ndarray | None:
    """LED torch level (N,) at times t when the schedule carries "torch_level", else None."""
    slots = sorted(schedule, key=lambda s: s["t_ms"])
    if not all("torch_level" in s for s in slots):
        return None
    st = np.array([s["t_ms"] for s in slots], float) / 1000.0
    lv = np.array([s["torch_level"] for s in slots], float)
    if np.ptp(lv) < 1e-6:
        return None
    return lv[np.clip(np.searchsorted(st, t, side="right") - 1, 0, len(st) - 1)]


def _transition_mask(schedule: list, t: np.ndarray, lag: float, guard: float = 0.15) -> np.ndarray:
    st = np.array(sorted(s["t_ms"] for s in schedule), float) / 1000.0 + lag
    d = np.abs(t[:, None] - (st[None, :] + guard / 3)).min(1)
    return d <= guard


def _highpass(x: np.ndarray, fs: float) -> np.ndarray:
    return x - _movmean(x, int(2.0 * fs))


def _fit_residual(y: np.ndarray, x: np.ndarray, keep: np.ndarray):
    """Least-squares residual of y on x (plus intercept), fitted on `keep` rows only."""
    a = np.column_stack([np.ones(len(x)), x])
    sc = a[keep].std(0)
    sc[0] = 1.0
    sc[sc < 1e-12] = 1.0
    a = a / sc
    g = a[keep].T @ a[keep] + 1e-8 * np.eye(a.shape[1])
    beta = np.linalg.solve(g, a[keep].T @ y[keep])
    res = y - a @ beta
    tot = ((y[keep] - y[keep].mean(0)) ** 2).sum(0)
    r2 = 1 - (res[keep] ** 2).sum(0) / (tot + 1e-30)
    return res, r2


def find_lag(tu: np.ndarray, logrgb: np.ndarray, schedule: list, fs: float) -> tuple[float, float]:
    """Screen-to-camera lag (s) that best explains the skin colour, and the R^2 there."""
    y = _highpass(logrgb, fs)
    keep = np.ones(len(tu), bool)
    best = (0.0, -1.0)
    for lag in np.arange(-0.10, 0.5001, 1 / 120):
        x = _highpass(schedule_light(schedule, tu - lag), fs)
        _, r2 = _fit_residual(y, x, keep)
        if r2.mean() > best[1]:
            best = (float(lag), float(r2.mean()))
    return best


def remove_illumination(tu: np.ndarray, rgb: dict, fs: float, schedule: list | None = None, gain: np.ndarray | None = None,
                        use_background: bool = False, lag: float | None = None, model: str = "palette") -> tuple[dict, dict]:
    """Regress the known screen light (and optionally the background trace) out of each region's colour trace.

    rgb maps region -> (N,3) on the uniform grid tu. Returns corrected traces (multiplicative, mean ~1) and fit info.
    """
    info: dict = {"schedule_used": bool(schedule), "background_used": bool(use_background)}
    cols = []
    keep = np.ones(len(tu), bool)
    face = np.nanmean([rgb[k] for k in FACE_REGIONS if k in rgb], axis=0)
    if schedule:
        if lag is None:
            lag, r2 = find_lag(tu, np.log(face + 1e-6), schedule, fs)
            info["r2_schedule_only"] = round(r2, 4)
        info["lag_ms"] = round(lag * 1000, 1)
        # "palette" fits one free response per distinct colour, so display gamma and colour mixing need no model.
        colours = len({tuple(int(c) for c in sl["rgb"]) for sl in schedule})
        if model == "palette" and (colours > 10 or len(schedule) < 2 * colours):
            # Too few repeats per colour to fit one response each without also fitting the pulse away.
            model = "linear"
        light = schedule_palette(schedule, tu - lag) if model == "palette" else schedule_light(schedule, tu - lag)
        info["model"] = model
        slow = np.empty_like(light)
        acc = light[0].copy()
        k = 1 - np.exp(-1 / (0.3 * fs))
        for i in range(len(light)):
            acc += k * (light[i] - acc)
            slow[i] = acc
        cols += [light[:, 1:], slow[:, 1:]] if model == "palette" else [light, slow, np.gradient(light, axis=0)]
        torch = schedule_torch(schedule, tu - lag)
        if torch is not None:
            cols.append(torch[:, None])
            info["torch_used"] = True
        if gain is not None and np.isfinite(gain).all():
            g = gain / np.median(gain)
            cols.append(light * (g[:, None] - 1))
        keep = ~_transition_mask(schedule, tu, lag)
        if keep.sum() < 0.4 * len(tu):
            keep = np.ones(len(tu), bool)
    bg_ok = use_background and "background" in rgb and np.isfinite(rgb["background"]).all()
    if bg_ok:
        cols.append(np.log(rgb["background"] + 1e-6))
    if not cols:
        return {k: v / (v.mean(0) + 1e-12) for k, v in rgb.items()}, info
    x = _highpass(np.column_stack(cols), fs)
    out, r2s = {}, {}
    for name, v in rgb.items():
        if not np.isfinite(v).all():
            out[name] = v
            continue
        xr = x
        if name == "background" and bg_ok:
            xr = x[:, :-3]
            if xr.shape[1] == 0:
                out[name] = v / v.mean(0)
                continue
        res, r2 = _fit_residual(_highpass(np.log(v + 1e-6), fs), xr, keep)
        # Samples inside a colour transition are not modelled; bridge them from their neighbours.
        if not keep.all():
            idx = np.arange(len(tu))
            res = np.column_stack([np.interp(idx, idx[keep], res[keep, c]) for c in range(3)])
        out[name] = np.exp(res)
        r2s[name] = round(float(r2.mean()), 4)
    info["r2"] = r2s
    return out, info


# ---------------------------------------------------------------- pulse


def _quality(tr: Traces) -> dict:
    ok = tr.ok
    t = tr.t
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    dt = np.diff(t) if len(t) > 1 else np.array([1 / TARGET_FPS])
    fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else 0.0
    q = {
        "duration_s": round(dur, 3), "frames": int(len(t)), "fps": round(fps, 3),
        "variable_frame_rate": bool(len(dt) > 2 and (dt.max() - dt.min()) > 0.25 * np.median(dt)),
        "face_coverage": round(float(ok.mean()), 4) if len(ok) else 0.0,
    }
    segs = face_segments(tr)
    lens = [float(t[b] - t[a]) for a, b in segs]
    q.update(tracked_seconds=round(float(sum(lens)), 3), longest_segment_s=round(max(lens, default=0.0), 3), face_segments=len(segs))
    w, h = tr.meta.get("width", 0), tr.meta.get("height", 0)
    br = tr.meta.get("bitrate_kbps", 0.0)
    q["bits_per_pixel"] = round(br * 1000 / (w * h * fps), 4) if w and h and fps > 0 and br > 0 else None
    if ok.any():
        lm = tr.lm[ok]
        fw = np.linalg.norm(lm[:, _R_SIDE, :2] - lm[:, _L_SIDE, :2], axis=1)
        iod = np.linalg.norm(lm[:, _EYE_OUT_R, :2] - lm[:, _EYE_OUT_L, :2], axis=1)
        c = lm[:, _ANCHOR, :2].mean(1) / np.median(iod)
        tt = t[ok]
        speed = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(tt), 1e-3) if len(tt) > 2 else np.zeros(1)
        face = np.nanmean(tr.rgb[ok][:, :3], axis=1)
        luma = face @ np.array([0.299, 0.587, 0.114])
        q.update(
            face_width_px=round(float(np.median(fw)), 1), iod_px=round(float(np.median(iod)), 1),
            skin_luma=round(float(np.nanmean(luma)), 1),
            head_speed_iod_per_s=round(float(np.sqrt(np.mean(speed ** 2))), 3),
            yaw_abs_p95=round(float(np.nanpercentile(np.abs(tr.pose[ok][:, 0]), 95)), 1),
            pitch_abs_p95=round(float(np.nanpercentile(np.abs(tr.pose[ok][:, 1]), 95)), 1),
        )
    else:
        q.update(face_width_px=0.0, iod_px=0.0, skin_luma=None, head_speed_iod_per_s=None, yaw_abs_p95=None, pitch_abs_p95=None)
    return q


def _window_stability(bvp: np.ndarray, fs: float, bpm: float) -> dict:
    n = len(bvp)
    secs = n / fs
    if secs >= 12:
        w, hop = int(8 * fs), int(2 * fs)
    elif secs >= 8:
        w, hop = int(0.6 * n), int(0.4 * n) - 1
    else:
        return {"windows": 0, "agreeing": 0}
    peaks = [spectral_peak(bvp[s:s + w], fs)["bpm"] for s in range(0, n - w + 1, max(1, hop))]
    peaks = [p for p in peaks if p is not None]
    return {"windows": len(peaks), "agreeing": int(sum(abs(p - bpm) <= 7 for p in peaks))}


def estimate_pulse(tr: Traces, schedule: list | None = None, method: str = "pos", correction: str = "auto",
                   quality: dict | None = None) -> dict:
    """Pulse evidence from region colour traces.

    correction: auto | none | schedule | schedule-linear | background | schedule+background.
    """
    q = quality or _quality(tr)
    out: dict = {"status": "cannot_tell", "reasons": [], "bpm": None, "snr_db": None, "dominance_db": None, "confidence": 0.0, "method": method}
    hard = []
    if q["duration_s"] < MIN_PULSE_SECONDS:
        hard.append(f"too_short: {q['duration_s']:.1f}s of continuous face < {MIN_PULSE_SECONDS:.0f}s")
    if q["fps"] < MIN_PULSE_FPS:
        hard.append(f"frame_rate_too_low: {q['fps']:.1f}")
    if q["face_coverage"] < MIN_COVERAGE:
        hard.append(f"face_not_tracked: coverage {q['face_coverage']:.2f}")
    if q["face_width_px"] < MIN_PULSE_FACE_PX:
        hard.append(f"face_too_small: {q['face_width_px']:.0f}px < {MIN_PULSE_FACE_PX:.0f}px")
    if q["skin_luma"] is not None and q["skin_luma"] < MIN_LUMA:
        hard.append(f"too_dark: skin luma {q['skin_luma']:.0f}")
    ok = tr.ok
    if ok.sum() < 3 * FS or q["duration_s"] < 4:
        out["reasons"] = hard or ["no_usable_face_signal"]
        return out

    t = tr.t[ok]
    tu = np.arange(t[0], t[-1], 1 / FS)
    fs = FS
    regions = {}
    for i, name in enumerate(REGIONS):
        v = tr.rgb[ok][:, i]
        good = np.isfinite(v).all(1)
        if good.mean() >= 0.9 and (name == "background" or np.median(tr.px[ok][:, i]) >= 40):
            regions[name] = _uniform(t[good], v[good], tu)
    face_names = [k for k in FACE_REGIONS if k in regions]
    if not face_names:
        out["reasons"] = hard or ["no_usable_face_signal"]
        return out
    wts = np.array([np.median(tr.px[ok][:, REGIONS.index(k)]) for k in face_names])
    lm = tr.lm[ok]
    iod = np.linalg.norm(lm[:, _EYE_OUT_R, :2] - lm[:, _EYE_OUT_L, :2], axis=1)
    gain = _uniform(t, (iod / np.median(iod)) ** 2, tu)

    mode = correction
    if mode == "auto":
        mode = "schedule" if schedule else "none"
    corrected, illum = remove_illumination(
        tu, regions, fs, schedule=schedule if "schedule" in mode else None, gain=gain, use_background="background" in mode,
        model="linear" if "linear" in mode else "palette")
    illum["mode"] = mode
    face = sum(corrected[k] * w for k, w in zip(face_names, wts)) / wts.sum()

    fn = _METHODS[method]
    bvp = fn(face, fs)
    main = spectral_peak(bvp, fs)
    if main["bpm"] is None:
        out["reasons"] = hard or ["no_usable_face_signal"]
        return out
    f0 = main["bpm"] / 60
    out["methods"] = {m: spectral_peak(f(face, fs), fs) for m, f in _METHODS.items()}
    out["methods"]["green"] = spectral_peak(green(face, fs), fs)

    reg_out, bvps = {}, {}
    for name in REGIONS[:4]:
        if name not in corrected:
            reg_out[name] = {"bpm": None, "snr_db": None, "snr_at_face_bpm_db": None, "pixels": int(np.median(tr.px[ok][:, REGIONS.index(name)]))}
            continue
        b = fn(corrected[name], fs)
        bvps[name] = _bandpass(b, fs, HR_LO, BVP_HI)
        own = spectral_peak(b, fs)
        reg_out[name] = {**own, "snr_at_face_bpm_db": spectral_peak(b, fs, f0)["snr_db"],
                         "pixels": int(np.median(tr.px[ok][:, REGIONS.index(name)]))}
    if "neck" in reg_out:
        sk = tr.neck_skin[np.isfinite(tr.neck_skin)]
        reg_out["neck"]["skin_fraction"] = round(float(np.median(sk)), 3) if len(sk) else None
    out["regions"] = reg_out

    agree = [k for k in face_names if reg_out[k]["bpm"] is not None and abs(reg_out[k]["bpm"] - main["bpm"]) <= 6]
    corrs = [abs(np.corrcoef(bvps[a], bvps[b])[0, 1]) for i, a in enumerate(face_names) for b in face_names[i + 1:]]
    out["agreement"] = {"regions_agreeing": len(agree), "of": len(face_names),
                        "mean_abs_corr": round(float(np.mean(corrs)), 3) if corrs else None}

    control = {"available": "background" in corrected}
    carries = False
    if control["available"]:
        cb = fn(corrected["background"], fs)
        own = spectral_peak(cb, fs)
        at = spectral_peak(cb, fs, f0)["snr_db"]
        fb = _bandpass(bvp, fs, HR_LO, BVP_HI)
        cbb = _bandpass(cb, fs, HR_LO, BVP_HI)
        r = float(abs(np.corrcoef(fb, cbb)[0, 1])) if cbb.std() > 1e-12 else 0.0
        carries = at is not None and at >= CONTROL_SNR_DB and r >= 0.4
        control.update(bpm=own["bpm"], snr_db=own["snr_db"], snr_at_face_bpm_db=at, abs_corr_with_face=round(r, 3),
                       carries_face_peak=bool(carries))
    out["control"] = control

    stab = _window_stability(bvp, fs, main["bpm"])
    out["stability"] = stab

    centre = lm[:, _ANCHOR, :2].mean(1) / np.median(iod)
    msig = np.column_stack([centre, np.log(iod / np.median(iod)), tr.pose[ok]])
    msig = _uniform(t, np.nan_to_num(msig), tu)
    coincident = []
    for j, nm in enumerate(("x", "y", "scale", "yaw", "pitch", "roll")):
        mp_ = spectral_peak(msig[:, j], fs)
        if mp_["bpm"] is not None and abs(mp_["bpm"] - main["bpm"]) <= 5 and mp_["snr_db"] >= 0:
            mb = _bandpass(msig[:, j], fs, HR_LO, BVP_HI)
            if abs(np.corrcoef(mb, _bandpass(bvp, fs, HR_LO, BVP_HI))[0, 1]) >= 0.4:
                coincident.append(nm)
    out["motion"] = {"head_speed_iod_per_s": q["head_speed_iod_per_s"], "peak_coincides_with": coincident}
    light_db = None
    if illum.get("schedule_used") or illum.get("background_used"):
        # If the light regressed out was stronger at the peak frequency than what is left, fit error alone can explain the peak.
        raw = sum(regions[k] / regions[k].mean(0) * w for k, w in zip(face_names, wts)) / wts.sum()
        removed = raw / np.maximum(face, 1e-6)
        fr, pr = _spectrum(_bandpass(fn(removed, fs), fs, HR_LO, BVP_HI), fs)
        fc, pc = _spectrum(_bandpass(bvp, fs, HR_LO, BVP_HI), fs)
        hw = max(0.1, 1.2 * fs / len(bvp))
        near = np.abs(fr - f0) <= hw
        light_db = round(float(10 * np.log10((pr[near].max() + 1e-30) / (pc[near].max() + 1e-30))), 2)
        illum["removed_light_vs_peak_db"] = light_db
    out["illumination"] = illum

    snr, dom = main["snr_db"], main["dominance_db"]
    conf = 1 / (1 + np.exp(-(dom - DOM_FOUND_DB) / 1.5))
    conf *= 0.4 + 0.6 * len(agree) / len(face_names)
    if stab["windows"]:
        conf *= 0.5 + 0.5 * stab["agreeing"] / stab["windows"]
    if snr < SNR_FOUND_DB:
        conf *= 0.5
    if carries:
        conf *= 0.3
    if coincident:
        conf *= 0.5
    out.update(bpm=main["bpm"], snr_db=snr, dominance_db=dom)

    soft = []
    if carries:
        soft.append("background_carries_same_periodicity")
    if coincident:
        soft.append("peak_coincides_with_head_motion: " + ",".join(coincident))
    if main["bpm"] < MIN_TRUSTED_BPM:
        soft.append(f"peak_at_band_edge: {main['bpm']:.0f} bpm")
    if light_db is not None and light_db > MAX_REMOVED_LIGHT_DB:
        soft.append(f"screen_light_dominates: removed illumination is {light_db:.0f} dB above the peak at its frequency")
    if q["head_speed_iod_per_s"] is not None and q["head_speed_iod_per_s"] > MAX_MOTION_IOD_S:
        soft.append(f"too_much_motion: {q['head_speed_iod_per_s']:.2f} iod/s")
    bpp = q.get("bits_per_pixel")
    corroborated = (len(agree) >= min(2, len(face_names)) and (not stab["windows"] or stab["agreeing"] >= 0.75 * stab["windows"]))
    detail = f"snr {snr:.1f} dB, peak {dom:.1f} dB above the next, {len(agree)}/{len(face_names)} regions agree"
    if stab["windows"]:
        detail += f", {stab['agreeing']}/{stab['windows']} sub-windows agree"
    if hard:
        out["status"], out["reasons"] = "cannot_tell", hard + soft
        conf *= 0.3
    elif snr >= SNR_FOUND_DB and dom >= DOM_FOUND_DB and corroborated and not soft:
        out["status"], out["reasons"] = "found", [f"periodic skin colour at {main['bpm']:.0f} bpm: {detail}"]
    elif soft:
        out["status"], out["reasons"] = "cannot_tell", soft
    elif dom < DOM_ABSENT_DB:
        if bpp is not None and bpp < MIN_PULSE_BPP:
            out["status"], out["reasons"] = "cannot_tell", [f"heavy_compression: {bpp:.3f} bits/pixel"]
        else:
            out["status"], out["reasons"] = "not_found", [f"no dominant periodic skin colour: {detail}"]
    else:
        out["status"], out["reasons"] = "cannot_tell", [f"weak_or_uncorroborated_periodicity: {detail}"]
    out["confidence"] = round(float(np.clip(conf, 0, 1)), 3)

    flags = []
    nk = reg_out.get("neck", {})
    if nk.get("bpm") is not None and (nk.get("skin_fraction") or 0) >= 0.5 and not hard and out["status"] != "found":
        nstab = _window_stability(fn(corrected["neck"], fs), fs, nk["bpm"])
        neck_found = (nk["snr_db"] >= SNR_FOUND_DB and nk["dominance_db"] >= DOM_FOUND_DB and nk["bpm"] >= MIN_TRUSTED_BPM
                      and (not nstab["windows"] or nstab["agreeing"] >= 0.75 * nstab["windows"]))
        face_at_neck = [spectral_peak(fn(corrected[k], fs), fs, nk["bpm"] / 60)["snr_db"] for k in face_names]
        reg_out["neck"]["found"] = bool(neck_found)
        reg_out["neck"]["face_snr_at_neck_bpm_db"] = round(float(max(face_at_neck)), 2)
        if neck_found and max(face_at_neck) < NECK_FACE_ABSENT_DB:
            flags.append("neck_pulse_without_face_pulse")
    out["flags"] = flags
    return out


# ---------------------------------------------------------------- blinking


def _ear(lm: np.ndarray, idx) -> np.ndarray:
    p = lm[:, idx, :]
    v = np.linalg.norm(p[:, 1] - p[:, 5], axis=1) + np.linalg.norm(p[:, 2] - p[:, 4], axis=1)
    return v / (2 * np.linalg.norm(p[:, 0] - p[:, 3], axis=1) + 1e-9)


def _rolling_low(x: np.ndarray, t: np.ndarray, half_s: float, pct: float) -> np.ndarray:
    out = np.empty_like(x)
    lo = np.searchsorted(t, t - half_s)
    hi = np.searchsorted(t, t + half_s)
    for i in range(len(x)):
        out[i] = np.percentile(x[lo[i]:max(hi[i], lo[i] + 1)], pct)
    return out


def detect_blinks(tr: Traces, quality: dict | None = None) -> dict:
    """Blink events from the eyeBlink blendshapes, cross-checked against the eye aspect ratio."""
    q = quality or _quality(tr)
    out: dict = {"status": "cannot_tell", "reasons": [], "count": None, "rate_per_min": None, "events": []}
    reasons = []
    if q["iod_px"] < MIN_BLINK_IOD_PX:
        reasons.append(f"eyes_not_resolvable: {q['iod_px']:.0f}px between eye corners < {MIN_BLINK_IOD_PX:.0f}px")
    if q["fps"] < MIN_BLINK_FPS:
        reasons.append(f"frame_rate_too_low: {q['fps']:.1f}")
    if q["tracked_seconds"] < MIN_BLINK_SECONDS:
        reasons.append(f"too_short: face tracked for {q['tracked_seconds']:.1f}s < {MIN_BLINK_SECONDS:.0f}s")
    ok = tr.ok
    if ok.sum() < 10 or "eyeBlinkLeft" not in tr.blend_names:
        out["reasons"] = reasons or ["no_usable_face_signal"]
        return out
    t = tr.t[ok]
    bl = tr.blend[ok][:, tr.blend_names.index("eyeBlinkLeft")]
    br = tr.blend[ok][:, tr.blend_names.index("eyeBlinkRight")]
    b = (bl + br) / 2
    d = b - _rolling_low(b, t, 1.5, 20)
    ear = (_ear(tr.lm[ok], _EAR_L) + _ear(tr.lm[ok], _EAR_R)) / 2
    ear_base = _rolling_low(-ear, t, 1.5, 20) * -1
    each_base = np.minimum(_rolling_low(bl, t, 1.5, 20), _rolling_low(br, t, 1.5, 20))
    pose = tr.pose[ok]
    events, closures, rejected = [], 0, 0
    i, n = 0, len(t)
    while i < n:
        if d[i] > 0.25 and b[i] > 0.35:
            j = i
            while j + 1 < n and d[j + 1] > 0.12 and t[j + 1] - t[j] < 0.25:
                j += 1
            a = i
            while a > 0 and d[a - 1] > 0.12 and t[a] - t[a - 1] < 0.25:
                a -= 1
            k = a + int(np.argmax(d[a:j + 1]))
            peak = float(d[k])
            half = peak / 2
            # Half-height crossing times, interpolated between samples.
            lo_i = k
            while lo_i > 0 and d[lo_i - 1] > half and t[lo_i] - t[lo_i - 1] < 0.25:
                lo_i -= 1
            hi_i = k
            while hi_i + 1 < n and d[hi_i + 1] > half and t[hi_i + 1] - t[hi_i] < 0.25:
                hi_i += 1
            t0 = t[lo_i] if lo_i == 0 else np.interp(half, [d[lo_i - 1], d[lo_i]], [t[lo_i - 1], t[lo_i]])
            t1 = t[hi_i] if hi_i + 1 >= n else np.interp(-half, [-d[hi_i], -d[hi_i + 1]], [t[hi_i], t[hi_i + 1]])
            dur = float(t1 - t0) * 1000
            both = min(bl[k], br[k]) - each_base[k]
            drop = float((ear_base[k] - ear[a:j + 1].min()) / (ear_base[k] + 1e-9))
            near = (t >= t[k] - 0.3) & (t <= t[k] + 0.3)
            turn = float(np.max(np.ptp(pose[near][:, :2], axis=0)))
            if abs(pose[k, 0]) > BLINK_MAX_YAW or abs(pose[k, 1]) > BLINK_MAX_PITCH or turn > BLINK_MAX_TURN:
                rejected += peak >= 0.30 and both >= 0.15
            elif peak >= 0.30 and both >= 0.15:
                if dur <= 600:
                    events.append({"t_s": round(float(t[k]), 3), "duration_ms": round(max(dur, 0.0), 1), "peak": round(float(b[k]), 3),
                                   "ear_drop": round(drop, 3)})
                else:
                    closures += 1
            i = j + 1
        else:
            i += 1
    span = q["tracked_seconds"]
    out.update(
        count=len(events), rate_per_min=round(len(events) * 60 / span, 2) if span > 0 else None, events=events, observed_seconds=span,
        long_closures=closures, rejected_off_pose=int(rejected),
        mean_duration_ms=round(float(np.mean([e["duration_ms"] for e in events])), 1) if events else None,
        ear_confirmed=int(sum(e["ear_drop"] >= 0.2 for e in events)),
        eye_openness_range=round(float(np.percentile(b, 98) - np.percentile(b, 2)), 3),
    )
    if reasons:
        out["status"], out["reasons"] = "cannot_tell", reasons
    elif events:
        out["status"], out["reasons"] = "found", [f"{len(events)} blink(s) in {span:.1f}s"]
    elif rejected:
        out["status"], out["reasons"] = "cannot_tell", [f"eyelid closures seen only while the head was turned or turning ({rejected})"]
    else:
        out["status"], out["reasons"] = "not_found", [f"no blink in {span:.1f}s"]
    return out


# ---------------------------------------------------------------- non-rigid motion


def _similarity_batch(src: np.ndarray, dst: np.ndarray):
    """Per-frame similarity (s, R, t) minimising |s R src + t - dst| over the anchor points (Umeyama)."""
    ms, md = src.mean(1, keepdims=True), dst.mean(0, keepdims=True)
    a, b = src - ms, dst - md
    h = np.einsum("nki,kj->nij", a, b) / src.shape[1]
    u, s, vt = np.linalg.svd(h)
    det = np.sign(np.linalg.det(np.einsum("nij,njk->nik", u, vt)))
    dm = np.ones((len(src), 3))
    dm[:, 2] = det
    r = np.einsum("nij,nj,njk->nik", u, dm, vt)
    var = (a ** 2).sum((1, 2)) / src.shape[1]
    scale = (s * dm).sum(1) / (var + 1e-12)
    return scale, r, ms, md


def _align(lm: np.ndarray, ref: np.ndarray) -> np.ndarray:
    scale, r, ms, md = _similarity_batch(lm[:, _ANCHOR], ref[_ANCHOR])
    return scale[:, None, None] * np.einsum("nki,nij->nkj", lm - ms, r) + md


def nonrigid_motion(tr: Traces, quality: dict | None = None) -> dict:
    """How much mouth, brows and eyelids move once the head's rigid motion is removed, in % of inter-ocular distance."""
    q = quality or _quality(tr)
    out: dict = {"status": "cannot_tell", "reasons": [], "frozen_face": None}
    reasons = []
    if q["face_coverage"] < MIN_COVERAGE:
        reasons.append(f"face_not_tracked: coverage {q['face_coverage']:.2f}")
    if q["duration_s"] < MIN_MOTION_SECONDS:
        reasons.append(f"too_short: {q['duration_s']:.1f}s")
    if q["face_width_px"] < MIN_MOTION_FACE_PX:
        reasons.append(f"face_too_small: {q['face_width_px']:.0f}px")
    ok = tr.ok
    if ok.sum() < 20:
        out["reasons"] = reasons or ["no_usable_face_signal"]
        return out
    t, lm, pose = tr.t[ok], tr.lm[ok], tr.pose[ok]
    ref = lm[int(np.argmin(np.abs(pose[:, 0]) + np.abs(pose[:, 1])))]
    for _ in range(2):
        al = _align(lm, ref)
        ref = np.median(al, axis=0)
    al = _align(lm, ref)
    iod = float(np.linalg.norm(ref[_EYE_OUT_R] - ref[_EYE_OUT_L]))
    res = (al - ref) / iod

    fs = min(FS, max(q["fps"], 1.0))
    tu = np.arange(t[0], t[-1], 1 / fs)
    if len(tu) < 16:
        out["reasons"] = reasons or ["too_short"]
        return out
    sel = sorted({i for g in _GROUPS.values() for i in g})
    e = _uniform(t, res[:, sel].reshape(len(t), -1), tu)
    # Residual that is a function of head pose is model leakage, not expression.
    pz = _uniform(t, np.nan_to_num(pose - np.nanmean(pose, axis=0)), tu)
    pz = pz / (pz.std(0) + 1e-9)
    design = np.column_stack([np.ones(len(tu)), pz, pz ** 2])
    beta, *_ = np.linalg.lstsq(design, e, rcond=None)
    e_pose = e - design @ beta

    hi_expr = min(6.0, 0.4 * fs)
    lo_fast = min(1.0, hi_expr / 2)
    has_hf = fs >= 20
    amp, fast, noise = {}, {}, {}
    for name, idxs in _GROUPS.items():
        cols = np.concatenate([[sel.index(i) * 3 + c for c in range(3)] for i in idxs])
        ex = _bandpass(e_pose[:, cols], fs, 0.25, hi_expr)
        amp[name] = float(np.sqrt(ex.var(0).reshape(-1, 3).sum(1).mean()) * 100)
        fast[name] = float(np.sqrt(_bandpass(e_pose[:, cols], fs, lo_fast, hi_expr).var(0).reshape(-1, 3).sum(1).mean()) * 100)
        if has_hf:
            hf = _bandpass(e_pose[:, cols], fs, 8.0, fs / 2)
            # Equal power per Hz in both bands (ratio 1) is what white landmark noise looks like.
            noise[name] = float((hf.var(0).sum() / (fs / 2 - 8.0)) / (ex.var(0).sum() / (hi_expr - 0.25) + 1e-30))
        else:
            noise[name] = None

    names = tr.blend_names
    bs = tr.blend[ok]

    def activity(shapes):
        cols = [names.index(s) for s in shapes if s in names]
        return float(np.max(bs[:, cols].std(0))) if cols else None

    # Lip-to-lip distance is unaffected by how well the rigid fit removes head pose.
    mo = np.linalg.norm(al[:, 13] - al[:, 14], axis=1) / iod
    mo_fast = float(_bandpass(_uniform(t, mo, tu), fs, lo_fast, hi_expr).std() * 100)
    out.update(
        mouth_open_fast_pct_iod=round(mo_fast, 3),
        mouth_open_range_pct_iod=round(float(np.percentile(mo, 95) - np.percentile(mo, 5)) * 100, 3),
        mouth_pct_iod=round(amp["mouth"], 3), brows_pct_iod=round(amp["brows"], 3), eyelids_pct_iod=round(amp["eyelids"], 3),
        jaw_pct_iod=round(amp["jaw"], 3),
        fast_band_pct_iod={k: round(v, 3) for k, v in fast.items()},
        noise_ratio={k: (round(v, 3) if v is not None else None) for k, v in noise.items()},
        blendshape_activity={"mouth": round(activity(_MOUTH_SHAPES), 4), "brows": round(activity(_BROW_SHAPES), 4)},
    )
    articulating = mo_fast >= ARTICULATION_PCT
    frozen = mo_fast < FROZEN_MOUTH_OPEN_PCT and fast["mouth"] < FROZEN_MOUTH_PCT and fast["brows"] < FROZEN_BROW_PCT
    jitter = bool(has_hf and articulating and noise["mouth"] is not None and noise["mouth"] > JITTER_RATIO)
    out["frozen_face"] = bool(frozen)
    out["articulating"] = bool(articulating and not jitter)
    out["jitter"] = jitter
    if reasons:
        out["status"], out["reasons"] = "cannot_tell", reasons
    elif jitter:
        out["status"], out["reasons"] = "jitter", ["mouth motion has no temporal smoothness (noise-like spectrum)"]
    elif articulating:
        out["status"], out["reasons"] = "articulating", [f"mouth opens and closes at speech rate ({mo_fast:.1f}% of inter-ocular distance)"]
    elif frozen:
        out["status"], out["reasons"] = "frozen", ["mouth and brows do not move relative to the head beyond landmark noise"]
    else:
        out["status"], out["reasons"] = "some_motion", [f"small non-rigid motion (mouth opening {mo_fast:.1f}%), within what a moved photo can show"]
    return out


# ---------------------------------------------------------------- summary


def life_summary(pulse: dict, blink: dict, motion: dict, seconds: float = MIN_NONE_SECONDS) -> dict:
    """Conservative roll-up. A missing pulse alone never yields none_found: compression removes it from live faces too."""
    found, against, unknown, flags = [], [], [], list(pulse.get("flags", []))
    if pulse["status"] == "found":
        found.append(f"pulse: {pulse['reasons'][0]}")
    elif pulse["status"] == "not_found":
        # Not counted against: most phone clips of live people show no measurable pulse either.
        unknown.append(f"pulse: {pulse['reasons'][0]} (uninformative on its own)")
    else:
        unknown.append("pulse: " + "; ".join(pulse["reasons"]))
    if blink["status"] == "found":
        found.append(f"blink: {blink['reasons'][0]}")
    elif blink["status"] == "not_found":
        against.append(f"blink: {blink['reasons'][0]}")
    else:
        unknown.append("blink: " + "; ".join(blink["reasons"]))
    ms = motion["status"]
    if ms == "articulating":
        found.append(f"motion: {motion['reasons'][0]}")
    elif ms in ("frozen", "jitter"):
        against.append(f"motion: {motion['reasons'][0]}")
        flags.append("frozen_face" if ms == "frozen" else "jittering_face")
        if ms == "frozen" and blink["status"] == "found":
            flags.append("eyes_move_face_frozen")
    else:
        unknown.append("motion: " + "; ".join(motion["reasons"]))

    if pulse["status"] == "found":
        status = "signs_found"
    elif ms == "articulating" and blink["status"] == "found":
        status = "signs_found"
    elif ms == "frozen" and blink["status"] == "not_found" and seconds >= MIN_NONE_SECONDS:
        status = "none_found"
    else:
        status = "inconclusive"
    reasons = [f"for: {r}" for r in found] + [f"against: {r}" for r in against] + [f"unknown: {r}" for r in unknown]
    return {"status": status, "reasons": reasons, "flags": flags}


def analyze_traces(tr: Traces, schedule: list | None = None) -> dict:
    """Blinks are counted over every tracked frame; pulse and motion use the longest continuous face segment."""
    # A face seen for under a second is as often a false detection (a reflection, a picture) as the subject.
    keep = np.zeros(len(tr.ok), bool)
    for a, b in face_segments(tr):
        if tr.t[b] - tr.t[a] >= MIN_SEGMENT_SECONDS:
            keep[a:b + 1] = tr.ok[a:b + 1]
    tr = Traces(tr.t, keep, tr.lm, tr.blend, tr.pose, tr.rgb, tr.px, tr.neck_skin, tr.bg_frac, tr.blend_names, tr.meta)
    q = _quality(tr)
    segs = face_segments(tr)
    seg = tr
    if segs:
        first, last = max(segs, key=lambda ab: tr.t[ab[1]] - tr.t[ab[0]])
        seg = slice_frames(tr, first, last)
        q["analysed_segment_s"] = [round(float(tr.t[first] - tr.t[0]), 3), round(float(tr.t[last] - tr.t[0]), 3)]
    qs = _quality(seg) if seg is not tr else q
    pulse = estimate_pulse(seg, schedule, quality=qs)
    blink = detect_blinks(tr, quality=q)
    motion = nonrigid_motion(seg, quality=qs)
    for k in ("head_speed_iod_per_s", "skin_luma", "face_width_px", "iod_px"):
        q[k] = qs[k]
    return {
        "version": VERSION,
        "video": {k: tr.meta.get(k) for k in ("width", "height", "rotation", "nominal_fps", "decimation", "bitrate_kbps")},
        "quality": q,
        "pulse": pulse,
        "blink": blink,
        "motion": motion,
        "life": life_summary(pulse, blink, motion, min(q["longest_segment_s"], q["tracked_seconds"])),
    }


def analyze_video(path: str, schedule: list | None = None, max_seconds: float | None = None) -> dict:
    """Signs-of-life evidence for one video.

    schedule: [{"t_ms": slot start in video time, "rgb": [r, g, b]}, ...] of the screen colours shown while recording;
    an optional "torch_level" (0..1) per slot is regressed out as well.
    """
    t0 = time.perf_counter()
    tr = extract_traces(path, max_seconds)
    t1 = time.perf_counter()
    out = analyze_traces(tr, schedule)
    out["timing"] = {"extract_s": round(t1 - t0, 3), "analyze_s": round(time.perf_counter() - t1, 3)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Signs of life (pulse, blinking, non-rigid motion) in a selfie video.")
    ap.add_argument("video")
    ap.add_argument("--schedule", help="JSON file: [{\"t_ms\": ..., \"rgb\": [r,g,b]}, ...] in video time")
    ap.add_argument("--max-seconds", type=float)
    args = ap.parse_args(argv)
    schedule = None
    if args.schedule:
        with open(args.schedule) as f:
            schedule = json.load(f)
        if isinstance(schedule, dict):
            schedule = schedule.get("slots") or schedule.get("schedule")
    try:
        out = analyze_video(args.video, schedule, args.max_seconds)
    except ValueError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
