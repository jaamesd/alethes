"""Off-the-shelf deepfake detectors behind one interface, each calibrated on public clips.

    score_video(path, max_frames=32) -> {"detectors": {...}, "combined": {...}, "faces_found": int, "frames_sampled": int}

A detector alone never decides a verdict: see `WORTH`. DETECTORS.md has provenance, licences and how the figures were
made; TRIED-DETECTORS.md every model that was tried and its numbers. The calibration is detectors.json, written by
bench_choose.py.
"""

from __future__ import annotations

import os

# Must be set before huggingface_hub / torch are imported.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import json
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

from shared import device as device_
from shared import films

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_REV = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

# YuNet only finds faces of roughly 10-300 px, so try progressively smaller copies of the frame.
_DETECT_MAX_SIDES = (640, 320, 160)
_BATCH = 8  # at 32 one model took 7 GB
# Above this many frames, seek instead of decoding sequentially.
_SEEK_THRESHOLD = 3000

_HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATION = os.path.join(_HERE, "detectors.json")

_FAKE_LABELS = {"fake", "deepfake", "artificial", "ai", "synthetic", "generated"}
_REAL_LABELS = {"real", "realism", "human", "hum", "authentic"}

# MPS and cv2.dnn are not safe to drive from several threads at once.
_INFER_LOCK = threading.Lock()


def _device() -> torch.device:
    return torch.device(device_.name())


def _shrink(img: np.ndarray, short_side: int, crop: int, resample) -> np.ndarray:
    h, w = img.shape[:2]
    s = short_side / min(h, w)
    size = max(crop, round(w * s)), max(crop, round(h * s))
    return img if size == (w, h) else np.asarray(Image.fromarray(img).resize(size, resample))


def _to_batch(images, short_side, crop, mean, std, resample) -> torch.Tensor:
    """Resize shortest edge, centre-crop, normalise. `images` are RGB uint8 arrays."""
    out = np.empty((len(images), crop, crop, 3), dtype=np.float32)
    for i, img in enumerate(images):
        img = _shrink(img, short_side, crop, resample)
        top, left = (img.shape[0] - crop) // 2, (img.shape[1] - crop) // 2
        out[i] = img[top : top + crop, left : left + crop]
    x = torch.from_numpy(out).permute(0, 3, 1, 2) / 255.0
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


def _quiet_transformers() -> None:
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()


def _from_pretrained_strict(cls, repo: str, revision: str):
    """from_pretrained that refuses a checkpoint whose keys do not match (a random head scores like a weak model)."""
    model, info = cls.from_pretrained(repo, revision=revision, use_safetensors=True, output_loading_info=True)
    bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    if bad:
        raise RuntimeError(f"{repo}: checkpoint does not match architecture: { {k: list(v)[:3] for k, v in bad.items()} }")
    return model


class _Detector:
    name: str
    repo: str
    revision: str
    label: str
    # "face": aligned face crops, "frame": full frames; either way only of frames that show a face
    input = "face"

    def __init__(self):
        self._loaded = False
        self._load_lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return f"{self.repo}@{self.revision[:12]}"

    def ensure_loaded(self, device: torch.device) -> float:
        with self._load_lock:
            if self._loaded:
                return 0.0
            t, own = time.perf_counter(), set(vars(self))
            self._load(device)
            self._made = set(vars(self)) - own
            self._loaded = True
            return time.perf_counter() - t

    def unload(self) -> None:
        with self._load_lock:
            if self._loaded:
                for name in self._made:
                    delattr(self, name)
                self._loaded = False

    def _load(self, device: torch.device) -> None:
        raise NotImplementedError

    def predict(self, images: list[np.ndarray], device: torch.device) -> list[float]:
        raise NotImplementedError


class _GenDClip(_Detector):
    """GenD (WACV 2026): CLIP ViT-L/14 with LayerNorm-only tuning and an L2-normalised linear head.

    Architecture re-declared from the repo's modeling_gend.py (MIT) so no remote code is executed.
    """

    name = "gend_clip_l14"
    label = "GenD"
    repo = "yermandy/GenD_CLIP_L_14"
    revision = "891ce014a0308386c4d7d25b3dcf436a22db5504"

    def _load(self, device):
        from safetensors.torch import load_file
        from transformers import CLIPVisionConfig, CLIPVisionModel

        _quiet_transformers()
        cfg = CLIPVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            patch_size=14,
            image_size=224,
            projection_dim=768,
        )
        encoder = CLIPVisionModel(cfg)
        head = torch.nn.Linear(1024, 2)
        sd = load_file(hf_hub_download(self.repo, "model.safetensors", revision=self.revision))
        # transformers 5 dropped the "vision_model." level from CLIPVisionModel keys; 4.x has it.
        nested = any(k.startswith("vision_model.") for k in encoder.state_dict())
        prefix = "feature_extractor." if nested else "feature_extractor.vision_model."
        enc_sd = {
            k[len(prefix) :]: v for k, v in sd.items() if k.startswith("feature_extractor.vision_model.")
        }
        encoder.load_state_dict(enc_sd, strict=True)
        head.load_state_dict({"weight": sd["model.linear.weight"], "bias": sd["model.linear.bias"]}, strict=True)
        self.encoder = encoder.eval().to(device)
        self.head = head.eval().to(device)

    @torch.inference_mode()
    def predict(self, images, device):
        probs = []
        for i in range(0, len(images), _BATCH):
            x = _to_batch(images[i : i + _BATCH], 224, 224, CLIP_MEAN, CLIP_STD, Image.BICUBIC).to(device)
            feats = self.encoder(pixel_values=x).pooler_output
            logits = self.head(F.normalize(feats, p=2, dim=1))
            # Index 1 is "fake" (app/run.py in the GenD repo).
            probs.append(logits.softmax(dim=-1)[:, 1].float().cpu())
        return torch.cat(probs).tolist()


FRAME = (440, 384)  # Community Forensics' short side and crop


class _CommFor(_Detector):
    """Community Forensics (CVPR 2025): ViT-S/16-384, single fake logit."""

    label = "Community Forensics"
    repo = "OwensLab/commfor-model-384"
    revision = "6076002bf0d9dd37537f965ee2f06f826c333b61"

    def __init__(self, name: str, input: str):
        super().__init__()
        self.name = name
        self.input = input

    def _load(self, device):
        import timm
        from safetensors.torch import load_file

        vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
        sd = load_file(hf_hub_download(self.repo, "model.safetensors", revision=self.revision))
        vit.load_state_dict({k.removeprefix("vit."): v for k, v in sd.items()}, strict=True)
        self.vit = vit.eval().to(device)

    @torch.inference_mode()
    def predict(self, images, device):
        probs = []
        for i in range(0, len(images), _BATCH):
            x = _to_batch(images[i : i + _BATCH], *FRAME, IMAGENET_MEAN, IMAGENET_STD, Image.BILINEAR).to(device)
            probs.append(torch.sigmoid(self.vit(x)[:, 0]).float().cpu())
        return torch.cat(probs).tolist()


def _fake_index(id2label: dict) -> int:
    labels = {int(i): str(l).strip().lower() for i, l in id2label.items()}
    fake = [i for i, l in labels.items() if l in _FAKE_LABELS]
    real = [i for i, l in labels.items() if l in _REAL_LABELS]
    if len(labels) != 2 or len(fake) != 1 or len(real) != 1:
        raise ValueError(f"cannot map labels to real/fake: {labels}")
    return fake[0]


class _HFImageClassifier(_Detector):
    """Any transformers image-classification repo with a two-way real/fake head."""

    def __init__(self, name: str, label: str, repo: str, revision: str, input: str = "face"):
        super().__init__()
        self.name, self.label, self.repo, self.revision, self.input = name, label, repo, revision, input

    def _load(self, device):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        _quiet_transformers()
        self.processor = AutoImageProcessor.from_pretrained(self.repo, revision=self.revision)
        model = _from_pretrained_strict(AutoModelForImageClassification, self.repo, self.revision)
        self.fake_idx = _fake_index(model.config.id2label)
        self.model = model.eval().to(device)

    @torch.inference_mode()
    def predict(self, images, device):
        probs = []
        for i in range(0, len(images), _BATCH):
            pil = [Image.fromarray(im) for im in images[i : i + _BATCH]]
            x = self.processor(images=pil, return_tensors="pt")["pixel_values"].to(device)
            probs.append(self.model(pixel_values=x).logits.softmax(dim=-1)[:, self.fake_idx].float().cpu())
        return torch.cat(probs).tolist()


class _GenDPE(_Detector):
    """GenD on Perception Encoder L/14: the same recipe as _GenDClip on a stronger backbone (timm's EVA class)."""

    name = "gend_pe"
    label = "GenD-PE"
    repo = "yermandy/GenD_PE_L"
    revision = "4fd5a38cf071af2640d314110826ed5cd25cab88"

    def _load(self, device):
        import timm
        from safetensors.torch import load_file

        sd = load_file(hf_hub_download(self.repo, "model.safetensors", revision=self.revision))
        encoder = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False, dynamic_img_size=True)
        encoder.head = torch.nn.Identity()
        encoder.load_state_dict({k.removeprefix("feature_extractor.backbone."): v for k, v in sd.items() if k.startswith("feature_extractor.backbone.")}, strict=True)
        head = torch.nn.Linear(1024, 2)
        head.load_state_dict({"weight": sd["model.linear.weight"], "bias": sd["model.linear.bias"]}, strict=True)
        self.encoder, self.head = encoder.eval().to(device), head.eval().to(device)

    @torch.inference_mode()
    def predict(self, images, device):
        out = []
        for i in range(0, len(images), _BATCH):
            x = _to_batch(images[i : i + _BATCH], 224, 224, (0.5,) * 3, (0.5,) * 3, Image.BICUBIC).to(device)
            z = self.head(F.normalize(self.encoder(x), p=2, dim=1))
            out.append(torch.sigmoid(z[:, 1] - z[:, 0]).float().cpu())
        return torch.cat(out).tolist()


_CANDIDATES: dict[str, _Detector] = {
    d.name: d
    for d in [
        _GenDPE(),
        _CommFor("commfor_frame", "frame"),
        _HFImageClassifier("guard_base_face", "Forensics Guard", "Tamarillo/ai-image-forensics-guard-base", "afe0850bbcf93612f8131bbfa77fdf63182490ac"),
        _HFImageClassifier("swinv2_aidet_face", "SwinV2", "haywoodsloan/ai-image-detector-deploy", "4ae1822603cb1ec980c217cfde1ef1b8e0477a16"),
        _GenDClip(),  # in use before GenD-PE, kept for comparison
    ]
}


def _calibration() -> dict:
    with open(CALIBRATION) as f:
        return json.load(f)


def list_detectors(include_dropped: bool = False) -> list[str]:
    return list(_CANDIDATES) if include_dropped else list(_calibration()["combined"]["detectors"])


class _FaceCropper:
    def __init__(self):
        self._det = None

    def _detector(self):
        if self._det is None:
            path = hf_hub_download(YUNET_REPO, YUNET_FILE, revision=YUNET_REV)
            self._det = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 50)
        return self._det

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """YuNet row [x, y, w, h, 5 x (lx, ly), score] of the largest face, in frame coordinates."""
        h, w = frame_bgr.shape[:2]
        det = self._detector()
        for side in _DETECT_MAX_SIDES:
            s = min(1.0, side / max(h, w))
            small = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
            det.setInputSize((small.shape[1], small.shape[0]))
            _, faces = det.detect(small)
            if faces is not None and len(faces):
                best = max(faces, key=lambda f: f[2] * f[3]).astype(np.float32)
                best[:14] /= s
                return best
            if s == 1.0:
                break
        return None

    def landmarks(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """5-point landmarks (image-left eye first) of the largest face."""
        row = self.detect(frame_bgr)
        return None if row is None else row[4:14].reshape(5, 2)


def align_face(frame_bgr: np.ndarray, landmarks: np.ndarray, scale: float = 1.3) -> np.ndarray:
    """Similarity-align a face to GenD's training template (port of detector.py, yermandy/GenD, MIT)."""
    dst = np.array(
        [[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]],
        dtype=np.float32,
    )
    iu = np.triu_indices(5, k=1)
    src_d = np.linalg.norm(landmarks[:, None] - landmarks[None], axis=-1)[iu]
    dst_d = np.linalg.norm(dst[:, None] - dst[None], axis=-1)[iu]
    size = int(np.round(np.mean(src_d / dst_d) * scale))
    if size < 8:
        raise ValueError("face too small to align")
    margin = size * (scale - 1) / 2.0
    dst = (dst * size + margin) * (size / (size + 2 * margin))
    m = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), dst, method=cv2.LMEDS)[0]
    if m is None:
        raise ValueError("degenerate landmarks")
    return cv2.warpAffine(frame_bgr, m, (size, size), flags=cv2.INTER_LINEAR)


_CROPPER = _FaceCropper()


def largest_face(frame_bgr: np.ndarray) -> dict | None:
    """Largest face in a BGR frame as {"box": (x, y, w, h), "landmarks": 5 x [x, y], "score"}, or None."""
    with _INFER_LOCK:
        row = _CROPPER.detect(frame_bgr)
    if row is None:
        return None
    return {
        "box": tuple(int(round(v)) for v in row[:4]),
        "landmarks": [[round(float(x), 1), round(float(y), 1)] for x, y in row[4:14].reshape(5, 2)],
        "score": float(row[14]),
    }


def sharpness(face: np.ndarray) -> float:
    """Detail left in a face crop at the models' own 224 pixels: logarithm of the variance of its grey middle's Laplacian."""
    interp = cv2.INTER_AREA if len(face) > 224 else cv2.INTER_LINEAR
    grey = cv2.cvtColor(cv2.resize(face, (224, 224), interpolation=interp), cv2.COLOR_RGB2GRAY)[56:190, 50:174]
    return float(np.log(cv2.Laplacian(grey, cv2.CV_64F).var() + 1e-3))


def _is_video_container(path: str) -> bool:
    """MP4/MOV or Matroska/WebM by magic bytes; FFmpeg alone will also "decode" text files and playlists."""
    with open(path, "rb") as f:
        head = f.read(12)
    return head[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip") or head[:4] == b"\x1a\x45\xdf\xa3"


def _sample_frames(path: str, max_frames: int) -> list[np.ndarray]:
    """Evenly spaced BGR frames; rotation metadata is applied by OpenCV."""
    return _sample_placed(path, max_frames)[0]


def _sample_placed(path: str, max_frames: int) -> tuple[list[np.ndarray], list[int], int, float]:
    """(those frames, which picture of the film each one is, how many it was taken to have, its rate)"""
    got = _sample_by_count(path, max_frames, trust_header=True)
    # phone timestamps start at boot time, which makes the reported frame count far too high
    if len(got[0]) < 0.9 * max_frames:
        got = _sample_by_count(path, max_frames, trust_header=False)
    return got


def _sample_by_count(path: str, max_frames: int, trust_header: bool) -> tuple[list[np.ndarray], list[int], int, float]:
    if not os.path.isfile(path) or not _is_video_container(path):
        raise ValueError(f"not an mp4/mov/mkv/webm file: {path}")
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if trust_header else 0
        if total <= 0:
            total = 0
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        if total <= 0:
            raise ValueError(f"no decodable frames: {path}")
        want = sorted(set(np.linspace(0, total - 1, min(max_frames, total)).round().astype(int).tolist()))
        frames, places = [], []
        if trust_header and total > _SEEK_THRESHOLD:
            for idx in want:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
                    places.append(idx)
            return frames, places, total, fps
        pos, wi = 0, 0
        while wi < len(want) and cap.grab():
            if pos == want[wi]:
                ok, frame = cap.retrieve()
                if ok:
                    frames.append(frame)
                    places.append(pos)
                wi += 1
            pos += 1
        return frames, places, total, fps
    finally:
        cap.release()


def preload(names: list[str] | None = None) -> dict[str, float]:
    """Load detectors up front; returns load seconds per detector (or the error string)."""
    device = _device()
    out = {}
    for name in names or list_detectors():
        try:
            out[name] = round(_CANDIDATES[name].ensure_loaded(device), 3)
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    return out


def unload() -> None:
    """Gives the models' memory back; the next video loads them again in a few seconds."""
    with _INFER_LOCK:
        for d in _CANDIDATES.values():
            d.unload()
        gc.collect()
        device_.finish()


# what the figures may be used for; shown with them
WORTH = (
    "A hint, never proof. On public clips of people and sources left out when its weights and limit were set, it marked {caught} of the fakes and {alarms} of the genuine clips; "
    "with light and compression like this app's, {app_caught} of the fakes and {app_alarms} of the genuine clips. So it misses more than half of the fakes, "
    "and slight local changes to a face mostly pass. All these models are public, so a forger can test against them."
)


def _logit(p, most: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.clip(np.log(p / (1 - p)), -most, most)


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def _above(genuine: list[float], score: float) -> float:
    """Share of the genuine public clips that scored lower"""
    return round(float(np.searchsorted(genuine, score) / len(genuine)), 3)


def calibrated(raw: dict[str, list[float]], cal: dict, face_px: float, sharp: float) -> tuple[dict, dict | None]:
    """Turns each detector's own probabilities per frame into calibrated ones, and combines them.

    `fake_prob` is what the score means where genuine and fake are equally common; `limit` is the value that one genuine
    clip in fifty passed, so per_frame / limit above 1 is unusual, not fake. The clip's figure comes from the mean of
    the logits, as measured; it is not the mean of `per_frame`."""
    most, each, z = cal["most"], {}, {}
    for name, p in raw.items():
        z[name] = _logit(p, most)
        c = cal["detectors"].get(name)
        if c is None:
            continue
        a, b = c["scale"]
        mean = float(np.clip(_logit(p, 14.0).mean(), -most, most))
        each[name] = {
            "fake_prob": round(float(_sigmoid(a * mean + b)), 6),
            "limit": round(float(_sigmoid(a * c["limit"] + b)), 6),
            "above_genuine": _above(c["genuine"], mean),
            "per_frame": [round(float(v), 4) for v in _sigmoid(a * z[name] + b)],
        }
    c = cal["combined"]
    if not all(n in raw for n in c["detectors"]):
        return each, None
    first, *w = c["weights"]
    means = [float(np.clip(_logit(raw[n], 14.0).mean(), -most, most)) for n in c["detectors"]]
    score = first + sum(a * m for a, m in zip(w, means))
    frames = first + sum(a * z[n] for a, n in zip(w, c["detectors"]))
    needs = cal["needs"]
    why = "the face is too small" if face_px < needs["face_px"] else "the face is too blurred" if sharp < needs["sharpness"] else None
    above = why is None and score > c["limit"]
    return each, {
        "fake_prob": round(float(_sigmoid(score)), 6),
        "limit": round(float(_sigmoid(c["limit"])), 6),
        "above_limit": bool(above),
        "above_genuine": _above(c["genuine"], score),
        "per_frame": [round(float(v), 4) for v in _sigmoid(frames)],
        "detectors": list(c["detectors"]),
        # the mix marks most genuine small or blurred faces, so nothing may be read into their score
        "judged": why is None,
        "says": f"not judged: {why}" if why else "unusual for a genuine clip" if above else "in the range of genuine clips",
        "worth": WORTH.format(**{k: f"{n} of {of}" for k, (n, of) in c["held_out"].items()}),
    }


def score_video(path: str, max_frames: int = 32, detectors: list[str] | None = None) -> dict:
    names = list(detectors) if detectors is not None else list_detectors()
    unknown = [n for n in names if n not in _CANDIDATES]
    if unknown:
        raise KeyError(f"unknown detectors: {unknown}")
    device = _device()

    t0 = time.perf_counter()
    frames, places, total, fps = _sample_placed(path, max_frames)
    known = films.seconds(path)
    if known is not None and places and places[-1] >= len(known):
        known = None  # times of another decoding
    total = total if known is None else len(known)
    t_decode = time.perf_counter() - t0

    t1 = time.perf_counter()
    inputs: dict[str, list] = {"face": [], "frame": []}
    at, at_s, widths = [], [], []
    wanted = {_CANDIDATES[n].input for n in names}
    with _INFER_LOCK:
        for i, frame in enumerate(frames):
            frames[i] = None  # 32 frames in 4K are 800 MB
            row = _CROPPER.detect(frame)
            if row is None:
                continue
            try:
                face = align_face(frame, row[4:14].reshape(5, 2))
            except ValueError:
                continue
            # frames are sampled evenly, so position in the list is position in the clip
            widths.append(float(row[2]))
            at.append(round(i / max(1, len(frames) - 1), 4))
            at_s.append(round(float(places[i] / fps if known is None else known[places[i]]), 4))
            inputs["face"].append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            if "frame" in wanted:
                inputs["frame"].append(_shrink(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), *FRAME, Image.BILINEAR))
    t_faces = time.perf_counter() - t1

    placed = {"at": at, "at_s": at_s, **({} if known is None else {"clock": "capture"})}
    results, raw = {}, {}
    for name in names:
        det = _CANDIDATES[name]
        entry = {"model": det.model_id, "label": det.label}
        try:
            if not at:
                raise RuntimeError("no face detected in any sampled frame")
            load_s = det.ensure_loaded(device)
            with _INFER_LOCK:
                t = time.perf_counter()
                per_frame = det.predict(inputs[det.input], device)
                device_.finish()
                seconds = time.perf_counter() - t
            if not np.isfinite(per_frame).all():
                raise RuntimeError("the model returned no number")
            raw[name] = [min(1.0, max(0.0, float(p))) for p in per_frame]
            # its own figure, replaced below where there is a calibration for it
            entry.update(fake_prob=round(float(np.mean(raw[name])), 6), per_frame=[round(p, 4) for p in raw[name]], n_frames=len(at), **placed, seconds=round(seconds, 4))
            if load_s:
                entry["load_seconds"] = round(load_s, 3)
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
        results[name] = entry
    face_px = float(np.median(widths)) if at else 0.0
    sharp = float(np.median([sharpness(f) for f in inputs["face"][::4]])) if at else 0.0
    each, combined = calibrated(raw, _calibration(), face_px, sharp)
    for name, c in each.items():
        results[name].update(c)
    if combined:
        combined.update(**placed, n_frames=len(at))

    return {
        "detectors": results,
        "combined": combined,
        "faces_found": len(at),
        "frames_sampled": len(frames),
        "frames_in_film": total,
        "face_size_px": int(np.median([f.shape[0] for f in inputs["face"]])) if at else 0,
        "face_width_px": round(face_px),
        "sharpness": round(sharp, 2),
        "device": device.type,
        "seconds": {
            "decode": round(t_decode, 4),
            "face_detect": round(t_faces, 4),
            "total": round(time.perf_counter() - t0, 4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a video with the Alethes deepfake detectors.")
    ap.add_argument("video")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--detectors", help="comma-separated names (default: kept set)")
    ap.add_argument("--all", action="store_true", help="include the ones in use before")
    args = ap.parse_args(argv)
    names = args.detectors.split(",") if args.detectors else list_detectors(include_dropped=args.all)
    json.dump(score_video(args.video, args.max_frames, names), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
