"""Adapters for every candidate detector of TRIED-DETECTORS.md, for measuring only; the examiner never imports this.

    .venv-detect/bin/python bench_models.py NAME ...     # work/detect/scores/<NAME>.json

A loader returns `score(clip) -> one number per face frame`, higher meaning more likely fake: the logit where the model
has one. Model code comes from the authors' repositories in work/detect/repos and was read before it was run; weights
load with weights_only=True or as safetensors, and strictly: no missing or unexpected key passes silently."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"  # the machine is shared
os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import gc
import importlib
import importlib.resources
import json
import pathlib
import sys
import time
import types

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import bench_clips as clips
from checks.detector import check as detectors

torch.set_num_threads(2)
cv2.setNumThreads(2)
LAB = clips.LAB
W, REPOS = LAB / "weights", LAB / "repos"
DEV = detectors._device()
CLIP, INET, HALF = (detectors.CLIP_MEAN, detectors.CLIP_STD), (detectors.IMAGENET_MEAN, detectors.IMAGENET_STD), ((0.5,) * 3, (0.5,) * 3)
torch.serialization.add_safe_globals([argparse.Namespace, pathlib.PosixPath, torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.Adam, torch.optim.AdamW,
                                      np.dtype, np._core.multiarray.scalar, *(type(np.dtype(t)) for t in ("f8", "f4", "i8", "i4"))])


if "pkg_resources" not in sys.modules:
    import packaging.version
    # gone from setuptools; CLIP's loader only compares versions with it
    sys.modules["pkg_resources"] = types.ModuleType("pkg_resources")
    sys.modules["pkg_resources"].packaging = packaging
    sys.modules["pkg_resources"].resource_stream = lambda package, name: (importlib.resources.files(package) / name).open("rb")


def read(name, *inside):
    p = W / name
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        s = load_file(str(p))
    else:
        s = torch.load(p, map_location="cpu", weights_only=True)
    for k in inside:
        s = s[k]
    return {k.removeprefix("module."): v for k, v in s.items()}


def under(s, prefix):
    return {k[len(prefix):]: v for k, v in s.items() if k.startswith(prefix)}


def strict(model, state, may_miss=()):
    missing, extra = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids") and not k.startswith(tuple(may_miss))]
    if missing or extra:
        raise RuntimeError(f"missing {len(missing)} {missing[:4]} unexpected {len(extra)} {extra[:4]}")
    return model.eval().to(DEV)


def tensor(images, size, norm, interp=cv2.INTER_LINEAR):
    """Squares to a normalised batch; shrinks by area first so that nothing aliases."""
    out = []
    for im in images:
        if im.shape[0] > size:
            im = np.asarray(Image.fromarray(im).resize((size, size), Image.BICUBIC if interp == cv2.INTER_CUBIC else Image.BILINEAR))
        elif im.shape[0] != size:
            im = cv2.resize(im, (size, size), interpolation=interp)
        out.append(im)
    x = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(norm[0]).view(1, 3, 1, 1)) / torch.tensor(norm[1]).view(1, 3, 1, 1)


def around(clip, wide, high=None, square=True):
    """Upright crops: the face's box times `wide`, cut from `loose`, which spans twice the box's longer side"""
    out = []
    for im, b in zip(clip["loose"], clip["box"]):
        cx, cy, w, h = b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]
        w, h = (max(w, h) * wide,) * 2 if square else (w * wide, h * (high or wide))
        x0, y0, x1, y1 = (int(round(np.clip(v, 0, 512))) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        out.append(im[y0:y1, x0:x1])
    return out


def framewise(forward, images, size, norm, interp=cv2.INTER_LINEAR, batch=8, grad=False):
    """`images(clip)` picks the crops, `forward(x)` gives a score per picture. `grad`: for code that sets requires_grad
    inside its forward, which inference_mode forbids"""
    @(torch.no_grad() if grad else torch.inference_mode())
    def score(clip):
        x = images(clip)
        x = [cv2.resize(i, (size, size), interpolation=cv2.INTER_AREA if min(i.shape[:2]) > size else interp) if i.shape[0] != i.shape[1] else i for i in x]
        return np.concatenate([forward(tensor(x[i:i + batch], size, norm, interp).to(DEV)).float().cpu().numpy().ravel() for i in range(0, len(x), batch)]) if x else np.zeros(0)
    return score


aligned = lambda c: c["aligned"]
native = lambda c: list(c["native"])
two = lambda z, fake=1: z[:, fake] - z[:, 1 - fake]  # logit of a two-way softmax
logit = lambda p: torch.log(p.clamp(1e-6, 1 - 1e-6) / (1 - p.clamp(1e-6, 1 - 1e-6)))


def clip_vision():
    from transformers import CLIPVisionConfig, CLIPVisionModel
    return CLIPVisionModel(CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=14, image_size=224, projection_dim=768))


def clip_state(model, state):
    """transformers 5 dropped the vision_model. level from CLIPVisionModel's keys"""
    nested = any(k.startswith("vision_model.") for k in model.state_dict())
    return {("vision_model." if nested else "") + k: v for k, v in state.items()}


# present and dropped ones, exactly as checks/detector/check.py runs them
def ours(name, kind="face"):
    d = detectors._CANDIDATES[name]
    d.ensure_loaded(DEV)

    def score(clip):
        images = clip["aligned"] if kind == "face" else list(clip["middle"][clip["face"]])
        if not images:
            return np.zeros(0)
        p = np.concatenate([d.predict(images[i:i + 16], DEV) for i in range(0, len(images), 16)])
        return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return score


def commfor(file=None, crops=lambda c: list(c["middle"][c["face"]])):
    import timm
    vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
    if file:
        s = read(file)
    else:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        s = load_file(hf_hub_download("OwensLab/commfor-model-384", "model.safetensors", revision="6076002bf0d9dd37537f965ee2f06f826c333b61"))
    strict(vit, {k.removeprefix("model.").removeprefix("vit."): v for k, v in s.items()})
    return framewise(lambda x: vit(x)[:, 0], crops, 384, INET)


def gend_pe():
    import timm
    from timm.models.eva import Eva  # noqa: F401
    s = read("gend_pe.safetensors")
    m = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False, dynamic_img_size=True)
    m.head = nn.Identity()
    strict(m, under(s, "feature_extractor.backbone."))
    w, b = s["model.linear.weight"].to(DEV), s["model.linear.bias"].to(DEV)
    return framewise(lambda x: two(F.linear(F.normalize(m(x), dim=1), w, b)), aligned, 224, HALF, cv2.INTER_CUBIC)


def hoopit_clip(file, size):
    """Another team's training of GenD's recipe on CLIP"""
    from transformers import CLIPVisionConfig, CLIPVisionModel
    s = read(file)
    m = CLIPVisionModel(CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=14, image_size=size, projection_dim=768))
    strict(m, clip_state(m, under(s, "feature_extractor.vision_model.")))
    w, b = s["model.linear.weight"].to(DEV), s["model.linear.bias"].to(DEV)
    return framewise(lambda x: two(F.linear(F.normalize(m(pixel_values=x).pooler_output, dim=1), w, b)), aligned, size, CLIP, cv2.INTER_CUBIC)


def whole(clip, side):
    """The full pictures behind the face frames, squashed to a square as some models want them"""
    n = 32 if clip["info"]["variant"] in ("base", "own") else 16
    frames = detectors._sample_frames(clip["info"]["path"], n)
    return [cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB), (side, side), interpolation=cv2.INTER_AREA) for i in clip["face"] if i < len(frames)]


def davdet(file):
    from transformers import AutoModel, DINOv3ViTConfig, DINOv3ViTModel
    q = types.ModuleType("dav")
    q.__path__ = [str(REPOS / "DAV-Det" / "src" / "video_detector" / "models")]
    sys.modules["dav"] = q
    lora = importlib.import_module("dav.dinov3")
    config = DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=16, num_register_tokens=4, image_size=224)
    lora.AutoModel = types.SimpleNamespace(from_pretrained=lambda name: DINOv3ViTModel(config))  # the file holds the whole backbone
    m = importlib.import_module("dav.gps_dino").GPS_DINO("", None)
    strict(m, read(file))
    return framewise(lambda x: m(x, is_training=False)[0], lambda c: whole(c, 640), 640, INET, batch=2)


def gend_dinov3(file="gend_dinov3.safetensors"):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    s = read(file)
    # the public ViT-L/16 sizes; Meta's own repository is gated, but these weights are complete without it
    m = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=16, num_register_tokens=4, image_size=224))
    state = under(s, "feature_extractor.backbone.")
    if any(k.startswith("model.layer") for k in m.state_dict()):
        state = {("model." + k if k.startswith("layer.") else k): v for k, v in state.items()}
    strict(m, state)
    w, b = s["model.linear.weight"].to(DEV), s["model.linear.bias"].to(DEV)
    return framewise(lambda x: two(F.linear(F.normalize(m(x).last_hidden_state[:, 0], dim=1), w, b)), aligned, 224, INET)


def yermandy_clip():
    s = {k.replace(".base_layer.", ".base."): v for k, v in read("yermandy_clip.ckpt", "state_dict").items()}
    enc = under(s, "feature_extractor.base_model.model.vision_model.")
    # LayerNorm tuning replaces the norm's weights; both copies are in the file
    state = {k.replace(".ln_tuning_layers.default.", "."): v for k, v in enc.items() if ".base." not in k and "position_ids" not in k}
    m = clip_vision()
    strict(m, clip_state(m, state))
    w, b = s["model.linear.weight"].to(DEV), s["model.linear.bias"].to(DEV)
    return framewise(lambda x: two(F.linear(F.normalize(m(pixel_values=x).pooler_output, dim=1), w, b)), aligned, 224, CLIP, cv2.INTER_CUBIC)


def dicome():
    s = under(read("dicome.ckpt", "state_dict"), "model.")
    enc, state = under(s, "primary_encoder.vision_model.base_model.model."), {}
    for k, v in enc.items():
        if ".lora_" in k:
            continue
        base = k.replace(".base_layer.", ".")
        if ".base_layer.weight" in k:
            stem = k[: k.index(".base_layer")]
            v = v + 2.0 * enc[stem + ".lora_B.default.weight"] @ enc[stem + ".lora_A.default.weight"]  # alpha 16 over rank 8
        state[base] = v
    m = clip_vision()
    strict(m, clip_state(m, state))
    s = {k: v.to(DEV) for k, v in s.items() if not k.startswith("primary_encoder.vision_model")}
    names = {"head": ("semantic_head", "evidential_head_1"), "head2": ("artifact_head", "evidential_head_2"), "norm": ("semantic_norm", "view1_norm"), "norm2": ("artifact_norm", "view2_norm")}
    pick = lambda key, tail: next(s[f"{n}.{tail}"] for n in names[key] if f"{n}.{tail}" in s)
    vae = next(k.split(".encoder_mlp")[0] for k in s if ".encoder_mlp" in k)
    lin = lambda x, k: F.linear(x, s[k + ".weight"], s[k + ".bias"])

    def forward(x):
        f = lin(m(pixel_values=x).pooler_output, "primary_encoder.projection")
        c = lin(F.relu(lin(lin(F.relu(lin(f, vae + ".encoder_mlp.0")), vae + ".fc_mu"), vae + ".decoder_mlp.0")), vae + ".decoder_mlp.2")
        r = f - c
        a = r - (r * f).sum(1, keepdim=True) / (f.pow(2).sum(1, keepdim=True) + 1e-8) * f
        alpha = []
        for v, n, h in ((f, "norm", "head"), (a, "norm2", "head2")):
            v = F.layer_norm(v, (64,), pick(n, "weight"), pick(n, "bias"))
            v = F.relu(F.linear(v, pick(h, "fc1.weight"), pick(h, "fc1.bias")))
            alpha.append(F.softplus(F.linear(v, pick(h, "fc2.weight"), pick(h, "fc2.bias"))) + 1)
        b, u = [(q - 1) / q.sum(1, keepdim=True) for q in alpha], [2 / q.sum(1, keepdim=True) for q in alpha]
        clash = (b[0][:, :1] * b[1][:, 1:] + b[0][:, 1:] * b[1][:, :1])
        belief, doubt = (b[0] * b[1] + b[0] * u[1] + b[1] * u[0]) / (1 - clash), u[0] * u[1] / (1 - clash)
        e = belief * 2 / doubt
        return logit((e[:, 1] + 1) / (e.sum(1) + 2))
    return framewise(forward, aligned, 224, CLIP, cv2.INTER_CUBIC)


def fsvfm(size):
    import timm
    s = read(f"fsvfm_{size}.pth", "model")
    m = timm.create_model({"b": "vit_base_patch16_224", "l": "vit_large_patch16_224"}[size], pretrained=False, num_classes=2, global_pool="avg")
    strict(m, s)
    norm = ((0.5482207536697388, 0.42340534925460815, 0.3654651641845703), (0.2789176106452942, 0.2438540756702423, 0.23493893444538116))
    return framewise(lambda x: two(m(x), fake=0), lambda c: around(c, 1.3), 224, norm)


def sbi(which):
    from efficientnet_pytorch import EfficientNet
    m = EfficientNet.from_name("efficientnet-b4", num_classes=2)
    strict(m, under(read(f"sbi_{which}.tar", "model"), "net."))
    return framewise(lambda x: two(m(x)), lambda c: around(c, 1.25, square=False), 380, ((0.0,) * 3, (1.0,) * 3))


def fakeformer():
    import timm
    s = {k: v.float() if v.is_floating_point() else v for k, v in read("fakeformer_b.pth", "state_dict").items()}
    m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    state = under(s, "backbone.")
    for k in ("norm.weight", "norm.bias"):  # its features may be taken before the last norm, which the file then lacks
        if k not in state:
            raise RuntimeError("no final norm in the file: features " + str([q for q in state if "blocks" not in q]))
    strict(m, state)
    w, b = s["keypoint_head.cls.1.weight"].to(DEV), s["keypoint_head.cls.1.bias"].to(DEV)
    return framewise(lambda x: F.linear(m(x), w, b)[:, 0], lambda c: around(c, 1.5), 224, INET)


def polimi(file):
    sys.path.insert(0, str(REPOS / "icpr2020dfdc"))
    from efficientnet_pytorch import EfficientNet
    EfficientNet.from_pretrained = classmethod(lambda cls, name, **k: cls.from_name(name))
    fornet = importlib.import_module("architectures.fornet")
    m = fornet.EfficientNetAutoAttB4ST()
    strict(m, read(file))
    return framewise(lambda x: m(x)[:, 0], lambda c: around(c, 1.3), 224, INET)


def dfdc_b7(file):
    import timm
    s = read(file)
    m = timm.create_model("tf_efficientnet_b7", pretrained=False, num_classes=1)
    strict(m, {k.removeprefix("encoder.").replace("fc.", "classifier.") if k.startswith("fc.") else k.removeprefix("encoder."): v
               for k, v in s.items() if not k.startswith("encoder.classifier.")})
    return framewise(lambda x: m(x)[:, 0], lambda c: around(c, 1.6), 380, INET, batch=4)


def forada():
    sys.path.insert(0, str(REPOS / "GenD"))
    pkg = REPOS / "GenD" / "src" / "model" / "forada"
    for name, path in (("src", REPOS / "GenD" / "src"), ("src.model", pkg.parent), ("src.model.forada", pkg)):
        q = types.ModuleType(name)
        q.__path__ = [str(path)]
        sys.modules[name] = q
    clipmod = importlib.import_module("src.model.forada.clip.model")
    s = read("forada.pth")
    import inspect
    built = clipmod.build_model(under(s, "clip_model.")) if len(inspect.signature(clipmod.build_model).parameters) == 1 else clipmod.build_model(under(s, "clip_model."), None)
    ds = importlib.import_module("src.model.forada.ds")
    ds.load = lambda *a, **k: (built.float(), None)
    m = ds.DS("ViT-L/14", "vit_tiny_patch16_224", 128, {1: 1, 2: 8, 3: 15}, 256, 128, 16).float()
    strict(m, s)

    return framewise(lambda x: two(m({"image": x}, inference=True)["logits"]), aligned, 256, CLIP, cv2.INTER_CUBIC, batch=8, grad=True)


def vlaforge():
    root = REPOS / "VLAForge"
    sys.path.insert(0, str(root))
    s = read("vlaforge.pth")
    clipmod = importlib.import_module("model.clip.model")
    built = clipmod.build_model({k: v for k, v in under(s, "clip_model.").items()}).float()
    mod = importlib.import_module("model.VLAForge")
    mod.load = lambda *a, **k: (built, None)
    m = mod.VLAForge("ViT-L/14", "vit_tiny_patch16_224", 128, {1: 1, 2: 8, 3: 15}, 256, 128, 16, DEV)
    strict(m, s)

    def forward(x):
        n = len(x)
        x = torch.cat([x, x]) if n == 1 else x  # it squeezes a batch of one away
        out = logit(m({"image": x, "name": [""] * len(x), "label": torch.zeros(len(x), dtype=torch.long, device=DEV)}, inference=True)["prob"])
        m.prob, m.label = [], []
        return out[:n]
    return framewise(forward, aligned, 256, CLIP, cv2.INTER_CUBIC, batch=8, grad=True)


def dfdhr():
    registry, keep = _dfb(REPOS / "DFD-HR" / "training")
    try:
        from transformers import CLIPConfig, CLIPModel
        mod = importlib.import_module("detectors.dfd_hr_detector")
        vision = dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=14, image_size=224, projection_dim=768)
        text = dict(hidden_size=64, intermediate_size=64, num_hidden_layers=1, num_attention_heads=1, projection_dim=768)
        mod.get_clip_visual = lambda **k: (None, CLIPModel(CLIPConfig(vision_config=vision, text_config=text, projection_dim=768)))
        mod.DFDHRDetector.build_loss = lambda self, config: nn.CrossEntropyLoss()
        m = mod.DFDHRDetector({"backbone_name": "ViT-L/14_proj", "loss_func": "cross_entropy", "backbone_config": {"mode": "original", "num_classes": 2, "layer": 24, "remain_layer": 20, "capacity": 0.75}})
        s = read("x_dfdhr/Youtu_Pangu_Security/genisun/DFD-HR/ckpt_best.pth")
        ours_ = m.state_dict()
        if any(k.startswith("backbone.vision_model.") for k in ours_):
            s = {("backbone.vision_model." + k[9:] if k.startswith("backbone.") else k): v for k, v in s.items()}
        strict(m, s)
        return framewise(lambda x: two(m({"image": x}, inference=True)["cls"]), aligned, 448, CLIP, cv2.INTER_CUBIC, batch=4, grad=True)
    finally:
        sys.modules.update(keep)


def _dfb(path):
    """DeepfakeBench's packages under their own names, without the parts that need its data or its training"""
    keep = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "detectors"}
    root = pathlib.Path(path)
    sys.path.insert(0, str(root))
    registry = importlib.import_module("metrics.registry")
    q = types.ModuleType("detectors")
    q.__path__, q.DETECTOR = [str(root / "detectors")], registry.DETECTOR
    sys.modules["detectors"] = q
    loss = types.ModuleType("loss")
    loss.LOSSFUNC = {"cross_entropy": nn.CrossEntropyLoss}
    loss.__path__ = [str(root / "loss")]
    sys.modules["loss"] = loss
    return registry, keep


def dfb(name, file, module, weights, root="DeepfakeBench/training", extra=None, also=None):
    """`also`: a repository built on DeepfakeBench that ships only its own detector and settings"""
    registry, keep = _dfb(REPOS / root)
    try:
        import yaml
        nets = types.ModuleType("networks")
        nets.__path__, nets.BACKBONE = [str(REPOS / root / "networks")], registry.BACKBONE
        sys.modules["networks"] = nets
        for n in ("xception", "efficientnetb4", "resnet34"):
            importlib.import_module("networks." + n)
        for n, what in (("dataset.sbiplus_dataset_v2", "SBIPlusV2Dataset"), ("detectors.utils.prodet_api", "feature_operation"), ("torch.utils.tensorboard", "SummaryWriter")):
            q = types.ModuleType(n)  # only used in training
            setattr(q, what, None)
            q.feature_operation_v2 = None
            sys.modules[n] = q
        if also:
            sys.modules["detectors"].__path__.append(str(REPOS / also / "detectors"))
        mod = importlib.import_module("detectors." + module)
        if hasattr(mod, "encoder_params"):
            from functools import partial
            for v in mod.encoder_params.values():
                v["init_op"] = partial(v["init_op"].func, pretrained=False)
        cfg = REPOS / also / "config" / f"{file}.yaml" if also else REPOS / root / "config" / "detector" / f"{file}.yaml"
        config = yaml.safe_load(cfg.read_text()) if cfg.exists() else {}
        # the detectors start from ImageNet weights that the checkpoint then replaces: any of the right shape will do
        blank = LAB / "blank_xception.pth"
        if not blank.exists():
            x = registry.BACKBONE["xception"]({"mode": "original", "num_classes": 2, "inc": 3, "dropout": False}).state_dict()
            torch.save({k: (v[..., 0, 0] if "pointwise" in k else v) for k, v in x.items()}, blank)
        config.update({"pretrained": str(blank) if config.get("backbone_name") == "xception" else None, "loss_func": "cross_entropy"}, **(extra or {}))
        for f in ("build_loss",):
            for c in vars(mod).values():
                if isinstance(c, type) and hasattr(c, f) and c.__name__.endswith("Detector"):
                    setattr(c, f, lambda self, config: nn.CrossEntropyLoss())
        m = registry.DETECTOR[name](config)
        strict(m, read(weights))
        size = config.get("resolution", 256)
        norm = (tuple(config.get("mean", HALF[0])), tuple(config.get("std", HALF[1])))

        def forward(x):
            out = m({"image": x, "label": torch.zeros(len(x), dtype=torch.long, device=DEV)}, inference=True)
            return two(out["cls"]) if out["cls"].dim() == 2 and out["cls"].shape[1] == 2 else logit(out["prob"])
        return framewise(forward, aligned, size, norm, cv2.INTER_CUBIC)
    finally:
        sys.modules.update(keep)


def moeffd():
    sys.path.insert(0, str(REPOS / "MoE-FFD"))
    import timm.models.registry
    timm.models.registry.register_model = lambda f: f  # it would register its own models over timm's
    mod = importlib.import_module("ViT_MoE")
    s = read("moeffd.tar", "model_state_dict")
    m = mod.VisionTransformer(num_classes=2)
    strict(m, s)
    return framewise(lambda x: two(m(x)[0]), lambda c: around(c, 1.3), 224, HALF)


def genconvit():
    sys.path.insert(0, str(REPOS / "GenConViT"))
    mod = importlib.import_module("model.genconvit_ed")
    m = mod.GenConViTED({"model": {"backbone": "convnext_tiny", "embedder": "swin_tiny_patch4_window7_224"}, "img_size": 224}, pretrained=False)
    # timm has since moved a stage's downsampling to the start of the next one, renamed the head and stopped saving index tables
    import re

    def today(k):
        k = re.sub(r"(embedder|patch_embed\.backbone)\.layers\.(\d)\.downsample", lambda q: f"{q[1]}.layers.{int(q[2]) + 1}.downsample", k)
        return re.sub(r"(embedder|patch_embed\.backbone)\.head\.(weight|bias)$", r"\1.head.fc.\2", k)
    strict(m, {today(k): v for k, v in read("genconvit_ed.pth").items() if not k.endswith(("relative_position_index", "attn_mask"))})
    # pred_func.py: index 0 is FAKE
    return framewise(lambda x: two(m(x), fake=0), lambda c: around(c, 1.1), 224, INET)


def ntire(name, backbone):
    import timm
    s = read(f"ntire_{name}.pt", "model_state_dict")
    m = timm.create_model(backbone, pretrained=False, num_classes=0)
    head = nn.Sequential(nn.BatchNorm1d(m.num_features), nn.Linear(m.num_features, 1))
    strict(m, under(s, "backbone."))
    strict(head, under(s, "head."))
    return framewise(lambda x: head(m(x))[:, 0], lambda c: around(c, 1.3), 224, INET)


def synthscope(key, file, crops=native):
    """Detectors of AI-made pictures through SynthScope, which holds each to its authors' own scores."""
    root = REPOS / "SynthScope"
    reader = sys.modules.setdefault("decord", types.ModuleType("decord"))  # reads videos for training; not used here
    reader.VideoReader = reader.cpu = None
    os.environ["SYNTHSCOPE_CKPT_DIR"] = str(LAB / "synthscope")
    (LAB / "synthscope").mkdir(exist_ok=True)
    sys.path.insert(0, str(root))
    from interface.backend.engine import Engine
    from interface.backend.registry import get_spec
    spec = get_spec(key)
    link = LAB / "synthscope" / spec.checkpoint
    if not link.exists():
        link.symlink_to(W / file)
    engine = Engine(device=DEV.type)
    m = engine._get_model(spec)

    @torch.inference_mode()
    def score(clip):
        out = []
        for im in crops(clip):
            x = spec.transform(Image.fromarray(im)).unsqueeze(0).to(DEV)
            if spec.modality == "video":
                z = m(x)
                z = z["logits"] if isinstance(z, dict) else z
                out.append(float(z.reshape(-1)[0]))
            else:
                p = engine._fake_prob(m, spec, x)
                out.append(float(logit(p.float().reshape(-1)[0])))
        return np.array(out)
    return score


def hf_classifier(repo, revision, fake, size=None, crops=aligned):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    try:
        proc = AutoImageProcessor.from_pretrained(repo, revision=revision)
    except ValueError:  # an old file that does not name its kind; these are plain ViTs
        from transformers import ViTImageProcessor
        proc = ViTImageProcessor.from_pretrained(repo, revision=revision)
    m = AutoModelForImageClassification.from_pretrained(repo, revision=revision, use_safetensors=True).eval().to(DEV)
    fake = [fake] if isinstance(fake, int) else list(fake)

    @torch.inference_mode()
    def score(clip):
        x = crops(clip)
        if not x:
            return np.zeros(0)
        out = []
        for i in range(0, len(x), 16):
            p = m(**proc(images=[Image.fromarray(q) for q in x[i:i + 16]], return_tensors="pt").to(DEV)).logits.softmax(-1)[:, fake].sum(1)
            out.append(logit(p).float().cpu().numpy())
        return np.concatenate(out)
    return score


# video models: scores per run of frames, from bench_clips.moving()
def video_batch(x, norm):
    x = torch.from_numpy(np.asarray(x)).permute(3, 0, 1, 2)[None].float() / 255
    return ((x - torch.tensor(norm[0]).view(1, 3, 1, 1, 1)) / torch.tensor(norm[1]).view(1, 3, 1, 1, 1)).to(DEV)


def ftcn():
    root = REPOS / "FTCN"
    sys.path.insert(0, str(root))
    torch.cuda.empty_cache = lambda: None
    torch.jit.script = lambda f, *a, **k: f  # gone from torch; it only sped things up
    nn.Conv3d.device = nn.Conv3d.dtype = None  # it copies every constructor argument from the module
    here = os.getcwd()
    os.chdir(root)
    try:
        cfg = importlib.import_module("config").config
        cfg.init_with_yaml()
        cfg.update_with_yaml("ftcn_tt.yaml")
        cfg.freeze()
        mod = importlib.import_module("model.classifier.i3d_temporal_var_fix_dropout_tt_cfg")
        net = mod.I3D8x8()
    finally:
        os.chdir(here)
    strict(net, read("ftcn_tt.safetensors"))

    @torch.no_grad()
    def score(m):
        return np.array([float(logit(net(video_batch(f, INET))["final_output"].float().reshape(-1)[0])) for f in m["face"]])
    return score


def lipforensics():
    root = REPOS / "LipForensics"
    sys.path.insert(0, str(root))
    here = os.getcwd()
    os.chdir(root)
    try:
        net = importlib.import_module("models.spatiotemporal_net").get_model(None, "cpu")
    finally:
        os.chdir(here)
    strict(net, read("lipforensics.safetensors"))

    @torch.no_grad()
    def score(m):
        out = []
        for f in m["mouth"]:
            x = (torch.from_numpy(f[3:28, 4:92, 4:92]).float()[None, None] / 255 - 0.421) / 0.165
            out.append(float(net(x.to(DEV), lengths=[25]).reshape(-1)[0]))
        return np.array(out)
    return score


def dfdfcg():
    root = REPOS / "DFD-FCG"
    sys.path.insert(0, str(root))
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    package = importlib.import_module("src.model.clip")
    vit = importlib.import_module("src.clip.model_syno").VisionTransformer
    blank = lambda arch, **k: (types.SimpleNamespace(visual=vit(input_resolution=224, patch_size=14, width=1024, layers=24, heads=16, output_dim=768, mlp_ratio=4, num_frames=1, **k)), None)
    package.load_model = blank  # the checkpoint holds the whole encoder, so nothing else needs loading
    svl = importlib.import_module("src.model.clip.svl")
    s = under(read("x_fcg/checkpoint/weights.ckpt", "state_dict"), "model.")
    mode = svl.OpMode.S | svl.OpMode.T
    net = svl.BinaryLinearClassifier(architecture="ViT-L/14", text_embed=False, pretrain=None, num_synos=4, num_frames=10, ksize_s=5, ksize_t=5, t_attrs=["q", "k", "v"], s_k_attr="k", s_v_attr="emb",
                                     op_mode=mode, store_attrs=[], attn_record=False)
    strict(net, s)

    @torch.no_grad()
    def score(m):
        if not len(m["spread"]):
            return np.zeros(0)
        x = tensor(list(m["spread"]), 224, CLIP)[None].to(DEV)
        return two(net(x)["logits"]).float().cpu().numpy()
    return score


VIDEO = {"ftcn": ftcn, "lipforensics": lipforensics, "dfdfcg": dfdfcg}

MODELS = {
    # in use or tried before
    "gend_clip": lambda: ours("gend_clip_l14"), "commfor_frame": lambda: ours("commfor_frame", "frame"), "swinv2_face": lambda: ours("swinv2_aidet_face"),
    # face forgery, frame by frame
    "gend_pe": gend_pe, "gend_dinov3": gend_dinov3, "yermandy_clip": yermandy_clip,
    "hoopit_clip14": lambda: hoopit_clip("hoopit_clip14.safetensors", 224), "hoopit_clip336": lambda: hoopit_clip("hoopit_clip336.safetensors", 336),
    "hoopit_dinov3": lambda: gend_dinov3("hoopit_dinov3.safetensors"), "dicome": dicome, "forada": forada, "vlaforge": vlaforge, "dfdhr": dfdhr,
    "fsvfm_b": lambda: fsvfm("b"), "fsvfm_l": lambda: fsvfm("l"), "sbi_c23": lambda: sbi("c23"), "sbi_raw": lambda: sbi("raw"),
    "moeffd": moeffd, "genconvit_ed": genconvit,
    "fakeformer": fakeformer, "polimi_dfdc": lambda: polimi("polimi_b4_dfdc.safetensors"), "polimi_ffpp": lambda: polimi("polimi_b4_ffpp.safetensors"),
    **{f"dfdc_b7_{k}": (lambda k=k: dfdc_b7(f"dfdc_b7_{k}.safetensors")) for k in ("111", "555", "888")},
    "ntire_convnext_b": lambda: ntire("r3d_fa_csb", "convnext_base"), "ntire_convnext_s": lambda: ntire("r3e_fa_css", "convnext_small"),
    "ntire_convnext_l": lambda: ntire("r3d_fa_csl_s43", "convnext_large"), "ntire_deit3": lambda: ntire("r3d_fa_deit3_s", "deit3_small_patch16_224"),
    **{f"dfb_{k}": (lambda k=k, r=r, f=f: dfb(r, f, f + "_detector", f"dfb_{k}.pth")) for k, r, f in (
        ("xception", "xception", "xception"), ("effnb4", "efficientnetb4", "efficientnetb4"), ("core", "core", "core"), ("spsl", "spsl", "spsl"), ("srm", "srm", "srm"),
        ("f3net", "f3net", "f3net"), ("ucf", "ucf", "ucf"), ("recce", "recce", "recce"), ("cnnaug", "resnet34", "resnet34"))},
    "prodet": lambda: dfb("prodet", "prodet", "ProDet_detector", "prodet.pth", extra={"linear_init": False, "comb_fake": {"cat_manner": "att"}, "feature_drift": False}, also="ProDet/training"),
    # pictures and films made whole
    "cf_face": lambda: commfor(crops=aligned), "cf_lowq": lambda: commfor("cf_lowq.safetensors"), "cf_lowq_face": lambda: commfor("cf_lowq.safetensors", aligned),
    "cf_frontier": lambda: commfor("cf_frontier.safetensors"), "cf_frontier_face": lambda: commfor("cf_frontier.safetensors", aligned),
    "detectra": lambda: commfor("detectra.safetensors"), "detectra_face": lambda: commfor("detectra.safetensors", aligned),
    **{k: (lambda k=k, f=f: synthscope(k, f)) for k, f in (("waverep_g4", "waverep_g4.ckpt"), ("bfree", "x_bfree/BFREE_dino2reg4/model_epoch_best.pth"), ("dda", "dda.pth"), ("vina", "vina.pth"),
        ("probe", "probe.pth"), ("cure", "cure.pt"), ("omniaid", "omniaid.pth"), ("remot", "remot.pth"), ("ns_net", "ns_net.pth"), ("spai", "spai.pth"), ("ltf", "ltf.pth"), ("npr", "npr_plain.pth"))},
    "davdet_mvad": lambda: davdet("davdet_mvad.pth"), "davdet_fakeav": lambda: davdet("davdet_fakeav.pth"),
    "vina_face": lambda: synthscope("vina", "vina.pth", aligned),
    "smogy_face": lambda: hf_classifier("Smogy/SMOGY-Ai-images-detector", "fb9aadb85642", 0),
    "nyuad_face": lambda: hf_classifier("NYUAD-ComNets/NYUAD_AI-generated_images_detector", "b0a2e665f6e4", (0, 2)),
    "organika_face": lambda: hf_classifier("Organika/sdxl-detector", "b37fede8562c", 0),
    "openfake_face": lambda: hf_classifier("bendavidsteel/openfake-swinv2-base", "90837e19c45b", 1),
    "guard_base_face": lambda: hf_classifier("Tamarillo/ai-image-forensics-guard-base", "afe0850bbcf9", 0),
    "guard_base_native": lambda: hf_classifier("Tamarillo/ai-image-forensics-guard-base", "afe0850bbcf9", 0, crops=native),
    "prithiv_siglip_face": lambda: hf_classifier("prithivMLmods/deepfake-detector-model-v1", "c5cb24c6a159", 0),
}


def skin_log(crops):
    """Log of the mean linear colour of the middle of each face"""
    return np.array([np.log(clips.LIN[a[int(0.35 * len(a)):int(0.8 * len(a)), int(0.3 * len(a)):int(0.7 * len(a))]].reshape(-1, 3).mean(0) + 1e-4) for a in crops])


_own = {}


def issued_gain(info, clip):
    """What the issued colours add to the logarithm of the face's linear RGB in each frame, or None where unknown"""
    at = np.asarray(clip["at"])
    if info["variant"] in ("app", "light", "phone"):
        g = np.array(json.loads(pathlib.Path(info["path"]).with_suffix(".json").read_text())["log_gain_bgr"])[:, ::-1]
        return 0.9 * g[np.round(at * (len(g) - 1)).astype(int)]
    if info["variant"] != "own":
        return None
    sid = info["file"][:8]
    if sid not in _own:
        d = next((clips.WORK / "bundles").glob(sid + "*"))
        _own[sid] = json.loads((d / "report.json").read_text())
    r = _own[sid]
    walls = np.array(r["content"]["frames_at_ms"], float)
    if "__" in info["file"]:
        walls = walls[:600:2]  # the altered copies hold every other frame of the first 20 s
    t = walls[np.round(at * (len(walls) - 1)).astype(int)]
    slots, start = sorted(r["structural"]["slots"], key=lambda s: s["t_ms"]), r["content"]["frames_at_ms"][0]
    st, parts = np.array([s["t_ms"] for s in slots]), (r.get("light") or {}).get("parts") or []
    lin = np.array([(clips.LIN[np.array(s["rgb"])] + clips.LIN[np.array(s.get("rgb2") or s["rgb"])]) / 2 for s in slots])
    out = np.zeros((len(t), 3))
    direct = [s for s in r["content"]["stretches"] if s["situation"] == "direct" and s["to_s"] - s["from_s"] >= 3]
    for s, p in zip(direct, parts):
        k = (t >= start + 1000 * s["from_s"]) & (t <= start + 1000 * s["to_s"])
        c = lin[np.clip(np.searchsorted(st, t[k] - p["delay_ms"], side="right") - 1, 0, None)]
        out[k] = p["brightness"] * (c @ clips.SKIN.T)[:, ::-1]
        out[k] -= out[k].mean(0) if k.any() else 0
    return out


def without_light(clip, gain):
    """The same crops with a per-frame gain divided out in linear light"""
    if gain is None or not len(gain):
        return None
    out = dict(clip)
    lut = [np.stack([clips.unlin(clips.LIN * np.exp(-g[c])) for c in range(3)], 1) for g in gain]
    put = lambda im, l: np.stack([l[im[..., c], c] for c in range(3)], -1)
    out["aligned"] = [put(a, l) for a, l in zip(clip["aligned"], lut)]
    out["loose"] = np.stack([put(a, l) for a, l in zip(clip["loose"], lut)])
    out["native"] = np.stack([put(a, l) for a, l in zip(clip["native"], lut)])
    out["middle"] = clip["middle"].copy()
    for i, l in zip(clip["face"], lut):
        out["middle"][i] = put(clip["middle"][i], l)
    return out


LIT = ("app", "light", "own")
FRAMES = 8  # of each clip, evenly spaced; a clip's mean score moves little beyond that
SLOW = {"bfree", "vlaforge", "forada", "davdet_mvad", "davdet_fakeav", "dfdhr", "remot"}  # half as many frames, or they would take hours
STAGES = {"base": ("base", "own"), "near": ("app", "light", "dark"), "conditions": clips.VARIANTS, "colour": LIT}


def thin(clip, n=FRAMES):
    k = len(clip["aligned"])
    if k <= n:
        return clip
    pick = np.linspace(0, k - 1, n).round().astype(int)
    out = dict(clip, aligned=[clip["aligned"][i] for i in pick])
    for key in ("loose", "native", "box", "at", "face"):
        out[key] = clip[key][pick]
    return out


def run(name, todo, stage):
    out = LAB / "scores" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    have = json.loads(out.read_text()) if out.exists() else {}
    moving, tint = name in VIDEO, stage == "colour"
    if tint and moving:
        return
    done = lambda c: "blind" in have.get(c["id"], {}) if tint else c["id"] in have
    left = [c for c in todo if c["variant"] in STAGES[stage] and not done(c) and (clips.moving_path if moving else clips.cache_path)(c["id"]).exists()]
    if not left:
        return
    t = time.time()
    score = (VIDEO if moving else MODELS)[name]()
    loaded, n = time.time() - t, 0
    t = time.time()
    for k, info in enumerate(left):
        if moving:
            m = dict(np.load(clips.moving_path(info["id"])))
            v = score(m)
            row = {"raw": np.round(v, 4).tolist(), "at": (m["at"] if len(m["at"]) == len(v) else np.full(len(v), 0.5)).tolist()}
            n += len(v)
        else:
            clip = thin(clips.load(info["id"]), FRAMES // 2 if name in SLOW else FRAMES) | {"info": info}
            row = have.get(info["id"], {})
            if not tint:
                row = {"raw": np.round(score(clip), 4).tolist(), "at": np.round(clip["at"], 4).tolist()}
                n += len(row["raw"])
            else:
                y = skin_log(clip["aligned"]) if clip["aligned"] else None
                for what, gain in (("issued", issued_gain(info, clip)), ("blind", None if y is None else y - np.median(y, 0))):
                    row[what] = np.round(score(without_light(clip, gain)), 4).tolist() if y is not None else []
                    n += len(row[what])
        have[info["id"]] = row
        # the GPU's allocator keeps what it once used, which counts against our share of the memory
        if DEV.type == "mps" and torch.mps.driver_allocated_memory() > 3e9:
            torch.mps.empty_cache()
        if k % 50 == 49 or k == len(left) - 1:
            out.with_suffix(".part").write_text(json.dumps(have))
            out.with_suffix(".part").rename(out)
    print(f"{name:20} {stage:10} {len(left)} clips, load {loaded:.0f} s, {1000 * (time.time() - t) / max(1, n):.0f} ms a frame", flush=True)


def main():
    todo = clips.everything()
    stages = [a for a in sys.argv[1:] if a in STAGES] or list(STAGES)
    names = [a for a in sys.argv[1:] if a not in STAGES and a != "--few"] or [*MODELS, *VIDEO]
    if "--few" in sys.argv:
        todo = [c for c in todo if c["variant"] == "base"][::40]
    for name, stage in ((n, s) for n in names for s in stages):
        try:
            run(name, todo, stage)
        except Exception as e:
            import traceback
            where = traceback.extract_tb(e.__traceback__)[-1]
            print(f"{name:20} FAILED {type(e).__name__}: {str(e)[:300]} ({pathlib.Path(where.filename).name}:{where.lineno})", flush=True)
        gc.collect()
        if DEV.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
