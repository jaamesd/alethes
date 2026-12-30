"""How far away everything in one ordinary picture roughly is, and how wide the lens saw it: MoGe-2, a public model. Rough, but independent of the rig."""

import os
import sys

import cv2
import numpy as np

HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_net = None


def look(picture):
    """(metres to everything, focal length in pixels) of a grey or BGR picture. Distances are along the lens's axis, NaN where unknown"""
    global _net
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if _net is None:
        sys.path.insert(0, os.path.join(HOME, "MoGe"))
        from moge.model.v2 import MoGeModel

        _net = MoGeModel.from_pretrained(os.path.join(HOME, "moge-2-vitl.pt")).to(dev).eval()
    h, w = picture.shape[:2]
    k = 1280 / max(h, w)
    x = cv2.resize(picture if picture.ndim == 3 else np.repeat(picture[..., None], 3, 2), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    r = _net.infer(torch.tensor(x).permute(2, 0, 1).float().to(dev) / 255, use_fp16=False)
    z = r["depth"].cpu().numpy()
    return np.where(np.isfinite(z) & (z > 0), z, np.nan), float(r["intrinsics"][0, 0]) * w
