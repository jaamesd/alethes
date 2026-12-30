"""Depth Anything 3 (Apache-2.0) on a folder of pictures: writes depth.npz beside them. Runs in .venv-sfm."""
import glob
import os
import sys
import types

import numpy as np
import torch

from shared import device

HERE = os.path.dirname(os.path.abspath(__file__))
# removed from torch 2.16; a dependency still decorates with it
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f if f is not None else (lambda g: g)
# the exporters load a second OpenMP, which aborts the process
sys.modules["depth_anything_3.utils.export"] = types.ModuleType("depth_anything_3.utils.export")
sys.modules["depth_anything_3.utils.export"].export = None
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "Depth-Anything-3", "src"))
from depth_anything_3.api import DepthAnything3  # noqa: E402

folder = sys.argv[1]
model = DepthAnything3.from_pretrained("depth-anything/DA3-LARGE-1.1").to(device.name()).eval()
out = model.inference(sorted(glob.glob(os.path.join(folder, "*.png"))), process_res=504)
np.savez(os.path.join(folder, "depth.npz"), depth=out.depth, conf=out.conf)
