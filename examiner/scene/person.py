"""The whole person from the pictures of pick.py, by LHM++ (Alibaba 2026, code Apache-2.0, weights non-commercial): what no picture shows is its guess.

.venv-person: person.py FOLDER      Writes views/person.npz: Gaussians in the model's own pose, and how they hang on its joints.
"""

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.join(os.path.dirname(HERE), "third_party", "LHM-plusplus")
src = os.path.join(os.path.abspath(sys.argv[1]), "views")
sys.path[0] = os.path.join(HERE, "scene", "lhm")  # stands in for the parts that exist for Nvidia's cards alone
sys.path.insert(1, HOME)
os.environ.update(HF_HUB_OFFLINE="1", APP_ENABLED="1", APP_MODEL_NAME="LHMPP-700M-PixelShuffle", APP_TYPE="infer.human_lrm_a4o", PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1")

import glob
import importlib.util
import json
import time

import cv2
import numpy as np
import torch

files, t0 = sorted(glob.glob(src + "/pick/*.png")), time.time()
if len(files) < 4:
    raise SystemExit("too few pictures to make a person from")
os.chdir(HOME)  # its settings name files from there
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch._dynamo.config.disable = True
torch.Tensor.cuda = torch.nn.Module.cuda = lambda s, *a, **k: s.to(DEV)

import core.models.encoders.dinov2_wrapper as dino
import core.models.encoders.sonata.transform as sonata
import core.models.rendering.skinnings.smplx_voxel_skinning as skinning

near, begin, make = skinning.knn_points, skinning.SMPLXVoxelSkinning._smplx_init, dino.Dinov2Wrapper._build_dinov2


def on_cpu(self):  # it mixes devices while it is built
    keep, torch.Tensor.cuda = torch.Tensor.cuda, lambda s, *a, **k: s
    try:
        begin(self)
    finally:
        torch.Tensor.cuda = keep


def copied(call):  # it moves the points it is given in place, and on the CPU those are the model's own
    return lambda self, d: call(self, {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()})


skinning.knn_points = lambda a, b, **k: near(a.cpu(), b.cpu(), **k)
skinning.SMPLXVoxelSkinning._smplx_init = on_cpu
dino.Dinov2Wrapper._build_dinov2 = staticmethod(lambda n, modulation_dim=None, pretrained=True: make(n, modulation_dim, False))  # its weights come with the rest
sonata.ToPvPoints.__call__ = copied(sonata.ToPvPoints.__call__)

from accelerate import Accelerator
from core.models import model_dict
from core.utils.hf_hub import wrap_model_hub
from core.utils.model_card import MODEL_CONFIG
from safetensors.torch import load_file

Accelerator()
spec = importlib.util.spec_from_file_location("to_gs_ply", "scripts/inference/to_gs_ply.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
np.random.seed(0)
torch.manual_seed(0)
name = "LHMPP-700M-PixelShuffle"
cfg, _ = ex.parse_app_configs({name: dict(model_path="./pretrained_models/Damo_XR_Lab/" + name, model_config=MODEL_CONFIG[name])})
with open(cfg.model_name + "/config.json") as f:
    model = wrap_model_hub(model_dict["human_lrm_a4o"])({**json.load(f), "use_face_id": False})  # that part only serves training
missing = [k for k in model.load_state_dict(load_file(cfg.model_name + "/model.safetensors"), strict=False)[0] if not k.startswith("id_face_net")]
if missing:
    raise SystemExit(f"weights are missing: {missing[:3]}")
model.eval()
model.to(DEV)
t1 = time.time()

pictures = np.stack([cv2.imread(f)[:, :, ::-1] for f in files])
motion = ex._build_synthetic_motion_seq(cfg)
pose = {k: v.to(DEV) for k, v in motion["smplx_params"].items()}
with torch.no_grad():
    gs, points, rest, *_, shape = model.infer_single_view(
        torch.from_numpy(pictures / 255.0).permute(0, 3, 1, 2).float().to(DEV)[None], None, None,
        **{k: motion[k].to(DEV) for k in ("render_c2ws", "render_intrs", "render_bg_colors")}, smplx_params=pose,
        ref_imgs_bool=torch.ones(1, len(files), dtype=torch.bool, device=DEV), return_pred_shape=True)
    betas = type(model).smplx_params_with_pred_shape_betas(pose, shape)["betas"]
    a, body = gs[0], model.renderer.smplx_model
    x = points["neutral_coords"][0] + a.offset_xyz
    fixed = (body.is_rhand + body.is_lhand + body.is_face) > 0
    w = body.query_voxel_skinning_weights(x[None])[0].clone()
    w[fixed] = body.skinning_weight[fixed]
    joints = body.get_zero_pose_human(shape_param=betas, device=betas.device, face_offset=None, joint_offset=None)[0]
    blend = skinning.blend_shapes(betas, body.shape_dirs)[0]
n = lambda t: t.detach().float().cpu().numpy()
np.savez(src + "/person.npz", xyz=n(x), rot=n(a.rotation), scale=n(a.scaling), opacity=n(a.opacity), rgb=n(a.shs.reshape(-1, 3)), weights=n(w).astype(np.float16),
         null=n(rest.reshape(55, 4, 4)), blend=n(blend), joints=n(joints), parents=np.asarray(body.smplx_layer.parents.cpu()), rhand=n(body.is_rhand) > 0, lhand=n(body.is_lhand) > 0)
print(f"person from {len(files)} pictures: {t1 - t0:.0f} s to load, {time.time() - t1:.0f} s to make")
