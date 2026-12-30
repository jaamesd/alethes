"""The body in every picture, by Multi-HMR 2 (NAVER 2026, non-commercial licence): how each bone lies and where the joints are.

.venv-body: bodies.py FOLDER      after views.py. Writes views/bodies.npz: per picture the bones, and one body for all of them.
"""

import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import time

import cv2
import numpy as np
import torch
from multihmr2 import api
from scene.split import kept_out

HOME = os.path.join(os.path.dirname(sys.path[0]), "third_party", "multi-hmr2")
torch.serialization.add_safe_globals([argparse.Namespace])
api.get_best_checkpoint = lambda p: (torch.load(p, weights_only=True, map_location="cpu"), p)  # no code from a file of weights


def whose(j2d, person):
    """How much of the outline's box a found body's upper joints cover: the person, not someone on a poster."""
    v, u = np.nonzero(person[::4, ::4] > 127)
    if len(u) < 50:
        return 0.0
    a, b = np.percentile(u, [2, 98]) * 4, np.percentile(v, [2, 98]) * 4
    ok = (j2d[:, 0] > a[0]) & (j2d[:, 0] < a[1]) & (j2d[:, 1] > b[0]) & (j2d[:, 1] < b[1])
    return float(ok.mean())


w = os.path.abspath(sys.argv[1])
src, t0 = w + "/views", time.time()
V = np.load(src + "/views.npz", allow_pickle=True)
S = api.InferenceSession(os.path.join(HOME, "checkpoints", "multihmr2.pt"), device="mps" if torch.backends.mps.is_available() else "cpu")
body = S.model.full_body_decoder.body_model
names = list(body.bone_labels)
face = np.array([names.index(b) for b in ("head", "neck01", "neck03", "shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R")])
got = []
for q, a in enumerate(V["name"]):
    if not V["has"][q]:
        continue
    r = S(f"{src}/rgb/{a}.png", conf_thresh=0.3)
    if not len(r.persons.conf):
        continue
    k = max(1280, 720) / S.img_size  # the model's picture back to ours
    j2 = r.persons.j2d.float().numpy() * k
    p = cv2.imread(f"{src}/person/{a}.png", 0)
    fits = [whose(j[face], p) for j in j2]
    b = int(np.argmax(fits))
    if fits[b] == 0:
        continue
    P = r.persons
    got.append(dict(q=q, conf=float(P.conf[b].reshape(-1)[0]), shape=P.shape[b].float().numpy(), rot=P.bone_poses[b, :, :3, :3].float().numpy(), at=P.j3d[b].float().numpy(), j2d=j2[b]))
B = {k: np.stack([g[k] for g in got]) for k in got[0]}
# one body: the middle of what the pictures with most of it in view say
may = ~kept_out(V["i"][B["q"]])
m = V["mirror"][B["q"]] & may if (V["mirror"][B["q"]] & may).sum() > 20 else may
shape = np.median(B["shape"][m], 0)
with torch.no_grad():
    body = body.to("cpu").float()
    one = torch.tensor(shape)[None]
    labels = list(body.phenotype_labels)
    zero = {k: torch.zeros(1) for k in body.local_change_labels}
    out = body(pose_parameters=torch.eye(4)[None, None].repeat(1, len(names), 1, 1), phenotype_kwargs=S.model.full_body_decoder.shape_kwargs(one) if hasattr(S.model.full_body_decoder, "shape_kwargs") else {k: one[:, i] for i, k in enumerate(labels)}, local_changes_kwargs=zero)
    rest = out["rest_bone_poses"][0].numpy()
    skin = out["rest_vertices"][0].numpy() if "rest_vertices" in out else None
print({k: tuple(v.shape) for k, v in out.items()}, "shape", dict(zip(labels, shape.round(2))), len(shape))
np.savez(src + "/bodies.npz", **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in B.items()}, names=names, parents=np.array(body.bone_parents), rest=rest, skin=skin if skin is not None else np.zeros(0),
         weights=body.vertex_bone_weights.numpy(), bones=body.vertex_bone_indices.numpy(), faces=body.get_triangular_faces().numpy(), body_shape=shape)
print(len(got), "of", int(V["has"].sum()), "pictures", round(time.time() - t0), "s")
