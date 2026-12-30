"""Surface direction, relative depth and soft outline of the head in every frame, by DAViD (Microsoft, MIT).

.venv-david: shape.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, time, numpy as np, cv2, onnxruntime as ort

w, every = sys.argv[1], 1
h = np.load(w + "/head.npz")
I = w + "/"
P = np.load(I + "poses.npz")
Z = np.load(I + "marks.npz")
cams = [str(c) for c in P["cams"]]
t0 = time.time()
o = ort.SessionOptions()
o.intra_op_num_threads = 6
net = ort.InferenceSession(
    os.path.dirname(sys.path[0]) + "/third_party/DAViD/models/multi-task-model-vitl16_384.onnx",
    o,
    providers=(
        [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"}), "CPUExecutionProvider"]
        if "gpu" in sys.argv
        else ["CPUExecutionProvider"]
    ),
)
name = net.get_inputs()[0].name
print(net.get_inputs()[0].shape, [(q.name, q.shape) for q in net.get_outputs()], "load %.0f s" % (time.time() - t0), flush=True)
out = {k: [] for k in ("view", "box", "depth", "normal", "front", "image")}
for q in range(0, len(h["keys"]), every):
    j, i = h["keys"][q]
    c = cams[j]
    e = h["coef"][list(h["frames"]).index(i)]
    v = (h["V"] + np.einsum("k,kvc->vc", e, h["basis"])) @ h["Rc"][q].T + h["Tc"][q]
    K = Z[c + "_k"]
    u = v[:, :2] / v[:, 2:]
    u = u * (1 + P["k1"][j] * (u**2).sum(1, keepdims=True)) * P["focal"][j] * K[[0, 1], [0, 1]] + K[[0, 1], 2]
    im = cv2.imread(f"{w}/images/{c}{i:04d}.jpg")
    W, H = Z[c + "_size"]
    g = im.shape[1] / W
    lo, hi = u[:9409].min(0), u[:9409].max(0)
    mid, half = (lo + hi) / 2 * g, (hi - lo).max() * 0.72 * g
    mid[1] -= half * 0.12
    A = np.array([[256 / half, 0, 256 - mid[0] * 256 / half], [0, 256 / half, 256 - mid[1] * 256 / half]])
    x = cv2.warpAffine(im, A, (512, 512), flags=cv2.INTER_AREA if half > 256 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    x = x if x.mean() > 60 else (255 * (x / 255.0) ** 0.5).astype(np.uint8)
    r = net.run(None, {name: (x[None].astype(np.float32) / 255).transpose(0, 3, 1, 2)})
    n = r[1][0]
    n = n / (np.linalg.norm(n, axis=0) + 1e-8)
    for k, a in zip(out, (q, np.r_[A[0], A[1]] * [g, g, 1, g, g, 1], np.squeeze(r[0]).astype(np.float32), n.astype(np.float16), np.squeeze(r[2]).astype(np.float16), x)):
        out[k].append(a)
np.savez(w + "/shape.npz", **{k: np.stack(a) for k, a in out.items()})
print(len(out["view"]), "views, %.0f s" % (time.time() - t0))
