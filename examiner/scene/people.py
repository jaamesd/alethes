"""Which frames film the person directly and which through the mirror, and where people and phones are in each.

.venv-scene: people.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, glob, time, numpy as np, cv2, torch, torchvision

from shared import device

w = sys.argv[1]
size = sys.argv[2] if len(sys.argv) > 2 else "base-plus"
z = np.load(w + "/marks.npz")
T = np.load(w + "/times.npz")
n = len(T["t"])
cams = [c for c in "fb" if c + "_k" in z]
os.makedirs(w + "/person", exist_ok=True)
t0 = time.time()
fwd = {c: z[c + "_gyro"][:, :, 2] for c in cams}
big = {c: np.nan_to_num(np.ptp(z[c + "_marks"][:, :, 1], axis=1) / z[c + "_size"][1]) > 0.22 for c in cams}
D = np.concatenate([fwd[c][big[c]] for c in cams])
if len(D) < 10:
    raise SystemExit("no face was filmed up close")
U = np.median(D, 0)
for _ in range(10):
    U /= np.linalg.norm(U)
    U = D[D @ U > 0.5].mean(0)
U /= np.linalg.norm(U)
direct = {c: fwd[c] @ U > np.cos(np.radians(60)) for c in cams}
apart = {c: big[c] & ~direct[c] for c in cams}  # a face this large was filmed directly, before another wall: a reflection is at least twice as far off
for c in cams:
    print(
        c,
        "direct",
        direct[c].sum(),
        "big faces on the other side",
        (big[c] & ~direct[c]).sum(),
        "angle at big",
        np.round(np.degrees(np.arccos(np.clip(fwd[c][big[c]] @ U, -1, 1))).max()) if big[c].any() else "none: no face close to it",
    )
net = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT", box_score_thresh=0.3).eval().to(device.name())
lit = lambda a: a if a.mean() > 60 else (255 * (a / 255.0) ** 0.5).astype(np.uint8)  # only for finding people
IM = {c: [lit(cv2.imread(f"{w}/images/{c}{i:04d}.jpg")) for i in range(n)] for c in cams}
box = {}
rough = {}
with torch.no_grad():
    for c in cams:
        for i, im in enumerate(IM[c]):
            g = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            o = net([torch.from_numpy(g).permute(2, 0, 1).float().to(device.name()) / 255])[0]
            o = {k: v.cpu() for k, v in o.items()}
            P = (o["labels"] == 1) & (o["scores"] > 0.5)
            X = (o["labels"] == 77) & (o["scores"] > 0.4)
            m = np.zeros(im.shape[:2], np.float32)
            for k in torch.nonzero(P | X)[:, 0]:
                m = np.maximum(m, cv2.resize(o["masks"][k, 0].numpy(), (im.shape[1], im.shape[0])))
            rough[c, i] = m
            k = torch.nonzero(P)[:, 0]
            if len(k):
                b = o["boxes"][k]
                a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                j = int(a.argmax())
                box[c, i] = (b[j].numpy() * 2, float(o["scores"][k[j]]))
print("detector", round(time.time() - t0), "s; frames with a person", len(box))
del net
from transformers import Sam2VideoModel, Sam2VideoProcessor

M = f"facebook/sam2.1-hiera-{size}"
sam = Sam2VideoModel.from_pretrained(M).to(device.name(), dtype=torch.float32).eval()
P = Sam2VideoProcessor.from_pretrained(M)
mask = {}
for c in cams:
    runs = [r for d_ in (direct[c], apart[c]) for I in [np.flatnonzero(d_)] for r in np.split(I, np.flatnonzero(np.diff(I) > 2) + 1)]
    for r in runs:
        if len(r) < 3:
            continue
        H, W = IM[c][0].shape[:2]
        have = [k for k, i in enumerate(r) if big[c][i] and (c, i) in box]
        if not have:
            continue
        # several clear frames start it, not one: a hand or a turn must not lose the person
        seeds = sorted({have[int(q)] for q in np.linspace(0, len(have) - 1, min(4, len(have)))})
        S = P.init_video_session(
            video=[IM[c][i][:, :, ::-1] for i in r], inference_device=device.name(), dtype=torch.float32, video_storage_device="cpu", inference_state_device="cpu"
        )
        with torch.inference_mode():
            for k in seeds:
                P.add_inputs_to_inference_session(inference_session=S, frame_idx=k, obj_ids=1, input_boxes=[[[float(v) for v in box[c, r[k]][0]]]])
                sam(inference_session=S, frame_idx=k)
            for rev in (False, True):
                for o in sam.propagate_in_video_iterator(S, start_frame_idx=seeds[0], reverse=rev):
                    mask[c, r[o.frame_idx]] = (
                        torch.sigmoid(P.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=False)[0].squeeze().float()).cpu().numpy()
                    )
for c in cams:
    for i in range(n):
        cv2.imwrite(f"{w}/person/{c}{i:04d}.png", (mask.get((c, i), rough[c, i]) * 255).astype(np.uint8))
        cv2.imwrite(f"{w}/person/rough_{c}{i:04d}.png", (rough[c, i] * 255).astype(np.uint8))
np.savez(
    w + "/side.npz",
    **{c + "_direct": direct[c] for c in cams},
    **{c + "_apart": apart[c] for c in cams},
    **{c + "_sam": np.array([(c, i) in mask for i in range(n)]) for c in cams},
    towards=U,
)
print("all", round(time.time() - t0), "s")
