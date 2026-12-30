"""The person's outline in the mirror, and what hangs before the glass. Both follow from where things must stand:
the head's place is known from the camera that films it directly, and nothing nearer than the mirror is a reflection.

.venv-scene: reflected.py FOLDER      after scale.py. Writes glass/<picture>.png (the person) and near/<picture>.png.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
import time

import cv2
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

from shared import device
from mirror import BODY, HEAD_AT as HEAD, Mirror

w = sys.argv[1]
t0 = time.time()
if not len(np.load(w + "/poses.npz")["mirror"]):
    raise SystemExit(print("no mirror"))
G = Mirror(w)
S = np.load(w + "/side.npz")
E = np.load(w + "/deep.npz")
D = {k: d for k, d in zip(E["names"], E["depth"])}
Sc = np.load(w + "/scale.npz")
scale = {(int(a), int(b)): v for (a, b), v in zip(Sc["keys"], Sc["v"])}
for f in ("glass", "near"):
    os.makedirs(f"{w}/{f}", exist_ok=True)
# neck, shoulders and chest, in face widths about the middle of the face
TRUNK = np.array([(-0.9, 1.25, 0.6), (0.9, 1.25, 0.6), (-0.5, 1.7, 0.4), (0.5, 1.7, 0.4), (0, 1.5, 0.35), (-1.1, 1.9, 0.6), (1.1, 1.9, 0.6), (0, 2.3, 0.4)])
a_, b_, c_ = BODY
HOLD = np.array([(x * (a_ + 0.010), y, -c_ / 2) for x in (-1, 1) for y in (0.02, 0.045, 0.065)])  # where fingers come round the phone

# the nearest reflection is the phone's own, twice as far off as the mirror: what is well short of that is really there
BEFORE = 1.4
MOST = 48  # pictures followed at once, which bounds the memory


def inside(uv, W, H, edge=12):
    return np.isfinite(uv).all(1) & (uv > edge).all(1) & (uv < [W - edge, H - edge]).all(1)


IM, yes, no, dist, how, line = {}, {}, {}, {}, {}, {}
for j, c in enumerate(G.cams):
    W, H = G.size[j]
    for i in np.flatnonzero(~S[c + "_direct"] & ~S[c + "_apart"]):
        im = cv2.imread(f"{w}/images/{c}{i:04d}.jpg")
        IM[j, i] = im if im.mean() > 60 else (255 * (im / 255.0) ** 0.5).astype(np.uint8)
        d = cv2.resize(D[f"{c}{i:04d}"], (W, H), interpolation=cv2.INTER_LINEAR)
        take = lambda uv: d[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        ph, phz = G.see(j, i, G.body(i))
        phone = G.fill(j, ph) > 0
        uv, z = G.see(j, i, G.head(i, np.r_[HEAD, TRUNK]))
        ok = inside(uv, W, H)
        ok[ok] &= ~phone[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        s = scale.get((j, i))
        if s is not None and s[3]:
            z_ = 1 / np.clip(s[0] / d + s[1], 1 / 14.0, None)
            how[j, i] = "room"
            line[j, i] = s[:2]
        elif (ok[: len(HEAD)]).sum() >= 2 and G.known[i]:
            q = np.flatnonzero(ok[: len(HEAD)])
            z_ = d * np.median(z[q] / take(uv[q]))
            how[j, i] = "head"
            line[j, i] = (np.median(take(uv[q]) / z[q]), 0.0)
        else:
            continue
        far = G.plane(j, i, 1)
        dist[j, i] = z_
        # the depth has to say what the geometry says, or something else is in the way there
        zz = np.full(len(uv), np.nan)
        zz[ok] = z_[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        rough = cv2.imread(f"{w}/person/rough_{c}{i:04d}.png", 0)
        there = np.ones(len(uv), bool)
        there[ok] = rough[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] > 127
        there[: len(HEAD)] |= rough.max() < 128  # a person the detector missed altogether is still where the geometry says
        good = ok & there & (np.abs(zz / z - 1) < np.r_[np.full(len(HEAD), 0.2), np.full(len(TRUNK), 0.15)]) & G.known[i]
        hu, hz = G.see(j, i, G.phone(i, HOLD))
        h_ = inside(hu, W, H)
        h_[h_] &= np.abs(z_[hu[h_, 1].astype(int), hu[h_, 0].astype(int)] / hz[h_] - 1) < 0.12
        hu = hu[h_]
        if c == "b":  # the fingers lie across the phone's dark back: the warm, bright places on it
            gu, _ = G.see(j, i, G.phone(i, [(x, y, -c_) for x in np.linspace(-a_, a_, 7) for y in np.linspace(-0.2 * b_, b_, 9)]))
            gu = gu[inside(gu, W, H)]
            q = cv2.blur(IM[j, i], (9, 9))[gu[:, 1].astype(int), gu[:, 0].astype(int)].astype(float)
            q = np.flatnonzero((q[:, 2] > 1.2 * q[:, 1]) & (q[:, 1] > q[:, 0]) & (q[:, 2] > 90) & (q.max(1) < 245))
            hu = np.r_[hu, gu[q[np.linspace(0, len(q) - 1, 3).astype(int)]]] if len(q) >= 5 else hu
        yes[j, i] = np.r_[uv[good], hu]
        near = (z_ < BEFORE * far) & np.isfinite(far)
        near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        cv2.imwrite(f"{w}/near/{c}{i:04d}.png", near * 255)
        out = [ph.mean(0)] if inside(ph.mean(0)[None], W, H)[0] else []
        k, lab, st, _ = cv2.connectedComponentsWithStats(near)
        for q in np.argsort(-st[1:, 4])[:2] + 1:
            if st[q, 4] > 4000:
                e = cv2.distanceTransform((lab == q).astype(np.uint8), cv2.DIST_L2, 5)
                out.append(np.array(np.unravel_index(e.argmax(), e.shape))[::-1])
        if (rough > 127).mean() > 0.03:  # and what stands beside the person at chest height
            q = (rough < 30) & (near == 0)
            q[: int(np.nanmax(uv[: len(HEAD), 1].clip(0, H - 1))) if ok[: len(HEAD)].any() else H // 2] = False
            k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode(q.astype(np.uint8), np.ones((9, 9), np.uint8)))
            for q in np.argsort(-st[1:, 4])[:2] + 1:
                if st[q, 4] > 6000:
                    e = cv2.distanceTransform((lab == q).astype(np.uint8), cv2.DIST_L2, 5)
                    out.append(np.array(np.unravel_index(e.argmax(), e.shape))[::-1])
        no[j, i] = np.array(out, float).reshape(-1, 2)
print("mirror pictures", len(IM), "with distances", len(dist), {k: sum(v == k for v in how.values()) for k in ("room", "head")}, round(time.time() - t0), "s", flush=True)
k_ = sorted(line)
np.savez(w + "/glass.npz", keys=np.array(k_, int).reshape(-1, 2), v=np.array([line[k] for k in k_], float).reshape(-1, 2))
M = "facebook/sam2.1-hiera-base-plus"
sam = Sam2VideoModel.from_pretrained(M).to(device.name(), dtype=torch.float32).eval()
P = Sam2VideoProcessor.from_pretrained(M)
made = 0
for j, c in enumerate(G.cams):
    I = np.array(sorted(i for d, i in IM if d == j), int)
    runs = np.split(I, np.flatnonzero(np.diff(I) > 2) + 1) if len(I) else []
    for run in [q for r in runs for q in np.array_split(r, -(-len(r) // MOST))]:
        torch.mps.empty_cache()
        have = [k for k, i in enumerate(run) if len(yes.get((j, i), ())) >= 2]
        if len(run) < 3 or not have:
            continue
        # told afresh about every half second, from the picture with the most to go by
        seeds = sorted({max(part, key=lambda k: len(yes[j, run[k]])) for part in np.array_split(have, max(1, min(len(have), len(run) // 7)))})
        H, W = IM[j, run[0]].shape[:2]
        V = P.init_video_session(
            video=[IM[j, i][:, :, ::-1] for i in run], inference_device=device.name(), dtype=torch.float32, video_storage_device="cpu", inference_state_device="cpu"
        )
        with torch.inference_mode():
            for k in seeds:
                a, b = yes[j, run[k]], no[j, run[k]]
                P.add_inputs_to_inference_session(
                    inference_session=V, frame_idx=int(k), obj_ids=1,
                    input_points=[[np.r_[a, b].astype(float).tolist()]], input_labels=[[[1] * len(a) + [0] * len(b)]],
                )
                sam(inference_session=V, frame_idx=int(k))
            for back in (False, True):
                for r in sam.propagate_in_video_iterator(V, start_frame_idx=int(seeds[0]), reverse=back):
                    a = torch.sigmoid(P.post_process_masks([r.pred_masks], original_sizes=[[H, W]], binarize=False)[0].squeeze().float())
                    cv2.imwrite(f"{w}/glass/{c}{run[r.frame_idx]:04d}.png", (a.cpu().numpy() * 255).astype(np.uint8))
        made += len(run)
print("with the person outlined", made, round(time.time() - t0), "s")
# where the person or the phone is seen in the mirror there is glass: often far more of it than the room's points showed
GL = dict(np.load(w + "/glass_rect.npz"))
ends = []
for (j, i), z_ in dist.items():
    c = G.cams[j]
    me = cv2.imread(f"{w}/glass/{c}{i:04d}.png", 0)
    if me is None:
        continue
    rough = cv2.imread(f"{w}/person/rough_{c}{i:04d}.png", 0)
    far = G.plane(j, i, 1)
    q = cv2.erode(((me > 200) & (rough > 127)).astype(np.uint8), np.ones((9, 9), np.uint8))[::6, ::6] > 0
    q &= (np.isfinite(far) & (z_ > 1.6 * far))[::6, ::6]
    if q.sum() < 60:
        continue
    hit = G.touch(j, i, 6)[q] - GL["ref"]
    ends.append(np.r_[np.percentile(hit @ GL["h"], [2, 98]), np.percentile(hit @ GL["v"], [2, 98])])
if len(ends) >= 10:
    e = np.sort(np.array(ends), 0)
    k = max(4, len(e) // 20)  # several pictures have to agree
    I, O = GL.get("sure", GL["inner"]), GL["outer"]
    new = [max(min(I[0], e[k, 0]), O[0]), max(min(I[1], e[k, 2]), O[1]), min(max(I[2], e[-1 - k, 1]), O[2]), min(max(I[3], e[-1 - k, 3]), O[3])]
    print("surely glass cm", np.round(100 * np.array(I)), "with the person seen in it", np.round(100 * np.array(new)))
    np.savez(w + "/glass_rect.npz", **{**GL, "sure": I, "inner": new})
