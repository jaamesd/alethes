"""What each point of the person in the mirror is: hand, hair, face, clothes, or nothing of theirs. Sapiens 2 (Meta) names the parts of a
body; Grounding DINO and SAM 2 find the chair they sit in, which every outline of a person takes in, and SAM 2 follows it to the pictures in which it was not found.

.venv-scene: parts.py FOLDER      after people.py. Writes parts/NAME.png for the pictures of the mirror: the number of the part
(Sapiens 2's: 0 nothing, 6 and 15 the person's own left and right hand), 100 for a chair.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import time

import cv2
import numpy as np
import torch
from PIL import Image

from scene.hands import lit

CHAIR = 100
SKIN = [2, 3, 4, 6, 7, 11, 15, 16, 20, 22, 24, 25, 26, 27, 28]  # what no chair is taken for
SEAT = "an office chair. a chair back."
OTHER = "a toilet."  # asked for a chair alone it takes one for a chair, but that stands still and belongs to the room


def chair_of(boxes, sure, masks, k):
    """Where the chair is: outlines that hold little of what is surely the person's"""
    out = np.zeros(k.shape, bool)
    own = np.isin(k, SKIN)
    for b, s, m in zip(boxes, sure, masks):
        if s < 0.3 or not 0.01 < m.mean() < 0.6 or (m & own).sum() > 0.15 * m.sum():
            continue
        out |= m & ~own
    return out


def same_place(a, b):
    """Which of the boxes a lie where one of the boxes b does"""
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    both = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None).prod(-1)
    size = lambda q: (q[..., 2:] - q[..., :2]).prod(-1)
    return (both / (size(a) + size(b) - both)).max(1) > 0.5


def main_part(m):
    """The mask without its small pieces: another chair in the room stands still and belongs to it"""
    n, l, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    size = stats[:, cv2.CC_STAT_AREA].astype(float)
    size[0] = 0
    return np.isin(l, np.flatnonzero(size >= 0.3 * size.max())) & m if n > 1 else m


def runs(numbers, gap=15):
    """Stretches of picture numbers without a long pause, as lists of places in `numbers`"""
    cut = np.flatnonzero(np.diff(numbers) > gap) + 1
    return [r.tolist() for r in np.split(np.arange(len(numbers)), cut) if len(r)]


def follow(video, ready, pictures, found, dev, seeds=3):
    """The chair in every picture of one stretch, followed forwards and back from the pictures that show most of it"""
    order = [k for k in np.argsort([-m.mean() for m in found])[:seeds].tolist() if found[k].any()]
    if not order:
        return [np.zeros_like(m) for m in found]
    s = ready.init_video_session(video=pictures, inference_device=dev, video_storage_device="cpu", dtype=torch.float32)
    got = [np.zeros_like(m) for m in found]
    with torch.no_grad():
        for k in sorted(order):
            ready.add_inputs_to_inference_session(inference_session=s, frame_idx=k, obj_ids=1, input_masks=found[k][None])
            video(inference_session=s, frame_idx=k)
        for back, first in ((False, min(order)), (True, max(order))):
            for o in video.propagate_in_video_iterator(s, start_frame_idx=first, reverse=back):
                m = ready.post_process_masks([o.pred_masks], original_sizes=[[s.video_height, s.video_width]], binarize=False)[0][0, 0]
                got[o.frame_idx] |= m.float().cpu().numpy() > 0
    return got


if __name__ == "__main__":
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor, Sapiens2ForSemanticSegmentation

    w, t0, dev = os.path.abspath(sys.argv[1]), time.time(), "mps"
    os.makedirs(w + "/parts", exist_ok=True)
    S = np.load(w + "/side.npz")
    cams = [k[0] for k in S.files if k.endswith("_direct")]
    names = [f"{c}{i:04d}" for c in cams for i in np.flatnonzero(~S[c + "_direct"].astype(bool) & ~(S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False))]
    body = Sapiens2ForSemanticSegmentation.from_pretrained("facebook/sapiens2-seg-0.8b", dtype=torch.float16).eval().to(dev)
    D, M = "IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-large"
    dino, look = AutoModelForZeroShotObjectDetection.from_pretrained(D).eval().to(dev), AutoProcessor.from_pretrained(D)
    sam, cut = Sam2Model.from_pretrained(M).eval().to(dev), Sam2Processor.from_pretrained(M)
    mean, dev_ = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
    done, found, toilets = [], {}, 0

    def found_as(pic, text):
        y = look(images=pic, text=text, return_tensors="pt").to(dev)
        return look.post_process_grounded_object_detection(dino(**y), y.input_ids, threshold=0.3, text_threshold=0.2, target_sizes=[pic.size[::-1]])[0]

    for a in names:
        im = cv2.imread(f"{w}/images/{a}.jpg")
        if im is None:
            continue
        H, W = im.shape[:2]
        rgb = lit(im)[:, ::-1, ::-1].copy()  # turned back from the mirror's way round, or left and right would change places
        x = torch.from_numpy((cv2.resize(rgb, (768, 1024)).astype(np.float32) - mean) / dev_).permute(2, 0, 1)[None].to(dev, torch.float16)
        with torch.no_grad():
            k = body(pixel_values=x).logits[0].float().argmax(0).byte().cpu().numpy()
            k = cv2.resize(k, (W, H), interpolation=cv2.INTER_NEAREST)
            pic = Image.fromarray(rgb)
            r = found_as(pic, SEAT)
            if len(r["boxes"]):  # the same place may go by the other name once both are asked for; that name alone says little, in the dark it is given to people and phones
                q = found_as(pic, SEAT + " " + OTHER)
                still = same_place(r["boxes"].cpu(), [b for b, t in zip(q["boxes"].cpu().tolist(), q.get("text_labels", q["labels"])) if "toilet" in str(t)])
                toilets += bool(still.any())
                r = {n: r[n][torch.as_tensor(~still, device=r[n].device)] for n in ("boxes", "scores")}
            if len(r["boxes"]):
                z = cut(images=pic, input_boxes=[r["boxes"].cpu().tolist()], return_tensors="pt").to(dev)
                m = cut.post_process_masks(sam(**z, multimask_output=False).pred_masks.cpu(), z["original_sizes"].cpu())[0][:, 0].numpy() > 0
                seat = chair_of(r["boxes"], r["scores"].cpu().numpy(), m, k)
                if seat.any():
                    found[a] = main_part(seat)
                k[seat] = CHAIR
        cv2.imwrite(f"{w}/parts/{a}.png", k[:, ::-1])
        done.append(a)
    del body, dino, sam
    torch.mps.empty_cache()
    if toilets > len(found):  # the few chairs left are the same thing under another name
        for a in found:
            k = cv2.imread(f"{w}/parts/{a}.png", 0)
            k[k == CHAIR] = 0
            cv2.imwrite(f"{w}/parts/{a}.png", k)
        found = {}
    seats, more = len(found), 0
    if found:
        video, ready = Sam2VideoModel.from_pretrained(M).eval().to(dev), Sam2VideoProcessor.from_pretrained(M)
        for c in cams:
            own = [a for a in done if a[0] == c]
            for r in runs(np.array([int(a[1:]) for a in own])) if own else []:
                r = [own[j] for j in r]
                if not any(a in found for a in r):
                    continue
                pics = [Image.fromarray(lit(cv2.imread(f"{w}/images/{a}.jpg"))[:, ::-1, ::-1]) for a in r]
                empty = np.zeros(pics[0].size[::-1], bool)
                for a, m in zip(r, follow(video, ready, pics, [found.get(a, empty) for a in r], dev)):
                    k = cv2.imread(f"{w}/parts/{a}.png", 0)[:, ::-1].copy()
                    body_ = np.isin(k, SKIN)
                    if not m.any() or (m & body_).sum() > 0.15 * m.sum():
                        continue
                    new = m & ~body_ & (k != CHAIR)
                    more += new.mean() > 0.01
                    k[new] = CHAIR
                    cv2.imwrite(f"{w}/parts/{a}.png", k[:, ::-1])
    print(len(names), "pictures of the mirror,", seats, "with a chair,", toilets, "with a toilet, more of it by following in", int(more), ",", round(time.time() - t0), "s")
