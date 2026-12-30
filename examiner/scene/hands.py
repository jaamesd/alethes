"""Arms and hands in every picture through the mirror, the hand round the phone included, and the hands the other camera films directly. RTMW (OpenMMLab, Apache-2.0).

.venv-pose: hands.py FOLDER      after views.py. Writes views/hands.npz: the 133 points of COCO-WholeBody, and how sure each is.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import time

import cv2
import numpy as np
from scene.frame import well_inside


def clear(kp, s, edge=None):
    """What may be believed of a picture filmed from close by: hands that are in it. The arms it names there lie outside it, and are guesses"""
    out = np.zeros_like(s)
    inside = well_inside(kp, edge)  # what lies outside is put on the rim, and surely so
    for a in (91, 112):
        p = slice(a, a + 21)
        if ((s[p] > 2.5) & inside[p]).sum() >= 12:
            out[p] = s[p] * inside[p]
    return out


def lit(im):
    """A picture taken for the screen in the mirror, as if it had been taken for the room"""
    g = im.astype(np.float32) / 255
    return (np.clip(g * min(0.6 / np.clip(np.percentile(g, 80), 0.02, 1), 6), 0, 1) ** 0.7 * 255).astype(np.uint8)


if __name__ == "__main__":
    from rtmlib import Wholebody

    src, t0 = os.path.abspath(sys.argv[1]) + "/views", time.time()
    V = np.load(src + "/views.npz", allow_pickle=True)
    edges = V["edge"] if "edge" in V.files else None
    pose = Wholebody(mode="performance", to_openpose=False, backend="onnxruntime", device="cpu").pose_model
    q_, kp_, s_ = [], [], []
    for q in range(len(V["name"])):
        im, who = cv2.imread(f"{src}/rgb/{V['name'][q]}.png"), cv2.imread(f"{src}/person/{V['name'][q]}.png", 0)
        y, x = np.nonzero(who > 127) if who is not None else ([], [])
        if len(x) < 2000:
            continue
        kp, s = pose(lit(im), bboxes=[[x.min(), y.min(), x.max(), y.max()]])
        s = s[0] if V["mirror"][q] else clear(kp[0], s[0], edges[q] if edges is not None else None)
        if not s.any():
            continue
        q_.append(q)
        kp_.append(kp[0])
        s_.append(s)
    np.savez(src + "/hands.npz", q=np.array(q_, int), kp=np.array(kp_, np.float32).reshape(-1, 133, 2), s=np.array(s_, np.float32).reshape(-1, 133))
    print(int(V["mirror"][q_].sum()), "pictures through the mirror, hands in", int((~V["mirror"][q_]).sum()), "direct ones,", round(time.time() - t0), "s")
