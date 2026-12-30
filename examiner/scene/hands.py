"""Arms and hands in every picture through the mirror, the hand round the phone included. RTMW (OpenMMLab, Apache-2.0).

.venv-pose: hands.py FOLDER      after views.py. Writes views/hands.npz: the 133 points of COCO-WholeBody, and how sure each is.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import time

import cv2
import numpy as np


def lit(im):
    """A picture taken for the screen in the mirror, as if it had been taken for the room"""
    g = im.astype(np.float32) / 255
    return (np.clip(g * min(0.6 / np.clip(np.percentile(g, 80), 0.02, 1), 6), 0, 1) ** 0.7 * 255).astype(np.uint8)


if __name__ == "__main__":
    from rtmlib import Wholebody

    src, t0 = os.path.abspath(sys.argv[1]) + "/views", time.time()
    V = np.load(src + "/views.npz", allow_pickle=True)
    pose = Wholebody(mode="performance", to_openpose=False, backend="onnxruntime", device="cpu").pose_model
    q_, kp_, s_ = [], [], []
    for q in np.flatnonzero(V["mirror"]):
        im, who = cv2.imread(f"{src}/rgb/{V['name'][q]}.png"), cv2.imread(f"{src}/person/{V['name'][q]}.png", 0)
        y, x = np.nonzero(who > 127) if who is not None else ([], [])
        if len(x) < 2000:
            continue
        kp, s = pose(lit(im), bboxes=[[x.min(), y.min(), x.max(), y.max()]])
        q_.append(q)
        kp_.append(kp[0])
        s_.append(s[0])
    np.savez(src + "/hands.npz", q=np.array(q_, int), kp=np.array(kp_, np.float32).reshape(-1, 133, 2), s=np.array(s_, np.float32).reshape(-1, 133))
    print(len(q_), "pictures through the mirror,", round(time.time() - t0), "s")
