"""Where the mirror stands, by the face: one camera films it, the other its image, and half way between the two stands the glass. A phone held still
before a mirror that fills its picture has little else to tell it by. Good to about a tenth of the distance, as faces are not all one size."""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if sys.path[0].endswith("scene") else sys.path[0]

import cv2
import numpy as np

WIDE = 0.142  # an adult's face, metres; one in three is off by more than 5%


def place(marks, K, size):
    """Where a face is before a lens, in metres, from its 468 marks; None where they make no face. A reflected one serves as well: faces are alike on both sides"""
    from checks.head import check as h

    if not np.isfinite(marks[0, 0]):
        return None
    q = (marks[h.USE] - K[:2, 2]) / [K[0, 0], K[1, 1]] * 1000
    on = ((marks[h.USE] > 4) & (marks[h.USE] < np.array(size) - 4)).all(1)
    if on.mean() < 0.9:
        return None
    x, q, k = h.C[h.USE][on], q[on], np.diag([1000.0, 1000, 1])
    try:
        ok, r, v, use = cv2.solvePnPRansac(x, q, k, None, reprojectionError=12, iterationsCount=200, flags=cv2.SOLVEPNP_EPNP)
        if not ok or use is None or len(use) < 0.6 * len(q):
            return None
        r, v = cv2.solvePnPRefineLM(x[use[:, 0]], q[use[:, 0]], k, None, r, v)
    except cv2.error:
        return None
    return WIDE * v[:, 0] if v[2, 0] > 0 else None


def pairs(Z, S, G, cams, lens):
    """Instants at which one camera sees the face and the other its image: (instants, half way from the front lens to each of the two, in the room's axes).
    G: how each camera stood; lens: the back lens from the front one"""
    I, half, gap = [], [], []
    if len(cams) < 2:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3))
    near = {c: S[c + "_direct"].astype(bool) | (S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False) for c in cams}
    for i in np.flatnonzero(near[cams[0]] != near[cams[1]]):
        v = {c: place(Z[c + "_marks"][i], Z[c + "_k"], Z[c + "_size"]) for c in cams}
        if any(q is None for q in v.values()):
            continue
        a, b = (G[c][i] @ v[c] + (G["f"][i] @ lens if c == "b" else 0) for c in sorted(cams, key=lambda c: ~near[c][i]))
        I.append(i)
        half.append((a + b) / 2)
        gap.append(a - b)
    return np.array(I, int), np.array(half).reshape(-1, 3), np.array(gap).reshape(-1, 3)


def few(I, half, m, most=8):
    """A handful of them spread over the time, each the middle one of those around it, and how sure all are together, in metres"""
    if len(I) < 5:
        return np.zeros(0, int), np.zeros((0, 3)), 1.0
    far = half @ m
    part = np.array_split(np.arange(len(I)), min(most, len(I) // 5))
    k = np.array([p[np.argsort(far[p])[len(p) // 2]] for p in part])
    return I[k], half[k], max(0.02, 0.1 * float(np.median(np.abs(far))))


def agrees(C, half, gap, q, d):
    """How far the image is from where the plane q, d puts it, as a share of the way between the two: the middle picture. C: the front lens at those instants"""
    a, b = C + half + gap / 2, C + half - gap / 2
    return float(np.median(np.linalg.norm(a - 2 * (a @ q - d)[:, None] * q - b, axis=1) / np.linalg.norm(gap, axis=1)))
