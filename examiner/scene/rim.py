"""Where a mirror ends, told by pictures that sweep across its edge.

Learned depth falls all at once from the room in the glass to the frame or wall before it. That line lies on the mirror's plane, so every picture has it at the
same place there; an edge of something reflected moves from picture to picture, and one in the room before the mirror does too.
"""

import os

import numpy as np

CELL, REACH = 0.005, 0.8


def grid(ref, h, v):
    """Points of the mirror's plane, rows going down and columns to the right, CELL apart"""
    a = np.arange(-REACH, REACH, CELL) + CELL / 2
    return ref + a[None, :, None] * h + a[:, None, None] * v


def crossing(e, side, box, least=1.5, inner=0.04, outer=0.03):
    """Where one picture has the edge on a side (0 left, 1 top, 2 right, 3 bottom) and how far off it takes what is beyond, or None.
    e: learned depth over the plane's, on `grid`; nan where the picture does not reach. box: the glass so far, in metres"""
    a = np.log(e.T if side % 2 else e)
    a = a if side >= 2 else a[:, ::-1]
    lo, hi = box[1 - side % 2], box[3 - side % 2]
    c = np.arange(-REACH, REACH, CELL) + CELL / 2
    a = a[(c > lo) & (c < hi)]
    if len(a) < 10:
        return None
    m, n, gap = int(inner / CELL), int(outer / CELL), 1
    w = np.lib.stride_tricks.sliding_window_view(a, m + n + 2 * gap, 1)
    if w.shape[1] == 0:
        return None
    fall = w[..., :m].mean(-1) - w[..., m + 2 * gap :].mean(-1)
    some = np.isfinite(fall).any(1)
    if some.sum() < 10:
        return None
    fall, w = np.where(np.isfinite(fall), fall, -9)[some], w[some]
    k = fall.argmax(1)
    r = np.arange(len(k))
    sharp = fall[r, k] > np.log(least)
    if sharp.sum() < 10:
        return None
    at = int(np.median(k[sharp]))
    able = fall[:, at] > -9
    k, r = k[sharp], r[sharp]
    if (abs(k - at) * CELL <= 0.015).sum() < max(10, 0.5 * able.sum()) or np.median(abs(k - at)) * CELL > 0.01:
        return None  # not a straight line along the side
    x = c[0] - CELL / 2 + (at + m + gap) * CELL
    return (x if side >= 2 else -x), float(np.exp(np.median(w[r, k][:, m + 2 * gap :])))


def edges(pictures, box, near=0.015, off=2.4):
    """The glass's edges, left top right bottom, nan where none was filmed. pictures: `e` of each, as in `crossing`"""
    out = np.full(4, np.nan)
    for side in range(4):
        sg = 1 if side >= 2 else -1
        # what was followed in the glass lies inside it, so a fall further in is of something reflected
        got = np.array([g for g in (crossing(e, side, box) for e in pictures) if g and (g[0] - box[side]) * sg > -0.01])
        if len(got) < 3:
            continue
        x = got[:, 0]
        best = x[(abs(x[:, None] - x[None]) < near).sum(1).argmax()]
        same = abs(x - best) < near
        if same.sum() < max(3, 0.6 * len(x)) or np.median(got[same, 1]) > off:
            continue
        out[side] = float(np.median(x[same]))
    return out


def ends(w, unit):
    """For the viewer: a point on each edge that was filmed, in the scene's own unit, and which way the glass ends there"""
    at = f"{w}/glass_rect.npz"
    g = dict(np.load(at)) if os.path.exists(at) else {}
    if "edge" not in g or not np.isfinite(g["edge"]).any():
        return {}
    out = [-g["h"], -g["v"], g["h"], g["v"]]
    return {"edges": [dict(at=((g["ref"] + e * axis) / unit).round(5).tolist(), out=o.round(5).tolist()) for e, o, axis in zip(g["edge"], out, [g["h"], g["v"]] * 2) if np.isfinite(e)]}
