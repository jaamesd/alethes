"""The pictures a learned model (LHM++) makes the whole person from: sharp ones, unlike each other, with nothing in them but the person.

.venv-scene: pick.py FOLDER      after bodyfit.py. Writes views/pick/*.png, 504 x 840 on white.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import glob
from concurrent.futures import ThreadPoolExecutor

import cv2
import dress
import numpy as np
from lay import HEAD
from scene.split import kept_out
from skin import Body

W, H = 504, 840
DIRECT, GLASS = 8, 7
SOLID, DIM = 0.55, 3.0  # a cut-out with less of its own outline filled is rags; a picture that would need more light than this shows little but noise
BARE = 0.7  # share of the head's outline that has to be the person's own for the head to be kept: half a face behind a phone spoils the other half


def fit(im):
    """As large as it goes, in the middle of white"""
    s = min(W / im.shape[1], H / im.shape[0])
    w, h = max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))
    r = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((H, W, 3), 255, np.uint8)
    out[(H - h) // 2 : (H - h) // 2 + h, (W - w) // 2 : (W - w) // 2 + w] = r
    return out


def outline(x, R, C, K, size):
    """The filled outline of these places in a picture, or None behind it"""
    y = (x - C) @ R.T
    if (y[:, 2] < 0.08).any():
        return None
    m = np.zeros(size, np.uint8)
    at = y[:, :2] / y[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
    cv2.fillConvexPoly(m, cv2.convexHull(at.clip(-4000, 4000).astype(np.int32)), 255)
    return m


def spread(rows, many):
    """The best, then again and again the best of those unlike what is taken: rows of (how good, what it is like, which)"""
    left, out = sorted(rows, key=lambda r: -r[0]), []
    while left and len(out) < many:
        worth = [r[0] * (1 if not out else min(1.0, min(np.linalg.norm(r[1] - o[1]) for o in out))) for r in left]
        out.append(left.pop(int(np.argmax(worth))))
    return [r[2] for r in out]


if __name__ == "__main__":
    w = os.path.abspath(sys.argv[1])
    src = w + "/views"
    if dress.bare(np.load(src + "/skin.npz")):  # no model makes up an unclothed body
        raise SystemExit("a bare chest, or none to be seen")
    V, B = dict(np.load(src + "/views.npz", allow_pickle=True)), Body(src + "/body.npz")
    own = B.b[np.arange(len(B.b)), B.w.argmax(1)]
    head = np.flatnonzero(np.array([n.startswith(HEAD) for n in B.names])[own])
    k_head, arms = B.names.index("head"), [B.names.index(b) for b in ("lowerarm01.L", "lowerarm01.R")]
    out = kept_out(V["i"])
    rows, made = {False: [], True: []}, {}
    Q = np.flatnonzero(V["has"] & ~out)
    with ThreadPoolExecutor(6) as pool:
        read = pool.map(lambda q: [cv2.imread(f"{src}/{k}/{V['name'][q]}.png", f) for k, f in (("rgb", 1), ("person", 0), ("use", 0))], Q)
    for q, (im, person, use) in zip(Q, read):
        keep = np.minimum(person, cv2.erode(use, np.ones((5, 5), np.uint8)))
        hm = outline(B.at(int(V["i"][q]))[0][head], V["R"][q], V["C"][q], V["K"][q], person.shape)
        if hm is None or not hm.any():
            continue
        bare = float((keep[hm > 0] > 127).mean())
        mirror = bool(V["mirror"][q])
        if not mirror and bare < 0.9:
            continue
        if mirror and bare < BARE:  # the head, and the hair around it, down to the neck
            u, v = np.nonzero(hm.any(0))[0], np.nonzero(hm.any(1))[0]
            wide = 0.25 * (u[-1] - u[0])
            keep[: int(v[-1] - 0.05 * (v[-1] - v[0])), int(max(0, u[0] - wide)) : int(u[-1] + wide)] = 0
        many, lab, st, _ = cv2.connectedComponentsWithStats((keep > 127).astype(np.uint8))
        if many < 2:
            continue
        for j in range(1, many):
            if st[j, 4] < 0.02 * st[1:, 4].max():
                keep[lab == j] = 0
        a = cv2.GaussianBlur(keep, (0, 0), 1.2).astype(np.float32)[..., None] / 255
        v, u = np.nonzero(keep > 127)
        x0, x1, y0, y1 = u.min(), u.max() + 1, v.min(), v.max() + 1
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        sharp = float(np.abs(cv2.Laplacian(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.CV_32F))[cv2.resize(keep, None, fx=0.5, fy=0.5) > 200].mean())
        whole = float((keep > 127).sum()) / max(1.0, cv2.contourArea(cv2.convexHull(np.c_[u, v].astype(np.int32))))
        if whole < SOLID:
            continue
        tone = np.median(im[(keep > 200) if mirror else (keep > 200) & (hm > 0)], 0) + 1.0
        T = B.turn[int(V["i"][q])]
        at = B.at(int(V["i"][q]))[0]
        side = lambda b: T[b].T @ (lambda d: d / np.linalg.norm(d))(V["C"][q] - at[own == b].mean(0))  # which side of a part the lens sees
        like = np.r_[side(k_head) / 0.35, *([side(a_) / 0.8 for a_ in arms] if mirror else [])]
        area = float((keep > 127).mean())
        rows[mirror].append((sharp * area**0.5 * (0.5 + bare if not mirror else 1.0) * (0.3 + whole), like, q, tone))
        made[q] = lambda gain, im=im, a=a, box=(x0, x1, y0, y1): fit(((im * gain).clip(0, 255) * a + 255 * (1 - a))[box[2] : box[3], box[0] : box[1]].astype(np.uint8))
    # one light for all of them: by the face's colour where it shows, by brightness alone in the glass
    tones = np.array([r[3] for r in rows[False]]) if rows[False] else np.zeros((0, 3))
    want = np.median(tones[tones.mean(1) >= np.percentile(tones.mean(1), 60)], 0) if len(tones) else np.full(3, 110.0)
    gain = {}
    for m in rows:
        kept = []
        for good, like, q, tone in rows[m]:
            gain[q] = want / tone if not m else np.full(3, max(1.0, 0.75 * want.mean() / tone.mean()))
            if gain[q].max() <= DIM:
                kept.append((good / max(1.0, gain[q].mean()) ** 1.5 / (1 + 3 * np.log(gain[q] / gain[q].mean()).std()), like, q))
        rows[m] = kept
    os.makedirs(src + "/pick", exist_ok=True)
    for f in glob.glob(src + "/pick/*.png"):
        os.remove(f)
    took = {m: spread(rows[m], n) for m, n in ((False, DIRECT), (True, GLASS))}
    for q in took[False] + took[True]:
        cv2.imwrite(f"{src}/pick/{V['name'][q]}.png", made[q](gain[q]))
    print("pictures for the whole person: direct", len(took[False]), "in the glass", len(took[True]), "of", len(rows[False]), len(rows[True]))
