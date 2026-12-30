"""The skeleton's body laid into the pictures: how far each pixel of it is, and which of its skin was filmed, in what colour.

.venv-scene: lay.py FOLDER      after bodyfit.py. Corrects views/depth below the neck and writes views/skin.npz. What no picture shows is left out.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import time
from multiprocessing import get_context

import cv2
import numpy as np
from skin import Body
from scene.split import kept_out

CELL = 4  # pixels of the picture to one of the depth drawn here
HEAD = ("head", "jaw", "special", "oris", "tongue", "levator", "eye", "orbic", "tempor", "oculi", "risor", "neck02", "neck03")


def sample(B, step=0.0045, seed=0):
    """Places evenly over the skin at rest: corners and shares of the face each lies on, and its normal"""
    f = B.faces
    a, b, c = (B.rest[f[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    rng = np.random.default_rng(seed)
    many = int(area.sum() / step**2)
    t = np.sort(rng.choice(len(f), many, p=area / area.sum()))
    u, v = np.sqrt(rng.random(many)), rng.random(many)
    return f[t], np.stack([1 - u, u * (1 - v), u * v], 1), n[t] / (2 * area[t, None] + 1e-12)


def posed(B, i, tri, bary):
    x = B.at(i)[0]
    p = x[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return np.einsum("mk,mkj->mj", bary, p), n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def draw(x, n, R, C, K, H, W):
    """Nearest skin per cell, and which samples are the ones seen there"""
    y, m = (x - C) @ R.T, n @ R.T
    z = np.maximum(y[:, 2], 1e-3)
    u, v = np.floor((K[0, 0] * y[:, 0] / z + K[0, 2]) / CELL).astype(int), np.floor((K[1, 1] * y[:, 1] / z + K[1, 2]) / CELL).astype(int)
    ok = (y[:, 2] > 0.06) & (u >= 0) & (v >= 0) & (u < W // CELL) & (v < H // CELL)
    d = np.full((H // CELL, W // CELL), np.inf)
    np.minimum.at(d, (v[ok], u[ok]), y[ok, 2])
    d = cv2.erode(np.where(np.isfinite(d), d, 1e3).astype(np.float32), np.ones((3, 3), np.uint8))  # close up the samples lie apart
    see = ok & ((m * y).sum(1) < -0.15 * np.linalg.norm(y, axis=1))
    see[see] &= y[see, 2] < d[v[see], u[see]] + 0.02
    return d, see, u, v


def one(q):
    a, i, R, C, K = str(V["name"][q]), int(V["i"][q]), V["R"][q], V["C"][q], V["K"][q]
    H, W = 1280, 720
    x, n = posed(B, i, tri, bary)
    d, see, u, v = draw(x, n, R, C, K, H, W)
    person = cv2.imread(f"{src}/person/{a}.png", 0)
    use = cv2.imread(f"{src}/use/{a}.png", 0)
    # the head keeps the depth stand.py gave it: hair and features are the person's own, not the model's
    dh = np.full(d.shape, 1e3, np.float32)
    k = see & head
    np.minimum.at(dh, (v[k], u[k]), ((x[k] - C) @ R.T)[:, 2].astype(np.float32))
    top = cv2.dilate((dh < d + 0.03).astype(np.uint8) * (d < 100), np.ones((3, 3), np.uint8)) > 0
    at = f"{src}/depth/{a}.npy"
    D = np.load(at).astype(np.float32) if os.path.exists(at) else np.zeros((H // 2, W // 2), np.float32)
    big = cv2.resize(d, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)
    whole = cv2.resize((d < 100).astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_LINEAR) > 0.99
    notop = cv2.resize(top.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_LINEAR) < 0.01
    p = person[::2, ::2] > 127
    # above the shoulders' line pixels off the model are hair; below it, off the model nobody knows
    below = np.zeros_like(p)
    if head.any() and (see & head).any():
        low = np.percentile(v[see & head], 97) * CELL // 2
        below[int(low) :] = True
    else:
        below[:] = True
    new = np.where(p & whole & notop, big, np.where(p & below & notop, 0, D))
    new[(use[::2, ::2] < 128) & p] = 0
    np.save(at, new.astype(np.float16))
    im = cv2.imread(f"{src}/rgb/{a}.png")[:, :, ::-1]
    in_ = see.copy()
    uu, vv = np.clip(u * CELL + CELL // 2, 0, W - 1), np.clip(v * CELL + CELL // 2, 0, H - 1)
    in_[in_] &= (person[vv[in_], uu[in_]] > 200) & (use[vv[in_], uu[in_]] > 200)
    k = np.flatnonzero(in_)
    return q, k.astype(np.int32), im[vv[k], uu[k]].astype(np.uint8), float(np.mean(np.abs(np.where(p & whole & notop & (D > 0), big - D, np.nan)[p & whole & notop & (D > 0)])) if (p & whole & notop & (D > 0)).any() else np.nan)


def start(w):
    global src, V, B, tri, bary, rest_n, head
    cv2.setNumThreads(1)
    src = w + "/views"
    V = dict(np.load(src + "/views.npz", allow_pickle=True))
    B = Body(src + "/body.npz")
    tri, bary, rest_n = sample(B)
    own = B.b[np.arange(len(B.b)), B.w.argmax(1)][tri[np.arange(len(tri)), bary.argmax(1)]]
    head = np.array([n.startswith(HEAD) for n in B.names])[own]


if __name__ == "__main__":
    w, t0 = os.path.abspath(sys.argv[1]), time.time()
    start(w)
    out = set(np.flatnonzero(kept_out(V["i"])).tolist())
    Q = [q for q in range(len(V["name"])) if V["has"][q]]
    many, tone, off = np.zeros(len(tri)), np.zeros((len(tri), 2, 4)), []
    with get_context("spawn").Pool(6, start, (w,)) as pool:
        for q, k, c, e in pool.imap_unordered(one, Q, 4):
            off.append(e)
            if q in out:
                continue
            many[k] += 1
            c = c / 255.0
            g = np.clip(c.max(1) - 0.05, 0.002, 0.5) ** 2 * (c.max(1) < 0.97)  # a dark picture knows the colour badly, a blown-out one not at all
            tone[k, V["cam"][q]] += np.c_[c * g[:, None], g]
    keep = many >= 2
    x = np.einsum("mk,mkj->mj", bary, B.rest[tri])
    np.savez(src + "/skin.npz", x=x[keep].astype(np.float32), n=rest_n[keep].astype(np.float32), tone=tone[keep].astype(np.float32), head=head[keep], times=many[keep])
    print(len(Q), "pictures; skin filmed", round(float(keep.mean()), 2), "of all, arms' and body's", int((keep & ~head).sum()), "places; learned depth was off by cm", round(100 * float(np.nanmedian(off)), 1), round(time.time() - t0), "s")
