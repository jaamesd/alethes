"""What of a picture was really filmed. film.py and tiewall.py shrink pictures to one focal length; what then lies beyond the film is only its last pixel, repeated."""

import os

import cv2
import numpy as np


def zooms(T, P, side, cams):
    """By how much each picture was shrunk: (camera, instant)"""
    n = len(T["t"])
    told = T["zoomed"] if "zoomed" in T.files else np.ones((2, n))
    out = np.stack([told["fb".index(c)] for c in cams]).astype(float)
    if "zoomed" in P.files:  # the pictures of the wall once more
        for j, c in enumerate(cams):
            near = ~side[c + "_direct"].astype(bool) & ~(side[c + "_apart"].astype(bool) if c + "_apart" in side.files else False)
            out[j] *= np.where(near, P["zoomed"][j], 1)
    return out


def on_lens(pictures, flat=0.02, steady=0.006, same=0.85, least=0.004, sharp=2.8):
    """What sits on the lens, a finger mostly: True there, or None. It never gets sharp, and its soft rim stays where it is whatever goes past.
    A plain ceiling is as flat, but has no rim that stays; a plain shirt has one, at its collar, but one that gets sharp. How far it goes is told by its shading, which always runs the same way."""
    w, h = 90, 160
    small = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA)
    slope = lambda q: [small(cv2.Sobel(q, cv2.CV_32F, *k)) for k in ((1, 0), (0, 1))]
    steep = lambda q, s: (lambda b: np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)) / 8)(cv2.GaussianBlur(q, (0, 0), s))
    G, U, fine = [], [], []
    for n, x in enumerate(pictures):
        H, W = x.shape[:2]
        l = cv2.resize(x, (4 * w, 4 * h), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2)
        s = cv2.GaussianBlur(l, (0, 0), 1.5)
        G.append(small(np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)) / 8 / (s + 12)))
        u = np.stack(slope(cv2.GaussianBlur(np.log(l + 12), (0, 0), 6)))
        U.append(u / np.maximum(np.linalg.norm(u, axis=0), 1e-9))
        if n % 3 == 0:  # how sharp each place is beside the broad change of light over it
            v = np.log(l + 12)
            fine.append(steep(v, 1.5) / (steep(v, 6) + 0.004))
    if len(G) < 30:
        return None
    square = lambda k: np.ones((k, k), np.uint8)
    plain = cv2.dilate(np.percentile(G, 90, axis=0), square(3)) < flat
    stays = cv2.dilate(np.percentile(G, 15, axis=0), square(9)) > steady
    oneway = np.linalg.norm(np.mean(U, 0), axis=0) > same
    fine = cv2.dilate(np.percentile(fine, 90, axis=0).astype(np.float32), square(9))  # at its sharpest thereabouts: the rim is not found to the pixel
    many, label = cv2.connectedComponents(cv2.morphologyEx(plain.astype(np.uint8), cv2.MORPH_OPEN, square(3)))
    out = np.zeros((h, w), bool)
    for k in range(1, many):
        part = label == k
        sides = [q.any() for q in (part[-1], part[0], part[:, -1], part[:, 0])]
        around = (cv2.dilate(part.astype(np.uint8), square(3)) > 0) & ~part
        if part.mean() < least or not any(sides) or around.sum() < 6 or stays[around].mean() < 0.7:
            continue
        near = (cv2.dilate(part.astype(np.uint8), square(5)) > 0) & ~part
        if np.percentile(fine[cv2.resize(near.astype(np.uint8), (4 * w, 4 * h), interpolation=cv2.INTER_NEAREST) > 0], 75) > sharp:
            continue
        _, rims = cv2.connectedComponents((oneway | part).astype(np.uint8))
        whole = np.isin(rims, np.unique(rims[part]))
        on = np.maximum.accumulate  # from its rim on to the side it comes in from
        for side, all_ in zip(sides, (on(whole, 0), on(whole[::-1], 0)[::-1], on(whole, 1), on(whole[:, ::-1], 1)[:, ::-1])):
            if side:
                out |= all_
    if not 0 < out.mean() < 0.4:
        return None
    return cv2.resize(cv2.dilate(out.astype(np.uint8), square(7)), (W, H), interpolation=cv2.INTER_LINEAR) > 0


def lens_cover(w, c):
    """What film.py found on camera c's lens, or None"""
    at = f"{w}/on_lens_{c}.png"
    return cv2.imread(at, 0) > 127 if os.path.exists(at) else None


def filmed(zoom, mid, size, rim=3, cover=None):
    """True where the picture, shrunk by `zoom` about `mid`, still shows film, and not what sits on the lens. size: (W, H)"""
    W, H = size
    if cover is not None:
        cover = cv2.resize(cover.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        s = 1 / max(zoom, 1)
        free = cv2.warpAffine(cover, np.array([[s, 0, mid[0] * (1 - s)], [0, s, mid[1] * (1 - s)]]), (W, H), flags=cv2.INTER_NEAREST) == 0
        return free & filmed(zoom, mid, size, rim)
    if zoom <= 1:
        return np.ones((H, W), bool)
    lo = np.array(mid) * (1 - 1 / zoom) + rim
    hi = lo + np.array([W, H]) / zoom - 2 * rim - 1
    v, u = np.mgrid[0:H, 0:W]
    return (u >= lo[0]) & (u <= hi[0]) & (v >= lo[1]) & (v <= hi[1])


EDGE = 4  # edge_map() keeps one place in so many pixels


def edge_map(film):
    """How far each place of a picture is from the edge of what was filmed, in pixels up to 255, small"""
    d = cv2.distanceTransform(cv2.copyMakeBorder(film.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return d[EDGE // 2 :: EDGE, EDGE // 2 :: EDGE].clip(0, 255).astype(np.uint8)


def well_inside(kp, edge, rim=12, W=720, H=1280):
    """Which points of a picture lie more than `rim` pixels within what was filmed; `edge`: its edge_map(), or None where all of it was"""
    x, y = kp[..., 0], kp[..., 1]
    ok = (x > rim) & (x < W - rim) & (y > rim) & (y < H - rim)
    if edge is not None:
        ok[ok] = edge[tuple((kp[ok][:, ::-1] / EDGE).astype(int).T)] > rim
    return ok


def passing(seen, t, gap=1.6):
    """Instants in a turn from one side to the other: too little is followed to place them, but the motion sensor carries the phone's place across from a fix before to one after"""
    firm, out = np.asarray(seen).max(0) >= 12, []
    for i in np.flatnonzero(~firm):
        a, b = np.flatnonzero(firm[:i]), np.flatnonzero(firm[i:])
        if len(a) and len(b) and t[i + b[0]] - t[a[-1]] <= gap:
            out.append(int(i))
    return out


def outlined(w, cams, n, least=0.004):
    """Instants where a picture has the person's outline, also those too few points could place"""

    def has(c, i, cover):
        at = f"{w}/person/{c}{i:04d}.png"
        return os.path.exists(at) and ((cv2.imread(at, 0) > 127) & (True if cover is None else ~cover)).mean() > least

    covers = {c: lens_cover(w, c) for c in cams}
    return [i for i in range(n) if any(has(c, i, covers[c]) for c in cams)]


def before_glass(z, ray, C, m, dd, near=0.8):
    """Where a surface z along each ray lies well before the mirror's plane: no reflection, whatever else it is"""
    to = ray @ m
    s = (dd - C @ m) / np.where(abs(to) < 1e-6, 1e-6, to)
    return z < near * np.where(s > 0, s, np.inf)
