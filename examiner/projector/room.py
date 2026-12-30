"""The whole scene in 3D, also where the projector does not reach: the two cameras matched against each other by S2M2, a public stereo model,
on the geometry the pattern proved. For looking at only: no signal rests on it."""

import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field

HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SIDES = ("left", "right")
WIDE, THIN = 544, 3  # width the model sees, and which of its pixels are kept
STILL = 0.8  # pixels of disparity: less is not movement
CHANGED, TINTED = 0.25, 0.4  # of a spot's usual brightness, off from what the pattern on it explains, in brightness or in colour: something came or went there
HELD = 0.1  # how firmly the light's paths are held to nothing, as a share of how much it varies
REACH = 24  # kept spots round such a change in which a new distance is believed
AGREE, NEWEST = 2.0, 0.4  # pixels of disparity up to which a moment goes on from the one before, and what it then counts
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def model():
    sys.path.insert(0, HOME)
    from s2m2.core.model.s2m2 import S2M2

    net = S2M2(feature_channels=192, dim_expansion=1, num_transformer=2, use_positivity=True, refine_iter=3)
    net.my_load_state_dict(torch.load(os.path.join(HOME, "CH192NTR2.pth"), weights_only=True, map_location="cpu")["state_dict"])
    return net.eval().to(dev)


class Pair:
    """Both cameras turned to look the same way, so that a thing is at the same height in both"""

    def __init__(s, G):
        R, t, d = ({c: np.array(G[c][k], float) for c in SIDES} for k in ("R", "t", "dist"))
        w, h = G["left"]["size"]
        s.w = WIDE
        small = round(h * WIDE / w)
        s.h = -(-small // 32) * 32
        K = {}
        for c in SIDES:
            K[c] = np.array(G[c]["K"], float)
            K[c][:2] *= WIDE / G[c]["size"][0]
        turn = R["right"] @ R["left"].T
        shift = t["right"] - turn @ t["left"]
        R1, R2, P1, P2, *_ = cv2.stereoRectify(K["left"], d["left"], K["right"], d["right"], (WIDE, small), turn, shift.reshape(3, 1), flags=0, alpha=-1, newImageSize=(s.w, s.h))
        # the model says no disparity below nothing: what is infinitely far gets none, or everything behind some distance would be told at that distance
        P2[0, 2] = min(P2[0, 2], P1[0, 2])
        s.small, s.f, s.base = small, P1[0, 0], np.linalg.norm(shift)
        s.c = {"left": P1[:2, 2], "right": P2[:2, 2]}
        s.maps = {c: cv2.initUndistortRectifyMap(K[c], d[c], r, p, (s.w, s.h), cv2.CV_32FC1) for c, r, p in (("left", R1, P1), ("right", R2, P2))}
        # where a straightened picture has anything, less the strip in which the model sees its edge
        s.inside = {c: cv2.erode(cv2.remap(np.full((small, WIDE), 255, np.uint8), *s.maps[c], cv2.INTER_NEAREST, borderValue=0), np.ones((7, 7), np.uint8), borderValue=0) > 0 for c in SIDES}
        s.away = s.c["left"][0] - s.c["right"][0]  # disparity of what is infinitely far
        # from a straightened camera to the projector's place, where everything is told
        s.back = {c: (R[c].T @ r.T, -R[c].T @ t[c]) for c, r in (("left", R1), ("right", R2))}

    def straight(s, c, im):
        return cv2.remap(cv2.resize(im, (WIDE, s.small), interpolation=cv2.INTER_AREA), *s.maps[c], cv2.INTER_LINEAR)


@torch.inference_mode()
def match(net, a, b):
    """Disparity of picture a against b, to its right; where b shows it too and it is sure"""
    x = [torch.tensor(np.ascontiguousarray(i[..., ::-1]), device=dev).permute(2, 0, 1)[None].float() for i in (a, b)]
    d, seen, sure = (v[0, 0].float().cpu().numpy() for v in net(*x))
    return d, (seen > 0.5) & (sure > 0.5)


def thrown(seeds, slots, slot_ms):
    """The light on every colour patch of the projector's picture at each moment, linear: moments by patch rows by patch columns by RGB. A pair of cells always has
    one half lit, so all that is left of the pattern in a coarse picture is the colour of its patch"""
    colour = field.linear(field.PALETTE)
    at = lambda k: colour[field.colours(seeds[field.epoch(int(np.clip(k, 0, len(seeds) - 1)), slot_ms)])]
    return np.stack([np.mean([at(k + e) for e in (-1, 0, 1)], 0) for k in slots]).astype(np.float32)


def patch_of(X, projector):
    """The patch that lights each point: its number, or -1 beside the picture. X as told from the projector's place"""
    uv = cv2.projectPoints(X.reshape(-1, 3).astype(np.float64), np.zeros(3), np.zeros(3), np.array(projector["K"], float), np.array(projector["dist"], float))[0].reshape(*X.shape[:-1], 2)
    rows, cols = field.ROWS // field.PATCH_ROWS, field.PAIRS // field.PATCH_PAIRS
    c, r = (np.floor(uv[..., i] / n).astype(int) for i, n in ((0, 2 * field.PATCH_PAIRS * field.CELL), (1, field.PATCH_ROWS * field.CELL)))
    return np.where((c >= 0) & (c < cols) & (r >= 0) & (r < rows) & (X[..., 2] > 0), r * cols + c, -1)


def changes(seen, patch, light):
    """Where and when something moved, by the pictures: a spot that stands still is as bright as the light thrown on it says, whatever the pattern.
    seen: moments by height by width by RGB, linear and coarse. Distances alone cannot tell: matched anew for each pattern, a bare wall sways by pixels"""
    M = len(seen)
    rows, cols = light.shape[1:3]
    off, light = np.zeros(seen.shape, np.float32), light.reshape(M, -1, 3)
    for n in np.unique(patch):
        here, r, c = patch == n, n // cols, n % cols
        # its own patch, those next to it, whose light spills over, and beside the picture what the whole of it throws into the room
        by = [q * cols + w for q, w in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= q < rows and 0 <= w < cols] if n >= 0 else []
        A = np.concatenate([np.ones((M, 1)), *([light[:, q] for q in by] or [light.mean(1)])], 1).astype(np.float64)
        # a few seconds hold few different colours: left free, so many paths of light would explain away whoever passes
        hold = M * max(A[:, 1:4].var(0).mean(), 1e-9) * np.r_[1e-6, [HELD] * 3, [10 * HELD] * (A.shape[1] - 4)]
        Y, left, w = seen[:, here].astype(np.float64), np.empty((M, here.sum(), 3)), np.ones((M, 1))
        for _ in range(3):  # moments in which something is in the way teach less
            for k in range(3):
                own = hold.copy()
                own[1 + k] /= 3  # red light comes back red
                left[..., k] = Y[..., k] - A @ np.linalg.solve((A * w * w).T @ A + np.diag(own), (A * w * w).T @ Y[..., k])
            w = 1 / np.sqrt(1 + (np.abs(left).mean((1, 2))[:, None] / (3 * np.median(np.abs(left)) + 2e-4)) ** 2)
        off[:, here] = left
    usual = np.median(seen.mean(-1), 0)
    off /= (usual + 0.15 * np.median(usual) + 1e-4)[..., None]
    off -= np.median(off, axis=(1, 2), keepdims=True)  # the room's own light swells and fades everywhere at once
    off = ndimage.uniform_filter(off, (3, 3, 3, 0))
    # something red before a grey wall may be as bright as the wall
    lab, n = ndimage.label((np.abs(off.mean(-1)) > CHANGED) | (np.abs(off).mean(-1) > TINTED))
    size, long = np.bincount(lab.ravel(), minlength=n + 1), np.array([0] + [b[0].stop - b[0].start for b in ndimage.find_objects(lab)])
    real = (long >= 4) & (size >= 40 * np.maximum(long, 1))
    real[0] = False
    return real[lab]


def about(change, reach=REACH):
    """The surroundings of a change, and the moments next to it"""
    round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    return ndimage.maximum_filter1d(np.stack([cv2.dilate(c.astype(np.uint8), round_) for c in change]), 5, axis=0) > 0


def steadied(inv, sure, step):
    """Distances that run on from moment to moment while they agree, and start anew where something else comes into view: a median over moments
    loses an arm that is gone again in the next. After RealSense's temporal filter (librealsense, Apache 2.0), here from both ends of the recording.
    Where a moment is unsure, the last sure one stands"""
    ways = []
    for way in (1, -1):
        out, last = np.empty_like(inv), np.full(inv.shape[1:], np.nan, inv.dtype)
        for n in range(len(inv))[::way]:
            here = np.where(np.abs(inv[n] - last) < AGREE * step, NEWEST * inv[n] + (1 - NEWEST) * last, inv[n])
            last = np.where(sure[n], here, last)
            out[n] = np.where(np.isnan(last), inv[n], last)
        ways.append(out)
    a, b = ways
    # halfway between an arm and the wall behind it there is nothing
    return np.where(np.abs(a - b) < AGREE * step, (a + b) / 2, np.where(sure, inv, a))


def followed(inv, sure, near, usual, step):
    """What moves, and how far away it is at every moment"""
    moves = sure & near & (np.abs(inv - usual) > STILL * step)
    if not moves.any():
        return inv, moves
    moves = np.stack([cv2.medianBlur(m.astype(np.uint8), 5) for m in moves]) > 0
    # what moves before and after moves in between, though it was lost for a moment, or it would leap to where it usually is and back
    whole = moves.copy()
    whole[1:-1] |= moves[:-2] & moves[2:]
    whole[1:] |= moves[:-1] & sure[1:] & near[1:]
    return steadied(inv, sure, step), whole


def confirmed(inv, sure, ok, step):
    """What may be shown of a still scene: whole pieces of surface that both cameras confirm well enough. A guess at the end of a couch is
    welcome, a ceiling that is nothing but guess is not"""
    n = inv.size
    at, I, J = np.arange(n).reshape(inv.shape), [], []
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))), ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        k = ok[a] & ok[b] & (np.abs(inv[a] - inv[b]) < np.maximum(1.1 * step, 0.02 * inv[a]))
        I.append(at[a][k])
        J.append(at[b][k])
    I, J = np.concatenate(I), np.concatenate(J)
    lab = connected_components(coo_matrix((np.ones(len(I)), (I, J)), (n, n)), directed=False)[1]
    size, good = np.bincount(lab), np.bincount(lab, sure.ravel())
    keep = (size >= 40) & (good > 0.4 * size)
    # and in the good ones nothing farther than a hand's breadth of picture from what is confirmed
    near = cv2.dilate((sure & keep[lab].reshape(inv.shape)).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    return ok & keep[lab].reshape(inv.shape) & near


def upwards(X, ok):
    """Which way is up: across floors, tables and ceilings, which are many small pieces that agree. The projector's own up where there are none"""
    n = np.cross(X[1:-1, 2:] - X[1:-1, :-2], X[2:, 1:-1] - X[:-2, 1:-1])
    whole = ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]
    n = n[whole] / np.maximum(np.linalg.norm(n[whole], axis=1, keepdims=True), 1e-12)
    n *= -np.sign(n[:, 1:2])
    up = np.array([0.0, -1.0, 0.0])
    for near in (30, 12, 5, 3):
        k = n @ up > np.cos(np.radians(near))
        if k.sum() < 0.02 * ok.size:
            return up if near < 12 else np.array([0.0, -1.0, 0.0])
        up = np.median(n[k], 0)
        up /= np.linalg.norm(up)
    return up


def build(path, G, film, by, slots, note=lambda *_: None, points=None):
    pair, net = Pair(G), model()
    got, bright = {c: ([], [], []) for c in SIDES}, {c: [] for c in SIDES}
    keep = (slice(THIN // 2, None, THIN),) * 2
    # last, the whole recording as one picture: the patterns and the noise cancel out, and plain walls can be matched too
    for n, k in enumerate(list(slots) + [None]):
        im = {}
        for c in SIDES:
            which = [i for q in (k - 1, k, k + 1) for d, i, _ in by.get(q, []) if d == c] if k is not None else np.unique(np.linspace(0.1, 0.95, 90) * len(film.frames[c])).astype(int)
            total = np.zeros(film.frames[c][0].shape, np.float32)
            for i in which:
                total += film.frames[c][i]
            total /= len(which)
            if k is None:  # a dim room with all its grey levels
                total *= max(1.0, min(4.0, 150 / max(float(np.percentile(total, 85)), 1)))
            im[c] = pair.straight(c, np.clip(total + 0.5, 0, 255).astype(np.uint8))
            if k is not None:
                bright[c].append(cv2.blur(field.linear(im[c][..., ::-1].astype(np.float32)).astype(np.float32), (5 * THIN,) * 2)[keep])
        # the right one against the left is the same task in a mirror
        for c, (a, b), m in (("left", (im["left"], im["right"]), 1), ("right", (im["right"], im["left"]), -1)):
            d, ok = match(net, a[:, ::m], b[:, ::m])
            inv = (d[:, ::m] - pair.away) / (pair.f * pair.base)
            there = pair.inside[c] & (inv > 1 / (60 * pair.base))
            got[c][0].append(inv[keep])
            got[c][1].append((ok[:, ::m] & there)[keep])
            got[c][2].append(there[keep])
        if n == len(slots) // 2:
            mid = im
        note(n + 1, len(slots))
    if os.environ.get("RIG_KEEP"):
        np.savez(os.environ["RIG_KEEP"], **{f"{c}{j}": np.stack(got[c][j]).astype(np.float32) for c in SIDES for j in (0, 1, 2)}, **{"im" + c: im[c] for c in SIDES})
    far, eye, moving = 1 / (pair.f * pair.base), {}, []
    v, u = np.mgrid[: pair.h, : pair.w][(slice(None),) + keep].astype(np.float32)
    ray = {c: np.stack([(u - pair.c[c][0]) / pair.f, (v - pair.c[c][1]) / pair.f, np.ones_like(u)], -1) for c in SIDES}
    light = thrown(film.codes.seeds, slots, film.slot_ms)
    for c in SIDES:
        # what only this camera sees has the model's guess for a distance, and its own true colours
        inv, sure, ok = np.stack(got[c][0]).astype(np.float32), np.stack(got[c][1]), np.stack(got[c][2])
        whole, wholly, inv, sure, ok = inv[-1], sure[-1], inv[:-1], sure[:-1], ok[:-1]
        # what stayed is where the whole recording has it; what moved, where most moments have it
        often = sure.mean(0)
        usual = np.nanmedian(np.where(sure | (often == 0), inv, np.nan), 0)
        usual = np.where((often < 0.5) | (np.abs(usual - whole) < 2 * STILL * far), whole, usual)
        # what stands still is told once, from all moments: also where it was unsure for a moment
        stays = confirmed(usual, wholly | (often > 0.5), ok.any(0), THIN * far)
        place = (ray[c] / np.maximum(usual, 1e-4)[..., None]) @ pair.back[c][0].T + pair.back[c][1]
        near = about(changes(np.stack(bright[c]), patch_of(place, G["projector"]), light))
        inv, moves = followed(inv, sure, near, usual, far)
        inv, ok = np.where(moves, inv, usual), ok & (stays | moves)
        eye[c] = (np.nan_to_num(inv), ok)
        moving.append(round(float(moves.mean()), 4))
    # of the right camera only what the left one does not show
    inv, ok = eye["right"]
    Ri, li = pair.back["right"], pair.back["left"]
    for n in range(len(inv)):
        z = 1 / np.maximum(inv[n], 1e-4)
        X = (((ray["right"] * z[..., None]) @ Ri[0].T + Ri[1]) - li[1]) @ li[0]
        at = X[..., :2] / np.maximum(X[..., 2:], 1e-3) * pair.f + pair.c["left"]
        i, j = (np.clip(((at[..., a] - THIN // 2) / THIN).round().astype(int), -1, s) for a, s in ((1, u.shape[0]), (0, u.shape[1])))
        inside = (i > 0) & (j > 0) & (i < u.shape[0] - 1) & (j < u.shape[1] - 1)
        i, j = i.clip(1, u.shape[0] - 2), j.clip(1, u.shape[1] - 2)
        there, here = eye["left"][0][n], 1 / np.maximum(X[..., 2], 1e-3)
        # the same surface twice would show as patches: near enough counts as the same
        shown = inside & np.any([eye["left"][1][n][i + a, j + b] & (np.abs(there[i + a, j + b] - here) < np.maximum(4 * far, 0.15 * here)) for a, b in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))], 0)
        if n == len(inv) // 2:  # how much brighter the left camera shows what both see, colour by colour
            a, b = mid["left"][keep][i, j][shown & ok[n]].astype(float), mid["right"][keep][shown & ok[n]].astype(float)
            clear = ((a > 20) & (a < 235) & (b > 20) & (b < 235)).all(1)
            gain = np.median(a[clear] / b[clear], 0)[::-1].tolist() if clear.sum() > 200 else [1.0, 1.0, 1.0]
        ok[n] &= ~shown
    for n, q in enumerate(slots if points is not None else []):
        on = {c: eye[c][1][n] & (eye[c][0][n] > 1e-3) for c in SIDES}
        points.append((float(np.mean([film.times[c][i] for c, i, _ in by[q]])), np.concatenate([(ray[c][on[c]] / eye[c][0][n][on[c]][:, None]) @ pair.back[c][0].T + pair.back[c][1] for c in SIDES])))
    k = len(slots) // 2
    X = (ray["left"] / np.maximum(eye["left"][0][k], 1e-4)[..., None]) @ li[0].T + li[1]
    head = dict(kind="room", up=upwards(X, got["left"][1][k]).tolist(), cols=u.shape[1], rows=u.shape[0], t=[float(np.mean([film.times[c][i] for c, i, _ in by[k]])) for k in slots], top=float(max(e[0][e[1]].max() for e in eye.values() if e[1].any())),
                cameras=[dict(turn=pair.back[c][0].tolist(), place=pair.back[c][1].tolist(), gain=gain if c == "right" else [1.0, 1.0, 1.0]) for c in SIDES], focal=pair.f / THIN, unit=pair.base)
    with open(path + ".part", "wb") as f:
        line = json.dumps(head).encode()
        f.write(line + b" " * (3 - len(line) % 4) + b"\n")
        for c in SIDES:
            f.write(ray[c][..., :2].astype("<f4").tobytes())
            # where each of these is in the camera's own picture, shares of its size
            f.write(np.stack([pair.maps[c][0][keep] / WIDE, pair.maps[c][1][keep] / pair.small], -1).astype("<f4").tobytes())
        for c in SIDES:
            inv, ok = eye[c]
            f.write((np.clip(inv / head["top"], 0, 1) * 65534 + 1).astype("<u2").__mul__(ok).astype("<u2").tobytes())
    os.replace(path + ".part", path)
    return dict(moments=len(slots), size=[pair.w, pair.h], filled=[round(float(eye[c][1].mean()), 3) for c in SIDES], moving=moving)
