"""Reads shape and proof out of what two cameras saw of a projected field (docs/PROTOCOL.md section 8, "Projected light").

Every pair of cells is a ray from the projector with one lit half. For each ray and each distance it might end at, both cameras say where the two
halves would show, and which looks brighter. At the true distance that follows the slot's seed.
"""

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field

dev = "mps" if torch.backends.mps.is_available() else "cpu"
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
SIDES = ("left", "right")
MOST = 900  # distances tried along a ray; only a rig that is still guessed badly asks for more, and then for thousands


def let_go():
    """Gives back what the graphics processor holds for nobody: it keeps every size it was ever asked for, twice of what is in use and more"""
    if dev == "mps":
        torch.mps.empty_cache()


class Rig:
    def __init__(s, G, near=0.55, far=8.0, step=1.5):
        """step: how far, in pixels of the projector's picture, neighbouring distances lie apart for the cameras"""
        s.G = G
        K = np.array(G["projector"]["K"], float)
        base = np.mean([np.linalg.norm(-np.array(G[c]["R"]).T @ np.array(G[c]["t"])) for c in SIDES])
        n = min(int(np.ceil((1 / near - 1 / far) * K[0, 0] * base / step)), MOST)
        s.parallax = K[0, 0] * base
        s.inv = np.linspace(1 / far, 1 / near, n)
        # two points in each half of a pair, away from its edges
        c, r = np.meshgrid(np.arange(field.PAIRS), np.arange(field.ROWS))
        s.uv = np.stack([np.stack([(2 * c + h) * field.CELL + field.CELL * q, (r + 0.5) * field.CELL + e], -1) for h in (0, 1) for q, e in ((0.38, -1.6), (0.62, 1.6))])
        flat = np.c_[s.uv.reshape(-1, 2), np.ones(s.uv.size // 2)] @ np.linalg.inv(K).T  # OpenCV knows no skew
        s.ray = cv2.undistortPoints(flat[:, None, :2].astype(np.float64), np.eye(3), np.array(G["projector"]["dist"], float))[:, 0].reshape(*s.uv.shape)
        s.at = {c: s.grid(c, s.inv) for c in SIDES}

    def project(s, side, X):
        g = s.G[side]
        uv = cv2.projectPoints(X.reshape(-1, 3).astype(np.float64), cv2.Rodrigues(np.array(g["R"], float))[0], np.array(g["t"], float), np.array(g["K"], float), np.array(g["dist"], float))[0]
        return uv[:, 0].reshape(*X.shape[:-1], 2)

    def grid(s, side, inv):
        """Where the four points of every pair would show, for every distance: distances by points by rows by pairs by 2, from -1 to 1.
        Lens as OpenCV has it, without its projectPoints(), which also makes gigabytes of derivatives."""
        g = s.G[side]
        z = 1 / T(inv)
        z = z.reshape(-1, 1, 1, 1) if z.ndim == 1 else z[:, None]
        R, t, K, (k1, k2, p1, p2, k3) = T(g["R"]), T(g["t"]), g["K"], (list(g["dist"]) + [0] * 5)[:5]
        # rays turned once; only their length changes with distance
        q = torch.cat([T(s.ray), torch.ones(*s.ray.shape[:3], 1, device=dev)], -1) @ R.T
        w = q[None, ..., 2] * z + t[2]
        x, y = (q[None, ..., 0] * z + t[0]) / w, (q[None, ..., 1] * z + t[1]) / w
        r = x * x + y * y
        bend = 1 + r * (k1 + r * (k2 + r * k3))
        u = K[0][0] * (x * bend + 2 * p1 * x * y + p2 * (r + 2 * x * x)) + K[0][2]
        v = K[1][1] * (y * bend + p1 * (r + 2 * y * y) + 2 * p2 * x * y) + K[1][2]
        return torch.stack([(u + 0.5) / g["size"][0] * 2 - 1, (v + 0.5) / g["size"][1] * 2 - 1], -1)

    def halves(s, frame, grid):
        """Which half is brighter, -1 to 1, and how bright both are. frame: height by width, linear"""
        n = grid.shape[0]
        x = F.grid_sample(frame[None, None].expand(n, 1, -1, -1), grid.reshape(n, -1, grid.shape[3], 2), align_corners=False, padding_mode="zeros").reshape(n, 4, *grid.shape[2:4])
        a, b = x[:, :2].mean(1), x[:, 2:].mean(1)
        return (a - b) / (a + b + 2e-3), a + b


def light(frame):
    """Linear brightness of an 8 bit BGR frame, or of its luma alone"""
    x = T(frame) / 255
    x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return x if x.ndim == 2 else x @ T((0.0722, 0.7152, 0.2126))


def near_by(x, across=5, down=7):
    return F.avg_pool2d(x[:, None], (down, across), 1, (down // 2, across // 2), count_include_pad=False)[:, 0]


class Codes:
    def __init__(s, seeds):
        s.seeds, s.kept = seeds, {}

    def __getitem__(s, k):
        if k not in s.kept:
            s.kept[k] = T(np.where(field.left(s.seeds[k]), 1.0, -1.0))
        return s.kept[k]


@torch.no_grad()
def votes(rig, side, frame, slots, codes):
    """What one frame says of every distance of every ray, for each slot that may have lit it: how far it agrees, and how loud it is"""
    r, _ = rig.halves(frame, rig.at[side])
    loud = r.abs() + 0.03
    return {k: (r * codes[k], loud) for k in slots}


@torch.no_grad()
def best_of(rig, up, low, across=5, down=7):
    """The surface that agrees best with summed votes. Inverse distance, how well it agrees (0 to 1), and how well the best other distance does"""
    score = near_by(up, across, down) / near_by(low, across, down)
    best, i = score.max(0)
    d = torch.arange(len(rig.inv), device=dev)[:, None, None]
    other = torch.where((d - i).abs() > 6, score, torch.full_like(score, -1)).amax(0)
    j = i.clamp(1, len(rig.inv) - 2)
    a, b, c = (score.gather(0, (j + e)[None])[0] for e in (-1, 0, 1))
    off = (0.5 * (a - c) / (a - 2 * b + c).clamp_max(-1e-6)).clamp(-0.5, 0.5)
    return rig.inv[0] + (j + off) * (rig.inv[1] - rig.inv[0]), best, other


@torch.no_grad()
def read(rig, side, frame, inv):
    """Which half of every pair is brighter in a frame, on a given surface"""
    g = rig.grid(side, inv.cpu().numpy()[None])
    r, both = rig.halves(frame, g)
    inside = (g.abs() < 0.995).all(-1).all(1)[0]
    return r[0], both[0], inside


def tosses(right, n):
    """In how many tries, as a power of ten, guessing would do as well: at least this many, by Chernoff's bound on fair coins"""
    if not n or right <= n / 2:
        return 0.0
    p = min(right / n, 1.0)
    loss = np.log(2) + p * np.log(p) + ((1 - p) * np.log(1 - p) if p < 1 else 0.0)
    return float(n * loss / np.log(10))


def plane_off(X, ok):
    """How far points lie from the best plane through most of them, metres (median), and that plane"""
    P = X[ok]
    if len(P) < 30:
        return None
    w = np.ones(len(P))
    for _ in range(15):
        c = np.average(P, 0, w)
        n = np.linalg.svd((P - c) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
        e = np.abs((P - c) @ n)
        w = 1 / (1 + (e / max(np.median(e), 5e-4)) ** 2)
    return float(np.median(e)), float(np.percentile(e, 90)), n, c


def stands_out(v):
    """By how much the largest of some shares is more than the rest have by chance, or 0 if it might be chance too. Real cloth and skin have
    folds and shine that agree with any pattern here and there: chance is a level with a spread, not nothing."""
    v = np.sort(np.asarray(v, float))
    if len(v) < 4:
        return 0.0, 0.0
    rest = v[: max(3, len(v) * 2 // 3)]
    base, spread = float(rest.mean()), float(rest.std())
    up = float(v[-1]) - base
    return (up if up > max(0.03, 6 * spread) else 0.0), base


def points(rig, inv):
    z = 1 / np.maximum(inv, 1e-3)
    q = rig.ray.mean(0)
    return np.stack([q[..., 0] * z, q[..., 1] * z, z], -1)
