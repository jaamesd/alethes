"""A made-up rig before a made-up room: a projector, a camera on either side of it, and someone who moves, or something that pretends to be someone.

Places are in metres from the projector's lens: x to its left-hand side as seen from the front, that is right as it sees; y down; z ahead.
"""

import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field

dev = "mps" if torch.backends.mps.is_available() else "cpu"
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)


def turn(rx, ry, rz=0.0):
    return cv2.Rodrigues(np.array([rx, 0, 0.0]))[0] @ cv2.Rodrigues(np.array([0, ry, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, float(rz)]))[0]


def rig(width=1920, height=1080, zoom=1.0):
    """A geometry like that of two box cameras screwed to a small projector: nothing quite straight, the projector's picture thrown upwards"""
    f = 1450.0 * zoom * width / 1920
    cam = lambda x, y, z, rx, ry, rz, f, cx, cy, k: dict(
        K=[[f, 0, width / 2 + cx], [0, f, height / 2 + cy], [0, 0, 1]], dist=[k, 0.02, 0, 0, 0], size=[width, height],
        R=turn(rx, ry, rz).T.tolist(), t=(-turn(rx, ry, rz).T @ np.array([x, y, z])).tolist())
    s = width / 1920
    return dict(
        projector=dict(K=[[2300.0, 0, 955], [0, 2300, 1010], [0, 0, 1]], dist=[0, 0, 0, 0, 0], size=[1920, 1080]),
        left=cam(-0.165, 0.03, -0.02, np.radians(9), np.radians(5), np.radians(0.8), f, 14 * s, -9 * s, -0.11),
        right=cam(0.172, 0.034, -0.015, np.radians(8.4), np.radians(-5.6), np.radians(-0.5), f * 1.02, -11 * s, 6 * s, -0.10))


def ellipsoid(p, c, r):
    r = T(r)
    k0, k1 = ((p - T(c)) / r).norm(dim=-1), ((p - T(c)) / (r * r)).norm(dim=-1)
    return k0 * (k0 - 1) / k1.clamp_min(1e-6)


def smin(a, b, k):
    h = (0.5 + 0.5 * (b - a) / k).clamp(0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def head(p, face=1.0):
    """Distance to a head and shoulders about the origin, facing -z. `face` stretches its features: another person's face"""
    d = ellipsoid(p, (0, -0.01, 0.0), (0.075, 0.108, 0.095))
    d = smin(d, ellipsoid(p, (0, 0.055, -0.035), (0.050, 0.055, 0.055)), 0.03)  # jaw
    d = smin(d, ellipsoid(p, (0, 0.008, -0.098), (0.012 * face, 0.024, 0.020 * face)), 0.016)  # nose
    for s in (-1, 1):
        d = -smin(-d, ellipsoid(p, (s * 0.031, -0.022, -0.105), (0.018, 0.012, 0.014)), 0.010)  # eye sockets
        d = smin(d, ellipsoid(p, (s * 0.040, 0.012, -0.070), (0.020, 0.018, 0.018 * face)), 0.015)  # cheeks
        d = smin(d, ellipsoid(p, (s * 0.077, 0.0, 0.01), (0.010, 0.030, 0.020)), 0.006)  # ears
    d = smin(d, ellipsoid(p, (0, 0.045, -0.092), (0.024, 0.008, 0.012)), 0.008)  # lips
    d = smin(d, ellipsoid(p, (0, 0.14, 0.02), (0.052, 0.09, 0.055)), 0.02)  # neck
    return smin(d, ellipsoid(p, (0, 0.33, 0.04), (0.22, 0.16, 0.11)), 0.04)


class Scene:
    """kind: person, photo (flat or bent), display (a screen that shows a person), print (a picture of a scene that fills the view, and nothing else)"""

    def __init__(s, kind="person", face=1.0, still=False, seed=0):
        s.kind, s.face, s.still = kind, face, still
        r = np.random.RandomState(seed)
        n = 512
        a = sum(cv2.resize(r.rand(k, k).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * w for k, w in ((6, 0.35), (25, 0.3), (120, 0.35)))
        s.grain = T(a)[None, None]

    def pose(s, t):
        k = 0.0 if s.still else 1.0
        c = np.array([0.03 + k * 0.035 * np.sin(1.3 * t), -0.22 + k * 0.012 * np.sin(2.1 * t + 1), 1.25 + k * 0.05 * np.sin(0.9 * t + 0.4)])
        return c, turn(k * 0.10 * np.sin(1.7 * t), 0.12 + k * 0.30 * np.sin(1.1 * t), k * 0.05 * np.sin(1.9 * t))

    def room(s, p):
        wall = 2.6 + 0.12 * p[..., 0] - p[..., 2]
        side = 1.5 - p[..., 0] + 0.1 * p[..., 2]
        q = (p - T((-0.75, 0.15, 2.1))).abs() - T((0.28, 0.5, 0.2))
        box = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)
        ball = (p - T((0.62, -0.55, 1.95))).norm(dim=-1) - 0.17
        return torch.minimum(torch.minimum(wall, side), torch.minimum(box, ball))

    def one(s, p, t):
        c, R = s.pose(t)
        q = (p - T(c)) @ T(R)
        if s.kind == "person":
            return head(q, s.face)
        if s.kind == "bent":
            q = torch.stack([q[..., 0], q[..., 1], q[..., 2] - 1.6 * q[..., 0] ** 2], -1)
        e = q.abs() - T((0.17, 0.22, 0.002))
        return (e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)) * (0.6 if s.kind == "bent" else 1)

    def dist(s, p, t):
        if s.kind == "print":
            return 1.7 + 0.10 * p[..., 0] - 0.12 * p[..., 0] ** 2 - p[..., 2]
        return torch.minimum(s.room(p), s.one(p, t))

    def march(s, o, d, t, steps=96, far=4.5):
        D = d.reshape(-1, 3)
        O = o.expand(D.shape) if o.ndim == 1 else o.reshape(-1, 3)
        z = torch.full((len(D),), 0.45, device=dev)
        on = torch.arange(len(D), device=dev)
        for k in range(steps // 8):
            q, a, b = z[on], O[on], D[on]
            for _ in range(8):
                e = s.dist(a + b * q[:, None], t)
                q = (q + e * 0.95).clamp_max(far)
            z[on] = q
            on = on[(e.abs() > 2e-4) & (q < far)]
            if len(on) == 0:
                break
        return z.reshape(d.shape[:-1])

    def normal(s, p, t, e=8e-4):
        g = torch.stack([s.dist(p + T(a), t) - s.dist(p - T(a), t) for a in np.eye(3) * e], -1)
        return g / g.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def paint(s, p, t):
        """Colour of what is there, linear, and how much light of its own it gives"""
        c, R = s.pose(t)
        q = (p - T(c)) @ T(R)
        mine = s.one(p, t) < s.room(p)
        g = torch.nn.functional.grid_sample(s.grain, (p[..., :2] * 0.55 + 0.21 * p[..., 2:3])[None], align_corners=False, padding_mode="reflection")[0, 0]
        room = (0.25 + 0.75 * g)[..., None] * T((0.62, 0.57, 0.50))
        x, y = q[..., 0], q[..., 1]
        near = lambda cx, cy, r, soft: torch.sigmoid((r - ((x - cx) ** 2 + ((y - cy) * 1.4) ** 2).sqrt()) / soft)
        skin = T((0.55, 0.33, 0.24)) * (0.85 + 0.3 * g)[..., None]
        skin = skin * (1 - 0.75 * (near(-0.031, -0.022, 0.010, 0.002) + near(0.031, -0.022, 0.010, 0.002)))[..., None]
        skin = skin * (1 - near(0, 0.045, 0.022, 0.003)[..., None] * T((0.25, 0.6, 0.55)))
        hair = torch.sigmoid((-0.062 - y - 0.25 * q[..., 2].clamp_min(-0.05)) / 0.004)[..., None]
        skin = skin * (1 - hair) + 0.03 * hair
        shirt = torch.sigmoid((y - 0.19) / 0.004)[..., None]
        skin = skin * (1 - shirt) + T((0.10, 0.16, 0.30)) * (0.6 + 0.8 * g)[..., None] * shirt
        own = torch.zeros_like(skin)
        if s.kind == "display":
            own, skin = skin * 0.35 * mine[..., None], torch.full_like(skin, 0.02)
        return torch.where(mine[..., None], skin, room), own, mine


def rays(cam, step=1):
    W, H = cam["size"]
    u, v = np.meshgrid(np.arange(0, W, step, dtype=np.float32) + (step - 1) / 2, np.arange(0, H, step, dtype=np.float32) + (step - 1) / 2)
    q = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64), np.array(cam["K"]), np.array(cam["dist"], float))[:, 0]
    d = np.c_[q, np.ones(len(q))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    R, t = np.array(cam.get("R", np.eye(3))), np.array(cam.get("t", np.zeros(3)))
    return -R.T @ t, (d @ R).reshape(*u.shape, 3)


class Eye:
    """What one camera sees of the scene at a moment: for every pixel where on the projector's picture its light comes from, and how much"""

    def __init__(s, G, side):
        s.G, s.cam = G, G[side]
        o, d = rays(s.cam)
        s.o, s.d = T(o), T(d)

    @torch.no_grad()
    def look(s, scene, t):
        z = scene.march(s.o, s.d, t)
        p = s.o + s.d * z[..., None]
        n = scene.normal(p, t)
        K = np.array(s.G["projector"]["K"])
        r = p.norm(dim=-1)
        to = p / r[..., None]
        lit = (-(n * to).sum(-1)).clamp_min(0)
        back = scene.march(T((0, 0, 0)), to, t)  # does the projector's ray get there?
        lit = lit * torch.sigmoid((back - r + 0.012) / 0.002)
        uv = torch.stack([p[..., 0] / p[..., 2] * K[0, 0] + K[0, 2], p[..., 1] / p[..., 2] * K[1, 1] + K[1, 2]], -1)
        paint, own, mine = scene.paint(p, t)
        lit = lit * ((uv[..., 0] > 0) & (uv[..., 0] < 1920) & (uv[..., 1] > 0) & (uv[..., 1] < 1080)) / (r / 1.25) ** 2
        soft = 0.5 + 0.5 * n[..., 1].neg()
        return dict(uv=uv, lit=lit, paint=paint, own=own, mine=mine, z=p[..., 2], ambient=soft)


def spread(times, starts, lag, exposure, rise=0.004, fine=9):
    """How much of each slot's picture falls into an exposure that begins at each of `times`: the projector is late by lag, and slow to change"""
    a = np.asarray(times)[:, None] + (np.arange(fine) + 0.5) / fine * exposure
    up = lambda x: np.where(x > 0, 1 - np.exp(-np.maximum(x, 0) / rise), 0.0)
    on = np.stack([up(a - (s + lag)).mean(1) for s in starts], 1)
    return on - np.c_[on[:, 1:], np.zeros(len(on))]


class Light:
    """The projector's pictures, a little out of focus"""

    def __init__(s, seeds, slot_ms, blur=1.3):
        s.seeds, s.slot_ms, s.blur, s.kept = seeds, slot_ms, blur, {}

    def picture(s, k):
        if k not in s.kept:
            c = field.picture(s.seeds[k], s.seeds[field.epoch(k, s.slot_ms)])
            c = np.kron(c, np.ones((field.CELL, field.CELL, 1), np.float32))
            s.kept[k] = T(cv2.GaussianBlur(c, (0, 0), s.blur).transpose(2, 0, 1))[None]
            for old in [q for q in s.kept if q < k - 12]:
                del s.kept[old]
        return s.kept[k]

    def on(s, seen, k):
        g = seen["uv"] / T((1920, 1080)) * 2 - 1
        return torch.nn.functional.grid_sample(s.picture(k), g[None], align_corners=False)[0].permute(1, 2, 0)


@torch.no_grad()
def expose(seen, light, weights, power=1.0, ambient=0.06, gain=1.15, noise=1.0, rng=None, swap=None):
    """One frame as the camera gives it, 8 bits. weights: rows by slots. swap: another set of what is seen, put in where it says `mine`"""
    def of(e):
        L = torch.zeros_like(e["paint"])
        for k in np.flatnonzero(weights.max(0) > 0.004):
            L = L + light.on(e, int(k)) * T(weights[:, k])[:, None, None]
        return e["paint"] * (L * power * e["lit"][..., None] + ambient * e["ambient"][..., None]) + e["own"]
    x = of(seen)
    if swap is not None:
        m = torch.nn.functional.avg_pool2d(seen["mine"].float()[None, None], 9, 1, 4)[0, 0, ..., None]
        x = x * (1 - m) + swap(of) * m
    x = x * gain
    g = torch.Generator(device="cpu").manual_seed(int(rng.randint(2**31)) if rng is not None else 0)
    x = x + torch.randn(x.shape, generator=g).to(dev) * (x.clamp_min(0) * 2e-4 + 6e-6).sqrt() * noise
    x = x.clamp(0, 1)
    x = torch.where(x < 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-6) ** (1 / 2.4) - 0.055)
    return (x * 255).round().byte().cpu().numpy()[..., ::-1].copy()
