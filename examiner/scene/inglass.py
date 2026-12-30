"""How bright, and how warm, each camera filmed the room and the body in the glass, against how the finished scene draws them there: both are drawn through the
glass for every such picture and held against the film. Points filmed both ways tell it only where something has corners, and a ceiling has none; the light on the head says little of the
body, which the phone may shade."""

import cv2
import numpy as np
import torch

from scipy.spatial.transform import Rotation as Ro

from scene.split import kept_out

SMALL = 0.125  # of the picture's size: light is told by surfaces


def tone(x, y, w=None, shift=True):
    """y = gain * x + shift, a gain for each colour and one shift or none, from rows of three: held to 1 and 0 where little tells, and a burnt-out place says only that it was at least so bright"""
    n = len(x)
    A = np.zeros((3 * n, 4))
    for c in range(3):
        A[c * n : (c + 1) * n, c], A[c * n : (c + 1) * n, 3] = x[:, c], 1
    b, w = y.T.ravel(), np.tile(np.ones(n) if w is None else w, 3)
    out, hold = np.array([1.0, 1, 1, 0]), np.diag([0.003, 0.003, 0.003, 2.0 if shift else 1e9]) * n
    for _ in range(40):
        got = A @ out
        due = np.where(b > 0.957, np.maximum(b, got), b)
        k = w / (1 + ((got - due) / 0.1) ** 2)
        out = np.linalg.solve((A * k[:, None]).T @ A + hold, (A * k[:, None]).T @ due + hold @ [1.0, 1, 1, 0])
        out[:3] = out[:3].clip(0.02, 4)
    return out


def smooth(at, v, t):
    """Over a fifth of a second, without the odd one out"""
    d = np.abs(at[:, None] - at[None])
    mid = np.stack([np.median(v[k < 0.11], 0) for k in d])
    g = np.exp(-0.5 * (d / 0.08) ** 2) * (d < 0.25)
    v = (g[:, :, None] * np.where(np.abs(v - mid) < 0.2, v, mid)[None]).sum(1) / g.sum(1)[:, None]
    return np.stack([np.interp(t, at, v[:, k]) for k in range(v.shape[1])], 1)


def faces(two):
    """The side each piece was filmed from, out of its two bytes; nothing where they are 0"""
    a, b = (two[:, 0] - 128.0) / 127, (two[:, 1] - 128.0) / 127
    z = 1 - abs(a) - abs(b)
    under = np.maximum(-z, 0)
    n = np.stack([a - np.sign(a) * under, b - np.sign(b) * under, z], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9) * (two[:, :1] > 0)


def drawn(rows, p, unit, R, C, K, W, H, pose=None):
    """Pieces as rows of a scene file, through a camera: colour as laid down, and how solid. As the viewer does, the room's fade from the side they were not filmed from.
    `pose` puts those of a body, given at rest, where they were at the n-th picture: places, turns, and how much of each is there"""
    from metal_gauss.metal_backend import render

    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    low, high = np.array(p["low"]), np.array(p["high"])
    x = (rows[:, :6].copy().view("<u2") / 65535 * (high - low) + low) * unit
    q = rows[:, 10:14].copy().view(np.int8) / 127.0
    size, o = np.exp(rows[:, 6:9] / 255 * 16 - 12) * unit, rows[:, 9] / 255
    colour = (rows[:, 14:17] / 255 * 1.5 - 0.25 - 0.5) / 0.28209479177387814
    side, wide = faces(rows[:, -2:].astype(float)), np.sort(size, 1)[:, ::-1] / unit
    o = o * ~((wide[:, 0] > 0.35) & (wide[:, 0] > 9 * wide[:, 1]))  # needles, which the viewer drops
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)
    a = [f(x).to("mps"), f(q).to("mps"), f(size).to("mps"), None, f(colour[:, None]).to("mps")]
    for n, (r, c, k) in enumerate(zip(R, C, K)):
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = r, -r @ c
        k = k.copy()
        k[:2] *= SMALL
        way = c - x
        g = ((side * way).sum(1) / np.linalg.norm(way, axis=1).clip(1e-9) / 0.35 + 1).clip(0, 1)
        a[3] = f(o * g * g * (3 - 2 * g)).to("mps")
        if pose:
            at, turn, there = pose(n, x)
            way = Ro.from_quat(turn[:, [1, 2, 3, 0]]).inv().apply(c - at)
            g = ((side * way).sum(1) / np.linalg.norm(way, axis=1).clip(1e-9) / 0.35 + 1).clip(0, 1)
            a[0], a[3] = f(at).to("mps"), f(o * there * g * g * (3 - 2 * g)).to("mps")
            a[1] = f((Ro.from_quat(turn[:, [1, 2, 3, 0]]) * Ro.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]).to("mps")
        with torch.no_grad():
            yield tuple(v.cpu().numpy() for v in render(*a, f(k), f(E), W, H, sh_degree=0, near=0.08, far=100.0)[:2])


def pane(s, mask, R, C, K, W, H):
    """Which pixels of a picture look into the glass: not at its frame, nor at the wall"""
    corner, right, down = (np.array(s["wall"][k]) * s["unit_m"] for k in ("corner", "right", "down"))
    v, u = np.mgrid[0:H, 0:W] / SMALL
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], 2) @ R
    n = np.cross(right, down)
    at = C + ray * ((corner - C) @ n / (ray @ n))[..., None] - corner
    a, b = at @ right / (right @ right), at @ down / (down @ down)
    ok = (a > 0) & (a < 1) & (b > 0) & (b < 1)
    ok[ok] = mask[(b[ok] * (mask.shape[0] - 1)).astype(int), (a[ok] * (mask.shape[1] - 1)).astype(int)] > 250
    return cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def light(w, s, rows, mask=None, who="room", moving=None):
    """{camera: how bright the room, or the body, is in its glass at every moment of the scene, (moments, 4): a gain for each colour, and what is added, for a body nothing}
    `moving`: where a body's pieces are at a time, from join.py"""
    src = w + "/views"
    V = np.load(src + "/views.npz", allow_pickle=True)
    t, own, out, W, H = np.array(s["t"]), np.array(s["light_room" if who == "room" else "light_body"]), {}, int(720 * SMALL), int(1280 * SMALL)
    least = 0.03 if who == "room" else 0.01
    for j, c in enumerate(V["cams"]):
        name = dict(f="front", b="back")[str(c)]
        Q = np.flatnonzero(V["mirror"] & (V["cam"] == j) & (V["seen"] >= 12) & ~kept_out(V["i"]))
        if len(Q) < 5:
            continue
        at, told, was = [], [], []
        when = lambda q: float(V["t" if str(c) == "f" else "tb"][V["i"][q]])
        pose = None if who == "room" else lambda n, x: moving(when(Q[n]))
        for q, (y, solid) in zip(Q, drawn(rows, s[who], s["unit_m"], V["R"][Q], V["C"][Q], V["K"][Q], W, H, pose)):
            a = V["name"][q]
            read = lambda d, f=0: cv2.imread(f"{src}/{d}/{a}.png", f)
            film = cv2.resize(read("rgb", 1), (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
            use = cv2.resize(read("use"), (W, H), interpolation=cv2.INTER_AREA) > 250
            person = cv2.resize(read("person"), (W, H), interpolation=cv2.INTER_AREA)
            m = use & (cv2.dilate(person, np.ones((3, 3), np.uint8)) <= 8 if who == "room" else cv2.erode(person, np.ones((3, 3), np.uint8)) > 247) & (np.squeeze(solid) > 0.9)
            if mask is not None:
                m &= pane(s, mask, V["R"][q], V["C"][q], V["K"][q], W, H)
            if m.sum() < least * W * H:
                continue
            lit = np.array([np.interp(when(q), t, own[:, e]) for e in range(own.shape[1])])
            x = y[m] * (1 + lit[:3]) + lit[3:]
            got = tone(x, film[m], shift=who == "room")
            at.append(when(q))
            told.append(got)
            was.append([np.sqrt(np.mean((x - film[m]) ** 2)), np.sqrt(np.mean((x * got[:3] + got[3] - film[m]) ** 2))])
        if len(at) >= 5:
            out[name] = smooth(np.array(at), np.array(told), t)
            print("light of the", who, "in the glass,", name, len(at), "pictures; off by", *np.round(255 * np.median(was, 0), 1), "of 255 as laid down and as lit; gain", np.median(told, 0).round(2).tolist())
    return out


def relit(s, got, body=None):
    """The scene's `glass` with the room's columns as light() found them: gain, person's gain, shift, person's shift, the room's tint, the person's; and the body's gain a colour after them"""
    body = body or {}
    for name in {*got, *body}:
        old, own = (s.get("glass") or {}).get(name), None if s.get("wall") else (s.get("own") or {}).get(name)
        g = np.array(old or [[1, 1, 0, 0]] * len({**body, **got}[name]), float)
        if g.shape[1] < 10:  # no tints yet
            g = np.c_[g[:, :4], np.ones((len(g), 6))]
        if not old and own:  # what the viewer goes by where nothing was told of the glass
            o = np.array(own, float)
            g = np.c_[o[:, :3].mean(1), o[:, 4:7].mean(1), o[:, 3], o[:, 7], o[:, :3] / o[:, :3].mean(1, keepdims=True), o[:, 4:7] / o[:, 4:7].mean(1, keepdims=True)]
        if name in got:
            v = got[name]
            g[:, 0] = v[:, :3].mean(1).clip(0.02, 3)
            g[:, 2] = v[:, 3].clip(-0.25, 0.25)
            g[:, 4:7] = v[:, :3] / g[:, :1]
        if name in body:
            g = np.c_[g[:, :10], body[name][:, :3]]
        s["glass"] = {**(s.get("glass") or {}), name: g.round(4).tolist()}
    return s
