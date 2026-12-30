"""The room alone as still Gaussians, from the pictures that show it directly, held to the depth measured in them. fit.py puts the person in front of it.

.venv-scene: room.py FOLDER [name=value ...]      after views.py. Writes room/room.npz, the pieces as fit.py takes them.

Without that hold a third of the room hangs in the air: from the phone's path nothing tells a bare wall from a scrap of it close to the lens.
"""

import json
import math
import os
import sys
import time

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
sys.path.insert(1, os.path.join(os.path.dirname(sys.path[0]), "third_party", "metal-gauss"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro

from scene.split import heads, kept_out

H, W, C0 = 1280, 720, 0.28209479177387814
NEAR, FAR = 0.8, 1.25  # a piece this far, as a share of the measured depth, lies on what was measured
BEYOND = 1.6  # times the person's distance, from which on the room's learned depth is believed: as in fit.py
ENOUGH = 12  # pictures with a depth of the room, below which there is nothing to hold it to


def measured(depth, person, use):
    """The room's depth in one picture, half size: 0 for the person, for what is masked, and for a wall that seems to touch the person"""
    d, who = depth.astype(np.float32), person > 127
    if who.mean() > 0.02 and (d[who] > 0.08).any():
        d = np.where(~who & (d < BEYOND * np.median(d[who & (d > 0.08)])), 0, d)
    return np.where(use & (d > 0.08), d, 0).astype(np.float32)


def rays(K, u, v):
    """Through the middle of pixels of a picture of half size"""
    return np.stack([(2 * u + 1 - K[0, 2]) / K[0, 0], (2 * v + 1 - K[1, 2]) / K[1, 1], np.ones(np.shape(u))], -1)


def agreed(D, K, R, C, most=16):
    """For each picture's depth how far the others have the same there, 0 to 1. R: room to camera"""
    out = []
    for a, d in enumerate(D):
        h, w = d.shape
        v, u = np.mgrid[2:h:4, 2:w:4]
        z = d[v, u]
        ok = z > 0.08
        x = (rays(K[a], u, v) * z[..., None])[ok] @ R[a] + C[a]
        near = [b for b in range(len(D)) if b != a and R[a][2] @ R[b][2] > 0.5]
        near = [near[k] for k in np.unique(np.linspace(0, len(near) - 1, min(most, len(near))).astype(int))] if near else []
        yes, no = np.zeros(len(x)), np.zeros(len(x))
        for b in near:
            y = (x - C[b]) @ R[b].T
            z_ = np.maximum(y[:, 2], 0.02)
            i, j = ((K[b][0, 0] * y[:, 0] / z_ + K[b][0, 2]) / 2).astype(int), ((K[b][1, 1] * y[:, 1] / z_ + K[b][1, 2]) / 2).astype(int)
            on = (y[:, 2] > 0.05) & (i >= 0) & (j >= 0) & (i < w) & (j < h)
            there = np.zeros(len(x))
            there[on] = D[b][j[on], i[on]]
            on &= there > 0.08
            off = np.log(z_ / np.maximum(there, 0.05))
            yes += on & (np.abs(off) < 0.1)
            no += on & (off < -0.15)
            no += 0.5 * (on & (off > 0.15))  # what another has nearer may also stand in front
        t = np.zeros(z.shape, np.float32)
        t[ok] = (yes + 0.5) / (yes + 1.5 * no + 1)
        out.append(cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR) * (d > 0.08))
    return out


def pull(far, d, sure, cap=1.5):
    """How far the drawn depth is from the measured one, as a ratio. It must still pull where it is far off: that is where loose pieces are"""
    return (torch.log(far.clamp_min(0.02) / d.clamp_min(0.08)).abs().clamp(max=cap) * sure).mean()


def lands(y, K, d):
    """The measured depth where each point of the camera's space shows, 0 where there is none"""
    h, w = d.shape
    z = y[:, 2].clamp_min(0.02)
    u, v = ((K[0, 0] * y[:, 0] / z + K[0, 2]) / 2).long(), ((K[1, 1] * y[:, 1] / z + K[1, 2]) / 2).long()
    on = (y[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    at = torch.zeros(len(y), device=y.device)
    at[on] = d[v[on], u[on]]
    return at, u.clamp(0, w - 1), v.clamp(0, h - 1)


def in_air(x, a, b, r=0.24):
    """Whether a point is within r of a line from the phone to the head: air, or the person"""
    e = b - a
    t = (((x[:, None] - a) * e).sum(-1) / (e * e).sum(-1).clamp_min(1e-6)).clamp(0, 1)
    return ((a + t[..., None] * e - x[:, None]) ** 2).sum(-1).min(1).values < r * r


def loose(x, wide, looks, lines):
    """Pieces that several pictures measured something behind, that no two measured, or that stand in the air. looks: (depth, sureness, K, R, C) of each picture"""
    front, fits, some = (torch.zeros(len(x), device=x.device) for _ in range(3))
    for d, sure, K, R, C in looks:
        y = (x - C) @ R.T
        at, u, v = lands(y, K, d)
        z, on, t = y[:, 2], at > 0.08, sure[v, u]
        some += on & (z > 0.75 * at) & (z < 1.35 * at)
        on = on & (t > 0.3)
        front += on * t * (z < 0.78 * at - 2 * wide)
        fits += on * t * ((z > NEAR * at) & (z < FAR * at))
    air = torch.cat([in_air(p, *lines) for p in x.split(5000)]) if len(lines[0]) else torch.zeros(len(x), dtype=torch.bool, device=x.device)
    return ((front > 1.5) & (front > fits)) | (some < 2) | air


def quat(R):
    a = Ro.from_matrix(R).as_quat()[..., [3, 0, 1, 2]]
    return a * np.where(a[..., :1] < 0, -1, 1)


def mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


unit = lambda q: q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def mat(q):
    a, x, y, z = q.unbind(-1)
    return torch.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y), 2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x), 2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)], -1
    ).reshape(3, 3)


def alike(x, c, first):
    """The second camera's colours from the first's, from places both saw: [A | b]"""
    _, at = np.unique(np.floor(x / 0.03).astype(np.int64), axis=0, return_inverse=True)
    at, m = at.ravel(), at.max() + 1
    mean = lambda s: (np.bincount(at[s], minlength=m), np.stack([np.bincount(at[s], c[s, k], m) for k in range(3)], 1))
    (na, a), (nb, b) = mean(first), mean(~first)
    ok = (na >= 4) & (nb >= 4)
    a, b = np.c_[a[ok] / na[ok, None], np.ones(ok.sum())], b[ok] / nb[ok, None]
    wt = np.ones(len(a))
    for _ in range(20):  # held near no change, or a few places would tell all
        M = np.linalg.lstsq(np.r_[a * wt[:, None], np.eye(4) * [3, 3, 3, 0.5]], np.r_[b * wt[:, None], np.c_[np.eye(3) * 3, np.zeros(3)].T], rcond=None)[0].T
        wt = 1 / (1 + (np.abs(a @ M.T - b).max(1, initial=0) / 0.05) ** 2)
    return M


class Each:
    """Adam that moves only the picture just used"""

    def __init__(self, **p):
        self.p, self.t = p, {k: np.zeros(len(a)) for k, (a, _) in p.items()}
        self.m, self.v = ({k: torch.zeros_like(a) for k, (a, _) in p.items()} for _ in range(2))

    @torch.no_grad()
    def step(self, r, f):
        for k, (a, lr) in self.p.items():
            g, m, v = a.grad[r], self.m[k], self.v[k]
            self.t[k][r] += 1
            t = self.t[k][r]
            m[r], v[r] = 0.8 * m[r] + 0.2 * g, 0.98 * v[r] + 0.02 * g * g
            a[r] -= lr * f * (m[r] / (1 - 0.8**t)) / ((v[r] / (1 - 0.98**t)).sqrt() + 1e-12)
            a.grad = None


def main(w, **given):
    from metal_gauss import mcmc
    from metal_gauss.metal_backend import render as raster

    o = dict(steps=8000, pieces=120000, seed=0, big=0.08, faint=0.002, sharp=0.05, solid=0.3) | {k: int(v) if v.isdigit() else float(v) for k, v in given.items()}
    src, out, dev, t0 = w + "/views", w + "/room", "mps", time.time()
    torch.manual_seed(o["seed"]), np.random.seed(o["seed"])
    X = lambda a, g=False: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev, requires_grad=g)
    V, P = dict(np.load(src + "/views.npz", allow_pickle=True)), np.load(w + "/poses.npz")
    cams, pics, D = [str(c) for c in V["cams"]], [], []
    for q in np.flatnonzero(~V["mirror"] & ~V["apart"] & (V["seen"] >= 12)):  # through the mirror the room comes out as fog before the lens
        name = V["name"][q]
        im, who, use = cv2.imread(f"{src}/rgb/{name}.png"), cv2.imread(f"{src}/person/{name}.png", 0), cv2.imread(f"{src}/use/{name}.png", 0) > 127
        use &= cv2.dilate((who > 60).astype(np.uint8), np.ones((21, 21), np.uint8)) == 0
        if use.mean() < 0.04:
            continue
        depth = f"{src}/depth/{name}.npy"
        D.append(measured(np.load(depth), who[::2, ::2], use[::2, ::2]) if os.path.exists(depth) else np.zeros((H // 2, W // 2), np.float32))
        pics.append((q, torch.from_numpy(im[:, :, ::-1].copy()), torch.from_numpy(use)))
    at = np.array([q for q, _, _ in pics], int)
    has = np.array([(d > 0).mean() > 0.02 for d in D], bool)
    if has.sum() < ENOUGH:
        raise SystemExit(f"the room has a measured depth in only {int(has.sum())} pictures")
    K, R, C, cam, I = V["K"][at], V["R"][at], V["C"][at], V["cam"][at], V["i"][at]
    may = np.flatnonzero(~kept_out(I))  # whose colours may teach; where things are, all may tell
    sure = agreed(D, K, R, C)
    print("pictures", len(pics), "with colours", len(may), "with a depth", int(has.sum()), "agreed on by the others %.2f" % np.mean([(t[d > 0] > 0.5).mean() for d, t in zip(D, sure) if (d > 0).any()]), "%.0f s" % (time.time() - t0), flush=True)
    Dt, St, Kt, Rt, Ct = [X(d) for d in D], [X(t) for t in sure], [X(k) for k in K], X(R), X(C)
    points = []
    for j, i in zip(cam, I):
        k = P["do"][(P["do"][:, 0] == j) & (P["do"][:, 1] == i), 4].astype(int) if len(P["do"]) else []
        points.append(X(P["pts"][k]) if len(k) >= 8 else None)
    hp = np.load(heads(w))
    lines = X(np.concatenate([P["C"][j][hp["I"].astype(int)][::5] for j in range(len(cams))])), X(np.concatenate([hp["C"][::5]] * len(cams)))

    # ---- start: measured surface, in the colours of the camera that leads
    xs, cs, js = [], [], []
    for a in may:
        d = D[a]
        edge = np.log(np.maximum(d, 0.05))
        ok = (d > 0) & (np.hypot(cv2.Sobel(edge, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(edge, cv2.CV_32F, 0, 1, ksize=3)) < 0.2)
        st = np.zeros_like(ok)
        st[1::4, 1::4] = True
        v, u = np.nonzero(ok & st)
        xs.append((rays(K[a], u, v) * d[v, u][:, None]) @ R[a] + C[a])
        cs.append(pics[a][1][2 * v, 2 * u].numpy() / 255.0)
        js.append(np.full(len(u), cam[a]))
    x, c, j = map(np.concatenate, (xs, cs, js))
    lead = cams.index("b") if "b" in cams else 0
    A = np.tile(np.c_[np.eye(3), np.zeros(3)], (len(cams), 1, 1))
    if len(np.unique(j)) > 1:
        A[1 - lead] = alike(x, c, j == lead)
        c = np.where((j != lead)[:, None], (c - A[1 - lead][:, 3]) @ np.linalg.inv(A[1 - lead][:, :3]).T, c).clip(0, 1)
    _, inv, many = np.unique(np.floor(x / 0.012).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    mean = lambda a: np.stack([np.bincount(inv.ravel(), a[:, k]) / many for k in range(3)], 1)[many >= 2]
    x, c = mean(x), mean(c)
    if len(x) > o["pieces"] // 2:
        s = np.random.choice(len(x), o["pieces"] // 2, False)
        x, c = x[s], c[s]
    n, most, span = len(x), o["pieces"], float(np.linalg.norm(x.std(0)))
    pad = lambda a, v: X(np.concatenate([a, np.broadcast_to(v, (most - n, *a.shape[1:]))]), True)
    G = dict(
        means=pad(x, 0.0),
        quats=pad(np.tile([1.0, 0, 0, 0], (n, 1)), np.array([1.0, 0, 0, 0])),
        log_scales=pad(np.log(np.clip(cKDTree(x).query(x, 4)[0][:, 1:].mean(1), 1e-4, 0.03))[:, None].repeat(3, 1), -7.0),
        logit_opac=pad(np.full(n, -1.0), -9.0),
        sh=pad(((c - 0.5) / C0)[:, None], 0.0),
    )
    rate = dict(means=1.6e-4 * span, quats=1e-3, log_scales=5e-3, logit_opac=4e-2, sh=2.5e-3)
    opt = torch.optim.Adam([dict(params=[v], lr=rate[k], name=k) for k, v in G.items()], eps=1e-15)

    # ---- cameras may move a little, and each picture has its own light
    N, eye = len(pics), torch.eye(4)
    Q, dq, dc, lr, A = X(quat(R)), X(np.zeros((N, 3)), True), X(np.zeros((N, 3)), True), X(np.zeros((N, 6)), True), X(A, True)
    own, tone = Each(dq=(dq, 4e-4), dc=(dc, 3e-4), lr=(lr, 1.5e-2)), torch.optim.Adam([A], lr=2e-4)

    def placed(a):
        q = unit(mul(torch.cat([torch.ones(1, device=dev), dq[a] / 2]), Q[a]))
        M = A[int(cam[a])]
        col = ((G["sh"][:n] * C0 + 0.5) @ M[:, :3].T + M[:, 3]) * (1 + lr[a, :3]) + lr[a, 3:]
        return (G["means"][:n] - Ct[a] - dc[a]) @ mat(q).T, mul(q.expand(n, 4), unit(G["quats"][:n])), G["log_scales"][:n].exp(), torch.sigmoid(G["logit_opac"][:n]), (col - 0.5) / C0

    def shoot(p, a, sc=1.0, sh=None):
        k = torch.tensor(np.array(K[a]), dtype=torch.float32)
        k[:2] *= sc
        rgb, al = raster(*p[:4], p[4] if sh is None else ((sh - 0.5) / C0)[:, None], k, eye, int(W * sc), int(H * sc), sh_degree=0, near=0.08, far=100.0)[:2]
        return rgb, al.reshape(rgb.shape[:2])

    g_ = torch.exp(-0.5 * ((torch.arange(11.0, device=dev) - 5) / 1.5) ** 2)
    g_ = g_ / g_.sum()
    blur = lambda t: F.conv2d(F.conv2d(t, g_.view(1, 1, 1, 11).expand(3, 1, 1, 11), padding=(0, 5), groups=3), g_.view(1, 1, 11, 1).expand(3, 1, 11, 1), padding=(5, 0), groups=3)

    def ssim(a, b):
        a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
        ma, mb = blur(a), blur(b)
        va, vb, ab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
        return (((2 * ma * mb + 1e-4) * (2 * ab + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))[0].mean(0)

    def truth(a, sc):
        f = lambda t: F.interpolate(t.to(dev).float().reshape(1, -1, H, W), scale_factor=sc, mode="area")[0] if sc < 1 else t.to(dev).float().reshape(-1, H, W)
        return f(pics[a][1].permute(2, 0, 1)).permute(1, 2, 0) / 255, (f(pics[a][2])[0] > 0.99).float()

    looks = lambda: [(Dt[a], St[a], Kt[a], Rt[a], Ct[a]) for a in np.flatnonzero(has)]

    @torch.no_grad()
    def set_down(bad):
        """Loose pieces go where the pictures come out worst, onto what is measured there: taken away for good they would leave holes in the walls"""
        J, here = torch.nonzero(bad)[:, 0], np.random.permutation(np.intersect1d(may, np.flatnonzero(has)))[:24]
        for k, a in enumerate(here):
            I_ = J[k :: len(here)]
            if not len(I_):
                break
            y, m = truth(a, 0.5)
            r, al = shoot(placed(a), a, 0.5)
            e = (((r - y).abs().mean(-1) + 0.3 * (1 - al) + 0.003) * m * (St[a] > 0.5) * (Dt[a] > 0.08)).flatten()
            if float(e.sum()) <= 0:
                continue
            p = torch.multinomial(e.cpu(), len(I_), replacement=True).to(dev)
            v, u = p // (W // 2), p % (W // 2)
            d, M = Dt[a][v, u], A[int(cam[a])]
            ray = torch.stack([(2 * u + 1 - K[a][0, 2]) / K[a][0, 0], (2 * v + 1 - K[a][1, 2]) / K[a][1, 1], torch.ones_like(d)], 1).float()
            G["means"][I_] = (ray * d[:, None]) @ mat(unit(mul(torch.cat([torch.ones(1, device=dev), dq[a] / 2]), Q[a]))) + Ct[a] + dc[a]
            col = ((y[v, u] - lr[a, 3:]) / (1 + lr[a, :3]) - M[:, 3]) @ torch.linalg.inv(M[:, :3].cpu()).to(dev).T
            G["quats"][I_], G["logit_opac"][I_], G["sh"][I_] = X([1.0, 0, 0, 0]), -0.5, ((col.clamp(0, 1) - 0.5) / C0)[:, None]
            G["log_scales"][I_] = torch.log(d * 6 / float(K[a][0, 0]))[:, None].repeat(1, 3)
        mcmc.reset_adam_state(opt, G, J)

    order, steps = [], o["steps"]
    for it in range(1, steps + 1):
        p = it / steps
        order = order or list(np.random.permutation(may))
        a = int(order.pop())
        opt.param_groups[0]["lr"] = rate["means"] * 0.01**p
        sc = 0.5 if p < 0.4 else 1.0
        y, m = truth(a, sc)
        s = placed(a)
        rgb, al = shoot(s, a, sc)
        loss = 0.8 * ((rgb - y).abs().mean(-1) * m).mean() + 0.2 * ((1 - ssim(rgb, y * m[..., None] + rgb.detach() * (1 - m[..., None]))) * m).mean() + 0.02 * ((1 - al) * m).mean()
        if it % 2 == 0 and (has[a] or points[a] is not None):
            inv = 1 / s[0][:, 2].clamp_min(0.08) / 4
            d, m2 = Dt[a], F.interpolate(m[None, None], size=(H // 2, W // 2), mode="nearest")[0, 0]
            with torch.no_grad():
                there = lands(s[0], Kt[a], d)[0]
                hangs = ((there > 0.08) & (s[0][:, 2] < NEAR * there - 2 * s[2].max(1).values)).float()
            r, al2 = shoot(s, a, 0.5, torch.stack([hangs, inv, inv**2], 1))
            far = al2.clamp_min(0.3) / (4 * r[..., 1]).clamp_min(1e-3)
            if has[a]:
                ok = (d > 0.08) * m2 * St[a]
                loss = loss + 0.05 * pull(far, d, ok) + 0.1 * (r[..., 0] * ok).mean() + 0.05 * ((r[..., 2] - r[..., 1] ** 2).clamp(1e-6, 0.02).sqrt() * m2).mean()
                l = torch.log(far.clamp(0.05, 50) / d.clamp_min(0.08))
                loss = loss + 0.05 * sum(((l[g] - l[h]).abs().clamp(max=0.3) * ok[g] * ok[h]).mean() for g, h in ((np.s_[:, 4:], np.s_[:, :-4]), (np.s_[4:], np.s_[:-4])))
            if points[a] is not None:
                z = (points[a] - Ct[a]) @ Rt[a].T
                uv = torch.stack([(K[a][0, 0] * z[:, 0] / z[:, 2] + K[a][0, 2]) / W * 2 - 1, (K[a][1, 1] * z[:, 1] / z[:, 2] + K[a][1, 2]) / H * 2 - 1], -1)[None, None].float()
                look = lambda t: F.grid_sample(t[None, None], uv, align_corners=False)[0, 0, 0]
                fine = (z[:, 2] > 0.1) * (look(m2) > 0.9)
                loss = loss + 0.03 * pull(look(far), z[:, 2], fine) * len(fine) / (fine.sum() + 30)
        op, e, col = torch.sigmoid(G["logit_opac"][:n]), G["log_scales"][:n].exp(), G["sh"][:n, 0] * C0 + 0.5
        z = e.sort(1).values
        loss = loss + o["faint"] * op.mean() + 0.01 * e.mean() + 0.004 * F.relu(z[:, 2] / z[:, 1].clamp_min(1e-5) - 4).mean() + 0.2 * (F.relu(-col) + F.relu(col - 1.1)).mean()
        loss = loss + (o["sharp"] * (op * (1 - op)).mean() if p > o["solid"] else 0) + 0.001 * lr[a].pow(2).mean() + 1e-3 * ((dc[a] / 0.006).pow(2).mean() + (dq[a] / 0.006).pow(2).mean())
        if it % 10 == 0:
            loss = loss + 0.01 * lr[may].mean(0).pow(2).mean()
        loss.backward()
        A.grad[lead] = 0
        own.step(a, 1 - 0.85 * p if p > 0.05 else 0.0)
        tone.step(), tone.zero_grad()
        opt.step(), opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            G["log_scales"].clamp_(max=math.log(o["big"]))
            if p < 0.8:
                mcmc.add_noise(G, 1.6e-4 * span * 0.01**p, weight=2e3, active=n)
            if p < 0.92 and it % 400 == 0:
                set_down(loose(G["means"][:n], G["log_scales"][:n].exp().max(1).values, looks(), lines))
            if it == int(0.8 * steps):  # what is too faint for a screen of 8 bits goes while the others can still make up for it
                G["logit_opac"][:n][torch.sigmoid(G["logit_opac"][:n]) < 0.05] = -9
            if p < 0.8 and it % 100 == 0:
                mcmc.relocate(G, 0.005, opt=opt, active=n)
                n = mcmc.grow(G, min(most, int(n * 1.05) + 1), n, opt=opt)
        if it % 250 == 0:
            torch.mps.empty_cache()
        if it % 1000 == 0:
            print(it, "loss %.4f" % float(loss), n, "%.0f s" % (time.time() - t0), flush=True)
    with torch.no_grad():
        op = torch.sigmoid(G["logit_opac"][:n])
        bad = loose(G["means"][:n], G["log_scales"][:n].exp().max(1).values, looks(), lines)
        keep = ~bad & (op > 0.02) & (G["log_scales"][:n].exp().max(1).values > 5e-4)  # half of them end as specks that no picture shows
        G["logit_opac"][:n][~keep] = -9
        hung = []
        for a in np.flatnonzero(has & kept_out(I)):  # how much of what is drawn hangs in front of what was measured
            s, ok = placed(a), (Dt[a] > 0.08).float()
            there = lands(s[0], Kt[a], Dt[a])[0]
            front = ((there > 0.05) & (s[0][:, 2] < 0.7 * there - 2 * s[2].max(1).values)).float()
            hung.append(float((shoot(s, a, 0.5, front[:, None].repeat(1, 3))[0][..., 0] * ok).sum() / ok.sum().clamp_min(1)))
    os.makedirs(out, exist_ok=True)
    np.savez(out + "/room.npz", **{k: v[:n][keep].detach().cpu().numpy() for k, v in G.items()})
    told = dict(pieces=int(keep.sum()), hangs=round(float(np.mean(hung or [0])), 3), taken_away=round(float(bad.float().mean()), 4), pictures=len(may))
    with open(out + "/room.json", "w") as f:
        json.dump(told, f)
    print("ROOM", told, "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), **dict(a.split("=") for a in sys.argv[2:]))
