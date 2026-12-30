"""Where the cameras stood during one recording. They are measured before it, but a mount gives and a lens ring slips, and a fifth of a degree is
enough to lose the pattern. Nothing moves within a recording, so the pattern itself, in many frames, says where both cameras point."""

import copy

import cv2
import numpy as np
import torch

import calibrate
import shape

SIDES = shape.SIDES
FAR = 10  # cells of the pattern, up or down, that a camera may be off and still be found
# standard deviations of what the measurement says: turn (radians), shift (baselines), focal length and middle (shares of the focal length), distortion
TURN, SHIFT, FOCAL, MIDDLE, BEND = 0.03, 0.03, 0.005, 0.002, 0.005


def cell_px(G, side):
    return 8 * G[side]["K"][0][0] / G["projector"]["K"][0][0]


def tilted(G, side, down):
    """The same rig with one camera's picture moved down by some pixels, as a tilt does"""
    G = copy.deepcopy(G)
    turn = cv2.Rodrigues(np.array([-down / G[side]["K"][1][1], 0, 0]))[0]
    for k in ("R", "t"):
        G[side][k] = (turn @ np.array(G[side][k])).tolist()
    return G


@torch.no_grad()
def look_for(rig, film, side, lags, most=3):
    """How far up or down a camera's picture is off, pixels, when nothing is found where it should be; None when nothing is found at all"""
    cell, h = cell_px(rig.G, side), rig.G[side]["size"][1]
    offs = np.arange(-FAR, FAR + 0.01, 0.35) * cell
    n, home = len(film.times[side]), rig.at[side]
    got = np.zeros((most, len(offs)))
    try:
        for b, i in enumerate(np.linspace(0.2 * n, 0.85 * n, most).astype(int)):
            on = sorted({int(k) for k in np.searchsorted(film.starts, film.times[side][i] - lags, "right") - 1 if k >= 0})
            for a, off in enumerate(offs):
                rig.at[side] = home + shape.T((0.0, 2 * off / h))
                got[b, a] = max(float((shape.best_of(rig, *v)[1] > 0.6).float().mean()) for v in shape.votes(rig, side, film.light(side, i), on, film.codes).values())
    finally:
        rig.at[side] = home
    m = got.mean(0)
    return float(offs[m.argmax()]) if shape.stands_out(m)[0] > 0 else None


@torch.no_grad()
def spots(rig, film, by, k, reach=2, around=3):
    """Where every ray of the projector shows in both cameras around one slot: rays, and pixels left and right"""
    seen, sure = {}, None
    for c in SIDES:
        cell, (w, h) = cell_px(rig.G, c), rig.G[c]["size"]
        offs, home = np.linspace(-0.45, 0.45, 2 * around + 1) * cell, rig.at[c]
        inv, score = [], []
        for off in offs:
            rig.at[c] = home + shape.T((0.0, 2 * off / h))
            up = low = 0
            for q in range(k - reach, k + reach + 1):
                for d, i, into in by.get(q, []):
                    if d == c and (film.own or 0.15 < into < 0.95):
                        a, b = film.vote(rig, c, i)
                        up, low = up + a, low + b
            if isinstance(up, int):
                rig.at[c] = home
                return None
            v, best, other = shape.best_of(rig, up, low)
            inv.append(v)
            score.append(torch.where(best > other + 0.1, best, torch.zeros_like(best)))
        rig.at[c] = home
        inv, score = torch.stack(inv), torch.stack(score)
        best, a = score.max(0)
        m = a.clamp(1, len(offs) - 2)
        x, y, z = (score.gather(0, (m + e)[None])[0] for e in (-1, 0, 1))
        bend = (0.5 * (x - z) / (x - 2 * y + z).clamp_max(-1e-6)).clamp(-0.5, 0.5)
        down = (offs[0] + (m + bend).cpu().numpy() * (offs[1] - offs[0]))
        at = shape.points(rig, inv.gather(0, a[None])[0].cpu().numpy())
        uv = rig.project(c, at)
        uv[..., 1] += down
        seen[c] = uv
        ok = ((best > 0.5) & (a > 0) & (a < len(offs) - 1)).cpu().numpy() & (uv > 2).all(-1) & (uv < np.array([w, h]) - 3).all(-1)
        sure = ok if sure is None else sure & ok
    return rig.ray.mean(0)[sure], seen["left"][sure], seen["right"][sure]


def pack(G):
    base = np.linalg.norm(np.subtract(*(-np.array(G[c]["R"]).T @ np.array(G[c]["t"]) for c in SIDES)))
    one = lambda g: np.r_[cv2.Rodrigues(np.array(g["R"], float))[0].ravel(), np.array(g["t"]) / base, g["K"][0][0], g["K"][0][2], g["K"][1][2], g["dist"][0], g["dist"][1]]
    # rays leave the projector as measured: here it is a plain one that nothing can move
    return np.r_[one(G["left"]), one(G["right"]), G["projector"]["K"][0][0], 0, 0, 0, 0, 0], base


def unpack(G, c, base):
    G = copy.deepcopy(G)
    for side, p in zip(SIDES, (c[:11], c[11:22])):
        G[side] |= dict(K=[[p[6], 0, p[7]], [0, p[6], p[8]], [0, 0, 1]], dist=[p[9], p[10], 0, 0, 0], R=cv2.Rodrigues(p[:3])[0].tolist(), t=(p[3:6] * base).tolist())
    return G


def refine(rig, film, by, slots):
    """The rig as the recording itself shows it. None when too little was seen to say. Also how far spots were off before and after, and slot by slot"""
    said = [(k, spots(rig, film, by, k)) for k in slots]
    got = [(k, s) for k, s in said if s is not None and len(s[0]) >= 150]
    if len(got) < 3:
        return None
    rng, few = np.random.RandomState(0), []
    for j, (_, (ray, L, R)) in enumerate(got):
        i = rng.permutation(len(ray))[:700]
        few.append((np.full(len(i), j), ray[i], L[i], R[i]))
    which, ray, L, R = (np.concatenate(v) for v in zip(*few))
    c0, base = pack(rig.G)
    f = c0[22]
    obs = np.stack([L, R, ray * f], 1)
    tries = base / np.linspace(rig.inv[0], rig.inv[-1], 200)[::-1]
    away = lambda c: np.stack([np.linalg.norm(calibrate.model(c, np.c_[ray, np.full(len(ray), 1 / z)]) - obs, axis=2)[:, :2].sum(1) for z in tries])
    q = np.c_[ray, 1 / tries[away(c0).argmin(0)]]
    cell = cell_px(rig.G, "left")
    lens = [FOCAL * c0[6], MIDDLE * c0[6], MIDDLE * c0[6], BEND, BEND]
    sd = np.r_[[TURN] * 3, [SHIFT] * 3, lens, [TURN] * 3, [SHIFT] * 3, lens, [1e-7] * 6]
    size = rig.G["left"]["size"]
    held = sd.copy()
    held[:] = 1e-7  # only the points move: how well the measurement explains the recording as it is
    _, q0, _, _ = calibrate.adjust(c0, q, obs, size, 15, 0.1 * cell, (c0, held))
    off = lambda c, q: np.linalg.norm(calibrate.model(c, q) - obs, axis=2)[:, :2].max(1) / cell
    c, q, _, _ = calibrate.adjust(c0, q0, obs, size, 60, 0.1 * cell, (c0, sd))
    after = off(c, q)
    G = unpack(rig.G, c, base)
    return G, dict(before=float(np.median(off(c0, q0))), after=float(np.median(after)), spots=len(q), slots=[[int(k), None] for k, s in said if s is None or len(s[0]) < 150] + [[int(k), float(np.median(after[which == j]))] for j, (k, _) in enumerate(got)])


def moved(G0, G):
    """How far each camera stands from where it was measured: degrees and millimetres"""
    out = {}
    for c in SIDES:
        A, B = np.array(G0[c]["R"]), np.array(G[c]["R"])
        out[c] = dict(degrees=round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(B @ A.T)[0]))), 3), mm=round(float(np.linalg.norm(B.T @ np.array(G[c]["t"]) - A.T @ np.array(G0[c]["t"])) * 1000), 1),
                      zoom=round(float(G[c]["K"][0][0] / G0[c]["K"][0][0] - 1), 4))
    return out
