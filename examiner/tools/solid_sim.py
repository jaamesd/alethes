"""Geometric simulator of live faces and presentation attacks filmed by a moving phone.

usage: solid_sim.py OUT_DIR [--attack live] [--seed 0] [--seconds 10] [--travel 120] ...

Renders a textured head in a room from a handheld camera with rolling shutter, a
little lens distortion, noise, blur and H.264, lit by room light and by the phone's
own screen. Writes video.mp4, imu.bin, capture.json, schedule.json, depth.bin and
truth.json. Attacks go through the same pipeline. Heads: see SOLID.md.

  world      nominal device axes: x right, y up, z out of the screen; millimetres
  camera     v_D = diag(-1,-1,1) v_C (front), diag(1,-1,-1) v_C (back)
  head       x the subject's left, y up, z forward, origin between the eyes
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from numba import njit

cv2.setNumThreads(1)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADS = os.environ.get("ALETHES_HEADS", os.path.join(HERE, "work", "pad", "dl", "heads"))
HEAD_NAMES = [
    "valid/derived/valid_White_M_1_Casual", "valid/derived/valid_Asian_F_1_Casual", "valid/derived/valid_Black_M_1_Casual",
    "valid/derived/valid_MENA_M_1_Casual", "valid/derived/valid_Hispanic_F_1_Casual", "valid/derived/valid_Asian_M_1_Casual",
    "rocketbox/derived/rocketbox_Male_Adult_01", "rocketbox/derived/rocketbox_Female_Adult_01", "rocketbox/derived/rocketbox_Medical_Male_01",
    "rocketbox/derived/rocketbox_Business_Female_01",
]
ATTACKS = ["live", "live_still", "live_follow", "print", "print_bent", "cutout", "replay", "replay_moire", "replay_phone", "mask", "mask_paper", "swap_flat", "swap_lit", "swap_one"]
PALETTE = [(255, 255, 255), (255, 214, 102), (102, 255, 153), (102, 230, 255), (128, 170, 255), (204, 153, 255), (255, 153, 221), (255, 178, 128)]
# the later palette, of equal luminance, each half held 200 ms
PALETTE_EQUAL = [(0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248), (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72)]
TORCH = [0.0, 0.1, 0.2, 0.4]
FRONT = np.diag([-1.0, -1.0, 1.0])
BACK = np.diag([1.0, -1.0, -1.0])
SCREEN_MM = (65.1, 141.1)
SCREEN_CENTRE = np.array([-4.0, -66.0, 0.0])
BACK_CAMERA = np.array([22.0, -4.0, -9.0])
LED = np.array([22.0, -26.0, -9.0])
READOUT_S = 0.018
FPS = 30
FACE_MM = 150.0
SRGB = 2.2


@dataclass
class Spec:
    attack: str = "live"
    seed: int = 0
    head: int = 0
    seconds: float = 10.0
    travel_mm: float = 120.0
    distance_mm: float = 350.0
    face_px: float = 0.0
    noise: float = 1.0
    bitrate: float = 1.0
    screen_ratio: float = 0.25
    halves: bool = True
    equal_luminance: bool = False
    situation: str = "direct"
    wrong_schedule: bool = False
    glasses: bool = False
    depth: bool = True


# ---------------------------------------------------------------- rasteriser

@njit(cache=True, fastmath=True)
def _raster(px, z, tris, uvc, nrm, wpos, mat, zb, g_uv, g_n, g_w, g_m):
    h, w = zb.shape
    for t in range(tris.shape[0]):
        a, b, c = tris[t]
        za, zb_, zc = z[a], z[b], z[c]
        if za < 20 or zb_ < 20 or zc < 20:
            continue
        xa, ya, xb, yb, xc, yc = px[a, 0], px[a, 1], px[b, 0], px[b, 1], px[c, 0], px[c, 1]
        x0, x1 = max(int(math.ceil(min(xa, xb, xc))), 0), min(int(max(xa, xb, xc)), w - 1)
        y0, y1 = max(int(math.ceil(min(ya, yb, yc))), 0), min(int(max(ya, yb, yc)), h - 1)
        if x0 > x1 or y0 > y1:
            continue
        d = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(d) < 1e-9:
            continue
        d = 1.0 / d
        ia, ib, ic = 1.0 / za, 1.0 / zb_, 1.0 / zc
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((yb - yc) * (x - xc) + (xc - xb) * (y - yc)) * d
                v = ((yc - ya) * (x - xc) + (xa - xc) * (y - yc)) * d
                q = 1.0 - u - v
                if u < -1e-7 or v < -1e-7 or q < -1e-7:
                    continue
                iz = u * ia + v * ib + q * ic
                if iz <= zb[y, x]:
                    continue
                zb[y, x] = iz
                u, v, q = u * ia / iz, v * ib / iz, q * ic / iz
                g_m[y, x] = mat
                for k in range(2):
                    g_uv[y, x, k] = u * uvc[t, 0, k] + v * uvc[t, 1, k] + q * uvc[t, 2, k]
                for k in range(3):
                    g_n[y, x, k] = u * nrm[a, k] + v * nrm[b, k] + q * nrm[c, k]
                    g_w[y, x, k] = u * wpos[a, k] + v * wpos[b, k] + q * wpos[c, k]


@njit(cache=True, fastmath=True)
def _shade(g_m, g_uv, g_n, g_w, pool, tex, mats, eyes, cam, amb, dirs, dir_rgb, lp, ln, lrgb, scr, scr_rgb, out):
    """mats: tint rgb, diffuse, spec, shininess, emissive, is_eye, alpha_tested. scr: origin, ex, ey (half axes), n of the lit screen."""
    h, w = g_m.shape
    alb = np.zeros(3)
    n = np.zeros(3)
    v = np.zeros(3)
    l = np.zeros(3)
    hv = np.zeros(3)
    for y in range(h):
        for x in range(w):
            m = g_m[y, x]
            if m < 0:
                continue
            o, tw, th = tex[m, 0], tex[m, 1], tex[m, 2]
            fu = min(max(g_uv[y, x, 0], 0.0), 1.0) * (tw - 1)
            fv = min(max(g_uv[y, x, 1], 0.0), 1.0) * (th - 1)
            iu, iv = min(int(fu), tw - 2), min(int(fv), th - 2)
            du, dv = fu - iu, fv - iv
            for k in range(3):
                p = o + (iv * tw + iu) * 3 + k
                alb[k] = ((pool[p] * (1 - du) + pool[p + 3] * du) * (1 - dv) + (pool[p + tw * 3] * (1 - du) + pool[p + tw * 3 + 3] * du) * dv) * mats[m, k]
            s = 0.0
            for k in range(3):
                n[k] = g_n[y, x, k]
                s += n[k] * n[k]
            s = 1.0 / math.sqrt(s + 1e-12)
            r = 0.0
            for k in range(3):
                n[k] *= s
                v[k] = cam[k] - g_w[y, x, k]
                r += v[k] * v[k]
            r = 1.0 / math.sqrt(r)
            nv = 0.0
            for k in range(3):
                v[k] *= r
                nv += n[k] * v[k]
            # a sheet seen from behind is lit from behind
            if nv < 0:
                for k in range(3):
                    n[k] = -n[k]
                nv = -nv
            emissive, diffuse, ks, shin = mats[m, 6], mats[m, 3], mats[m, 4], mats[m, 5]
            for k in range(3):
                out[y, x, k] = alb[k] * emissive + alb[k] * diffuse * amb[k] * (0.75 + 0.25 * n[1])
            for i in range(dirs.shape[0]):
                c = dirs[i, 0] * n[0] + dirs[i, 1] * n[1] + dirs[i, 2] * n[2]
                if c > 0 and ks <= 0:
                    for k in range(3):
                        out[y, x, k] += dir_rgb[i, k] * c * alb[k] * diffuse
                elif c > 0:
                    hn = 0.0
                    s = 0.0
                    for k in range(3):
                        hv[k] = dirs[i, k] + v[k]
                        s += hv[k] * hv[k]
                        hn += hv[k] * n[k]
                    sp = ks * (shin + 8) / 8 * max(hn / math.sqrt(s + 1e-12), 0.0) ** shin
                    for k in range(3):
                        out[y, x, k] += dir_rgb[i, k] * c * (alb[k] * diffuse + sp)
            # far from the screen one patch per half stands for all four
            far = lp.shape[0] >= 8 and (lp[0, 0] - g_w[y, x, 0]) ** 2 + (lp[0, 1] - g_w[y, x, 1]) ** 2 + (lp[0, 2] - g_w[y, x, 2]) ** 2 > 640000.0
            for i in range(lp.shape[0]):
                if far and i < 8 and i % 4:
                    continue
                s = 0.0
                for k in range(3):
                    l[k] = lp[i, k] - g_w[y, x, k]
                    s += l[k] * l[k]
                d = math.sqrt(s)
                c, e = 0.0, 0.0
                for k in range(3):
                    l[k] /= d
                    c += l[k] * n[k]
                    e -= l[k] * ln[i, k]
                if c <= 0 or e <= 0:
                    continue
                f = c * e / s * (4.0 if far and i < 8 else 1.0)
                if ks <= 0:
                    for k in range(3):
                        out[y, x, k] += lrgb[i, k] * f * alb[k] * diffuse
                    continue
                hn = 0.0
                s = 0.0
                for k in range(3):
                    hv[k] = l[k] + v[k]
                    s += hv[k] * hv[k]
                    hn += hv[k] * n[k]
                sp = ks * (shin + 8) / 8 * max(hn / math.sqrt(s + 1e-12), 0.0) ** shin
                for k in range(3):
                    out[y, x, k] += lrgb[i, k] * f * (alb[k] * diffuse + sp)
            refl = 0.0
            if mats[m, 7] > 0:
                for i in range(eyes.shape[0]):
                    s = 0.0
                    for k in range(3):
                        s += (g_w[y, x, k] - eyes[i, k]) ** 2
                    if s > 6.2 ** 2:
                        continue
                    # true-size cornea: 7.8 mm sphere behind the iris plane
                    b, cc = 0.0, -7.8 * 7.8
                    for k in range(3):
                        l[k] = g_w[y, x, k] + 30.0 * v[k] - (eyes[i, k] - 5.0 * eyes[i, 3 + k])
                        b -= l[k] * v[k]
                        cc += l[k] * l[k]
                    disc = b * b - cc
                    if disc <= 0:
                        continue
                    t = -b - math.sqrt(disc)
                    for k in range(3):
                        hv[k] = l[k] - t * v[k]
                        n[k] = hv[k] / 7.8
                        l[k] = hv[k] + eyes[i, k] - 5.0 * eyes[i, 3 + k]
                    nv = v[0] * n[0] + v[1] * n[1] + v[2] * n[2]
                    refl = 0.025
            elif mats[m, 8] > 0:
                refl = mats[m, 8]
                for k in range(3):
                    l[k] = g_w[y, x, k]
            if refl > 0:
                den, num = 0.0, 0.0
                for k in range(3):
                    hv[k] = 2 * nv * n[k] - v[k]
                    den += hv[k] * scr[3, k]
                    num += (scr[0, k] - l[k]) * scr[3, k]
                if abs(den) > 1e-6 and num / den > 0:
                    t = num / den
                    a, b = 0.0, 0.0
                    for k in range(3):
                        q = l[k] + t * hv[k] - scr[0, k]
                        a += q * scr[1, k]
                        b += q * scr[2, k]
                    if abs(a) < 1 and abs(b) < 1:
                        half = 0 if b > 0 else 1
                        for k in range(3):
                            out[y, x, k] += refl * scr_rgb[half, k]
                for i in range(dirs.shape[0]):
                    c = hv[0] * dirs[i, 0] + hv[1] * dirs[i, 1] + hv[2] * dirs[i, 2]
                    if c > 0.985:
                        for k in range(3):
                            out[y, x, k] += refl * dir_rgb[i, k] * 20


# ---------------------------------------------------------------- assets

def _read_obj(path):
    v, vt, f, ft, groups, g = [], [], [], [], [], ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "vt":
                vt.append([float(x) for x in p[1:3]])
            elif p[0] == "g":
                g = p[1]
            elif p[0] == "f":
                c = [q.split("/") for q in p[1:]]
                for k in range(1, len(c) - 1):
                    f.append([int(c[j][0]) - 1 for j in (0, k, k + 1)])
                    ft.append([int(c[j][1]) - 1 for j in (0, k, k + 1)])
                    groups.append(g)
    return np.array(v), np.array(vt), np.array(f, np.int64), np.array(ft, np.int64), np.array(groups)


def _normals(v, t):
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _linear(img_bgr):
    return (img_bgr[:, :, ::-1].astype(np.float32) / 255.0) ** SRGB


class Head:
    _cache: dict = {}

    @classmethod
    def load(cls, i):
        i %= len(HEAD_NAMES)
        if i not in cls._cache:
            cls._cache[i] = cls(HEAD_NAMES[i])
        return cls._cache[i]

    def __init__(self, name):
        base = os.path.join(HEADS, name)
        v, vt, f, ft, g = _read_obj(base + ".obj")
        self.rocket = "rocketbox" in name
        self.name = os.path.basename(name)
        eye = np.isin(g, ["eye", "h_L_eye", "h_R_eye"])
        keep = ~np.isin(g, ["hair_lashes"])
        ev = np.unique(f[eye])
        left, right = ev[v[ev, 0] > 0], ev[v[ev, 0] < 0]
        iris = []
        for e in (left, right):
            front = e[v[e, 2] > v[e, 2].max() - 0.15]
            iris.append(v[front].mean(0))
        self.origin = (iris[0] + iris[1]) / 2
        self.v = (v - self.origin) * 10.0
        self.iris = (np.array(iris) - self.origin) * 10.0
        self.f, self.uvc, self.is_eye = f[keep], vt[ft[keep]].copy(), eye[keep]
        self.uvc[..., 1] = 1.0 - self.uvc[..., 1]
        tex = cv2.imread(base + ("_head.png" if self.rocket else "_color.png"), cv2.IMREAD_COLOR)
        self.tex = _linear(tex)
        z = np.load(base + "_shapes.npz")
        self.shapes = {str(n).split(".")[-1]: z["deltas"][k].astype(np.float64) * 10.0 for k, n in enumerate(z["names"])}

    def posed(self, jaw=0.0, smile=0.0, blink=0.0, brow=0.0):
        s = self.shapes
        names = {
            "jaw": ["AK_25_JawOpen"] if self.rocket else ["MouthOpen_h"],
            "smile": ["AK_44_MouthSmileLeft", "AK_45_MouthSmileRight"] if self.rocket else ["RsmileClose_h", "LsmileClose_h"],
            "blink": ["AK_09_EyeBlinkLeft", "AK_10_EyeBlinkRight"] if self.rocket else ["ReyeClose_h", "LeyeClose_h"],
            "brow": ["AK_03_BrowInnerUp"] if self.rocket else ["RbrowUp_h", "LbrowUp_h"],
        }
        v = self.v.copy()
        for key, w in (("jaw", jaw), ("smile", smile), ("blink", blink), ("brow", brow)):
            if w:
                for n in names[key]:
                    v += w * s[n]
        return v


def room_texture(rng, w, h, base=None):
    img = cv2.resize(rng.integers(60, 200, (6, 6, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if base is not None:
        img = 0.35 * img + 0.65 * np.array(base, np.float32)
    for _ in range(45):
        p = rng.integers(0, [w, h])
        q = p + rng.integers(w // 40, w // 6, 2)
        cv2.rectangle(img, tuple(int(a) for a in p), tuple(int(a) for a in q), tuple(float(a) for a in rng.integers(10, 245, 3)), -1 if rng.random() < 0.6 else 3)
    img += cv2.GaussianBlur(rng.normal(0, 40, (h, w, 1)).astype(np.float32), (0, 0), 1.5)[:, :, None] * 0.8
    return _linear(np.clip(img, 0, 255))


def grid(w, h, nx, ny, bend=None):
    """Sheet facing +z, centred, u to +x... viewed from +z; bend is a cylinder radius about the vertical."""
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx + 1), np.linspace(h / 2, -h / 2, ny + 1))
    u, vv = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    z = np.zeros_like(x)
    if bend:
        a = x / bend
        x, z = bend * np.sin(a), bend * (np.cos(a) - 1.0)
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    uv = np.stack([u, vv], -1).reshape(-1, 2)
    i = np.arange((nx + 1) * ny).reshape(ny, nx + 1)[:, :-1].ravel()
    t = np.concatenate([np.stack([i, i + nx + 1, i + 1], 1), np.stack([i + 1, i + nx + 1, i + nx + 2], 1)])
    return v, t.astype(np.int64), uv[t]


def ellipsoid(rx, ry, rz, n=24):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n))
    v = np.stack([rx * np.sin(th) * np.cos(ph), ry * np.cos(th), rz * np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
    uv = np.stack([ph / (2 * np.pi), th / np.pi], -1).reshape(-1, 2)
    i = np.arange((2 * n - 1) * n).reshape(-1, n)[:, :-1].ravel()
    t = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
    return v, t.astype(np.int64), uv[t]


@dataclass
class Material:
    tex: np.ndarray
    tint: tuple = (1.0, 1.0, 1.0)
    diffuse: float = 1.0
    spec: float = 0.0
    shin: float = 20.0
    emissive: float = 0.0
    eye: bool = False
    mirror: float = 0.0
    mm_per_texel: float = 0.0


@dataclass
class Part:
    v: np.ndarray
    f: np.ndarray
    uvc: np.ndarray
    mat: int
    # "world", "head" or "sheet"
    frame: str = "world"
    n: np.ndarray | None = None


# ---------------------------------------------------------------- motion

def rot(rv):
    return cv2.Rodrigues(np.asarray(rv, np.float64))[0]


class Wave:
    """Sum of sines scaled to a given peak-to-peak over the clip."""

    def __init__(self, rng, p2p, seconds, lo=0.12, hi=0.6, n=4):
        self.f = np.sort(rng.uniform(lo, hi, n))
        self.a = rng.uniform(0.5, 1.0, n) / (1 + 2 * self.f)
        self.p = rng.uniform(0, 2 * np.pi, n)
        x = self(np.linspace(0, seconds, 400))
        self.a = self.a * (p2p / max(np.ptp(x), 1e-9))

    def __call__(self, t):
        t = np.asarray(t, float)
        return (self.a * np.sin(2 * np.pi * self.f * t[..., None] + self.p)).sum(-1)


class Motion:
    def __init__(self, spec, rng, centre, forward):
        s, tr = spec.seconds, spec.travel_mm
        self.centre, self.forward = centre, forward
        self.dist = float(np.linalg.norm(centre))
        self.lat = [Wave(rng, tr, s), Wave(rng, 0.6 * tr, s), Wave(rng, 0.4 * tr, s)]
        self.tremor = [Wave(rng, 2.0, s, 1.0, 3.5) for _ in range(3)]
        self.aim = [Wave(rng, math.radians(d), s, 0.15, 0.9) for d in (6.0, 5.0, 8.0)]
        self.shake = [Wave(rng, math.radians(0.8), s, 1.0, 4.0) for _ in range(3)]
        self.head_t = [Wave(rng, d, s, 0.1, 0.5) for d in (14.0, 6.0, 12.0)]
        self.head_r = [Wave(rng, math.radians(d), s, 0.1, 0.6) for d in (4.0, 5.0, 3.0)]
        self.look = 0.8

    def camera(self, t):
        """(R_wd, position) of the device."""
        a, b = float(self.lat[0](t)) / self.dist, float(self.lat[1](t)) / self.dist
        r = float(self.lat[2](t))
        r_orbit = rot([0, a, 0]) @ rot([b, 0, 0])
        p = self.centre - r_orbit @ self.forward * (self.dist + r) + [float(w(t)) for w in self.tremor]
        r_look = rot([0, self.look * a, 0]) @ rot([self.look * b, 0, 0])
        r = r_look @ rot([float(w(t)) + float(q(t)) for w, q in zip(self.aim, self.shake)])
        return r, p


# ---------------------------------------------------------------- scene

def screen_rgb(slots, t_ms, key, fade_ms=80.0):
    """Linear light of one half at a time, with a cross-fade."""
    cur = prev = None
    for s in slots:
        if s["t_ms"] <= t_ms:
            prev = cur if cur is not None and s[key] != cur[key] else prev
            if cur is None or s[key] != cur[key]:
                cur = s
        else:
            break
    if cur is None:
        cur = slots[0]
    c = (np.array(cur[key], float) / 255.0) ** SRGB
    if prev is not None:
        k = min(1.0, (t_ms - cur["t_ms"]) / fade_ms)
        c = k * c + (1 - k) * (np.array(prev[key], float) / 255.0) ** SRGB
    return c


def make_schedule(rng, seconds, halves, equal=False):
    palette, step_ms = (PALETTE_EQUAL, 200) if equal else (PALETTE, 400)
    slots, up, low = [], None, None
    n = int(seconds * 1000 / (step_ms / 2)) + 2
    for k in range(n):
        if k % 2 == 0:
            up = palette[rng.integers(8)]
        if k % 2 == 1 or low is None:
            low = palette[rng.integers(8)]
        s = {"t_ms": k * step_ms / 2, "rgb": list(up)}
        if halves:
            s["rgb2"] = list(low)
        s["torch"] = TORCH[int(rng.integers(4))] if k % (800 // step_ms) == 0 else slots[-1]["torch"]
        slots.append(s)
    if not halves:
        slots = [s for s in slots if (s["t_ms"] / (step_ms / 2)) % 2 == 0]
    return slots


class Scene:
    """Everything static about a clip plus the per-frame placement of its parts."""

    def __init__(self, spec, rng, centre, forward, content=False):
        self.spec, self.rng = spec, rng
        self.parts, self.mats = [], []
        self.centre, self.forward = centre, forward
        # rotation taking head axes to the world for a user looking back at the phone
        self.r0 = np.diag([-1.0, 1.0, -1.0]) if forward[2] > 0 else np.eye(3)
        self.head = Head.load(spec.head)
        self.amb = rng.uniform(0.45, 0.7) * rng.uniform(0.93, 1.07, 3)
        yaw = rng.uniform(-1.2, 1.2)
        toward = np.array([math.sin(yaw), 0.0, -math.cos(yaw) * np.sign(forward[2])])
        self.dirs = np.array([(toward + [0, rng.uniform(0.3, 0.9), 0])])
        self.dirs /= np.linalg.norm(self.dirs, axis=1, keepdims=True)
        self.dir_rgb = (rng.uniform(0.25, 0.7) * rng.uniform(0.9, 1.1, 3))[None]
        self.eye_part = None
        self.talk = [Wave(rng, 1.0, spec.seconds, 0.8, 3.5, 6), Wave(rng, 1.0, spec.seconds, 0.1, 0.6)]
        self.blinks = np.cumsum(rng.uniform(1.8, 4.0, 20))
        self._room()
        if not content and forward[2] < 0:
            return

    def add_mat(self, m):
        self.mats.append(m)
        return len(self.mats) - 1

    def add(self, v, f, uvc, mat, frame="world"):
        self.parts.append(Part(v, f, uvc, mat, frame, _normals(v, f)))
        return self.parts[-1]

    def _room(self):
        rng, s = self.rng, np.sign(self.forward[2])
        depth = rng.uniform(900, 1800)
        c = self.centre
        face_cam = np.diag([-1.0, 1.0, -1.0]) if s > 0 else np.eye(3)
        v, f, uv = grid(5200, 4200, 24, 20)
        self.add(v @ face_cam.T + c + [0, 0, s * depth], f, uv, self.add_mat(Material(room_texture(rng, 2048, 1650), mm_per_texel=2.5)))
        for _ in range(3):
            w, h = rng.uniform(250, 700, 2)
            v, f, uv = grid(w, h, 6, 6)
            at = c + np.array([rng.choice([-1, 1]) * rng.uniform(330, 800), rng.uniform(-500, 500), s * rng.uniform(0.35, 0.8) * depth])
            self.add(v @ (rot([0, rng.uniform(-0.5, 0.5), 0]) @ face_cam).T + at, f, uv, self.add_mat(Material(room_texture(rng, 512, 512, rng.integers(30, 220, 3)), mm_per_texel=1.0)))

    def add_head(self, head, skin, eye=None, torso=True, frame="head"):
        m = self.add_mat(skin)
        self.add(head.v, head.f[~head.is_eye], head.uvc[~head.is_eye], m, frame)
        m = self.add_mat(eye or Material(skin.tex, spec=0.02, shin=60, eye=True, mm_per_texel=0.28))
        self.eye_part = self.add(head.v, head.f[head.is_eye], head.uvc[head.is_eye], m, frame)
        if torso:
            v, f, uv = ellipsoid(230, 190, 110)
            cloth = room_texture(self.rng, 256, 256, self.rng.integers(20, 200, 3))
            self.add(v + [0, -330.0, -90.0], f, uv, self.add_mat(Material(cloth, mm_per_texel=2.0)), frame)

    def expression(self, t):
        w = float(np.clip(self.talk[0](t) + 0.25, 0, 0.7)) * float(np.clip(1.2 * self.talk[1](t) + 0.6, 0, 1))
        blink = float(np.exp(-((t - self.blinks) / 0.07) ** 2).max())
        return {"jaw": 0.45 * w, "smile": float(np.clip(self.talk[1](t + 3.0), 0, 0.5)) * 0.5, "blink": min(1.0, 1.3 * blink), "brow": float(np.clip(self.talk[1](t + 7.0), 0, 0.4))}


class Pool:
    """Textures flattened into one array, each at the mip level that suits its size in the picture."""

    def __init__(self, mats, mm_per_px):
        chunks, self.tex, off = [], [], 0
        for m in mats:
            t = m.tex
            if m.mm_per_texel:
                while m.mm_per_texel * (m.tex.shape[1] / t.shape[1]) * 1.5 < mm_per_px and min(t.shape[:2]) > 16:
                    t = cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2), interpolation=cv2.INTER_AREA)
            chunks.append(t.astype(np.float32).ravel())
            self.tex.append((off, t.shape[1], t.shape[0]))
            off += t.size
        self.pool = np.concatenate(chunks)
        self.tex = np.array(self.tex, np.int64)
        self.mats = np.array([[*m.tint, m.diffuse, m.spec, m.shin, m.emissive, float(m.eye), m.mirror] for m in mats], np.float64)


def lights_of(scr_o, ex, ey, n, rgb, area):
    """Eight point patches standing in for the two halves of the screen."""
    p, c = [], []
    for half, sign in ((0, 1), (1, -1)):
        for a in (-0.5, 0.5):
            for b in (0.25, 0.75):
                p.append(scr_o + a * ex + sign * b * ey)
                c.append(rgb[half] * area / 8 / math.pi)
    return np.array(p), np.tile(n, (8, 1)), np.array(c)


class Camera:
    def __init__(self, w, h, f, axes, offset, k1=0.0):
        self.w, self.h, self.axes, self.offset, self.k1 = w, h, axes, offset, k1
        self.k = np.array([[f, 0, w / 2 + 0.005 * w], [0, f, h / 2 - 0.002 * h], [0, 0, 1.0]])

    def project(self, x, pose):
        r, p = pose
        c = (x - p - r @ self.offset) @ r @ self.axes
        z = np.maximum(c[:, 2], 1e-3)
        a, b = c[:, 0] / z, c[:, 1] / z
        d = 1 + self.k1 * np.minimum(a * a + b * b, 1.0)
        return np.stack([self.k[0, 0] * a * d + self.k[0, 2], self.k[1, 1] * b * d + self.k[1, 2]], 1), c[:, 2]


def reflect(x, mirror, vector=False):
    n, d = mirror
    return x - 2.0 * np.outer(x @ n - (0.0 if vector else d), n)


class Renderer:
    """Draws one scene through one camera; keeps its buffers between frames."""

    def __init__(self, scene, cam, mm_per_px):
        self.scene, self.cam = scene, cam
        self.pool = Pool(scene.mats, mm_per_px)
        s = (cam.h, cam.w)
        self.zb, self.uv, self.n = np.zeros(s, np.float32), np.zeros(s + (2,), np.float32), np.zeros(s + (3,), np.float32)
        self.wp, self.m, self.out = np.zeros(s + (3,), np.float32), np.zeros(s, np.int16), np.zeros(s + (3,), np.float32)

    def draw(self, geometry, poses, lights, screen, mirror=None, eyes=None):
        """geometry: part -> (vertices, normals) in the world; poses at readout start, middle, end."""
        self.zb[:] = 0
        self.m[:] = -1
        self.out[:] = 0
        cam = self.cam
        for part, (v, n) in zip(self.scene.parts, geometry):
            if v is None:
                continue
            seen = reflect(v, mirror) if mirror else v
            a, za = cam.project(seen, poses[0])
            b, zb = cam.project(seen, poses[2])
            s = np.clip((a[:, 1] + b[:, 1]) / 2 / cam.h, 0, 1)
            px = a * (1 - s[:, None]) + b * s[:, None]
            _raster(px, za * (1 - s) + zb * s, part.f, part.uvc.astype(np.float64), n, v, part.mat, self.zb, self.uv, self.n, self.wp, self.m)
        r, p = poses[1]
        eye = p + r @ cam.offset
        if mirror:
            eye = reflect(eye[None], mirror)[0]
        lp, ln, lc = lights
        _shade(self.m, self.uv, self.n, self.wp, self.pool.pool, self.pool.tex, self.pool.mats, eyes if eyes is not None else np.zeros((0, 6)),
               eye, self.scene.amb.astype(np.float64), self.scene.dirs, self.scene.dir_rgb, lp, ln, lc, *screen, self.out)
        return self.out


NO_LIGHT = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
NO_SCREEN = (np.array([[0, 0, -1e6], [0, 0, 0], [0, 0, 0], [0, 0, 1.0]]), np.zeros((2, 3)))


# ---------------------------------------------------------------- one clip

class Portrait:
    """The attacker's own footage of the victim: a person filmed by another camera in another room."""

    def __init__(self, spec, rng, w, h, mm_w, moving):
        dist = 700.0
        s = Spec(attack="live", head=spec.head, seconds=spec.seconds, travel_mm=90.0 if moving else 0.01, distance_mm=dist)
        self.scene = Scene(s, rng, np.array([0, 0, dist]), np.array([0, 0, 1.0]), content=True)
        self.scene.add_head(self.scene.head, skin_material(self.scene.head))
        self.motion = Motion(s, rng, self.scene.centre, self.scene.forward)
        self.moving = moving
        if not moving:
            self.motion.look = 0.0
        self.cam = Camera(w, h, dist * w / mm_w, FRONT, np.zeros(3))
        self.r = Renderer(self.scene, self.cam, mm_w / w)

    def frame(self, t):
        if self.moving:
            pose = self.motion.camera(t)
            geo, eyes = place(self.scene, self.motion, t, 1.0, 0.0)
        else:
            pose = (np.eye(3), np.zeros(3))
            geo, eyes = place(self.scene, None, 0.0, 0.0, 0.0)
        img = self.r.draw(geo, [pose] * 3, NO_LIGHT, NO_SCREEN, eyes=eyes)
        return np.clip(img * 0.85, 0, 1)


def skin_material(head, **kw):
    return Material(head.tex, **{"spec": 0.02, "shin": 14.0, "mm_per_texel": 0.28, **kw})


def place(scene, motion, t, life, follow, pose=None):
    """World vertices and normals of every part, and the irises."""
    r_h, p_h = scene.r0, scene.centre.copy()
    if motion is not None:
        p_h = p_h + [float(w(t)) for w in motion.head_t]
        sway = rot([float(w(t)) for w in motion.head_r])
        r_h = sway @ r_h
        if follow and pose is not None:
            to_cam = pose[1] - p_h
            d = to_cam / np.linalg.norm(to_cam)
            z = scene.r0[:, 2]
            axis = np.cross(z, d)
            r_h = rot(follow * axis) @ r_h
    shape = scene.head.posed(**{k: life * w for k, w in scene.expression(t).items()}) if life else None
    geo = []
    for part in scene.parts:
        v, n = part.v, part.n
        if part.frame == "world":
            geo.append((v, n))
            continue
        if part.frame == "head" and shape is not None and v is scene.head.v and part is not scene.eye_part:
            v = shape
            if life:
                n = _normals(v, part.f)
        geo.append((v @ r_h.T + p_h, n @ r_h.T))
    eyes = np.concatenate([scene.head.iris @ r_h.T + p_h, np.tile(r_h[:, 2], (2, 1))], 1)
    return geo, eyes


def _paint_mask(head, rng, paper):
    """Resin mask: a smoother, less varied albedo with a paint's colour. Paper mask: the photo on matte paper."""
    t = head.tex
    if paper:
        return Material(np.clip(t * 0.85 + 0.05, 0, 1), spec=0.004, shin=8.0, mm_per_texel=0.28)
    small = cv2.GaussianBlur(t, (0, 0), 6)
    grey = small.mean(axis=2, keepdims=True)
    painted = 0.55 * small + 0.45 * grey * np.array([1.15, 0.98, 0.85], np.float32)
    return Material(np.clip(painted, 0, 1), spec=0.05, shin=45.0, mm_per_texel=0.28)


def _moire(img, t, period_px, depth=0.10):
    """Beat between the display's pixel grid and the sensor's, plus a rolling refresh band."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    beat = np.sin(2 * np.pi * (x * 0.97 + y * 0.18) / period_px + 3 * t) * np.sin(2 * np.pi * (y * 0.93 - x * 0.11) / (period_px * 1.3) + 2 * t)
    band = 1 + 0.06 * np.sin(2 * np.pi * (y / h * 1.5 + 2.3 * t))
    return img * ((1 + depth * beat) * band)[:, :, None]


def swap_faces(frame, v_world, cam, pose, donor_img, donor_pts, lit, state):
    """A warped still of another face pasted over the live one: right place and size, no parallax of its own."""
    dst, _ = cam.project(v_world[donor_pts["idx"]], pose)
    m, _ = cv2.estimateAffine2D(donor_pts["px"][donor_pts["fit"]].astype(np.float32), dst[donor_pts["fit"]].astype(np.float32), method=cv2.LMEDS)
    if m is None:
        return frame
    h, w = frame.shape[:2]
    face = cv2.warpAffine(donor_img, m, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(donor_pts["mask"], m, (w, h), flags=cv2.INTER_LINEAR)[:, :, None]
    sel = mask[:, :, 0] > 0.9
    if sel.sum() < 50:
        return frame
    mean_live, mean_face = frame[sel].mean(0), face[sel].mean(0)
    if lit:
        gain = mean_live / np.maximum(mean_face, 1e-4)
    else:
        # colour matched once, when the clip started
        state.setdefault("gain", mean_live / np.maximum(mean_face, 1e-4))
        gain = state["gain"]
    return frame * (1 - mask) + face * gain.astype(np.float32) * mask


def _imu_sample(motion, t, rng, noise=1.0):
    h = 1e-3
    r, _ = motion.camera(t)
    rate = cv2.Rodrigues(motion.camera(t - h)[0].T @ motion.camera(t + h)[0])[0].ravel() / (2 * h)
    p = [motion.camera(t + k * 0.004)[1] for k in (-1, 0, 1)]
    acc = (p[0] - 2 * p[1] + p[2]) / 0.004 ** 2 / 9806.65
    q = cv2.Rodrigues(np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) @ r)[0].ravel()
    a = np.linalg.norm(q)
    ax = q / max(a, 1e-12) * math.sin(a / 2)
    # CoreMotion's user acceleration came out as minus the true one on two real recordings
    return (t, *(rate + rng.normal(0, 0.004, 3)), *(-r.T @ acc + rng.normal(0, 0.004, 3)), *(r.T @ [0, -1.0, 0]), *ax, math.cos(a / 2))


def _encoder(path, w, h, kbps):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-b:v", f"{int(kbps)}k", "-maxrate", f"{int(1.5 * kbps)}k", "-bufsize", f"{int(2 * kbps)}k", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


_NOISE = {}


def _grain(shape, rng):
    """A window of a larger noise field, so that each frame need not draw its own."""
    h, w = shape[:2]
    if (h, w) not in _NOISE:
        _NOISE[h, w] = rng.standard_normal((h + 211, w + 173, 3), np.float32)
    y, x = int(rng.integers(0, 211)), int(rng.integers(0, 173))
    return _NOISE[h, w][y:y + h, x:x + w]


def _sensor(lin, spec, rng, scale):
    img = cv2.GaussianBlur(lin, (0, 0), max(0.45, 0.65 * scale) * (0.7 + 0.3 * spec.noise))
    if spec.noise:
        sigma = np.sqrt(np.maximum(img, 0) * 2.2e-4 + 6e-6) * spec.noise
        img = img + sigma * _grain(img.shape, rng)
    return (np.clip(img, 0, 1) ** (1 / SRGB) * 255 + 0.5).astype(np.uint8)[:, :, ::-1]


def write_depth(path, records):
    """The DPT1 format specified in SOLID.md."""
    with open(path, "wb") as f:
        f.write(b"DPT1")
        for t, d, k in records:
            h, w = d.shape
            f.write(struct.pack("<dHH4f", t, w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
            f.write(d.astype("<f2").tobytes())


def render_clip(spec: Spec, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(1000 + spec.seed)
    reflected = spec.situation == "reflected"
    face_px = spec.face_px or 1285.0 * FACE_MM / 350.0
    if reflected:
        w, h, f = 1080, 1920, 1285.0
        if spec.face_px:
            w, h, f = 2 * int(w * face_px / 175 / 2), 2 * int(h * face_px / 175 / 2), f * face_px / 175
    else:
        # the face size sets the resolution, so the geometry stays the same
        q = face_px / (1285.0 * FACE_MM / spec.distance_mm)
        w, h, f = 2 * int(540 * q), 2 * int(960 * q), 1285.0 * q
    scale = w / 1080.0
    mirror = None
    if reflected:
        n = rot([math.radians(rng.uniform(-3, 3)), math.radians(rng.uniform(-3, 3)), 0]) @ np.array([0, 0, 1.0])
        mirror = (n, rng.uniform(330, 480))
        centre, forward = np.array([rng.uniform(-20, 20), rng.uniform(90, 140), -spec.distance_mm]), np.array([0, 0, -1.0])
    else:
        centre, forward = np.array([0, 0, spec.distance_mm]), np.array([0, 0, 1.0])
    slots = make_schedule(rng, spec.seconds, spec.halves, spec.equal_luminance)
    shown = make_schedule(np.random.default_rng(99991 + spec.seed), spec.seconds, spec.halves, spec.equal_luminance) if spec.wrong_schedule else slots
    scene = Scene(spec, rng, centre, forward)
    head, attack = scene.head, spec.attack
    motion = Motion(spec, rng, centre, forward)
    if attack == "live_still":
        motion.look = 1.0
    life, follow, portrait, sheet_mat, bend = 1.0, 0.0, None, None, None
    if attack == "live_follow":
        follow = 0.9
    donor = None
    mm_px = FACE_MM / face_px
    if attack in ("print", "print_bent", "cutout"):
        pw, ph = 210.0, 297.0
        portrait = Portrait(spec, rng, 1260, 1782, pw, False)
        img = portrait.frame(0.0).copy()
        img = np.clip(0.05 + 0.85 * img, 0, 1)
        bend = rng.uniform(130, 260) if attack == "print_bent" else None
        v, fc, uv = grid(pw, ph, 28, 36, bend)
        if attack == "cutout":
            # drop the triangles off the head, as scissors would
            m = cv2.erode((portrait.r.m >= len(portrait.scene.mats) - 3).astype(np.uint8), np.ones((9, 9)))
            v, fc, uv = grid(pw, ph, 84, 118, None)
            cx = np.clip((uv.mean(1) * [1260, 1782]).astype(int), 0, [1259, 1781])
            fc, uv = fc[m[cx[:, 1], cx[:, 0]] > 0], uv[m[cx[:, 1], cx[:, 0]] > 0]
        sheet_mat = scene.add_mat(Material(img, spec=0.012, shin=25.0, mm_per_texel=pw / 1260))
        scene.add(v, fc, uv, sheet_mat, "sheet")
        life = 0.0
    elif attack.startswith("replay"):
        size = {"replay_phone": (65.1, 141.1)}.get(attack, (344.0, 223.0))
        cw = 720 if attack == "replay_phone" else 1280
        ch = 2 * int(cw * size[1] / size[0] / 2)
        zoom = 0.42 if attack == "replay_phone" else rng.uniform(0.75, 1.0)
        portrait = Portrait(spec, rng, cw, ch, size[0] / zoom, True)
        v, fc, uv = grid(*size, 24, 16)
        sheet_mat = scene.add_mat(Material(np.zeros((ch, cw, 3), np.float32), diffuse=0.02, emissive=1.35, mirror=0.03))
        scene.add(v, fc, uv, sheet_mat, "sheet")
        v, fc, uv = grid(size[0] + 18, size[1] + 18, 24, 16)
        scene.add(v - [0, 0, 0.8], fc, uv, scene.add_mat(Material(np.full((8, 8, 3), 0.03, np.float32))), "sheet")
    elif attack.startswith("mask"):
        life = 0.0
        scene.add_head(head, _paint_mask(head, rng, attack == "mask_paper"), eye=Material(head.tex, spec=0.02, shin=60, eye=attack == "mask", mm_per_texel=0.28))
    else:
        scene.add_head(head, skin_material(head))
    if attack.startswith("swap"):
        other = Spec(head=spec.head + 1, seconds=spec.seconds)
        dp = Portrait(other, np.random.default_rng(spec.seed + 5), 900, 1200, 260.0, False)
        dimg = dp.frame(0.0).copy()
        iris = dp.cam.project(dp.scene.head.iris @ dp.scene.r0.T + dp.scene.centre, (np.eye(3), np.zeros(3)))[0]
        c, iod = iris.mean(0), np.linalg.norm(iris[0] - iris[1])
        mask = np.zeros(dimg.shape[:2], np.float32)
        cv2.ellipse(mask, (int(c[0]), int(c[1] + 0.55 * iod)), (int(0.98 * iod), int(1.25 * iod)), 0, 0, 360, 1.0, -1)
        # the same anatomical points on both heads: irises, nose tip, chin and mouth height from the shapes
        def anchors(hd):
            iri = [int(np.argmin(np.linalg.norm(hd.v - p, axis=1))) for p in hd.iris]
            near = np.abs(hd.v[:, 0]) < 4
            low = near & (hd.v[:, 1] > -75) & (hd.v[:, 1] < -20)
            nose = int(np.argmax(np.where(low, hd.v[:, 2], -1e9)))
            jaw = "AK_25_JawOpen" if hd.rocket else "MouthOpen_h"
            chin = int(np.argmax(np.where(near, np.linalg.norm(hd.shapes[jaw], axis=1), -1)))
            return iri + [nose, chin]
        px, _ = dp.cam.project(dp.scene.head.v[anchors(dp.scene.head)] @ dp.scene.r0.T + dp.scene.centre, (np.eye(3), np.zeros(3)))
        donor = (dimg, {"px": px, "idx": anchors(head), "fit": np.arange(4), "mask": cv2.GaussianBlur(mask, (0, 0), 14)})

    k1 = rng.uniform(-0.02, 0.02)
    cam = Camera(w, h, f, FRONT, np.zeros(3), k1)
    ren = Renderer(scene, cam, mm_px)
    kbps = 10000 * spec.bitrate * (w * h) / (1080 * 1920) + 300
    enc = _encoder(os.path.join(out_dir, "video.mp4"), w, h, kbps)
    back = None
    if reflected:
        back_cam = Camera(w, h, f, BACK, BACK_CAMERA, k1)
        back = (back_cam, Renderer(scene, back_cam, mm_px), _encoder(os.path.join(out_dir, "back.mp4"), w, h, kbps))
    # radiance of a white screen that lights a face at 350 mm with `screen_ratio` of the room light
    white = spec.screen_ratio * math.pi * 350.0 ** 2 / (SCREEN_MM[0] * SCREEN_MM[1])
    exposure = 0.33 / (0.45 * (scene.amb.mean() + 0.5 * scene.dir_rgb.mean() + 0.5 * spec.screen_ratio))
    n_frames = int(round(spec.seconds * FPS))
    truth, depth, swap_state, back_state = [], [], {}, {}
    for k in range(n_frames):
        t = k / FPS
        poses = [motion.camera(t + s * READOUT_S / 2) for s in (-1, 0, 1)]
        r, p = poses[1]
        geo, eyes = place(scene, motion, t, life, follow, poses[1])
        rgb = np.array([screen_rgb(shown, t * 1000, "rgb"), screen_rgb(shown, t * 1000, "rgb2" if spec.halves else "rgb")]) * white
        o, ex, ey, nz = p + r @ SCREEN_CENTRE, r[:, 0] * SCREEN_MM[0] / 2, r[:, 1] * SCREEN_MM[1] / 2, r[:, 2]
        if mirror:
            o, ex, ey, nz = reflect(o[None], mirror)[0], reflect(ex[None], mirror, True)[0], reflect(ey[None], mirror, True)[0], reflect(nz[None], mirror, True)[0]
        lights = lights_of(o, ex, ey, nz, rgb, SCREEN_MM[0] * SCREEN_MM[1])
        screen = (np.array([o, ex / (ex @ ex), ey / (ey @ ey), nz]), rgb)
        if mirror:
            level = next(s["torch"] for s in reversed(shown) if s["t_ms"] <= t * 1000 + 1e-6)
            led = p + r @ LED
            lights = tuple(np.concatenate([a, b]) for a, b in zip(lights, (led[None], -r[:, 2][None], np.full((1, 3), level * 350.0 ** 2 * 1.2))))
        if portrait is not None and portrait.moving:
            tex = portrait.frame(t)
            if attack == "replay_moire":
                tex = _moire(tex, t, 9.0)
            off, tw, th = ren.pool.tex[sheet_mat]
            for rr in (ren,) if back is None else (ren, back[1]):
                rr.pool.pool[off:off + tw * th * 3] = tex.astype(np.float32).ravel()
        lin = ren.draw(geo, poses, lights, screen, mirror, eyes)
        if spec.depth and k % 3 == 0 and not mirror:
            depth.append((t, *_depth_map(ren, cam, rng)))
        if donor is not None:
            head_v = next(g for g, part in zip(geo, scene.parts) if part.frame == "head")[0]
            lin = swap_faces(lin.copy(), reflect(head_v, mirror) if mirror else head_v, cam, poses[1], *donor, attack == "swap_lit", swap_state)
        enc.stdin.write(_sensor(lin * exposure, spec, rng, scale).tobytes())
        if back:
            lin = back[1].draw(geo, poses, lights, screen, None, eyes)
            if donor is not None and attack != "swap_one":
                lin = swap_faces(lin.copy(), head_v, back[0], poses[1], *donor, attack == "swap_lit", back_state)
            back[2].stdin.write(_sensor(lin * exposure, spec, rng, scale).tobytes())
        c, z = cam.project(reflect(eyes[:, :3], mirror) if mirror else eyes[:, :3], poses[1])
        rec = {"t": t, "p": p.tolist(), "eyes_px": c.tolist(), "eyes_z": z.tolist()}
        if mirror:
            # the plane in front-camera axes, as shared/rigid.py reports it
            rec["mirror_n"] = (FRONT @ r.T @ mirror[0]).tolist()
            rec["mirror_d"] = float(mirror[1] - mirror[0] @ p)
        truth.append(rec)
    for e in [enc] + ([back[2]] if back else []):
        e.stdin.close()
        e.wait()
    with open(os.path.join(out_dir, "imu.bin"), "wb") as fh:
        fh.write(b"IMU1")
        for t in np.arange(-0.05, spec.seconds + 0.05, 0.01):
            fh.write(struct.pack("<d13f", *_imu_sample(motion, float(t), rng)))
    ks = {"fx": float(cam.k[0, 0]), "fy": float(cam.k[1, 1]), "cx": float(cam.k[0, 2]), "cy": float(cam.k[1, 2])}
    capture = {
        "device_model": "solid-sim", "frame": {"width": w, "height": h, "fps": FPS, "codec": "h264"}, "intrinsics": ks,
        "screen": {"width_mm": SCREEN_MM[0], "height_mm": SCREEN_MM[1], "centre_from_front_camera_mm": SCREEN_CENTRE[:2].tolist()},
        "exposure_locked": True, "wb_locked": True, "video_mirrored": False, "pts_to_wall_ms": 0.0,
    }
    if back:
        capture["back"] = {"intrinsics": ks, "frame": {"width": w, "height": h}, "position_from_front_camera_mm": BACK_CAMERA.tolist()}
    for name, obj in (("capture.json", capture), ("schedule.json", slots), ("truth.json", {"spec": asdict(spec), "head": head.name, "frames": truth})):
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(obj, fh)
    if depth:
        write_depth(os.path.join(out_dir, "depth.bin"), depth)
    return {"dir": out_dir, "size": [w, h], "face_px": face_px}


def _depth_map(ren, cam, rng, size=(180, 320)):
    """TrueDepth-like map: millimetre noise growing with range, holes at depth edges."""
    iz = cv2.resize(ren.zb, size, interpolation=cv2.INTER_NEAREST)
    z = np.where(iz > 0, 1.0 / np.maximum(iz, 1e-9), np.nan) / 1000.0
    z = z + rng.normal(0, 1, z.shape) * 0.0008 * (z / 0.35) ** 2
    g = cv2.morphologyEx(np.nan_to_num(z).astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3)))
    z[(g > 0.05) | (rng.random(z.shape) < 0.01) | (z > 5)] = np.nan
    s = np.diag([size[0] / cam.w, size[1] / cam.h, 1.0])
    return z.astype(np.float16), s @ cam.k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    for name, val in asdict(Spec()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(val, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=val)
        else:
            ap.add_argument(flag, type=type(val), default=val)
    a = vars(ap.parse_args())
    print(json.dumps(render_clip(Spec(**{k: v for k, v in a.items() if k != "out"}), a["out"])))


if __name__ == "__main__":
    main()
