"""Fast deterministic checks of checks/solid/solid.py on exactly known geometry.

No video, model or download: a textured surface is drawn from known camera poses and
handed over with its true landmarks, so only the mathematics is under test.
Run: .venv-pad/bin/python -m pytest -q test_solid.py
"""
import functools
import math
import struct

import cv2
import numpy as np
import pytest

from checks.solid import solid

cv2.setNumThreads(1)
W, H, F = 480, 640, 620.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
CAPTURE = {"intrinsics": {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2}, "frame": {"width": W, "height": H}, "wb_locked": True}
COLOURS = [(0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248), (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72)]
SECONDS, FPS = 7.0, 15.0


def schedule(seed):
    rng = np.random.default_rng(seed)
    out, a, b = [], 0, 1
    for k in range(int(SECONDS / 0.2) + 1):
        if k % 2 == 0:
            a = int(rng.integers(8))
        else:
            b = int(rng.integers(8))
        out.append({"t_ms": 200.0 * k, "rgb": COLOURS[a], "rgb2": COLOURS[b]})
    return out


def surface(shape):
    x = solid.CANON.copy()
    if shape == "plane":
        x[:, 2] = 0
    if shape == "bent":
        x[:, 2] = x[:, 0] ** 2 / 300.0
    n = np.zeros_like(x)
    t = solid.TRIS
    fn = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    fn *= np.where(fn[:, 2:] > 0, -1.0, 1.0)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return x, n / np.linalg.norm(n, axis=1, keepdims=True)


def texture():
    rng = np.random.default_rng(3)
    a = sum(s * cv2.GaussianBlur(rng.normal(0, 1, (440, 400)).astype(np.float32), (0, 0), s) for s in (2, 5, 11))
    return np.clip(0.42 + 0.11 * a, 0.12, 0.8)


def poses(motion):
    """Camera rotation and position in head axes, over time."""
    t = np.arange(0, SECONDS, 1 / FPS)
    a = math.radians(14) * np.sin(2 * np.pi * 0.31 * t)
    b = math.radians(7) * np.sin(2 * np.pi * 0.22 * t + 1)
    if motion == "rotate":
        return t, [(cv2.Rodrigues(np.array([q / 2, p / 2, 0]))[0], np.array([0, 0, -350.0])) for p, q in zip(a, b)]
    return t, [((r := cv2.Rodrigues(np.array([q, p, 0]))[0]), r @ np.array([0, 0, -350.0])) for p, q in zip(a, b)]


@functools.lru_cache(maxsize=None)
def filmed(shape, motion="orbit", seed=1):
    """A tape of the surface, lit by the room and by the two halves of the screen."""
    x, n = surface(shape)
    tex = texture()
    t, cams = poses(motion)
    rec, sched = solid.Recorder(), schedule(seed)
    rng = np.random.default_rng(0)
    tp = np.float32(x[:, :2] * [2, 2] + [200, 190])
    order = np.argsort(-x[solid.TRIS][:, :, 2].mean(axis=1))
    for ti, (r, c) in zip(t, cams):
        cam = (x - c) @ r
        uv = cam[:, :2] / cam[:, 2:] * F + [W / 2, H / 2]
        eu, el = solid.screen_shading(x, n, (r.T, -r.T @ c), solid.SCREEN_CENTRE_MM)
        s = 0.35 * 350.0 ** 2
        up, low = (solid.screen_light(sched, np.array([ti]), 0.0, key)[0] for key in ("rgb", "rgb2"))
        img = np.full((H, W, 3), 0.25, np.float32)
        for tri in solid.TRIS[order]:
            d = np.float32(uv[tri])
            x0, y0 = np.floor(d.min(axis=0)).astype(int) - 1
            w, h = np.ceil(d.max(axis=0)).astype(int) + 2 - (x0, y0)
            if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                continue
            m = cv2.getAffineTransform(tp[tri], d - np.float32([x0, y0]))
            patch = cv2.warpAffine(tex, m, (int(w), int(h)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mask, np.round((d - [x0, y0]) * 16).astype(np.int32), 1, shift=4)
            light = 0.8 + s * (eu[tri].mean() * up + el[tri].mean() * low)
            roi = img[y0:y0 + h, x0:x0 + w]
            roi[mask > 0] = (patch[:, :, None] * light.astype(np.float32))[mask > 0]
        img = np.clip((0.55 * img) ** (1 / solid.GAMMA) * 255 + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)[:, :, ::-1]
        iris = np.array([uv[[33, 133]].mean(axis=0)] * 5 + [uv[[263, 362]].mean(axis=0)] * 5)
        rec.push(float(ti), img, np.vstack([uv, iris]))
    return rec.tape


@pytest.fixture(autouse=True)
def no_models(monkeypatch):
    monkeypatch.setattr(solid, "_pad_crops", lambda frame, lm: None)


def motion(shape, how="orbit"):
    return solid.motion_evidence(filmed(shape, how), K, "test", None)


def test_head_is_solid():
    ev, _ = motion("head")
    assert ev["status"] == "pass", ev["reason"]
    assert 0.7 < ev["number"] < 1.3


@pytest.mark.parametrize("shape", ["plane", "bent"])
def test_sheet_is_flat(shape):
    ev, _ = motion(shape)
    assert ev["status"] == "fail", ev["reason"]
    assert abs(ev["number"]) < 0.15


def test_turning_on_the_spot_says_nothing():
    ev, _ = motion("head", "rotate")
    assert ev["status"] == "cannot_tell"
    assert "move the phone" in ev["reason"]


def light(shape, seed):
    ev, state = motion(shape)
    return solid.light_evidence(filmed(shape), state, schedule(seed), CAPTURE, "direct")


def test_screen_light_has_the_shape_of_a_head():
    ev = light("head", 1)
    assert ev["lit_by_screen"] and ev["status"] == "pass", ev["reason"]


def test_screen_light_on_a_sheet_has_none():
    ev = light("plane", 1)
    assert ev["lit_by_screen"] and ev["status"] == "fail", ev["reason"]


def test_wrong_schedule_is_not_this_screen():
    ev = light("head", 2)
    # another lamp looks the same, so it is told and accuses nobody
    assert not ev["lit_by_screen"] and ev["status"] == "cannot_tell" and ev["steps"]["against"], ev["reason"]


def test_depth_and_its_file_format(tmp_path):
    for shape, want in (("head", "pass"), ("plane", "fail")):
        tape = filmed(shape)
        x, _ = surface(shape)
        s = 0.25
        k = np.diag([s, s, 1.0]) @ K
        path = tmp_path / f"{shape}.bin"
        with open(path, "wb") as f:
            f.write(b"DPT1")
            for t, (r, c) in list(zip(*poses("orbit")))[::8]:
                cam = (x - c) @ r
                uv = cam[:, :2] / cam[:, 2:] * F * s + [W * s / 2, H * s / 2]
                d = np.full((int(H * s), int(W * s)), np.nan, np.float16)
                for tri in solid.TRIS[np.argsort(-cam[solid.TRIS][:, :, 2].mean(axis=1))]:
                    layer = np.zeros(d.shape, np.uint8)
                    cv2.fillConvexPoly(layer, np.round(uv[tri] * 16).astype(np.int32), 1, shift=4)
                    d[layer > 0] = cam[tri, 2].mean() / 1000
                f.write(struct.pack("<dHH4f", t, d.shape[1], d.shape[0], k[0, 0], k[1, 1], k[0, 2], k[1, 2]) + d.tobytes())
        ev = solid.depth_evidence(tape, solid.read_depth(path), K)
        assert ev["status"] == want, ev
        assert 55 < ev["eye_spacing_mm"] < 72


def test_mirror_stereo_rays_meet():
    x = solid.CANON[solid._STEADY]
    face = x @ np.diag([-1.0, 1.0, -1.0]) + [10.0, 40.0, -350.0]
    n = np.array([0.05, -0.03, 1.0])
    n /= np.linalg.norm(n)
    d, at = 400.0, solid.FRONT @ np.array([22.0, -4.0, -9.0])
    img = face - 2 * np.outer(face @ n - d, n)
    front = img[:, :2] / img[:, 2:] * F + [W / 2, H / 2]
    flipped = np.c_[W - 1 - front[:, 0], front[:, 1]]
    kf = K.copy()
    kf[0, 2] = W - 1 - K[0, 2]
    b = (face - at) @ (solid.FRONT @ solid.BACK)
    back = b[:, :2] / b[:, 2:] * F + [W / 2, H / 2]
    o, u, v = solid.stereo_rays(flipped, back, kf, K, n, d)
    p, miss, near = solid._meet(o, u, at, v)
    assert near.min() > 0 and miss.max() < 1e-6
    assert np.abs(p - face).max() < 1e-6


def test_mirror_plane_from_rigid_poses():
    from shared import rigid

    class Seen:
        times, solutions = [], []

        def choose_frames(self):
            pass

    layout = np.array([[x, y] for x in (-17.0, 17.0) for y in (-49.6, -15.6, 15.6, 49.6)])
    centre = solid.FRONT @ np.array(solid.SCREEN_CENTRE_MM)
    want, seen = [], Seen()
    for i in range(24):
        n = np.array([0.25 * math.sin(i / 3), 0.2 * math.cos(i / 4), 1.0])
        n /= np.linalg.norm(n)
        d = 400.0 + 5 * math.sin(i)
        x = centre + np.c_[layout, np.zeros(len(layout))] @ solid.FRONT
        x = x - 2 * np.outer(x @ n - d, n)
        px = x[:, :2] / x[:, 2:] * F + [W / 2, H / 2]
        seen.times.append(1000.0 + 33 * i)
        seen.solutions.append(rigid.planar_poses(layout, px, K))
        want.append((n, d))
    got = solid.mirror_from_rigid(seen, 1000.0)
    for g, (n, d) in zip(got, want):
        assert np.degrees(np.arccos(min(1.0, float(np.dot(g["n"], n))))) < 0.1
        assert abs(g["d_mm"] - d) < 1.0


def test_summary_is_conservative():
    def ev(**kw):
        base = {k: {"status": "cannot_tell", "reason": ""} for k in ("motion", "scale", "light", "glint", "artefacts", "depth", "model")}
        for k, v in kw.items():
            base[k]["status"] = v
        return base

    assert solid.summarise(ev())["status"] == "cannot_tell"
    assert solid.summarise(ev(motion="fail"))["status"] == "flat"
    assert solid.summarise(ev(motion="pass"))["status"] == "cannot_tell"
    assert solid.summarise(ev(motion="pass", light="pass"))["status"] == "solid"
    assert solid.summarise(ev(motion="pass", light="pass", model="fail"))["status"] == "inconsistent"
    advice = ev(motion="pass", light="pass", model="fail")
    advice["model"]["advisory"] = True
    assert solid.summarise(advice)["status"] == "solid"
