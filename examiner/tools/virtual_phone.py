"""Stand-in for the phone: renders one video segment showing the challenge
pattern a set of slots derives, plus matching IMU samples.

usage: virtual_phone.py request.json video_out imu_out

Mode 2 is a geometric simulation of a phone held in front of a mirror: the
screen is reflected through a fixed world plane and projected into the front
camera, so the mirror reversal and the pose come from the geometry.

  world        x, y up (gravity is -y), z from the phone toward the mirror
  device       x right, y up, z out of the screen; camera at the origin
  camera       x image-right, y image-down, z out of the screen
  quaternion   x, y, z, w (Hamilton) of the rotation taking DEVICE vectors to
               a z-up reference frame, as CMAttitude.quaternion is believed to

  VP_ATTACK    imu-mismatch | overlay | second-screen | second-screen-flipped
  VP_NOISE     scales the camera's imperfections together (default 1):
               pixel noise 3 grey levels, blur 0.35 px, and 0.15 px of jitter
               on the projected phone outline (rolling shutter, distortion,
               focus: the rendering alone localises to ~0.02 px, unlike a phone)
  VP_PIXEL_NOISE, VP_BLUR, VP_JITTER   set one of those on its own
  VP_EXPOSURE_MS, VP_READOUT_MS   exposure time and rolling-shutter readout of
               the whole frame (default 16.7 and 20): an exposure that straddles
               a slot change shows both slots blended, row by row
  VP_DISPLAY_LATENCY_MS   how long after its slot starts the screen shows it (default 0)
  VP_LAYOUT=iphone16   the layout an iPhone 16 reports instead of the protocol's proportions
  VP_LAYOUT=fast       the fast app's layout: symbols off centre, colours split above the middle
  VP_SIZE, VP_FX, VP_MIRROR_MM   frame size, focal length in pixels, mirror distance
  VP_TRUTH=1   also write the true mirror normal per frame to truth.jsonl
"""
import json
import math
import os
import struct
import sys

import cv2
import numpy as np
import segno

W, H = (int(v) for v in os.environ.get("VP_SIZE", "540x960").split("x"))
FPS = 30
# incommensurate, so the motion never repeats within a session
ROLL = [(0.07, 0.31, 0.0), (0.05, 0.47, 1.3), (0.03, 0.83, 2.1), (0.02, 1.31, 0.7)]

# VP_ATTACK=imu-mismatch: the IMU describes some other motion
# VP_ATTACK=overlay: correct screen stamped at a fixed frontal pose onto footage it never lit
# VP_ATTACK=second-screen: correct pattern on a display fixed in the room, seen directly
# VP_ATTACK=second-screen-flipped: the same display showing a pre-mirrored pattern
ATTACK = os.environ.get("VP_ATTACK", "")
NOISE = float(os.environ.get("VP_NOISE", "1"))
PIXEL_NOISE = float(os.environ.get("VP_PIXEL_NOISE", 3.0 * NOISE))
BLUR = float(os.environ.get("VP_BLUR", 0.35 * NOISE))
JITTER = float(os.environ.get("VP_JITTER", 0.15 * NOISE))
EXPOSURE_MS = max(float(os.environ.get("VP_EXPOSURE_MS", "16.7")), 1e-3)
READOUT_MS = float(os.environ.get("VP_READOUT_MS", "20"))
DISPLAY_LATENCY_MS = float(os.environ.get("VP_DISPLAY_LATENCY_MS", "0"))

OTHER = [(0.07, 0.23, 0.5), (0.05, 0.59, 0.2), (0.03, 0.97, 1.0), (0.02, 1.13, 2.6)]

FX = FY = float(os.environ.get("VP_FX", 700.0 * W / 540.0))
CX, CY = W / 2.0 - 3.0 * W / 540.0, H / 2.0 + 5.0 * H / 960.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
MIRROR_MM = float(os.environ.get("VP_MIRROR_MM", "400"))
SCREEN_MM = (65.1, 141.1)
BODY_MM = (71.5, 147.5)
SCREEN_CENTRE_D = np.array([-4.0, -66.0, 0.0])
B = np.diag([-1.0, -1.0, 1.0])
REF_FROM_WORLD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
MASTER_PPM = 12.0
QR_MODULES = 21
LAYOUT = os.environ.get("VP_LAYOUT", "")
# as an iPhone 16 running the app reports it
IPHONE16_LAYOUT = {
    "mode": 2,
    "qrs": [{"center_mm": [0.028, 32.578], "side_mm": 51.021, "modules": 21}, {"center_mm": [0.028, -32.578], "side_mm": 51.021, "modules": 21}],
    "fiducials_mm": [[-16.979, 49.585], [17.035, 49.585], [-16.979, 15.571], [-16.979, -15.571], [17.035, -15.571], [-16.979, -49.585]],
    "fiducial_dot_mm": 7.289,
    "fiducial_pad_mm": 12.148,
    "colour_patches_mm": [[0, 0, 30.598, 5.115]],
}
# as the fast-protocol app reports it: the lower colour starts above the middle
FAST_LAYOUT = {
    "mode": 2,
    "qrs": [{"center_mm": [0.028, 35.45], "side_mm": 46.383, "modules": 21}, {"center_mm": [0.028, -22.363], "side_mm": 46.383, "modules": 21}],
    "fiducials_mm": [[-15.433, 50.91], [15.488, 50.91], [-15.433, 19.989], [-15.433, -6.902], [15.488, -6.902], [-15.433, -37.824]],
    "fiducial_dot_mm": 6.626,
    "fiducial_pad_mm": 11.043,
    "colour_patches_mm": [[0, 8.655, 30.598, 1.651], [0, 4.404, 30.598, 1.623]],
    "colour_split_mm": 6.516,
    "stop_control_mm": [0.028, -59.635, 4.97],
}
SUPERSAMPLE = 4

# amplitude rad, frequency Hz, phase: about +-12 deg yaw, +-8 deg pitch, +-7 deg roll
MOTION = {
    "yaw": [(0.085, 0.23, 0.4), (0.060, 0.41, 2.0), (0.040, 0.71, 1.1), (0.025, 1.17, 0.3)],
    "pitch": [(0.055, 0.29, 1.7), (0.040, 0.53, 0.2), (0.028, 0.89, 2.6), (0.017, 1.27, 1.0)],
    "roll": [(0.050, 0.31, 0.0), (0.035, 0.47, 1.3), (0.022, 0.83, 2.1), (0.015, 1.31, 0.7)],
}
OTHER_MOTION = {
    "yaw": [(0.085, 0.19, 2.2), (0.060, 0.37, 0.6), (0.040, 0.79, 2.9), (0.025, 1.09, 1.4)],
    "pitch": [(0.055, 0.26, 0.3), (0.040, 0.61, 1.9), (0.028, 0.94, 0.8), (0.017, 1.21, 2.5)],
    "roll": [(0.050, 0.23, 0.5), (0.035, 0.59, 0.2), (0.022, 0.97, 1.0), (0.015, 1.13, 2.6)],
}
# hand sway of the camera position, mm
SWAY = [[(6.0, 0.17, 0.9), (3.0, 0.43, 2.4)], [(5.0, 0.21, 0.1), (2.5, 0.57, 1.6)], [(12.0, 0.13, 2.0), (5.0, 0.37, 0.5)]]


def roll(t):
    return sum(a * math.sin(2 * math.pi * f * t + p) for a, f, p in ROLL)


def roll_rate(t, terms=ROLL):
    return sum(a * 2 * math.pi * f * math.cos(2 * math.pi * f * t + p) for a, f, p in terms)


def wave(terms, t):
    return sum(a * math.sin(2 * math.pi * f * t + p) for a, f, p in terms)


def lit(rgb, ambient):
    skin = np.array([0.55, 0.42, 0.36])
    v = skin * (ambient + (1 - ambient) * (np.array(rgb) / 255.0) ** 2.2)
    return tuple(int(255 * c ** (1 / 2.2)) for c in v[::-1])


def background():
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(rng.integers(40, 200, (H * 2, W * 2, 3), dtype=np.uint8), (0, 0), 6)
    for _ in range(60):
        p = rng.integers(0, [W * 2, H * 2])
        cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in p + rng.integers(20, 120, 2)),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def qr_matrix(text):
    """Version 1 (21 modules), level L, alphanumeric, as the phone app draws it."""
    return np.array(segno.make(text, version=1, error="l", mode="alphanumeric", micro=False, boost_error=False).matrix, dtype=np.uint8)


def layout_mm():
    """Mode 2 screen layout, mm from the screen centre, x right / y up as viewed."""
    if LAYOUT == "iphone16":
        return IPHONE16_LAYOUT
    if LAYOUT == "fast":
        return FAST_LAYOUT
    w, h = SCREEN_MM
    s = min(0.80 * w, 0.38 * h)
    y = s / 2 + 0.10 * w
    module = s / QR_MODULES
    inset = 3.5 * module
    fiducials = []
    for cy in (y, -y):
        fiducials += [[-s / 2 + inset, cy + s / 2 - inset], [s / 2 - inset, cy + s / 2 - inset], [-s / 2 + inset, cy - s / 2 + inset]]
    band = (h / 2 - (y + s / 2)) / 2
    patches = [[0.0, 0.0, 0.30 * w, 0.06 * w]]
    if band > 0.03 * w:
        patches += [[0.0, sign * (y + s / 2 + band), 0.30 * w, 0.6 * band] for sign in (1, -1)]
    return {
        "mode": 2,
        "qrs": [{"center_mm": [0.0, round(cy, 3)], "side_mm": round(s, 3), "modules": QR_MODULES} for cy in (y, -y)],
        "fiducials_mm": [[round(v, 3) for v in f] for f in fiducials],
        "fiducial_dot_mm": round(3 * module, 3),
        "fiducial_pad_mm": round(5 * module, 3),
        "colour_patches_mm": [[round(v, 3) for v in p] for p in patches],
    }


def capture_info(req):
    return {
        "device_model": "virtual-phone",
        "frame": {"width": W, "height": H, "fps": FPS, "codec": "mp4v"},
        "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
        "video_mirrored": False,
        "pts_to_wall_ms": req["t0_ms"],
        "screen": {"width_mm": SCREEN_MM[0], "height_mm": SCREEN_MM[1]},
        "layout": layout_mm(),
        "quaternion_order": "xyzw",
    }


def draw_phone(texts, rgb, ppm=MASTER_PPM, flipped=False, rgb2=None):
    """Phone body with the mode 2 screen on it as (BGR, alpha), `ppm` pixels
    per mm: two QR symbols, black on the palette colour, nothing else. A text
    of None leaves its symbol out; `rgb2` colours the lower half."""
    lay = layout_mm()
    bw, bh = BODY_MM
    size = (int(round(bw * ppm)), int(round(bh * ppm)))
    img = np.full((size[1], size[0], 3), 20, np.uint8)
    alpha = np.zeros((size[1], size[0]), np.uint8)
    r = int(8.0 * ppm)
    cv2.rectangle(alpha, (r, 0), (size[0] - 1 - r, size[1] - 1), 255, -1)
    cv2.rectangle(alpha, (0, r), (size[0] - 1, size[1] - 1 - r), 255, -1)
    for cx in (r, size[0] - 1 - r):
        for cy in (r, size[1] - 1 - r):
            cv2.circle(alpha, (cx, cy), r, 255, -1, cv2.LINE_AA)

    # layout coordinates of every pixel centre, so nothing is placed by rounding a corner
    x = (np.arange(size[0]) + 0.5) / ppm - bw / 2
    y = bh / 2 - (np.arange(size[1]) + 0.5) / ppm
    if flipped:
        x = -x
    sw, sh = SCREEN_MM
    cols, rows = np.abs(x) < sw / 2, np.abs(y) < sh / 2
    img[np.ix_(rows, cols)] = (rgb[2], rgb[1], rgb[0])
    if rgb2 is not None:
        img[np.ix_(rows & (y < lay.get("colour_split_mm", 0.0)), cols)] = (rgb2[2], rgb2[1], rgb2[0])
    if "stop_control_mm" in lay:
        sx, sy, sr = lay["stop_control_mm"]
        centre = (int(round((sx + bw / 2) * ppm)) if not flipped else int(round((bw / 2 - sx) * ppm)), int(round((bh / 2 - sy) * ppm)))
        cv2.circle(img, centre, int(round(sr * ppm)), (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(img, centre, int(round(0.45 * sr * ppm)), (40, 40, 200), -1, cv2.LINE_AA)
    for text, qr in zip(texts, lay["qrs"]):
        if text is None:
            continue
        m = qr_matrix(text)
        side, n = qr["side_mm"], qr["modules"]
        col = np.floor((x - (qr["center_mm"][0] - side / 2)) / side * n).astype(int)
        row = np.floor(((qr["center_mm"][1] + side / 2) - y) / side * n).astype(int)
        ci, ri = np.flatnonzero((col >= 0) & (col < n)), np.flatnonzero((row >= 0) & (row < n))
        dark = m[np.ix_(row[ri], col[ci])].astype(bool)
        block = img[np.ix_(ri, ci)]
        block[dark] = 0
        img[np.ix_(ri, ci)] = block
    return img, alpha


def phone_layer(texts, rgb, ppm, flipped=False, rgb2=None):
    """draw_phone() reduced to `ppm` pixels per mm with area averaging."""
    img, alpha = draw_phone(texts, rgb, flipped=flipped, rgb2=rgb2)
    size = (int(round(BODY_MM[0] * ppm)), int(round(BODY_MM[1] * ppm)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)


def screen_states(slots):
    """What the screen shows from each slot's start. A revision 2 slot changes
    one symbol's text and leaves the other's up; its rgb2 is the lower half's colour."""
    states, held = [], [None, None]
    for s in slots:
        if "symbol" in s:
            if s.get("shown"):
                held = list(s["shown"])
            held[s["symbol"]] = s["qr"]
            held[1] = s.get("qr2") or held[1]
            texts = tuple(held)
        else:
            texts = (s["qr"], s.get("qr2") or s["qr"])
        states.append({"t_ms": s["t_ms"], "texts": texts, "rgb": s["rgb"], "rgb2": s.get("rgb2")})
    return states


def both_halves(rgb, rgb2):
    """The colour of light from a screen showing rgb above and rgb2 below."""
    if rgb2 is None:
        return rgb
    mean = ((np.array(rgb) / 255.0) ** 2.2 + (np.array(rgb2) / 255.0) ** 2.2) / 2
    return [float(v) for v in 255.0 * mean ** (1 / 2.2)]


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


MIRROR_NORMAL = rot_y(math.radians(3.0)) @ rot_x(math.radians(-2.0)) @ np.array([0.0, 0.0, 1.0])


def attitude(t, motion=MOTION):
    """R_wd: device axes written in world coordinates."""
    return rot_y(wave(motion["yaw"], t)) @ rot_x(wave(motion["pitch"], t)) @ rot_z(wave(motion["roll"], t))


def position(t):
    return np.array([wave(terms, t) for terms in SWAY])


def reflect(x):
    return x - 2.0 * np.outer(x @ MIRROR_NORMAL - MIRROR_MM, MIRROR_NORMAL)


def to_pixels(world, r_wd, p):
    cam = (world - p) @ r_wd @ B
    return np.c_[FX * cam[:, 0] / cam[:, 2] + CX, FY * cam[:, 1] / cam[:, 2] + CY], cam


def screen_to_world(pts, r_wd, p):
    """Layout points (mm from the screen centre) on the device, in world coordinates."""
    dev = SCREEN_CENTRE_D + np.c_[pts, np.zeros(len(pts))]
    return p + dev @ r_wd.T


def display_to_world(pts):
    """Layout points on the stand-alone display of the second-screen attack."""
    centre = np.array([25.0, -45.0, 0.95 * MIRROR_MM * 2])
    r = rot_y(math.radians(4.0)) @ rot_x(math.radians(-3.0))
    # a viewer looking along +z with y up has their right hand toward -x
    return centre + np.c_[-pts[:, 0], pts[:, 1], np.zeros(len(pts))] @ r.T


def phone_quad(r_wd, p):
    """Image positions of the body's corners (canvas order TL, TR, BR, BL)."""
    bw, bh = BODY_MM
    corners = np.array([[-bw / 2, bh / 2], [bw / 2, bh / 2], [bw / 2, -bh / 2], [-bw / 2, -bh / 2]])
    if ATTACK.startswith("second-screen"):
        world = display_to_world(corners)
    elif ATTACK == "overlay":
        r_wd, p = np.eye(3), np.zeros(3)
        world = reflect(screen_to_world(corners, r_wd, p))
    else:
        world = reflect(screen_to_world(corners, r_wd, p))
    return to_pixels(world, r_wd, p)[0]


def paste(frame, layer, alpha, quad):
    """Warps the layer onto the frame, supersampled so small modules stay crisp."""
    h, w = layer.shape[:2]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 3
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, frame.shape[1]), min(y1, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    s = SUPERSAMPLE
    src = np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    dst = np.float32((quad - (x0, y0) + 0.5) * s - 0.5)
    m = cv2.getPerspectiveTransform(src, dst)
    size = ((x1 - x0) * s, (y1 - y0) * s)
    colour = cv2.warpPerspective(layer, m, size, flags=cv2.INTER_LINEAR)
    cover = cv2.warpPerspective(alpha, m, size, flags=cv2.INTER_LINEAR)
    colour = cv2.resize(colour, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)
    cover = cv2.resize(cover, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)[:, :, None] / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(roi * (1 - cover) + colour * cover, 0, 255).astype(np.uint8)


def quaternion(r):
    """x, y, z, w of a rotation matrix."""
    rv = cv2.Rodrigues(r)[0].ravel()
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    axis = rv / angle
    s = math.sin(angle / 2)
    return axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)


def imu_sample(t, motion):
    h = 1e-3
    r = attitude(t, motion)
    rate = cv2.Rodrigues(attitude(t - h, motion).T @ attitude(t + h, motion))[0].ravel() / (2 * h)
    accel = (position(t + 0.01) - 2 * position(t) + position(t - 0.01)) / 1e-4 / 9806.65
    return (t, *rate, *(r.T @ accel), *(r.T @ np.array([0.0, -1.0, 0.0])), *quaternion(REF_FROM_WORLD @ r))


def exposed_slots(slots, wall):
    """(screen state, share of each image row's exposure during which it was up)
    for the frame whose first row starts exposing at `wall`."""
    row_start = wall + READOUT_MS * np.arange(H) / H
    shown = [s["t_ms"] + DISPLAY_LATENCY_MS for s in slots]
    out = []
    for k, slot in enumerate(slots):
        lo = shown[k] if k else -np.inf
        hi = shown[k + 1] if k + 1 < len(slots) else np.inf
        share = np.clip(np.minimum(row_start + EXPOSURE_MS, hi) - np.maximum(row_start, lo), 0.0, None) / EXPOSURE_MS
        if share.max() > 1e-6:
            out.append((slot, share.astype(np.float32)))
    return out


def render_mirror(req, video_out, imu_out, bg, slots, rng, out_dir):
    if out_dir and not os.path.exists(os.path.join(out_dir, "capture.json")):
        tmp = os.path.join(out_dir, f"capture.json.{os.getpid()}")
        with open(tmp, "w") as f:
            json.dump(capture_info(req), f, indent=1)
        os.replace(tmp, os.path.join(out_dir, "capture.json"))
    truth = open(os.path.join(out_dir, "truth.jsonl"), "a") if out_dir and os.environ.get("VP_TRUTH") else None

    work_ppm = float(np.clip(1.1 * SUPERSAMPLE * FX / (2 * MIRROR_MM), 1.0, MASTER_PPM))
    layers = {}
    bg_k = np.array([[FX, 0, CX + W / 2.0], [0, FY, CY + H / 2.0], [0, 0, 1.0]])
    face_world = (2 * MIRROR_MM + 350.0) / (2 * MIRROR_MM) * (reflect(SCREEN_CENTRE_D[None])[0] + np.array([0.0, 128.0, 0.0]))
    n = max(1, round((req["t_end_ms"] - req["t_start_ms"]) * FPS / 1000))
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    states = screen_states(slots)
    for k in range(n):
        wall = req["t_start_ms"] + k * 1000.0 / FPS
        t = (wall - req["t0_ms"]) / 1000.0
        r_wd, p = attitude(t), position(t)
        scene = cv2.warpPerspective(bg, K @ B @ r_wd.T @ B @ np.linalg.inv(bg_k), (W, H), borderMode=cv2.BORDER_REFLECT)
        face_px, face_cam = to_pixels(face_world[None], r_wd, p)
        radius = int(round(FX * 105.0 / face_cam[0, 2]))
        quad = phone_quad(r_wd, p) + rng.normal(0, JITTER, (4, 2))
        frame = np.zeros((H, W, 3), np.float32)
        for state, share in exposed_slots(states, wall):
            rgb, rgb2 = state["rgb"], state["rgb2"]
            spill = (255, 255, 255) if ATTACK == "overlay" else both_halves(rgb, rgb2)
            seen = scene.copy()
            cv2.ellipse(seen, (int(round(face_px[0, 0])), int(round(face_px[0, 1]))), (radius, radius), 0, 0, 360, lit(spill, 0.6), -1, cv2.LINE_AA)
            key = (state["texts"], tuple(rgb), tuple(rgb2 or ()))
            if key not in layers:
                layers[key] = phone_layer(state["texts"], rgb, work_ppm, ATTACK == "second-screen-flipped", rgb2)
            paste(seen, *layers[key], quad)
            frame += seen * share[:, None, None]
        if BLUR > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), BLUR)
        frame += rng.normal(0, PIXEL_NOISE, frame.shape)
        out.write(np.clip(frame, 0, 255).astype(np.uint8))
        if truth:
            n_c = B @ r_wd.T @ MIRROR_NORMAL
            truth.write(json.dumps({"wall_ms": wall, "n_c": n_c.tolist(), "d_mm": float(MIRROR_MM - MIRROR_NORMAL @ p)}) + "\n")
    out.release()
    if truth:
        truth.close()

    rec = struct.Struct("<d13f")
    motion = OTHER_MOTION if ATTACK == "imu-mismatch" else MOTION
    with open(imu_out, "wb") as f:
        f.write(b"IMU1")
        t = (req["t_start_ms"] - req["t0_ms"]) / 1000.0
        end = (req["t_end_ms"] - req["t0_ms"]) / 1000.0
        while t < end:
            f.write(rec.pack(*imu_sample(t, motion)))
            t += 0.01


def render_face(req, video_out, imu_out, bg, slots, rng):
    n = max(1, round((req["t_end_ms"] - req["t_start_ms"]) * FPS / 1000))
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for k in range(n):
        wall = req["t_start_ms"] + k * 1000.0 / FPS
        slot = [s for s in slots if s["t_ms"] <= wall + 1] or slots[:1]
        slot = slot[-1]
        t = (wall - req["t0_ms"]) / 1000.0
        angle = roll(t)
        m = cv2.getRotationMatrix2D((W, H), math.degrees(angle), 1.0)
        m[:, 2] -= (W / 2, H / 2)
        frame = cv2.warpAffine(bg, m, (W, H))
        cv2.ellipse(frame, (W // 2, H // 2), (150, 200), 0, 0, 360, lit(both_halves(slot["rgb"], slot.get("rgb2")), 0.35), -1)
        noise = rng.normal(0, 3, frame.shape)
        out.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
    out.release()

    rec = struct.Struct("<d13f")
    with open(imu_out, "wb") as f:
        f.write(b"IMU1")
        t = (req["t_start_ms"] - req["t0_ms"]) / 1000.0
        end = (req["t_end_ms"] - req["t0_ms"]) / 1000.0
        while t < end:
            rate = roll_rate(t, OTHER if ATTACK == "imu-mismatch" else ROLL)
            f.write(rec.pack(t, 0.0, 0.0, rate, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0))
            t += 0.01


def render(req, video_out, imu_out, out_dir=None):
    """`out_dir` is the bundle directory, where capture.json belongs."""
    rng = np.random.default_rng(req["index"] + 1)
    slots = req["slots"]
    if req.get("wrong"):
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
        for s in slots:
            s["rgb"] = [int(v) for v in rng.integers(100, 255, 3)]
            s["qr"] = s["qr"][:6] + "".join(rng.choice(list(alphabet), 18))
            if "qr2" in s:
                s["qr2"] = s["qr2"][:6] + "".join(rng.choice(list(alphabet), 18))
            if "rgb2" in s:
                s["rgb2"] = [int(v) for v in rng.integers(100, 255, 3)]
    if req["mode"] == 2:
        render_mirror(req, video_out, imu_out, background(), slots, rng, out_dir)
    else:
        render_face(req, video_out, imu_out, background(), slots, rng)


def main():
    render(json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], os.path.dirname(os.path.abspath(sys.argv[1])))


if __name__ == "__main__":
    main()
