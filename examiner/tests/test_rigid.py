"""Pure-geometry tests of the reflection math (synthetic points, no video).

The scene is built from physical statements only (a plane, a pinhole, named
axes) and shares no matrices with shared/rigid.py, so a common sign error cannot hide.
The last block draws one still of the screen to test the finder search.

run: .venv/bin/python test_rigid.py
"""
import math
import sys

import cv2
import numpy as np

from shared import rigid

F, CX, CY, SIZE = 700.0, 267.0, 485.0, (540, 960)
SCREEN_W = 65.1
OFFSET_D = np.array([-4.0, -66.0, 0.0])
QR_SIDE = 0.80 * SCREEN_W
QR_Y = QR_SIDE / 2 + 0.10 * SCREEN_W
MODULE = QR_SIDE / 21
# finder centres: upper symbol top-left, top-right, bottom-left, then the lower symbol's
FIDUCIALS = np.array([[sx * (QR_SIDE / 2 - 3.5 * MODULE), cy + sy * (QR_SIDE / 2 - 3.5 * MODULE)]
                      for cy in (QR_Y, -QR_Y) for sx, sy in ((-1, 1), (1, 1), (-1, -1))])
CAPTURE = {
    "frame": {"width": SIZE[0], "height": SIZE[1]},
    "intrinsics": {"fx": F, "fy": F, "cx": CX, "cy": CY},
    "pts_to_wall_ms": 0,
    "screen": {"width_mm": SCREEN_W, "height_mm": 141.1},
    "layout": {
        "mode": 2,
        "qrs": [{"center_mm": [0, QR_Y], "side_mm": QR_SIDE, "modules": 21}, {"center_mm": [0, -QR_Y], "side_mm": QR_SIDE, "modules": 21}],
        "fiducials_mm": FIDUCIALS.tolist(), "fiducial_dot_mm": 3 * MODULE, "fiducial_pad_mm": 5 * MODULE,
        "colour_patches_mm": [[0, 0, 0.3 * SCREEN_W, 0.06 * SCREEN_W]],
    },
}
UP = np.array([0.0, 1.0, 0.0])


def axis_turn(axis, angle):
    return cv2.Rodrigues(np.asarray(axis, float) * angle)[0]


class Phone:
    """Device axes in a y-up world; the camera sits at `at` looking along the screen normal."""

    def __init__(self, yaw, pitch, roll, at=(0.0, 0.0, 0.0)):
        r = axis_turn([0, 1, 0], yaw) @ axis_turn([1, 0, 0], pitch) @ axis_turn([0, 0, 1], roll)
        self.right, self.top, self.out = r[:, 0], r[:, 1], r[:, 2]
        self.at = np.asarray(at, float)

    def screen_point(self, x, y):
        cx, cy = OFFSET_D[0] + x, OFFSET_D[1] + y
        return self.at + cx * self.right + cy * self.top

    def see(self, world):
        """Pinhole image of a world point; looking out of the screen, image-right is the phone's left."""
        rel = world - self.at
        x, y, z = -(rel @ self.right), -(rel @ self.top), rel @ self.out
        return np.array([F * x / z + CX, F * y / z + CY])

    def in_camera(self, v):
        return np.array([-(v @ self.right), -(v @ self.top), v @ self.out])

    def in_device(self, v):
        return np.array([v @ self.right, v @ self.top, v @ self.out])

    def quaternion(self):
        """x, y, z, w taking device vectors into a z-up reference (x east, y north = -world z)."""
        ref = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        m = ref @ np.c_[self.right, self.top, self.out]
        w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
        if w > 1e-6:
            return np.array([(m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w), w])
        rv = cv2.Rodrigues(m)[0].ravel()
        a = np.linalg.norm(rv)
        return np.r_[rv / a * math.sin(a / 2), math.cos(a / 2)]


class Mirror:
    def __init__(self, normal, distance):
        self.n = np.asarray(normal, float) / np.linalg.norm(normal)
        self.d = distance

    def image_of(self, p):
        return p - 2 * (p @ self.n - self.d) * self.n


def motion(t, seed=0.0, roll=True):
    yaw = 0.14 * math.sin(1.3 * t + seed) + 0.07 * math.sin(3.1 * t + 1 + 2 * seed)
    pitch = 0.09 * math.sin(1.7 * t + 2 + seed) + 0.05 * math.sin(4.3 * t + 3 * seed)
    roll = 0.08 * math.sin(2.1 * t + 0.5 + seed) + 0.04 * math.sin(5.3 * t + seed) if roll else 0.0
    at = np.array([8 * math.sin(0.9 * t), 6 * math.sin(1.1 * t + 1), 15 * math.sin(0.7 * t + 2)])
    return Phone(yaw, pitch, roll, at)


MIRROR = Mirror(axis_turn([0, 1, 0], 0.05) @ axis_turn([1, 0, 0], -0.04) @ np.array([0.0, 0.0, 1.0]), 400.0)
TIMES = np.arange(0, 10, 1 / 30)


def honest_points(phone, mirror=MIRROR, noise=0.0, rng=None):
    pts = np.array([phone.see(mirror.image_of(phone.screen_point(x, y))) for x, y in FIDUCIALS])
    return pts + (rng.normal(0, noise, pts.shape) if noise else 0)


def display_points(phone, premirrored):
    """A display fixed in the room, facing the camera's rest position, seen directly."""
    centre = np.array([20.0, -40.0, 760.0])
    out = []
    for x, y in FIDUCIALS:
        shown_x = -x if premirrored else x
        # a viewer looking along +z with y up has their right hand toward -x
        out.append(phone.see(centre + np.array([-shown_x, y, 0.0])))
    return np.array(out)


def imu_rows(times, seed=0.0, conjugate=False, roll=True):
    rows = []
    for t in times:
        ph = motion(t, seed, roll)
        q = ph.quaternion()
        if conjugate:
            q = q * [-1, -1, -1, 1]
        rows.append([t, 0, 0, 0, 0, 0, 0, *ph.in_device(-UP), *q])
    return np.array(rows)


def k_matrix():
    return np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]])


def collect(point_sets, mirrored=True):
    col = rigid.Collector(CAPTURE)
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for t, pts in zip(TIMES, point_sets):
        col.push(t * 1000.0, frame, {"located": True, "mirrored": mirrored, "fiducials": 6, "symbols": 2, "single": False, "layout_points": FIDUCIALS, "image_points": pts})
    return col


def still_image_tests():
    """locate() on a drawn still: zxing hands back a mirror-imaged symbol's
    corners transposed, which must not fool the handedness."""
    try:
        import virtual_phone as vp
    except Exception as e:
        print(f"skip still-image tests: {e}")
        return []
    results = []
    for name, capture in (("protocol layout", CAPTURE), ("iPhone 16 layout", dict(CAPTURE, layout=vp.IPHONE16_LAYOUT))):
        vp.LAYOUT = "iphone16" if capture is not CAPTURE else ""
        results += still_images(vp, name, rigid.Layout(capture))
    vp.LAYOUT = ""
    return results


def still_images(vp, layout_name, layout):
    results = []
    layer, alpha = vp.phone_layer(("AAAAAAAAAAAAAAAAAAAAAAAA", "BBBBBBBBBBBBBBBBBBBBBBBB"), (102, 230, 255), 4.0)
    bw, bh = vp.BODY_MM
    body = np.array([[-bw / 2, bh / 2], [bw / 2, bh / 2], [bw / 2, -bh / 2], [-bw / 2, -bh / 2]])
    phone = Phone(0.12, -0.07, 0.05, (5.0, -3.0, 10.0))
    corners = [layout.qr_corners(0), layout.qr_corners(1)]
    transposed = [q[[0, 3, 2, 1]] for q in corners]
    views = {
        "reflection": lambda x, y: phone.see(MIRROR.image_of(phone.screen_point(x, y))),
        "direct view": lambda x, y: phone.see(np.array([20.0, -40.0, 760.0]) + np.array([-x, y, 0.0])),
    }
    for name, view in views.items():
        image = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
        vp.paste(image, layer, alpha, np.array([view(x, y) for x, y in body]))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        truth = np.array([view(x, y) for x, y in layout.fiducials])
        mirrored = name == "reflection"
        # what zxing reports: true corners for a direct view, transposed ones for a mirror image
        seen = transposed if mirrored else corners
        quads = [np.array([view(x, y) for x, y in q]) + 0.7 for q in seen]
        for label, symbols in (("both symbols", [(0, quads[0]), (1, quads[1])]), ("upper symbol only", [(0, quads[0])]), ("unlabelled lower symbol only", [(None, quads[1])])):
            loc = rigid.locate(gray, symbols, layout)
            ok = loc["located"] and loc["mirrored"] is mirrored and loc["fiducials"] == 6
            err = float(np.abs(loc["image_points"][:6] - truth).max()) if ok else float("nan")
            results.append(check(f"still, {layout_name}, {name}, {label}: handedness and all six finders", ok and err < 0.15, f"mirrored={loc['mirrored']} finders={loc['fiducials']} max error {err:.3f} px"))
        # a notification over the upper code's first lines: its two finder patterns there are gone, or half there and found
        # beside where they are; and the reader's guess at the corner without one is a square off
        square, corners_all = layout.sides[0] / 21, np.vstack(corners)
        near = lambda x, y: 4 * view(x, y)  # as large as the phone films it
        large = np.full((4 * SIZE[1], 4 * SIZE[0], 3), 90, np.uint8)
        vp.paste(large, layer, alpha, np.array([near(x, y) for x, y in body]))
        where = np.array([near(x, y) for x, y in corners_all])
        for lines in (3.2, 4.0, 7.5):
            hidden, top = large.copy(), layout.centres[0] + [0, layout.sides[0] / 2]
            half = 0.47 * SCREEN_W
            banner = [(-half, top[1] + 3 * square), (half, top[1] + 3 * square), (half, top[1] - lines * square), (-half, top[1] - lines * square)]
            cv2.fillConvexPoly(hidden, np.round([near(x, y) for x, y in banner]).astype(np.int32), (235, 225, 205))
            rough = np.array([near(x, y) for x, y in seen[1]])
            # bottom left in the layout, whichever way round the reader names it
            guess = int(np.argmin([math.hypot(*(q - corners[1][3])) for q in seen[1]]))
            rough[guess] += np.linalg.norm(where[5] - where[4]) / 21 * np.array([0.7, -0.7])
            loc = rigid.locate(cv2.cvtColor(hidden, cv2.COLOR_BGR2GRAY), [(1, rough)], layout)
            err = float(np.abs(rigid.apply_h(loc["h"], corners_all) - where).max()) / (np.linalg.norm(where[5] - where[4]) / 21) if loc["located"] else float("nan")
            results.append(check(f"still, {layout_name}, {name}, {lines} lines under a notification: both codes' corners", loc["located"] and loc["mirrored"] is mirrored and err < 0.25, f"located={loc['located']} mirrored={loc['mirrored']} max error {err:.2f} squares"))
    return results


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    return bool(ok)


def main():
    results = []
    rng = np.random.default_rng(3)
    k = k_matrix()

    # physical anchors for the conventions
    upright = Phone(0, 0, 0)
    g = upright.in_device(-UP)
    results.append(check("upright phone reads gravity (0,-1,0) in device axes", np.allclose(g, [0, -1, 0]), str(g)))
    flat = Mirror([0, 0, 1], 400.0)
    centre = upright.see(flat.image_of(upright.screen_point(0, 0)))
    want = (CX + F * 4 / 800, CY + F * 66 / 800)
    results.append(check("screen centre appears f*66/(2d) px below the image centre", np.allclose(centre, want), f"{centre.round(2)} vs {np.round(want, 2)}"))
    h, _ = cv2.findHomography(FIDUCIALS, honest_points(upright, flat), 0)
    results.append(check("a reflection is mirror-reversed", rigid.is_mirrored(h) is True))
    h, _ = cv2.findHomography(FIDUCIALS, display_points(upright, False), 0)
    results.append(check("a directly viewed display is not (wrong handedness detected)", rigid.is_mirrored(h) is False))

    # M_obs = R diag(1,-1,1) is the Householder reflection about the true mirror normal
    worst_res = worst_n = worst_alt = 0.0
    alt_normals = []
    for t in TIMES:
        ph = motion(t)
        sols = rigid.planar_poses(FIDUCIALS, honest_points(ph), k)
        true_n = ph.in_camera(MIRROR.n)
        scored = sorted((math.degrees(math.acos(min(1.0, abs(rigid.reflection_of(r)[0] @ true_n)))), rigid.reflection_of(r)[1], rigid.reflection_of(r)[0]) for r, _, _ in sols)
        worst_n, worst_res = max(worst_n, scored[0][0]), max(worst_res, scored[0][1])
        if len(scored) > 1:
            worst_alt = max(worst_alt, scored[1][1])
            alt_normals.append(scored[1][2])
    results.append(check("true IPPE branch: reflection residual ~ 0 and n = mirror normal", worst_res < 1e-3 and worst_n < 1e-3, f"residual {worst_res:.2e} deg, normal error {worst_n:.2e} deg"))
    alt = np.array(alt_normals)
    alt_spread = float(np.degrees(np.arccos(np.clip(alt @ (alt.mean(0) / np.linalg.norm(alt.mean(0))), -1, 1))).max())
    print(f"     other IPPE branch: residual up to {worst_alt:.2f} deg, its normal stays within {alt_spread:.1f} deg of a fixed camera direction {np.round(alt.mean(0) / np.linalg.norm(alt.mean(0)), 3)}")

    # the whole chain on noise-free and noisy points
    for noise, c_tol in ((0.0, 0.05), (0.05, 1.0)):
        col = collect([honest_points(motion(t), noise=noise, rng=rng) for t in TIMES])
        ev = col.evidence(imu_rows(np.arange(0, 10, 0.01)), 0.0)
        c = np.array(ev["offset_fit"]["c_mm"])
        want_c = np.array([4.0, 66.0, 0.0])
        true_d = [MIRROR.d - MIRROR.n @ motion(t).at for t in TIMES]
        ok = (ev["pass"] is True and np.abs(c - want_c).max() <= c_tol + 0.05
              and abs(ev["mirror_distance_mm"]["min"] - np.percentile(true_d, 2)) < 5 + 100 * noise)
        results.append(check(
            f"honest, {noise} px noise: pass, c within {c_tol} mm of (4, 66, 0)", ok,
            f"c {c.tolist()} rms {ev['offset_fit']['rms_mm']} mm, residual {ev['reflection_residual_deg']}, d {ev['mirror_distance_mm']}, roll {ev['roll']}, slant follow {ev['offset_fit']['follow']}, "
            f"attitude {ev['attitude']['spread_deg']} (null {ev['attitude']['null_median_deg']}, p {ev['attitude']['p_value']}), "
            f"gravity {ev['gravity']['spread_deg']} (null {ev['gravity']['null_median_deg']}), tilt {ev['tilt_range_deg']}"))
        results.append(check("quaternion read as device -> reference, settled by gravity", ev["attitude"]["quaternion_direction"] == "device_to_reference" and ev["attitude"]["direction_from"] == "gravity"))

    col = collect([honest_points(motion(t)) for t in TIMES])
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01), conjugate=True), 0.0)
    results.append(check("conjugated quaternion is recognised and still passes", ev["pass"] is True and ev["attitude"]["quaternion_direction"] == "reference_to_device", str(ev["attitude"])))

    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01), seed=1.9), 0.0)
    results.append(check("IMU of another motion: the screen does not move with it", ev["pass"] is False and ev["failed"] == ["unrelated_to_imu"], f"{ev['failed']} attitude {ev['attitude']['spread_deg']} p {ev['attitude']['p_value']} follow {ev['attitude']['follow']} gravity {ev['gravity']['spread_deg']} p {ev['gravity']['p_value']}"))

    # a perfect reflection pose that ignores the device's motion
    still = motion(0.0)
    col = collect([honest_points(still) for _ in TIMES])
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01)), 0.0)
    results.append(check("stamped-on screen at a fixed pose: does not move with the IMU",
                         ev["pass"] is False and ev["failed"] == ["unrelated_to_imu"],
                         f"{ev['failed']} residual {ev['reflection_residual_deg']['median']} attitude {ev['attitude']['spread_deg']} p {ev['attitude']['p_value']} follow {ev['attitude']['follow']}"))

    still_imu = imu_rows(np.arange(0, 10, 0.01))
    still_imu[:, 7:] = still_imu[0, 7:]
    ev = col.evidence(still_imu, 0.0)
    results.append(check("nothing moved: insufficient, not a pass", ev["status"] == "insufficient" and ev["pass"] is None, ev.get("reason", "")))

    # a non-reflection: a pre-mirrored display fixed in the room
    col = collect([display_points(motion(t), True) for t in TIMES])
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01)), 0.0)
    results.append(check("pre-mirrored display fixed in the room: turns in the picture as the phone rolls",
                         ev["pass"] is False and ev["failed"] == ["turns_with_roll"] and abs(abs(ev["roll"]["gain"]) - 1) < 0.2,
                         f"{ev['failed']} roll {ev['roll']} slant follow {ev['offset_fit']['follow']} attitude follow {ev['attitude']['follow']} p {ev['attitude']['p_value']} c {ev['offset_fit']['c_mm']}"))

    # the same display with a phone that turns but does not roll: nothing first-order is left to tell it by
    col = collect([display_points(motion(t, roll=False), True) for t in TIMES])
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01), roll=False), 0.0)
    results.append(check("pre-mirrored display, phone not rolled: never a pass",
                         ev["pass"] is not True,
                         f"pass {ev['pass']} {ev.get('failed')} roll {ev['roll']} slant follow {ev['offset_fit']['follow']} found {ev.get('found')}"))
    col = collect([honest_points(motion(t, roll=False), noise=0.05, rng=rng) for t in TIMES])
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01), roll=False), 0.0)
    results.append(check("honest, phone not rolled: passes on the screen's slant",
                         ev["pass"] is True and ev["found"]["stays_upright_when_rolled"] is None,
                         f"pass {ev['pass']} roll {ev['roll']} slant follow {ev['offset_fit']['follow']} found {ev.get('found')}"))

    col = collect([display_points(motion(t), False) for t in TIMES], mirrored=False)
    ev = col.evidence(imu_rows(np.arange(0, 10, 0.01)), 0.0)
    results.append(check("display that is not mirror-reversed fails outright", ev["pass"] is False and ev["failed"] == ["mirrored"], ev.get("reason", "")))

    results += still_image_tests()

    ev = rigid.Collector(None).evidence(np.zeros((0, 14)), 0.0)
    results.append(check("no capture.json: no_capture_info", ev["status"] == "no_capture_info" and ev["pass"] is None))

    print(f"{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
