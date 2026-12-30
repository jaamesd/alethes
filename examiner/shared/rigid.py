"""Rigid-body / self-reflection check for mirror mode.

The phone is one rigid body: the screen its front camera sees in the mirror
must be the reflection of the device whose camera and IMU made the recording.

Frames: device D is x right, y up, z out of the screen; camera C is x
image-right, y image-down, z out of the screen, so v_D = B v_C with
B = diag(-1, -1, 1). Screen-layout coordinates are x right, y up as viewed.
"""
import itertools
import math

import cv2
import numpy as np

from shared import films

# Provisional thresholds, chosen on virtual-phone footage and looked at on
# three phone recordings. They are UNTUNED on phone footage in any real sense.
MIN_FRAMES = 30
MIN_LOCATED_FRACTION = 0.5
MIN_MIRRORED_FRACTION = 0.5
MIN_UNMIRRORED_FRAMES = 5
MIN_TILT_RANGE_DEG = 8.0
MAX_OFFSET_MM = 110.0
MIRROR_DISTANCE_MM = (60.0, 1500.0)
MAX_P_VALUE = 0.05
# "follow" is 1 when a seen direction tracks what it is compared with and 0
# when it ignores it. For the screen's slant it is 0.5 for a display standing
# in the room, but phone footage reads 0.2 to 0.9 on genuine mirrors (the slant
# rests on a 1 % foreshortening that rolling shutter and the lens also make),
# so the slant may support a reflection and never speaks against one.
FOLLOW_RANGE = (0.65, 1.35)
# a screen standing in the room turns in the picture as the phone rolls; its reflection stays upright
MIN_ROLL_RANGE_DEG = 4.0
ROLL_ROOM_GAIN = 0.6
ROLL_ROOM_CORRELATION = 0.7
ROLL_MIRROR_GAIN = 0.3
# unrelated to the IMU: no better than a shifted IMU, or not following it at all
UNRELATED_P = 0.2
UNRELATED_FOLLOW = 0.35
MAX_ATTITUDE_SPREAD_DEG = 8.0
MAX_GRAVITY_SPREAD_DEG = 8.0
MAX_SPREAD_TO_NULL = 0.7
MIN_SWING_DEG = 1.0
NULL_SHIFTS = 200
NULL_MIN_SHIFT_S = 2.0
MAX_LAG_S = 0.1
# a displacement of the IMU counts when it leaves at least this share of the pictures measured, and the comparison when
# enough displacements do for MAX_P_VALUE to be reached at all
MIN_MEASURED = 0.5
MIN_NULL_SHIFTS = 19
MIN_REFERENCE_FRAMES = 5
LAGS_S = np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, 1.0 / 60.0)
DEFAULT_FOV_DEG = 60.0
# version 1 symbols, as the phone app draws them
DEFAULT_MODULES = 21
# where a square's light is compared, in squares from its middle
EVEN_AT = np.array([-0.3, 0.0, 0.3])
# a fit that leaves the middle square no more uneven than this is right; one a square off leaves it at 0.3 or more,
# and a picture of several codes at once may too
MAX_UNEVEN = 0.2
# finder patterns seen whole agree with one fit to this many squares; one half hidden is off by 0.3 to 0.8
MAX_OFF = 0.2

B = np.diag([-1.0, -1.0, 1.0])
FLIP_Y = np.diag([1.0, -1.0, 1.0])
# back camera axes (x image-right, y image-down, z out of the back) in device axes
BACK = np.diag([1.0, -1.0, -1.0])
# the two cameras see the same mirror when their normals agree this well
MAX_CAMERAS_APART_DEG = 10.0
# the light is the LED's when it is there in at least this much more of the lit pictures than of the dark ones
MIN_ON_OFF = 1, 2  # a half; counts are compared as whole numbers
MIN_ON_OFF_DRAWS = 2
MIN_ON_OFF_FRAMES = 5
# share of the picture along its edges where the light may lie outside although the mirror's normal does not
RIM = 0.05


class Layout:
    """Mode 2 screen constellation: two QR symbols on the palette colour, whose
    six finder patterns are the fiducials. Millimetres when capture.json gives
    a layout, otherwise screen widths with the default proportions."""

    def __init__(self, capture=None):
        capture = capture or {}
        lay = capture.get("layout") or {}
        screen = capture.get("screen") or {}
        qrs = lay.get("qrs") or []
        self.metric = len(qrs) == 2 and all("center_mm" in q and "side_mm" in q for q in qrs)
        if self.metric:
            self.centres = np.array([q["center_mm"] for q in qrs], float)
            self.sides = np.array([q["side_mm"] for q in qrs], float)
            modules = np.array([q.get("modules") or DEFAULT_MODULES for q in qrs], float)
            self.width = float(screen.get("width_mm") or self.sides[0] / 0.80)
        else:
            self.width = 1.0
            self.sides = np.array([0.80, 0.80])
            self.centres = np.array([[0.0, 0.50], [0.0, -0.50]])
            modules = np.array([DEFAULT_MODULES, DEFAULT_MODULES], float)
        self.module = float((self.sides / modules).mean())
        inset = 3.5 * self.sides / modules
        derived = []
        for (cx, cy), s, d in zip(self.centres, self.sides, inset):
            derived += [[cx - s / 2 + d, cy + s / 2 - d], [cx + s / 2 - d, cy + s / 2 - d], [cx - s / 2 + d, cy - s / 2 + d]]
        given = lay.get("fiducials_mm") if self.metric else None
        self.fiducials = np.array(given if given is not None and len(given) == 6 else derived, float)
        self.dot = float(lay.get("fiducial_dot_mm") or 3 * self.module) if self.metric else 3 * self.module
        self.pad = float(lay.get("fiducial_pad_mm") or 5 * self.module) if self.metric else 5 * self.module
        # where the upper colour ends and the lower begins; mid-screen unless the phone says otherwise
        self.colour_split = float(lay.get("colour_split_mm") or 0.0) if self.metric else 0.0
        patches = lay.get("colour_patches_mm") if self.metric else None
        gap = abs(self.centres[0][1] - self.centres[1][1]) - self.sides.mean()
        self.colour_patches = np.array(patches if patches else [[0.0, float(self.centres[:, 1].mean()), 0.30 * self.width, 0.3 * gap]], float)

    def qr_corners(self, which):
        """Corners of the upper (0) or lower (1) symbol in zxing order:
        top-left, top-right, bottom-right, bottom-left."""
        h = self.sides[which] / 2.0
        return self.centres[which] + np.array([[-h, h], [h, h], [h, -h], [-h, -h]])

    def spill_point(self):
        """Where the user's reflection usually is: above the phone."""
        return np.array([0.0, 1.58 * self.width]), 0.18 * self.width


def intrinsics(capture, width, height):
    """Camera matrix for the delivered frame and where it came from."""
    capture = capture or {}
    k = capture.get("intrinsics") or {}
    if all(key in k for key in ("fx", "fy", "cx", "cy")):
        frame = capture.get("frame") or {}
        sx = width / float(frame.get("width") or width)
        sy = height / float(frame.get("height") or height)
        m = np.array([[k["fx"] * sx, 0, k["cx"] * sx], [0, k["fy"] * sy, k["cy"] * sy], [0, 0, 1.0]])
        return m, "capture.intrinsics"
    if capture.get("hfov_deg"):
        side = max(width, height) if capture.get("hfov_axis") == "long" else min(width, height)
        f = side / 2.0 / math.tan(math.radians(float(capture["hfov_deg"])) / 2.0)
        source = "capture.hfov_deg"
    else:
        f = min(width, height) / 2.0 / math.tan(math.radians(DEFAULT_FOV_DEG) / 2.0)
        source = f"assumed {DEFAULT_FOV_DEG:.0f} deg on the short axis"
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]]), source


def apply_h(h, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def is_mirrored(h, at=(0.0, 0.0)):
    """Layout y is up and image y is down, so a direct view has a negative
    Jacobian determinant and a mirror image a positive one."""
    e = 1e-3
    p = apply_h(h, [at, (at[0] + e, at[1]), (at[0], at[1] + e)])
    j = np.array([p[1] - p[0], p[2] - p[0]]).T
    return bool(np.linalg.det(j) > 0)


def _local_scale(h, at, unit):
    p = apply_h(h, [at, (at[0] + unit, at[1]), (at[0], at[1] + unit)])
    j = np.array([p[1] - p[0], p[2] - p[0]]).T / unit
    return math.sqrt(abs(float(np.linalg.det(j))))


def refine_fiducial(gray, h, centre, layout, search):
    """Sub-pixel image position of the finder pattern near the layout point
    `centre`: the centroid of its solid dark square, accepted only when that
    square sits in a light ring inside a dark ring. None otherwise."""
    scale = _local_scale(h, centre, layout.pad)
    if not np.isfinite(scale) or scale * layout.dot < 2.5:
        return None
    res = float(np.clip(4.0 * scale, 9.0 / layout.dot, 45.0 / layout.dot))
    a_dot, a_pad = layout.dot / 2.0 * res, layout.pad / 2.0 * res
    step = (a_pad - a_dot)
    half = search + layout.pad / 2.0 + (layout.pad - layout.dot) / 2.0
    n = int(2 * half * res) | 1
    to_layout = np.array([
        [1.0 / res, 0, centre[0] - half + 0.5 / res],
        [0, -1.0 / res, centre[1] + half - 0.5 / res],
        [0, 0, 1.0],
    ])
    m = h @ to_layout
    corners = apply_h(m, [(0, 0), (n - 1, 0), (n - 1, n - 1), (0, n - 1)])
    hh, ww = gray.shape[:2]
    if corners[:, 0].min() < 0 or corners[:, 1].min() < 0 or corners[:, 0].max() > ww - 1 or corners[:, 1].max() > hh - 1:
        return None
    patch = cv2.warpPerspective(gray, m, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)

    k = int(math.ceil(a_pad + step))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    cheb = np.maximum(np.abs(xx), np.abs(yy))
    core = (cheb <= 0.75 * a_dot).astype(np.float32)
    ring = ((cheb >= a_dot + 0.3 * step) & (cheb <= a_pad - 0.2 * step)).astype(np.float32)
    outer = ((cheb >= a_pad + 0.2 * step) & (cheb <= a_pad + 0.8 * step)).astype(np.float32)
    if min(core.sum(), ring.sum(), outer.sum()) < 4:
        return None
    kernel = ring / ring.sum() - 0.5 * core / core.sum() - 0.5 * outer / outer.sum()
    response = cv2.filter2D(patch, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    gy, gx = np.mgrid[0:n, 0:n]
    mid = (n - 1) / 2.0
    response[np.maximum(np.abs(gx - mid), np.abs(gy - mid)) > search * res] = -np.inf
    iy, ix = np.unravel_index(int(np.argmax(response)), response.shape)
    cx, cy = float(ix), float(iy)
    for _ in range(6):
        d = np.maximum(np.abs(gx - cx), np.abs(gy - cy))
        ring_px = patch[(d >= a_dot + 0.3 * step) & (d <= a_pad - 0.2 * step)]
        core_px = patch[d <= 0.6 * a_dot]
        bright, dark = float(np.percentile(ring_px, 80)), float(core_px.mean())
        contrast = bright - dark
        if contrast < max(25.0, 0.25 * bright):
            return None
        w = np.clip(bright - patch - 0.2 * contrast, 0, None) * (d <= a_dot + 0.5 * step)
        total = float(w.sum())
        if total <= 0:
            return None
        nx, ny = float((w * gx).sum() / total), float((w * gy).sum() / total)
        moved = math.hypot(nx - cx, ny - cy)
        cx, cy = nx, ny
        if moved < 0.02:
            break
    if max(abs(cx - mid), abs(cy - mid)) > (search + 0.5 * layout.module) * res:
        return None
    d = np.maximum(np.abs(gx - cx), np.abs(gy - cy))
    ring_px = patch[(d >= a_dot + 0.3 * step) & (d <= a_pad - 0.2 * step)]
    outer_px = patch[(d >= a_pad + 0.2 * step) & (d <= a_pad + 0.8 * step)]
    if len(outer_px) < 4 or float(np.median(ring_px)) < dark + 0.4 * contrast or float(outer_px.mean()) > bright - 0.3 * contrast:
        return None
    ink = float((bright - patch[d <= a_dot + 0.5 * step]).sum()) / (0.9 * bright * (2 * a_dot) ** 2)
    if not 0.3 <= ink <= 2.2:
        return None
    return apply_h(m, [(cx, cy)])[0]


def _pinned(idx):
    """Do these finder patterns fix the fit by themselves? Four of the six lie on one line down the
    screen's side, so both of the other side's are needed."""
    return len(idx) >= 4 and {1, 4} <= set(idx)


def _fit_h(layout_pts, image_pts):
    layout_pts, image_pts = np.asarray(layout_pts, float), np.asarray(image_pts, float)
    if len(layout_pts) == 4:
        return cv2.getPerspectiveTransform(np.float32(layout_pts), np.float32(image_pts))
    h, _ = cv2.findHomography(layout_pts, image_pts, 0)
    return h


class Grid:
    """The squares of both codes in one picture. Light changes only between squares, so a fit is right
    where every square is even inside, whatever the codes say."""

    def __init__(self, gray, layout):
        n, k = DEFAULT_MODULES, len(EVEN_AT)
        self.gray, self.layout, self.spots = gray, layout, k * k
        self.middle, self.unit = layout.centres.mean(axis=0), float(layout.sides.mean())
        # square by square, k * k spots in each
        row, col, i, j = (v.ravel() for v in np.meshgrid(np.arange(n), np.arange(n), EVEN_AT, EVEN_AT, indexing="ij"))
        at = np.c_[(col + 0.5 + j) / n - 0.5, 0.5 - (row + 0.5 + i) / n]
        points = np.concatenate([(at * s + c - self.middle) / self.unit for c, s in zip(layout.centres, layout.sides)])
        self.points = np.c_[points, np.ones(len(points))]
        self.scale = np.array([[self.unit, 0, self.middle[0]], [0, self.unit, self.middle[1]], [0, 0, 1.0]])

    def blurred(self, h, squares):
        wide = _local_scale(h, self.middle, self.unit) * self.layout.module
        if not np.isfinite(wide) or not 3.0 <= wide <= 200.0:
            return None
        q = apply_h(h, np.vstack([self.layout.qr_corners(0), self.layout.qr_corners(1)]))
        lo, hi = np.floor(q.min(axis=0) - 4 * wide).astype(int), np.ceil(q.max(axis=0) + 4 * wide).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [self.gray.shape[1], self.gray.shape[0]])
        if (hi - lo < 20).any():
            return None
        return cv2.GaussianBlur(self.gray[lo[1]:hi[1], lo[0]:hi[0]], (0, 0), max(0.6, squares * wide)).astype(np.float32), lo

    def _apart(self, v):
        """Each spot's light less its square's."""
        v = v.reshape(-1, self.spots, *v.shape[1:])
        return (v - v.mean(axis=1, keepdims=True)).reshape(-1, *v.shape[2:])

    def residual(self, m, light, of=slice(None)):
        q = self.points[of] @ m.T
        with np.errstate(all="ignore"):
            at = q[:, :2] / q[:, 2:3] - light[1]
        height, width = light[0].shape
        if not np.isfinite(at).all() or at.min() < 0 or at[:, 0].max() > width - 1 or at[:, 1].max() > height - 1:
            return None, 0.0, None
        at = at.astype(np.float32)
        v = cv2.remap(light[0], at[:, 0], at[:, 1], cv2.INTER_LINEAR).ravel()
        return self._apart(v), float(v.std()), (q, at)

    def slopes(self, m, seen, rise, of=slice(None)):
        """How each spot's light, less its square's, changes with the fit's eight freedoms."""
        q, at = seen
        gx, gy = (cv2.remap(g, at[:, 0], at[:, 1], cv2.INTER_LINEAR).ravel() for g in rise)
        u, v = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        along = [(gx * (m[0, r] - u * m[2, r]) + gy * (m[1, r] - v * m[2, r])) / q[:, 2] for r in range(3)]
        return self._apart(np.stack([along[r] * self.points[of, c] for r in range(3) for c in range(3)][:8], axis=1))

    def spread(self, e):
        return np.sqrt((e * e).reshape(-1, self.spots).mean(axis=1))

    def uneven(self, h, light=None):
        """How uneven the middle square is, as a share of the contrast, in the worse of the two codes."""
        light = self.blurred(h, 0.12) if light is None else light
        if light is None:
            return math.inf
        e, _, seen = self.residual(h @ self.scale, light)
        if e is None:
            return math.inf
        v = cv2.remap(light[0], seen[1][:, 0], seen[1][:, 1], cv2.INTER_LINEAR).reshape(2, -1)
        contrast = v.std(axis=1)
        return math.inf if contrast.min() < 5 else float((np.median(self.spread(e).reshape(2, -1), axis=1) / contrast).max())

    def settle(self, h, code=None):
        """The fit moved to where the squares are even, those of one code or of both, and how uneven they stay."""
        half = len(self.points) // 2
        of = slice(None) if code is None else slice(code * half, (code + 1) * half)
        for squares, rounds in ((0.35, 8), (0.12, 8)):
            light = self.blurred(h, squares)
            if light is None:
                return h, math.inf
            rise = [cv2.Sobel(light[0], cv2.CV_32F, *d, ksize=3, scale=1 / 8) for d in ((1, 0), (0, 1))]
            m = h @ self.scale
            m, damp = m / m[2, 2], 1e-2
            e, contrast, seen = self.residual(m, light, of)
            if e is None or contrast < 5:
                return h, math.inf
            for _ in range(rounds):
                # squares under something else on the screen stay uneven and count little
                w = np.repeat(1 / (1 + self.spread(e) / (0.25 * contrast)) ** 2, self.spots)
                j = self.slopes(m, seen, rise, of)
                a, b = (j * w[:, None]).T @ j, j.T @ (w * e)
                d = -np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), b)
                new = m @ (np.eye(3) + np.r_[d, 0].reshape(3, 3))
                after, _, there = self.residual(new, light, of)
                if after is not None and (w * after * after).sum() < (w * e * e).sum():
                    m, e, seen, damp = new / new[2, 2], after, there, damp / 4
                    if np.abs(d).max() < 3e-4:
                        break
                else:
                    damp *= 8
            h = m @ np.linalg.inv(self.scale)
        return h, self.uneven(h, light)


def _without_perspective(layout_pts, image_pts):
    a, *_ = np.linalg.lstsq(np.c_[layout_pts, np.ones(len(layout_pts))], image_pts, rcond=None)
    return np.vstack([a.T, [0, 0, 1.0]])


def on_grid(gray, h, layout, found):
    """A fit checked against the codes' squares. One that misses them is sought again from one code at a
    time: a finder pattern half under a notification is found, but beside where it is, and only its own
    code suffers. None where the fit is right, or where no clearly better one is found."""
    grid = Grid(gray, layout)
    before = grid.uneven(h)
    idx = [i for i, p in enumerate(found) if p is not None]
    off = np.linalg.norm(apply_h(h, layout.fiducials[idx]) - np.array([found[i] for i in idx]), axis=1).max()
    if before <= MAX_UNEVEN and _pinned(idx) and off <= MAX_OFF * _local_scale(h, layout.centres.mean(axis=0), layout.module) * layout.module:
        return None
    best, best_uneven = None, 0.8 * before
    for code in (None, 1, 0):
        start = h
        if code is not None:
            own = [3 * code + i for i in range(3)]
            if any(found[i] is None for i in own):
                continue
            start, _ = grid.settle(_without_perspective(layout.fiducials[own], np.array([found[i] for i in own])), code)
        got, uneven = grid.settle(start)
        if uneven < best_uneven:
            best, best_uneven = got, uneven
    return best


def _readings(symbols, layout):
    """Every way the decoded quads could sit on the layout: which symbol each
    is (when its text did not say) and whether zxing reported it transposed,
    as it may for a mirror image. Yields (assignment, layout corners, image corners)."""
    if len(symbols) == 2 and symbols[0][0] is not None and symbols[0][0] == symbols[1][0]:
        symbols = symbols[:1]
    known = [w for w, _ in symbols]
    if len(symbols) == 1:
        assignments = [(known[0],)] if known[0] is not None else [(0,), (1,)]
    elif known[0] is None and known[1] is None:
        assignments = [(0, 1), (1, 0)]
    else:
        first = known[0] if known[0] is not None else 1 - known[1]
        assignments = [(first, 1 - first)]
    for assign in assignments:
        for flips in itertools.product((False, True), repeat=len(symbols)):
            lp = np.vstack([layout.qr_corners(w) for w in assign])
            ip = np.vstack([np.asarray(q, float)[[0, 3, 2, 1]] if f else np.asarray(q, float) for (_, q), f in zip(symbols, flips)])
            yield assign, lp, ip


def locate(gray, symbols, layout):
    """Fits the layout to the picture from the decoded symbols of one frame.

    symbols: [(which, quad)] with which = 0 upper, 1 lower, None unknown.
    Two symbols settle the reading by their relative placement; one symbol
    needs the other's finder patterns to be found where the reading predicts
    them. Returns the layout->image homography, whether the view is
    mirror-reversed, and the refined finder centres."""
    symbols = list(symbols)[:2]
    miss = {"located": False, "fiducials": 0, "h": None, "mirrored": None, "symbols": len(symbols)}
    readings = []
    for assign, lp, ip in _readings(symbols, layout):
        h0 = _fit_h(lp, ip)
        if h0 is None:
            continue
        size = _local_scale(h0, layout.centres[assign[0]], layout.sides[assign[0]]) * layout.sides[assign[0]]
        misfit = float(np.sqrt(((apply_h(h0, lp) - ip) ** 2).sum(axis=1).mean())) / max(size, 1e-6)
        if len(assign) == 2 and misfit > 0.08:
            continue
        mine = [i for i in range(6) if i // 3 in assign]
        found = [refine_fiducial(gray, h0, f, layout, (1.2 if i in mine else 2.5) * layout.module) for i, f in enumerate(layout.fiducials)]
        other = sum(found[i] is not None for i in range(6) if i not in mine)
        own = sum(found[i] is not None for i in mine)
        readings.append(((own + other, -misfit) if len(assign) == 2 else (other, own), assign, h0, found, lp, ip))
    if not readings:
        return miss
    readings.sort(key=lambda r: r[0], reverse=True)
    key, assign, h, found, lp, ip = readings[0]
    # one symbol cannot tell its own transposition: the other's finders must break the tie. A notification
    # hides two of them for seconds, so the third will do where no other reading finds any
    if len(assign) == 1:
        rival = readings[1][0][0] if len(readings) > 1 else 0
        if rival == key[0] or (key[0] < 2 and (rival or key[1] < 3)):
            return miss
    count = sum(p is not None for p in found)
    if count < 3:
        return dict(miss, fiducials=count)
    for _ in range(2):
        idx = [i for i, p in enumerate(found) if p is not None]
        fp, fi = layout.fiducials[idx], np.array([found[i] for i in idx])
        # the coarse corners only steady the fit while the precise points are too few
        h = _fit_h(fp, fi) if _pinned(idx) else _fit_h(np.vstack([fp] * 3 + [lp]), np.vstack([fi] * 3 + [ip]))
        again = [refine_fiducial(gray, h, f, layout, 1.0 * layout.module) for f in layout.fiducials]
        if sum(p is not None for p in again) < count:
            break
        found, count = again, sum(p is not None for p in again)
    idx = [i for i, p in enumerate(found) if p is not None]
    pinned = _pinned(idx)
    fp, fi = layout.fiducials[idx], np.array([found[i] for i in idx])
    better = on_grid(gray, h, layout, found)
    if better is not None:
        h = better
        found = [refine_fiducial(gray, h, f, layout, 0.5 * layout.module) for f in layout.fiducials]
        # a reader's corners are rough, the one without a finder pattern most of all; the grid's are not
        lp = np.vstack([layout.qr_corners(0), layout.qr_corners(1)])
        ip = apply_h(h, lp)
        idx = [i for i, p in enumerate(found) if p is not None]
        pinned = _pinned(idx)
        fp, fi = layout.fiducials[idx], np.array([found[i] for i in idx]).reshape(-1, 2)
    return {
        "located": True,
        "fiducials": len(idx),
        "found": idx,
        "symbols": len(symbols),
        "h": h,
        "mirrored": is_mirrored(h),
        "single": not pinned,
        "layout_points": fp if pinned else np.vstack([fp, lp]),
        "image_points": fi if pinned else np.vstack([fi, ip]),
    }


def fallback_h(symbols, layout):
    """Without fiducials: read the first quad whichever way puts the layout's y axis upright."""
    which, quad = symbols[0]
    quad = np.asarray(quad, float)
    which = which or 0
    best = None
    for q in (quad, quad[[0, 3, 2, 1]]):
        h = _fit_h(layout.qr_corners(which), q)
        up = apply_h(h, [(0.0, 0.0), (0.0, layout.width)])
        d = up[1] - up[0]
        score = abs(d[1]) - abs(d[0])
        if best is None or score > best[0]:
            best = (score, h)
    return best[1]


def planar_poses(layout_pts, image_pts, k):
    """Both IPPE poses of the mirror-reversed constellation as (R, t, reprojection rms px).

    The layout's x is negated so that R comes out a proper rotation."""
    obj = np.c_[-layout_pts[:, 0], layout_pts[:, 1], np.zeros(len(layout_pts))].astype(np.float64)
    img = np.ascontiguousarray(image_pts, dtype=np.float64).reshape(-1, 1, 2)
    try:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, k, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    out = []
    for rv, tv, e in zip(rvecs, tvecs, np.asarray(errs).ravel()):
        # IPPE hands back NaN for a degenerate view
        if np.isfinite(rv).all() and np.isfinite(tv).all() and np.isfinite(e):
            out.append((cv2.Rodrigues(rv)[0], np.asarray(tv, float).ravel(), float(e)))
    return out


def reflection_of(rot):
    """M_obs = R diag(1,-1,1) maps device axes (written in camera coordinates)
    to their image. Returns the nearest mirror normal (n_z > 0) and how far
    M_obs is from the Householder reflection about it, in degrees."""
    m = rot @ FLIP_Y
    w, v = np.linalg.eigh((m + m.T) / 2.0)
    n = v[:, 0]
    if n[2] < 0:
        n = -n
    d = m @ (np.eye(3) - 2.0 * np.outer(n, n))
    angle = math.degrees(math.acos(float(np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0))))
    return n, angle


def rot_angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0))))


def select_branches(solutions):
    """One pose per frame from IPPE's two: the lower reprojection error, and
    nothing else. Continuity must not have a say: the wrong branch is the one
    that faces the camera squarely and never moves, so it always looks smoother."""
    return [min(sols, key=lambda sol: sol[2]) for sols in solutions]


def position_normals(centres, device_to_ref):
    """Mirror normals (camera axes) from where the reflected screen sits. The
    lens sees itself along the mirror's normal and the screen centre a constant
    c beside the lens, so n = unit(t' - c). c (in the screen plane) is solved
    together with the mirror's direction in the reference frame; the caller
    repeats this inside every null shift so the fit favours no alignment."""
    c = np.zeros(3)
    eye = np.tile(np.eye(3), (len(centres), 1, 1))
    for _ in range(2):
        v = centres - c
        length = np.linalg.norm(v, axis=1)
        n = v / length[:, None]
        turned = np.einsum("nij,jk,nkl->nil", device_to_ref, B, eye - n[:, :, None] * n[:, None, :])
        a = np.concatenate([-turned[:, :, :2] / length[:, None, None], -eye], axis=2).reshape(-1, 5)
        b = -np.einsum("nij,nj->ni", device_to_ref, n @ B.T) - np.einsum("nij,j->ni", turned[:, :, :2], c[:2]) / length[:, None]
        sol = np.linalg.lstsq(a, b.reshape(-1), rcond=None)[0]
        c = np.array([sol[0], sol[1], 0.0])
        if np.linalg.norm(c) > 250.0:
            c *= 250.0 / np.linalg.norm(c)
    return _unit(centres - c), c


def picture_turn(layout_pts, image_pts, n, d, c, k):
    """How far (degrees, signed) the seen constellation is turned in the picture
    against where a mirror with normal n at distance d shows it, and the misfit
    left after that turn and a change of size (px rms)."""
    p = np.c_[layout_pts, np.zeros(len(layout_pts))] @ B.T + c
    q = p - 2.0 * np.outer(p @ n - d, n)
    uv = q @ k.T
    a = uv[:, :2] / uv[:, 2:3]
    a, b = a - a.mean(axis=0), image_pts - image_pts.mean(axis=0)
    angle = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
    scale = math.sqrt(float((b * b).sum()) / max(float((a * a).sum()), 1e-9))
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    left = b - scale * a @ turn.T
    return math.degrees(angle), float(np.sqrt((left ** 2).sum(axis=1).mean()))


def fit_offset(normals, centres):
    """Constant screen-centre offset c (c_z = 0) from (I - n n^T)(t' - c) = 0."""
    a = np.zeros((2, 2))
    b = np.zeros(2)
    rows = []
    for n, t in zip(normals, centres):
        p = np.eye(3) - np.outer(n, n)
        rows.append((p[:, :2], p @ t))
    weights = np.ones(len(rows))
    c = np.zeros(2)
    for _ in range(4):
        a[:] = 0
        b[:] = 0
        for (pa, pb), w in zip(rows, weights):
            a += w * pa.T @ pa
            b += w * pa.T @ pb
        c = np.linalg.solve(a, b)
        res = np.array([np.linalg.norm(pa @ c - pb) for pa, pb in rows])
        cut = 1.5 * max(float(np.median(res)), 1e-6)
        weights = np.where(res <= cut, 1.0, cut / res)
    c3 = np.array([c[0], c[1], 0.0])
    dist = np.array([(n @ t + n @ c3) / 2.0 for n, t in zip(normals, centres)])
    return c3, res, dist


def quat_to_rot(q):
    """Rotation matrices of unit quaternions given as rows of x, y, z, w (Hamilton)."""
    q = np.asarray(q, float)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((len(q), 3, 3))
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - z * w)
    r[:, 0, 2] = 2 * (x * z + y * w)
    r[:, 1, 0] = 2 * (x * y + z * w)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - x * w)
    r[:, 2, 0] = 2 * (x * z - y * w)
    r[:, 2, 1] = 2 * (y * z + x * w)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _angles_deg(v, ref):
    return np.degrees(np.arccos(np.clip(v @ ref, -1.0, 1.0)))


def _follow(observed, predicted):
    """Least-squares gain of the observed swing on the predicted one, or None
    when the prediction hardly swings."""
    o, q = observed - observed.mean(axis=0), predicted - predicted.mean(axis=0)
    power = float((q * q).sum())
    if math.degrees(math.sqrt(power / len(q))) < MIN_SWING_DEG:
        return None
    return float((o * q).sum() / power)


def _direction_spread(v):
    """Angular RMS of unit vectors about their mean direction, degrees."""
    mean = v.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-9:
        return 180.0
    return float(np.sqrt((_angles_deg(v, mean / norm) ** 2).mean()))


class ImuTrack:
    """IMU samples resampled at frame times, with the device->reference
    rotation taken from the quaternion in either reading. Between readings too
    far apart for the pace the sensor was delivered at, there is none (NaN); a
    gravity or quaternion that is none is a reading missing."""

    def __init__(self, imu, t0_s):
        self.t = imu[:, 0] - t0_s
        self.step = float(np.median(np.diff(self.t))) if len(self.t) > 1 else 0.01
        self.period = float(self.t[-1] - self.t[0]) + self.step
        size = np.linalg.norm(imu[:, 7:10], axis=1)
        self.pulled = np.isfinite(size) & (size > 0)
        self.gravity = _unit(imu[:, 7:10])
        self.sound = np.abs(np.linalg.norm(imu[:, 10:14], axis=1) - 1.0) < 0.05
        self.has_quat = int(self.sound.sum()) >= MIN_FRAMES
        q = imu[self.sound, 10:14].copy()
        # q and -q are the same attitude; keep the sign continuous for interpolation
        flip = np.cumsum((q[1:] * q[:-1]).sum(axis=1) < 0) % 2 == 1
        q[1:][flip] *= -1
        self.quat = q

    def _sample(self, times, good, values):
        """Between the good readings, whose own spacing says nothing of the sensor's pace"""
        at = self.t[good]
        if len(at) < 2:
            return np.full((len(times), values.shape[1]), np.nan)
        out = films.sample(times, at, values)
        k = np.clip(np.searchsorted(at, times), 1, len(at) - 1)
        out[np.isin(k, films.breaks(at, self.step)) & (times > at[k - 1]) & (times < at[k])] = np.nan
        return out

    def at(self, times, shift_s=0.0):
        """(gravity_D, R(q)) at the given times, with the IMU displaced by `shift_s` and what leaves the end coming in at the start."""
        times = np.asarray(times, float)
        if shift_s:
            times = self.t[0] + (times - shift_s - self.t[0]) % self.period
        g = _unit(self._sample(times, self.pulled, self.gravity[self.pulled]))
        return g, quat_to_rot(self._sample(times, self.sound, self.quat)) if self.has_quat else np.full((len(times), 3, 3), np.nan)

    def around(self, times, shift_s=0.0):
        """`at` for every delay that is tried, and which of the times have a reading at all of them."""
        got = [self.at(np.asarray(times, float) + lag, shift_s) for lag in LAGS_S]
        return got, np.all([np.isfinite(g).all(axis=1) & (np.isfinite(rot).all(axis=(1, 2)) if self.has_quat else True) for g, rot in got], axis=0)

    def shifts(self):
        """Displacements to compare with, in seconds; none in a recording too short for them."""
        n = int(round(self.period / max(self.step, 1e-4)))
        lo = int(math.ceil(NULL_MIN_SHIFT_S / max(self.step, 1e-4)))
        return np.unique(np.linspace(lo, n - lo, NULL_SHIFTS).astype(int)) * self.step if n - 2 * lo >= 2 else np.zeros(0)

    def quaternion_direction(self):
        """Which way R(q) maps, decided inside the IMU alone: the reading that
        carries device-frame gravity onto the reference frame's -z."""
        if not self.has_quat:
            return None
        both = self.pulled[self.sound]
        if not both.any():
            return None
        r, g = quat_to_rot(self.quat[both]), self.gravity[self.sound][both]
        down = np.array([0.0, 0.0, -1.0])
        fwd = float(np.median(_angles_deg(np.einsum("nij,nj->ni", r, g), down)))
        back = float(np.median(_angles_deg(np.einsum("nji,nj->ni", r, g), down)))
        if min(fwd, back) > 10.0 or abs(fwd - back) < 10.0:
            return None
        return "device_to_reference" if fwd < back else "reference_to_device"


def _to_reference(rot, direction, v, inverse=False):
    if (direction == "device_to_reference") != inverse:
        return np.einsum("nij,nj->ni", rot, v)
    return np.einsum("nji,nj->ni", rot, v)


def _frame_clock(times_ms, imu, capture, first_frame_ms):
    """(frame times on the IMU clock, the IMU's zero, how the two were tied)."""
    pts_to_wall = (capture or {}).get("pts_to_wall_ms")
    if pts_to_wall is not None:
        return (np.asarray(times_ms, float) - float(pts_to_wall)) / 1000.0, 0.0, "capture.pts_to_wall_ms"
    # same assumption as the motion check: both streams start together
    return (np.asarray(times_ms, float) - first_frame_ms) / 1000.0, float(imu[0, 0]), "assumed the IMU and the video start together"


def front_normals(col, c=None):
    """(wall ms, mirror normal in device axes) for each frame the screen was
    placed in, however few; None below five. `c` is the screen centre beside
    the lens if it is known, else it is taken from the poses."""
    if len(col.poses) < 5:
        return None
    best = select_branches([p[1] for p in col.poses])
    centres = np.array([t for _, t, _ in best])
    if c is None:
        c = fit_offset(np.array([reflection_of(r)[0] for r, _, _ in best]), centres)[0]
        if np.linalg.norm(c) >= MAX_OFFSET_MM:
            c = np.zeros(3)
    return np.array([p[0] for p in col.poses]), _unit(centres - np.asarray(c, float)) @ B.T


def spot_reflection(times_ms, xy, k, imu, capture, first_frame_ms, front=None, jump_px=100.0, pictures=None, size=None):
    """The back camera sees its own LED in a mirror along the mirror's normal,
    wherever the phone is: the LED sits beside the lens, so its image lies on
    the perpendicular from the camera to the mirror. Carried into the IMU's
    frame, the spot's direction must therefore be the mirror normal the front
    camera found from the screen (`front`, from front_normals), and stay there
    while the phone turns. A lamp is as fixed in the room as a mirror, so
    without `front` nothing is concluded, and `pass` is never False.

    The sightings are those made while the LED was lit; a lamp that never goes
    off is among them too. `pictures` tells the two apart: (wall ms, spot in
    pixels or None, number of the LED's draw, whether that was lit) for every
    picture in which the LED's state is certain, of `size` (width, height).
    Without it there is no pass."""
    return rounded(_spot_reflection(times_ms, xy, k, imu, capture, first_frame_ms, front, jump_px, pictures, size))


def on_off(pictures, size, k, clock, track, direction, mirror):
    """Is the light toward the mirror there when the LED is lit and gone when it is dark? Counted where the back camera looked at the
    mirror, seen or not. The levels were drawn one by one, so a draw counts once, however many pictures it lasted."""
    ft = clock([p[0] for p in pictures])
    due = _to_reference(track.at(ft)[1], direction, np.tile(mirror, (len(ft), 1)), inverse=True) @ BACK
    x, y = (k[i, i] * due[:, i] / due[:, 2] + k[i, 2] for i in (0, 1))
    there = (due[:, 2] > 0) & (np.abs(x / size[0] - 0.5) < 0.5 - RIM) & (np.abs(y / size[1] - 0.5) < 0.5 - RIM)
    frames, draws = {True: [], False: []}, {True: {}, False: {}}
    for i in np.flatnonzero(there):
        _, at, draw, lit = pictures[i]
        ray = None if at is None else _unit(np.array([(at[0] - k[0, 2]) / k[0, 0], (at[1] - k[1, 2]) / k[1, 1], 1.0]))
        seen = ray is not None and bool(_angles_deg(ray, due[i]) <= MAX_CAMERAS_APART_DEG)
        frames[bool(lit)].append(seen)
        draws[bool(lit)].setdefault(draw, []).append(seen)
    out = {"lit_frames": len(frames[True]), "lit_seen": sum(frames[True]), "dark_frames": len(frames[False]), "dark_seen": sum(frames[False])}
    lit, dark = ([np.mean(v) >= 0.5 for v in draws[q].values()] for q in (True, False))
    out.update({"lit_draws": len(lit), "lit_draws_seen": int(sum(lit)), "dark_draws": len(dark), "dark_draws_seen": int(sum(dark)), "same_light": None})
    if min(len(lit), len(dark)) < MIN_ON_OFF_DRAWS or min(len(frames[True]), len(frames[False])) < MIN_ON_OFF_FRAMES:
        return out
    # Fisher's exact test: how often as many of the draws with the light would be lit ones by chance
    a, both = int(sum(lit)), int(sum(lit) + sum(dark))
    out["p_value"] = sum(math.comb(len(lit), n) * math.comb(len(dark), both - n) for n in range(a, min(len(lit), both) + 1)) / math.comb(len(lit) + len(dark), both)
    n, m = out["lit_frames"], out["dark_frames"]
    if MIN_ON_OFF[1] * (out["lit_seen"] * m - out["dark_seen"] * n) < MIN_ON_OFF[0] * n * m:
        out["same_light"] = False
    elif out["p_value"] <= MAX_P_VALUE:
        out["same_light"] = True
    return out


def _spot_reflection(times_ms, xy, k, imu, capture, first_frame_ms, front, jump_px, pictures, size):
    times_ms, xy = np.asarray(times_ms, float), np.asarray(xy, float)
    out = {"status": "insufficient", "pass": None, "frames_with_spot": int(len(times_ms))}
    if len(times_ms) < MIN_FRAMES or len(imu) < 100:
        out["reason"] = "the LED's spot was seen in too few frames" if len(imu) >= 100 else "no IMU samples"
        return out
    frame_t, t0, out["clock"] = _frame_clock(times_ms, imu, capture, first_frame_ms)
    track = ImuTrack(imu, t0)
    direction = track.quaternion_direction()
    if direction is None:
        out["reason"] = "the IMU's attitude cannot be read"
        return out
    nd = _unit(np.c_[(xy[:, 0] - k[0, 2]) / k[0, 0], (xy[:, 1] - k[1, 2]) / k[1, 1], np.ones(len(xy))]) @ BACK.T
    inside = np.isfinite(track.at(frame_t)[1]).all(axis=(1, 2))
    cut = np.flatnonzero((np.diff(times_ms) > 120.0) | (np.hypot(*np.diff(xy, axis=0).T) > jump_px) | (np.diff(inside.astype(int)) != 0)) + 1
    runs = [r for r in np.split(np.arange(len(times_ms)), cut) if len(r) >= 5 and inside[r].all()]
    out["sightings"] = len(runs)
    if not runs:
        out["reason"] = "the LED's spot was never seen for long"
        return out

    def world(t, v, shift_s=0.0):
        return _to_reference(track.at(t, shift_s)[1], direction, v)

    if front is not None:
        front_t = _frame_clock(front[0], imu, capture, first_frame_ms)[0]
        known = np.isfinite(track.at(front_t)[1]).all(axis=(1, 2))
        front_t, front = front_t[known], (None, np.asarray(front[1], float)[known])
        out["compared_with"] = "the mirror the front camera saw"
        if len(front_t) < MIN_REFERENCE_FRAMES:
            out["reason"] = "the front camera's view of the mirror and the IMU do not overlap"
            return out
    else:
        longest = max(runs, key=len)
        front_t, front = frame_t[longest], (None, nd[longest])
        out["compared_with"] = "its own longest sighting"

    def toward_mirror(shift_s=0.0):
        """Sightings whose direction is the mirror's normal, that normal, and the share of all sightings measured; None without enough of them."""
        there, seen = world(front_t, front[1], shift_s), world(frame_t, nd, shift_s)
        there, known = there[np.isfinite(there).all(axis=1)], np.isfinite(seen).all(axis=1)
        parts = [r[known[r]] for r in runs]
        share = sum(map(len, parts)) / sum(map(len, runs))
        if len(there) < max(MIN_REFERENCE_FRAMES, MIN_MEASURED * len(front_t)) or share < MIN_MEASURED:
            return None
        mirror = _unit(there.mean(axis=0))
        return [r for r in parts if len(r) and _angles_deg(_unit(seen[r].mean(axis=0)), mirror) <= MAX_CAMERAS_APART_DEG], mirror, seen, share

    near, mirror, seen, _ = toward_mirror()
    idx = np.concatenate(near) if near else np.zeros(0, dtype=int)
    out.update({"sightings_toward_mirror": len(near), "frames": int(len(idx)), "mirror_reference": [round(float(v), 4) for v in mirror]})
    if len(idx):
        out["apart_from_mirror_deg"] = float(_angles_deg(_unit(seen[idx].mean(axis=0)), mirror))
    # the same count with the IMU displaced: how often chance lines them up
    if out["compared_with"].startswith("the mirror"):
        moved = [q for q in map(toward_mirror, track.shifts()) if q is not None]
        if len(moved) >= MIN_NULL_SHIFTS:
            null = np.array([sum(map(len, q[0])) / q[3] for q in moved])
            out["null_frames_median"] = int(np.median(null))
            out["p_value"] = (1 + int((null >= len(idx)).sum())) / (len(null) + 1)
    if pictures:
        out["on_off"] = on_off(pictures, size, k, lambda t: _frame_clock(t, imu, capture, first_frame_ms)[0], track, direction, mirror)
    if len(idx) < MIN_FRAMES:
        out["reason"] = "the LED's spot was seen toward the mirror in too few frames"
        return out
    agree, _ = imu_agreement(frame_t[idx], nd[idx], track)
    if agree["status"] != "ok":
        out["reason"] = agree["reason"]
        return out
    out.update({"status": "ok", "gravity": agree["gravity"], "attitude": agree["attitude"], "lag_s": agree["lag_s"], "tilt_range_deg": agree["tilt_range_deg"]})
    att = agree["attitude"]
    steady = "spread_deg" in att and att["spread_deg"] <= MAX_ATTITUDE_SPREAD_DEG and att["p_value"] <= MAX_P_VALUE and _in_range(att["follow"])
    if out["tilt_range_deg"] < MIN_TILT_RANGE_DEG:
        out["status"], out["reason"] = "insufficient", "phone barely turned while the spot was in view"
    elif steady and out.get("p_value") is not None and out["p_value"] <= MAX_P_VALUE:
        # everything fits this phone's LED; so would a lamp in that place
        same = out.get("on_off", {}).get("same_light")
        if same:
            out["pass"] = True
        elif same is None:
            out["status"], out["reason"] = "insufficient", "too few pictures of the mirror with the LED lit and dark to tell its light from another"
        else:
            out["reason"] = "the light toward the mirror does not clearly go on and off with this phone's LED, so it may be another light"
    return out


def imu_agreement(frame_t, normals_d, track, centres=None):
    """Does the mirror normal seen by the camera stay put in the IMU's frames?

    frame_t: seconds on the IMU clock; normals_d: mirror normal per frame in
    device axes; centres: where the reflected screen sits (camera axes), from
    which the normals are taken instead when the IMU has an attitude. Every
    choice that looks at both streams (lag, quaternion reading when gravity
    cannot settle it, the screen's offset from the lens) is made afresh inside
    each null shift, among the frames measured at every one of these delays.
    Returns the evidence, not yet rounded, and the per-frame arrays behind it."""
    fixed = track.quaternion_direction()
    directions = [fixed] if fixed else ["device_to_reference", "reference_to_device"]
    ok = track.around(frame_t)[1]
    if ok.sum() < MIN_FRAMES:
        return {"status": "insufficient", "reason": "IMU and video do not overlap"}, None
    ft, given = frame_t[ok], normals_d[ok]
    cen = centres[ok] if centres is not None and track.has_quat else None

    def evaluate(shift_s):
        best = None
        readings, has = track.around(ft, shift_s)
        if has.sum() < max(MIN_FRAMES, MIN_MEASURED * len(ft)):
            return None
        for lag, (g, rot) in zip(LAGS_S, readings):
            g, rot = g[has], rot[has]
            for direction in directions:
                cur, c = given[has], None
                if cen is not None:
                    seen, c = position_normals(cen[has], rot if direction == "device_to_reference" else rot.transpose(0, 2, 1))
                    cur = seen @ B.T
                elev = np.degrees(np.arcsin(np.clip((cur * g).sum(axis=1), -1.0, 1.0)))
                grav = float(elev.std())
                att = _direction_spread(_to_reference(rot, direction, cur)) if track.has_quat else None
                key = att if att is not None else grav
                if best is None or key < best[0]:
                    best = (key, grav, att, direction, float(lag), float(elev.mean()), cur, c)
        return best

    _, grav, att, direction, lag, elev, nd, c = evaluate(0.0)
    null = [x for x in map(evaluate, track.shifts()) if x is not None]
    if len(null) < MIN_NULL_SHIFTS:
        return {"status": "insufficient", "reason": "recording too short to test against shifted IMU"}, None
    null_g = np.array([x[1] for x in null])

    def summary(value, null_values):
        return {
            "spread_deg": value,
            "null_median_deg": float(np.median(null_values)),
            "null_p05_deg": float(np.percentile(null_values, 5)),
            "p_value": (1 + int((null_values <= value).sum())) / (len(null_values) + 1),
        }

    g_track, rot = track.at(ft + lag)
    out = {"status": "ok", "lag_s": lag, "null_shifts": len(null), "frames": int(ok.sum())}
    out["gravity"] = summary(grav, null_g)
    out["gravity"]["mirror_elevation_deg"] = elev
    # had the normal been fixed to the device, its elevation would swing like this
    fixed_elev = np.arcsin(np.clip(g_track @ _unit(nd.mean(axis=0)), -1.0, 1.0))[:, None]
    seen_elev = np.arcsin(np.clip((nd * g_track).sum(axis=1), -1.0, 1.0))[:, None]
    leak = _follow(seen_elev, fixed_elev)
    out["gravity"]["follow"] = None if leak is None else 1.0 - leak
    if att is not None:
        out["attitude"] = summary(att, np.array([x[2] for x in null]))
        mirror = _unit(_to_reference(rot, direction, nd).mean(axis=0))
        out["mirror_reference"] = [round(float(v), 4) for v in mirror]
        gain = _follow(nd, _to_reference(rot, direction, np.tile(mirror, (len(ft), 1)), inverse=True))
        out["attitude"]["follow"] = gain
        out["attitude"]["quaternion_direction"] = direction
        out["attitude"]["direction_from"] = "gravity" if fixed else "best fit, re-chosen in every null shift"
        z_ref = _to_reference(rot, direction, np.tile([0.0, 0.0, 1.0], (len(ft), 1)))
        to_ref = rot if direction == "device_to_reference" else rot.transpose(0, 2, 1)
        rel = np.einsum("ji,njk->nik", to_ref[0], to_ref)
        roll = np.arctan2(rel[:, 1, 0] - rel[:, 0, 1], rel[:, 0, 0] + rel[:, 1, 1])
    else:
        out["attitude"] = {"status": "no_quaternion"}
        z_ref = None
        roll = np.arctan2(g_track[:, 0], -g_track[:, 1])
    out["tilt_range_deg"] = tilt_range(g_track, z_ref)
    return out, {"used": ok, "normals_d": nd, "c": c, "roll_deg": np.degrees(np.unwrap(roll))}


def tilt_range(gravity_d, z_ref):
    """How far the screen normal swung, from the IMU alone: the extent of the
    device z axis in the reference frame, or without a quaternion the swing
    of gravity's z component (blind to turning about the vertical)."""
    if z_ref is None:
        e = np.degrees(np.arcsin(np.clip(gravity_d[:, 2], -1, 1)))
        return float(np.percentile(e, 98) - np.percentile(e, 2))
    mean = _unit(z_ref.mean(axis=0))
    a = _unit(np.cross(mean, [1.0, 0.0, 0.0] if abs(mean[0]) < 0.9 else [0.0, 1.0, 0.0]))
    b = np.cross(mean, a)
    xy = np.degrees(np.c_[z_ref @ a, z_ref @ b])
    xy -= xy.mean(axis=0)
    _, vecs = np.linalg.eigh(xy.T @ xy)
    along = xy @ vecs[:, -1]
    return float(np.percentile(along, 98) - np.percentile(along, 2))


class Collector:
    """Gathers per-frame observations during analyze()'s single pass."""

    def __init__(self, capture):
        self.capture = capture or {}
        self.layout = Layout(capture)
        self.k = None
        self.k_source = None
        self.decoded = self.decoded_both = self.located_both = self.tracked = 0
        self.located = 0
        self.mirrored = 0
        # (wall ms, IPPE solutions, pose rests on one symbol only, layout points, image points)
        self.poses = []
        self.times, self.solutions, self.points = [], [], []

    def push(self, wall_ms, frame, loc):
        """`loc` is locate()'s result for a frame where a Alethes QR decoded, or
        for one where the screen was followed from such a frame (`tracked`)."""
        if loc.get("tracked"):
            self.tracked += 1
        else:
            self.decoded += 1
            self.decoded_both += loc["symbols"] == 2
        if not loc["located"]:
            return
        self.located += 1
        self.located_both += loc["symbols"] == 2 and not loc.get("tracked")
        self.mirrored += bool(loc["mirrored"])
        if not self.layout.metric or not loc["mirrored"]:
            return
        if self.k is None:
            self.k, self.k_source = intrinsics(self.capture, frame.shape[1], frame.shape[0])
        sols = planar_poses(loc["layout_points"], loc["image_points"], self.k)
        if sols:
            self.poses.append((wall_ms, sols, loc["single"], np.asarray(loc["layout_points"], float), np.asarray(loc["image_points"], float)))

    def choose_frames(self, usable=None):
        """Poses resting on both symbols, or failing that every pose there is. `usable` marks those the IMU was measured for:
        only they can make both symbols enough, unless the rest would not be enough either."""
        full = [p for p in self.poses if not p[2]]
        usable = np.ones(len(self.poses), bool) if usable is None else usable
        enough = sum(bool(u) for p, u in zip(self.poses, usable) if not p[2]) >= MIN_FRAMES
        use = full if len(full) >= MIN_FRAMES and (enough or sum(map(bool, usable)) < MIN_FRAMES) else self.poses
        self.times, self.solutions, self.points = [p[0] for p in use], [p[1] for p in use], [(p[3], p[4]) for p in use]
        return len(full), len(self.poses) - len(full), use is not full

    def evidence(self, imu, first_frame_ms):
        return rigid_evidence(self, imu, first_frame_ms)


def rigid_evidence(col, imu, first_frame_ms):
    return rounded(_rigid_evidence(col, imu, first_frame_ms))


# places after the point in the report; everything is decided on the numbers as measured
PLACES = {"spread_deg": 2, "null_median_deg": 2, "null_p05_deg": 2, "p_value": 4, "follow": 3, "gain": 3, "correlation": 3, "lag_s": 3, "tilt_range_deg": 1, "range_deg": 1,
          "mirror_elevation_deg": 1, "apart_from_mirror_deg": 1, "min": 0, "max": 0}


def rounded(told):
    """The evidence as it is reported"""
    if not isinstance(told, dict):
        return told
    return {k: v if k == "thresholds" else rounded(v) if isinstance(v, dict) else round(v, PLACES[k]) if k in PLACES and isinstance(v, float) else v for k, v in told.items()}


def _rigid_evidence(col, imu, first_frame_ms):
    out = {"status": "ok", "pass": None, "frames_decoded": col.decoded, "frames_both_symbols": col.decoded_both, "frames_located": col.located,
           "frames_tracked": col.tracked}
    if col.located:
        frac = col.mirrored / col.located
        out["mirrored"] = bool(frac > MIN_MIRRORED_FRACTION)
        out["mirrored_fraction"] = round(frac, 3)
    # a fact of single frames, so it needs no minimum length of footage
    if col.located >= MIN_UNMIRRORED_FRAMES and not out["mirrored"]:
        out.update({"pass": False, "failed": ["mirrored"], "reason": "the screen in the picture is not mirror-reversed"})
        return out
    if not col.layout.metric:
        out["status"] = "no_capture_info"
        known = bool((col.capture.get("layout") or {}).get("mode"))
        out["reason"] = "capture.json describes a screen layout this check does not know (an older app)" if known else "capture.json with the screen layout was not uploaded"
        return out
    if col.decoded + col.tracked < MIN_FRAMES:
        out["status"] = "insufficient"
        out["reason"] = "the screen was seen in too few frames"
        return out
    out["thresholds"] = thresholds()
    # both symbols read means both were in view, so their finders must be where the layout puts them;
    # one symbol alone may be a phone half out of the picture, which is not held against it
    if col.decoded_both >= MIN_FRAMES and col.located_both < MIN_LOCATED_FRACTION * col.decoded_both:
        # blur does this as well as a wrong layout, so it is no finding against the recording
        out.update({"failed": [], "reason": "the finder patterns are not where the layout puts them"})
        return out
    track, usable = None, None
    if len(imu) >= 100 and col.poses:
        pose_t, t0, _ = _frame_clock([p[0] for p in col.poses], imu, col.capture, first_frame_ms)
        track = ImuTrack(imu, t0)
        usable = track.around(pose_t)[1]
        if track.has_quat and usable.sum() < MIN_FRAMES:
            # no attitude while the mirror was seen: what gravity says is left
            track.has_quat = False
            usable = track.around(pose_t)[1]
    full, single, mixed = col.choose_frames(usable)
    out["frames_used"] = len(col.solutions)
    out["frames_single_symbol"] = single
    out["pose_from"] = "finder patterns of both symbols" if not mixed else "one symbol in some frames (less accurate)"
    if len(col.solutions) < MIN_FRAMES:
        out["status"] = "insufficient"
        out["reason"] = "the finder patterns were measured in too few frames"
        return out

    chosen = select_branches(col.solutions)
    refl = [reflection_of(r) for r, _, _ in chosen]
    slant = np.array([n for n, _ in refl])
    residual = np.array([a for _, a in refl])
    centres = np.array([t for _, t, _ in chosen])
    out["intrinsics"] = col.k_source
    out["reprojection_px"] = round(float(np.median([e for _, _, e in chosen])), 3)
    out["reflection_residual_deg"] = {"median": round(float(np.median(residual)), 2), "p90": round(float(np.percentile(residual, 90)), 2)}
    c_slant = fit_offset(slant, centres)[0]
    if len(imu) < 100:
        out["status"], out["reason"] = "insufficient", "no IMU samples"
        return out
    frame_t, _, out["clock"] = _frame_clock(col.times, imu, col.capture, first_frame_ms)
    agree, arrays = imu_agreement(frame_t, _unit(centres - c_slant) @ B.T, track, centres)
    if agree["status"] != "ok":
        out["status"], out["reason"] = "insufficient", agree["reason"]
        return out
    used = arrays["used"]
    normals = arrays["normals_d"] @ B.T
    c = c_slant if arrays["c"] is None else arrays["c"]
    centres, slant = centres[used], slant[used]
    points = [p for p, keep in zip(col.points, used) if keep]
    dist = ((normals * centres).sum(axis=1) + normals @ c) / 2.0
    # the screen's slant against where it sits: both must name the same mirror
    off = centres - c
    res = np.linalg.norm(off - (off * slant).sum(axis=1, keepdims=True) * slant, axis=1)
    gain = _follow(slant, normals)
    out["offset_fit"] = {
        "c_mm": [round(float(v), 1) for v in c],
        "from": "where the reflection sits, with the IMU" if arrays["c"] is not None else "the screen's slant",
        "rms_mm": round(float(np.sqrt((res ** 2).mean())), 1),
        "follow": gain,
        "plausible": bool(np.linalg.norm(c) < MAX_OFFSET_MM),
    }
    out["mirror_distance_mm"] = {"min": float(np.percentile(dist, 2)), "max": float(np.percentile(dist, 98))}
    out["gravity"], out["attitude"] = agree["gravity"], agree["attitude"]
    out["mirror_reference"] = agree.get("mirror_reference")
    out["lag_s"], out["tilt_range_deg"] = agree["lag_s"], agree["tilt_range_deg"]

    turned = np.array([picture_turn(lay, img, n, d, c, col.k) for (lay, img), n, d in zip(points, normals, dist)])
    roll = arrays["roll_deg"] - arrays["roll_deg"].mean()
    turn = turned[:, 0] - np.median(turned[:, 0])
    roll_range = float(np.percentile(roll, 98) - np.percentile(roll, 2))
    power = float((roll * roll).sum())
    out["roll"] = {
        "range_deg": roll_range,
        "picture_turn_deg": round(float(turn.std()), 2),
        "gain": float((turn * roll).sum() / power) if power > 0 else None,
        "correlation": float(np.corrcoef(turn, roll)[0, 1]) if power > 0 and turn.std() > 0 else None,
        "misfit_px": round(float(np.median(turned[:, 1])), 2),
    }

    def agrees(ev, limit):
        return (ev["spread_deg"] <= limit and ev["p_value"] <= MAX_P_VALUE
                and ev["spread_deg"] <= MAX_SPREAD_TO_NULL * ev["null_median_deg"] and ev["follow"] is not None and _in_range(ev["follow"]))

    # gravity cannot see turning about the vertical, so it speaks only where there is no attitude
    with_imu, limit = (out["attitude"], MAX_ATTITUDE_SPREAD_DEG) if "spread_deg" in out["attitude"] else (out["gravity"], MAX_GRAVITY_SPREAD_DEG)
    if out["tilt_range_deg"] < MIN_TILT_RANGE_DEG or (with_imu is out["gravity"] and with_imu["follow"] is None):
        out["status"], out["failed"] = "insufficient", []
        out["reason"] = "phone barely turned relative to the mirror"
        return out
    rolled = roll_range >= MIN_ROLL_RANGE_DEG and out["roll"]["gain"] is not None and out["roll"]["correlation"] is not None
    failed = []
    if with_imu["p_value"] >= UNRELATED_P or (with_imu["follow"] is not None and with_imu["follow"] < UNRELATED_FOLLOW):
        failed.append("unrelated_to_imu")
    elif rolled and abs(out["roll"]["gain"]) >= ROLL_ROOM_GAIN and abs(out["roll"]["correlation"]) >= ROLL_ROOM_CORRELATION:
        failed.append("turns_with_roll")
    out["failed"] = failed
    if failed:
        out["pass"] = False
        out["reason"] = {"unrelated_to_imu": "the screen in the picture does not move with the phone's motion sensor",
                         "turns_with_roll": "the screen turns in the picture when the phone rolls, as a screen standing in the room does"}[failed[0]]
        return out
    moves = agrees(with_imu, limit)
    upright = rolled and abs(out["roll"]["gain"]) <= ROLL_MIRROR_GAIN
    slanted = gain is not None and _in_range(gain)
    sane = out["offset_fit"]["plausible"] and MIRROR_DISTANCE_MM[0] <= out["mirror_distance_mm"]["min"] and out["mirror_distance_mm"]["max"] <= MIRROR_DISTANCE_MM[1]
    out["found"] = {"moves_with_imu": bool(moves), "stays_upright_when_rolled": bool(upright) if rolled else None, "slant_follows": bool(slanted) if gain is not None else None, "geometry_plausible": bool(sane)}
    if moves and sane and (upright or slanted):
        out["pass"] = True
    elif not moves or not sane:
        out["reason"] = "the reflection could not be fitted well enough"
    else:
        out["reason"] = "the footage does not tell a mirror from a second screen: the phone hardly rolled and the screen's slant is unclear"
    return out


def _in_range(follow):
    return follow is None or FOLLOW_RANGE[0] <= follow <= FOLLOW_RANGE[1]


def thresholds():
    return {
        "follow": list(FOLLOW_RANGE),
        "offset_mm": MAX_OFFSET_MM,
        "mirror_distance_mm": list(MIRROR_DISTANCE_MM),
        "attitude_spread_deg": MAX_ATTITUDE_SPREAD_DEG,
        "gravity_spread_deg": MAX_GRAVITY_SPREAD_DEG,
        "spread_to_null": MAX_SPREAD_TO_NULL,
        "p_value": MAX_P_VALUE,
        "tilt_range_deg": MIN_TILT_RANGE_DEG,
        "roll_range_deg": MIN_ROLL_RANGE_DEG,
        "roll_gain_of_a_room_display": ROLL_ROOM_GAIN,
        "roll_gain_of_a_mirror": ROLL_MIRROR_GAIN,
        "unrelated_p_value": UNRELATED_P,
        "unrelated_follow": UNRELATED_FOLLOW,
        "provisional": True,
    }
