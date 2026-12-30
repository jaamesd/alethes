"""Content checks: does the video show the pattern the commits derive, and
does the picture move the way the IMU says the phone moved.

Thresholds are provisional until tuned on real phone recordings.
"""
import bisect
import base64
import collections
import itertools
import math
import os
import struct

import cv2
import numpy as np

from shared import films
from shared import newest
from shared import rigid

try:
    import zxingcpp
except ImportError:
    zxingcpp = None

PALETTE = [
    (255, 255, 255), (255, 214, 102), (102, 255, 153), (102, 230, 255),
    (128, 170, 255), (204, 153, 255), (255, 153, 221), (255, 178, 128),
]
# revision 2's colours: equal in luminance, so a change is not a flash
PALETTE_2 = [
    (0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248),
    (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72),
]
IMU_RECORD = struct.Struct("<d13f")
# what the phone's opening says it lights, as bits
SCREEN_COLOUR, CODES, LED = 1, 2, 4
# without init segments the app cut the back camera's pieces 1.4 frames before the front one's, so they start that much earlier
BACK_LEAD_MS = 1.4 / 30 * 1000
# the screen is followed from a frame where it was read for at most this many frames
TRACK_MAX_FRAMES = 20
# ... and a followed frame counts only with this many of the six finder patterns found, or with all of one code's
# and one of the other's: a notification covers the upper code's top two
TRACK_MIN_FIDUCIALS = 5
# the session's own QR in this many frames makes the recording a reflection
MIN_QR_FRAMES = 5
# frames reading the QR this close together belong to one reflected stretch
REFLECTED_GAP_MS = 600.0
# this long before and after one the phone is turning: neither reflected nor direct
STRETCH_MARGIN_MS = 400.0
QR_MIN_SLOTS_READ = 3
# a screen sample this bright in every channel has lost its colour to overexposure
CLIPPED_LEVEL = 245.0
# frames this near a logged exposure change are left out
EXPOSURE_SETTLE_MS = 150.0
# tint samples this far apart have each their own gain, though the camera ran on between them
SEGMENT_GAP_MS = 250.0
# the LED is seen when the back picture's jumps follow its level changes this well
TORCH_MIN_CHANGES = 8
TORCH_STEADY = 0.05
# the LED's spot: this white, at most this share of the frame, with a glow
# stepping down by this much into a surround no brighter than this
SPOT_WHITE = 250
SPOT_MAX_SHARE = 0.01
SPOT_HALO_STEP = 15.0
SPOT_SURROUND_MAX = 200.0
SPOT_HALO_LEVEL = 180
# a slot counts as in view with a sighting this shortly before and after it
SPOT_VIEW_MS = 700.0
SPOT_TRACK_STEP = 0.12
SPOT_MIN_SLOTS = 6
# the back camera shows a change of the LED at most this late
LED_DELAY_MS = 80.0
# a picture turns as its phone turns, whatever else moves in it: less than this share of the turning there is another phone's,
# where the same gyro trace slid out of place says that the share is known this well
MOTION_UNRELATED_ROLL = 0.4
MOTION_ROLL_KNOWN = 0.6
MOTION_MIN_ROLL = 0.05  # radians a second, as it varies: a steady turn has nothing to be compared by
# the front camera's picture is not mirrored: which way it goes when the phone turns about its own axes (rigid.B)
MOTION_SIGN = {"roll": -1, "pan": 1, "tilt": -1}
# fewer displaced comparisons than this cannot show that a match is no luck
MOTION_MIN_DISPLACED = 20
MOTION_REVERSED = 0.5  # as well as this the picture goes the wrong way at the very time of the turn
CLOCK_AGREES_ALONE_MS = 3  # stretches of motion signed by themselves, to a whole millisecond
CLOCK_AGREES_MS = 100  # the signed times of motion lie within 60 of the clock told
TORCH_MIN_CORRELATION = 0.5
SPOT_DARK_SHARE = 0.75
# another sequence is shown, not merely an unclear one, only over at least this
# many runs and when the committed one is not even weakly made out
TINT_UNRELATED_P = 0.01
TINT_MIN_RUNS = 14
# a tint is in step with the slots when it jumps at this share of their change
# times (of at least this many in view) and steps there explain this much of it
TINT_JUMP_SHARE = 0.7
TINT_MIN_CHANGES = 6
TINT_STEP_MIN = 0.5
# ... and follows another sequence when the committed colours explain under this share of that
TINT_OTHER_SCHEDULE = 0.35
TINT_SWAPS = 1 / 3  # share of the changes at which one colour must rise while another falls
# provisional, untuned on phone footage: how late (or early) the picture may
# run against the committed schedule, as one constant for the recording
QR_LATENCY_RANGE_MS = (-100.0, 200.0)
QR_LATENCY_SEARCH_MS = 2000.0
QR_TIME_TOLERANCE_MS = 20.0
QR_MAX_MISTIMED = 0.1
QR_MIN_COVERAGE = 0.6
# codes on screen for this many frames or fewer are not all expected to be read
QR_FAST_FRAMES_PER_CODE = 3.0
QR_MIN_COVERAGE_FAST = 0.4
# a code read this long outside the time the phone says it drew them does not fit what it says
QR_DRAWN_SLACK_MS = 1000.0
# the app draws codes from the start, and puts them away or takes them out again when two looks agree: a quarter of a second apart while it
# draws them, a tenth while it does not. So the first stretch lasts this long, a later one this long, and codes are away this long
QR_DRAWN_FIRST_MS = 200.0
QR_DRAWN_LEAST_MS = 400.0
QR_AWAY_LEAST_MS = 100.0
# so many pictures on either side of a moment say how fast the camera ran there
PACE_PICTURES = 8


def lin(rgb):
    return (np.asarray(rgb, dtype=float) / 255.0) ** 2.2


def palette_of(slots):
    """The palette the slots' colours come from; a recording uses one throughout."""
    used = {tuple(s[k]) for s in slots for k in ("rgb", "rgb2") if s.get(k)}
    return PALETTE_2 if used and used <= set(PALETTE_2) else PALETTE


def part_files(bundle_dir, manifest, kind):
    out = []
    for c in manifest["commits"]:
        for p in c["body"]["parts"]:
            name = manifest["parts"].get(p["hash"])
            if p["kind"] != kind or not name or "/" in name or ".." in name:
                continue
            path = os.path.join(bundle_dir, "parts", name)
            if os.path.exists(path):
                out.append((c["body"], path))
    return out


def _decode(path, t0_ms):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pts = cap.get(cv2.CAP_PROP_POS_MSEC)
        if first is None:
            first = pts
        # some containers report no timestamps; fall back to the frame rate
        rel = pts - first if pts - first > 0 or i == 0 else i * 1000.0 / fps
        yield t0_ms + rel, frame
        i += 1
    cap.release()


def _joined_bytes(files):
    out = []
    for _, path in files:
        with open(path, "rb") as f:
            out.append(f.read())
    return b"".join(out)


def iter_frames(bundle_dir, manifest, work_dir, kind=1, init_kind=0, name="video.mp4"):
    """Yields (prover wall-clock ms, BGR frame) for the primary video, or for
    another camera's parts of `kind` with their own init segment."""
    combined = os.path.join(work_dir, name)
    films.forget(combined)  # whatever this recording has, an older film is not it
    segs = part_files(bundle_dir, manifest, kind)
    if not segs:
        return
    init = part_files(bundle_dir, manifest, init_kind)
    if init:
        with open(combined, "wb") as out:
            out.write(_joined_bytes(init[:1] + segs))
        walls = []
        for wall, frame in _decode(combined, segs[0][0]["t_start_ms"]):
            walls.append(wall)
            yield wall, frame
        films.keep(combined, walls)  # not reached when the caller stops early: the rest was never timed
    else:
        for commit, path in segs:
            yield from _decode(path, commit["t_start_ms"] - (BACK_LEAD_MS if kind == 2 else 0.0))


def combined_video(bundle_dir, manifest, work_dir, kind=1):
    """The front (1) or back (2) camera's parts as one playable file, with shared/films.py's times beside it, or None"""
    init_kind, name, joined = {1: (0, "video.mp4", "joined.mp4"), 2: (4, "video2.mp4", "joined2.mp4")}[kind]
    combined, out = os.path.join(work_dir, name), os.path.join(work_dir, joined)
    films.forget(out)
    frames = iter_frames(bundle_dir, manifest, work_dir, kind, init_kind, name)
    segs, init = part_files(bundle_dir, manifest, kind), part_files(bundle_dir, manifest, init_kind)
    if segs and init:
        kept = films.walls(combined)
        if kept is not None:
            with open(combined, "rb") as f:
                kept = kept if f.read() == _joined_bytes(init[:1] + segs) else None
        if kept is None:
            collections.deque(frames, maxlen=0)
            kept = films.walls(combined)
        return combined if kept is not None and len(kept) else None
    writer, walls = None, []
    for wall, frame in frames:
        if writer is None:
            cap = cv2.VideoCapture(segs[0][1])
            size = frame.shape[1::-1]
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30.0, size)
            cap.release()
        # the writer drops a picture of another size without a word
        writer.write(frame if frame.shape[1::-1] == size else cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        walls.append(wall)
    if writer is None:
        return None
    writer.release()
    films.keep(out, walls)
    return out


def read_qr(frame):
    """Decoded texts with their quads. The mirror image is tried as well until
    two symbols are in hand, since mode 2 shows two."""
    found = {}
    if zxingcpp is not None:
        for flipped in (False, True):
            img = cv2.flip(frame, 1) if flipped else frame
            for r in zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode):
                p = r.position
                quad = np.array([[q.x, q.y] for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], float)
                if flipped:
                    quad[:, 0] = frame.shape[1] - 1 - quad[:, 0]
                found.setdefault(r.text, quad)
            if len(found) >= 2:
                break
    return list(found.items())


def is_alethes_qr(text, session):
    if len(text) != 24:
        return False
    try:
        raw = base64.b32decode(text)
    except Exception:
        return False
    return raw[:4] == bytes.fromhex(session)[:4]


def patch_mean(frame, centre, radius):
    h, w = frame.shape[:2]
    x, y, r = int(centre[0]), int(centre[1]), max(2, int(radius))
    if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
        return None
    return frame[y - r:y + r, x - r:x + r].reshape(-1, 3).mean(axis=0)[::-1]


def rectified(frame, h, cx, cy, hw, hh, limit=64):
    """The layout rectangle about (cx, cy) resampled upright, or None when it
    is not wholly in the picture; `h` maps layout coordinates to the picture."""
    height, width = frame.shape[:2]
    corners = rigid.apply_h(h, [(cx - hw, cy + hh), (cx + hw, cy + hh), (cx + hw, cy - hh), (cx - hw, cy - hh)])
    if corners[:, 0].min() < 0 or corners[:, 1].min() < 0 or corners[:, 0].max() > width - 1 or corners[:, 1].max() > height - 1:
        return None
    nx = int(np.clip(np.linalg.norm(corners[1] - corners[0]), 2, limit))
    ny = int(np.clip(np.linalg.norm(corners[3] - corners[0]), 2, limit))
    to_layout = np.array([[2 * hw / nx, 0, cx - hw + hw / nx], [0, -2 * hh / ny, cy + hh - hh / ny], [0, 0, 1.0]])
    return cv2.warpPerspective(frame, h @ to_layout, (nx, ny), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def screen_colour(frame, h, layout, patches=None):
    """Mean of the layout's pure palette-colour rectangles."""
    total, weight = np.zeros(3), 0.0
    for cx, cy, hw, hh in (layout.colour_patches if patches is None else patches):
        # stay clear of the symbols' edges, which blur into the patch
        patch = rectified(frame, h, cx, cy, 0.8 * hw, 0.7 * hh)
        if patch is not None:
            total += patch.reshape(-1, 3).mean(axis=0)[::-1] * patch.shape[0] * patch.shape[1]
            weight += patch.shape[0] * patch.shape[1]
    return total / weight if weight else None


def half_colour(frame, h, layout, which):
    """Colour of the upper (0) or lower (1) half of a two-colour screen: the
    palette patches on that side of the middle and its symbol's light modules."""
    sign = 1.0 if which == 0 else -1.0
    split = layout.colour_split
    pixels = []
    for cx, cy, hw, hh in layout.colour_patches:
        lo, hi = sign * (cy - split) - hh, sign * (cy - split) + hh
        if lo < 0 < hi:
            # a patch across the join shows both colours; keep this half's part, off the join
            lo = layout.module
        if lo >= 0 and hi - lo >= min(layout.module, 2 * hh):
            patch = rectified(frame, h, cx, split + sign * (lo + hi) / 2, 0.8 * hw, 0.35 * (hi - lo))
            if patch is not None:
                pixels.append(patch.reshape(-1, 3).astype(float))
    (cx, cy), half = layout.centres[which], layout.sides[which] / 2
    symbol = rectified(frame, h, cx, cy, half, half, limit=96)
    if symbol is not None:
        flat = symbol.reshape(-1, 3).astype(float)
        lum = flat.sum(axis=1)
        # about half the modules are light; the brightest quarter is clear of blurred edges
        pixels.append(flat[lum >= np.percentile(lum, 75)])
    if not pixels:
        return None
    return np.concatenate(pixels).mean(axis=0)[::-1]


def code_colour(frame, corners):
    """Chromaticity (linear light, channels summing to 1) of a symbol's light
    modules from its four corners alone. Where they are burnt out, the blurred
    edges of the dark modules still carry the hue and are used instead.
    Returns (chromaticity, burnt out?) or None."""
    corners = np.asarray(corners, np.float32)
    height, width = frame.shape[:2]
    if corners[:, 0].min() < 0 or corners[:, 1].min() < 0 or corners[:, 0].max() > width - 1 or corners[:, 1].max() > height - 1:
        return None
    n = 64
    m = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]]))
    pix = cv2.warpPerspective(frame, m, (n, n), flags=cv2.INTER_LINEAR).reshape(-1, 3)[:, ::-1].astype(float)
    top = pix.max(axis=1)
    light = top >= np.percentile(top, 60)
    whole = light & (top < 250)
    burnt = whole.sum() < 0.5 * light.sum()
    use = (top >= 60) & (top < 235) if burnt else whole
    if use.sum() < 40:
        return None
    linear = lin(pix[use])
    return (linear / np.maximum(linear.sum(axis=1, keepdims=True), 1e-6)).mean(axis=0), bool(burnt)


def follow_screen(prev_gray, gray, h, mirrored, layout):
    """The screen's place in `gray`, followed from where `h` put it in the frame
    before. Counts only if the finder patterns are then found where it says."""
    points = np.vstack([layout.fiducials, layout.qr_corners(0), layout.qr_corners(1)])
    p0 = rigid.apply_h(h, points).astype(np.float32).reshape(-1, 1, 2)
    p1, found, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(41, 41), maxLevel=4)
    ok = found.ravel() == 1
    if ok.sum() < 6:
        return ("points lost", int(ok.sum()))
    step, inliers = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 4.0)
    if step is None or inliers.sum() < 6:
        return ("points disagree", 0 if inliers is None else int(inliers.sum()))
    guess = step @ h
    loc = rigid.locate(gray, [(w, rigid.apply_h(guess, layout.qr_corners(w))) for w in (0, 1)], layout)
    enough = loc["located"] and (loc["fiducials"] >= TRACK_MIN_FIDUCIALS or loc["fiducials"] == 4 and {len([i for i in loc["found"] if i // 3 == w]) for w in (0, 1)} == {1, 3})
    if not enough or loc["mirrored"] != mirrored:
        return ("finders not found", loc.get("fiducials", 0))
    loc["tracked"] = True
    return loc


def spill_colour(frame, h, layout):
    """Where the user's reflection usually is in mirror mode: above the phone."""
    centre, radius = layout.spill_point()
    p = rigid.apply_h(h, [centre, centre + [radius, 0.0]])
    return patch_mean(frame, p[0], np.linalg.norm(p[1] - p[0]))


_face = None


def face_box(frame):
    """Largest face as (x, y, w, h), or None. Uses the detectors' YuNet cropper
    when that module loads; without it the caller falls back to a fixed region."""
    global _face
    if _face is None:
        try:
            from checks.detector import check as detectors
            _face = detectors.largest_face
        except Exception:
            _face = False
    if not _face:
        return None
    found = _face(frame)
    return None if found is None else np.asarray(found["box"], dtype=float)[:4]


def centre_colour(frame):
    h, w = frame.shape[:2]
    return frame[int(0.3 * h):int(0.7 * h), int(0.3 * w):int(0.7 * w)].reshape(-1, 3).mean(axis=0)[::-1]


def face_colour(frame):
    box = face_box(frame)
    if box is not None:
        x, y, fw, fh = box  # may reach beyond the picture
        roi = frame[max(0, int(y + 0.2 * fh)):max(0, int(y + 0.8 * fh)), max(0, int(x + 0.2 * fw)):max(0, int(x + 0.8 * fw))]
        if roi.size:
            return roi.reshape(-1, 3).mean(axis=0)[::-1], True
    return centre_colour(frame), False


def colour_runs(slots, keys=("rgb",)):
    """Consecutive slots that expect the same colours are a single sample: the
    picture cannot tell them apart, so counting them twice would overstate the
    evidence. Two colours light it together, so which is which does not matter.
    `torch` is the LED's mean level over the run."""
    runs = []
    for s in slots:
        rgb = tuple(sorted(tuple(s.get(k) or s["rgb"]) for k in keys))
        level = float(s.get("torch_level") or 0.0)
        if runs and runs[-1]["rgb"] == rgb:
            runs[-1]["torch"] = (runs[-1]["torch"] * runs[-1]["slots"] + level) / (runs[-1]["slots"] + 1)
            runs[-1]["slots"] += 1
        else:
            runs.append({"t_ms": s["t_ms"], "rgb": rgb, "torch": level, "slots": 1})
    return runs


def usable(capture):
    """(what can be used of the phone's own description, names of the parts that cannot). It is optional, so a broken part costs that part and nothing else."""
    c = dict(capture) if isinstance(capture, dict) else {}
    bad = [] if capture is None or isinstance(capture, dict) else ["capture"]

    def number(v, least=-1e15):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and least <= v <= 1e15

    def keep(name, within, works):
        if within.get(name) is None:
            return
        try:
            fine = works(within[name])
        except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            fine = False
        if not fine:
            within.pop(name)
            bad.append(name)

    def laid_out(_):
        lay = rigid.Layout(c)
        sizes = [lay.width, lay.module, lay.dot, lay.pad, *lay.sides]
        return (lay.centres.shape == (2, 2) and lay.fiducials.shape == (6, 2) and lay.colour_patches.shape[1:] == (4,) and all(number(float(v), 1e-6) for v in sizes)
                and all(np.isfinite(v).all() for v in (lay.centres, lay.fiducials, lay.colour_patches, lay.colour_split)))

    def seen_by(k):
        return isinstance(k, dict) and all(number(k[q], 1e-6) for q in ("fx", "fy")) and all(number(k[q]) for q in ("cx", "cy"))

    keep("extra", c, lambda e: isinstance(e, dict))
    keep("device_model", c, lambda v: isinstance(v, str))
    keep("pts_to_wall_ms", c, number)
    keep("exposure_events", c, lambda all_: isinstance(all_, list) and all(number(e["pts_s"]) and number(e["duration_s"], 1e-12) and number(e["iso"], 1e-12) for e in all_))
    keep("screen", c, lambda q: all(q.get(k) is None or number(q[k], 0) for k in ("width_mm", "height_mm"))
         and (q.get("centre_from_front_camera_mm") is None or len(q["centre_from_front_camera_mm"]) == 2 and all(number(v) for v in q["centre_from_front_camera_mm"])))
    keep("layout", c, laid_out)
    keep("frame", c, lambda q: all(q.get(k) is None or number(q[k], 0) for k in ("width", "height")))
    keep("intrinsics", c, lambda k: k == {} or seen_by(k))
    keep("hfov_deg", c, lambda v: v == 0 or number(v, 1e-3) and v < 180)
    keep("cameras", c, lambda all_: isinstance(all_, list) and all(isinstance(q, dict) for q in all_))
    if c.get("cameras"):  # one camera's broken lens is that camera's
        c["cameras"] = [dict(q) for q in c["cameras"]]
        for q in c["cameras"]:
            keep("intrinsics", q, lambda k: not k or seen_by(k) and all(q.get(a) is None or number(q[a], 0) for a in ("width", "height")))
    keep("back", c, lambda q: isinstance(q, dict) and (q.get("position_from_front_camera_mm") is None or len(q["position_from_front_camera_mm"]) == 3 and all(number(v) for v in q["position_from_front_camera_mm"])))
    if c.get("extra"):
        c["extra"] = dict(c["extra"])
        keep("first_video_wall_ms", c["extra"], number)
        keep("qr_drawn_spans", c["extra"], lambda all_: isinstance(all_, list) and number(c["extra"]["first_video_wall_ms"]) and all(number(q["from_pts_s"]) and number(q["to_pts_s"], q["from_pts_s"]) for q in all_))
    return c, bad


def exposure_gain(capture, walls):
    """(relative exposure of each frame, frames to drop while a change settles)
    from the exposure changes the phone logged; all ones when it logged none."""
    walls = np.asarray(walls, dtype=float)
    events = sorted((capture or {}).get("exposure_events") or [], key=lambda e: e.get("pts_s", 0))
    shift = (capture or {}).get("pts_to_wall_ms")
    gain, settling = np.ones(len(walls)), np.zeros(len(walls), dtype=bool)
    if shift is None or not all("duration_s" in e and "iso" in e and "pts_s" in e for e in events):
        return gain, settling
    for k, e in enumerate(events):
        at = 1000.0 * e["pts_s"] + shift
        gain[walls >= at] = e["duration_s"] * e["iso"]
        if k:
            settling |= (walls >= at - EXPOSURE_SETTLE_MS) & (walls < at + EXPOSURE_SETTLE_MS)
    return gain / gain.max(), settling


def led_spot(frame):
    """The LED as the back camera sees it in a mirror: a small near-white blob
    whose glow falls off into a darker surround. None when there is none.
    Area and halo are in shares of the frame, the position in shares of its sides."""
    scale = 640.0 / max(frame.shape[:2])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    white = small.min(axis=2)
    h, w = white.shape
    count, _, stats, centres = cv2.connectedComponentsWithStats((white >= SPOT_WHITE).astype(np.uint8), 8)
    best = None
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 3 or area > SPOT_MAX_SHARE * h * w or max(bw, bh) > 2.5 * min(bw, bh) or area < 0.45 * bw * bh:
            continue
        r = max(bw, bh)
        near = white[max(0, y - r):y + bh + r, max(0, x - r):x + bw + r].astype(float)
        wide = white[max(0, y - 3 * r):y + bh + 3 * r, max(0, x - 3 * r):x + bw + 3 * r].astype(float)
        ring = (near.sum() - 255.0 * area) / max(1, near.size - area)
        outer = (wide.sum() - near.sum()) / max(1, wide.size - near.size)
        # a lit wall or window has no falling-off glow around it
        if ring - outer < SPOT_HALO_STEP or outer > SPOT_SURROUND_MAX:
            continue
        if best is None or area > best["area"] * h * w:
            best = {"area": area / (h * w), "halo": float((wide >= SPOT_HALO_LEVEL).sum()) / (h * w),
                    "x": float(centres[i][0]) / w, "y": float(centres[i][1]) / h}
    return best


def led_slots(slots):
    """The slots at which the LED's level was drawn afresh: in fast recordings it holds each for several, too short to be seen one by one."""
    return [s for i, s in enumerate(slots) if i == 0 or s.get("epoch", i) != slots[i - 1].get("epoch", i - 1)]


def spot_evidence(back, slots, rng):
    """Does the LED's spot in the mirror shine and vanish as committed? Only
    slots with a sighting shortly before and after count: elsewhere the spot may
    simply be out of view. None when the challenge set no LED levels."""
    levels = np.array([np.nan if s.get("torch_level") is None else s["torch_level"] for s in slots], dtype=float)
    if len(back) < 12 or np.isnan(levels).any() or len(set(levels)) < 2:
        return None
    times = np.array([b[0] for b in back])
    piece = films.pieces(times / 1000)
    # one spot is followed from frame to frame: another bright thing elsewhere is not the LED
    area = {t: a for t, _, _, a in tracked_spot(back)}
    halo = np.array([area.get(b[0], 0.0) for b in back])
    seen = halo > 0
    starts = np.array([s["t_ms"] for s in slots], dtype=float)
    ends = np.append(starts[1:], starts[-1] + np.median(np.diff(starts)))
    out = {"status": "insufficient", "frames": len(back), "frames_with_spot": int(seen.sum()), "pass": None,
           "series": [[int(t - starts[0]), round(1e4 * v, 2) if v else None] for t, v in zip(times, halo)], "series_unit": "ms from the first slot, spot area in 1/10000 of the frame"}
    if seen.sum() < 6:
        return out

    def per_slot(offset):
        size, idx = [], []
        for k in range(len(slots)):
            a, b = starts[k] + offset, ends[k] + offset
            inside = (times >= a + 60) & (times < b)
            if not inside.any():
                continue
            near = piece == np.bincount(piece[inside]).argmax()
            inside &= near
            before = seen[near & (times >= a - SPOT_VIEW_MS) & (times < a)].any()
            after = seen[near & (times >= b) & (times < b + SPOT_VIEW_MS)].any()
            if inside.sum() >= 2 and (seen[inside].any() or (before and after)):
                size.append(halo[inside].mean())
                idx.append(k)
        return np.array(size), np.array(idx, dtype=int)

    tried = [(offset, *per_slot(offset)) for offset in range(0, 241, 33)]
    tried = [q for q in tried if len(q[2]) >= SPOT_MIN_SLOTS and q[1].std() > 0]

    def best(levels):
        fits = [(float(np.corrcoef(size, levels[idx])[0, 1]), n) for n, (_, size, idx) in enumerate(tried) if levels[idx].std() > 0]
        return max(fits, key=lambda f: f[0], default=None)

    found = best(levels)
    if found is None:
        return out
    r, (offset, size, idx) = found[0], tried[found[1]]
    # other levels get to choose their delay too, among the slots that were in view
    known, null = np.unique(np.concatenate([q[2] for q in tried])), []
    for _ in range(1000):
        other = levels.copy()
        other[known] = rng.permutation(levels[known])
        null.append((best(other) or (-1.0,))[0])
    p = (1 + sum(1 for v in null if v >= r - 1e-9)) / (len(null) + 1)
    off = levels[idx] == 0
    out.update({
        "status": "ok",
        "slots_in_view": int(len(idx)),
        "off_slots_in_view": int(off.sum()),
        "off_slots_dark": int((size[off] == 0).sum()),
        "lit_slots_with_spot": int((size[~off] > 0).sum()),
        "correlation": round(r, 3),
        "p_value": round(p, 6),
        "latency_ms": int(offset),
    })
    # a light that stays on while the LED is off is a lamp, however well its size happens to follow
    dark = not off.any() or out["off_slots_dark"] >= SPOT_DARK_SHARE * off.sum()
    out["pass"] = True if p < 0.01 and r >= TORCH_MIN_CORRELATION and dark else None
    return out


def lit_sightings(back, draws):
    """[(wall, x, y)] of the spots seen while the LED was lit, allowing for a late picture; what shines while it is dark is another light"""
    if not draws or any(s.get("torch_level") is None for s in draws):
        return []
    starts = np.array([s["t_ms"] for s in draws], dtype=float)
    ends = np.append(starts[1:], starts[-1] + films.interval(starts, 500.0))
    on = np.array([s["torch_level"] > 0 for s in draws])
    return [(b[0], b[2]["x"], b[2]["y"]) for b in back if b[2] and (on & (starts <= b[0]) & (ends > b[0] - LED_DELAY_MS)).any()]


def led_pictures(back, draws):
    """[(wall, (x, y) of the spot or None, number of the draw, whether it was lit)] of the back pictures in which the LED was surely lit or surely dark"""
    if not draws or any(s.get("torch_level") is None for s in draws):
        return []
    starts = np.array([s["t_ms"] for s in draws], dtype=float)
    end = starts[-1] + films.interval(starts, 500.0)
    out = []
    for b in back:
        last, first = (int(np.searchsorted(starts, t, side="right")) - 1 for t in (b[0], b[0] - LED_DELAY_MS))
        if first >= 0 and b[0] < end and len({s["torch_level"] > 0 for s in draws[first:last + 1]}) == 1:
            out.append((b[0], (b[2]["x"], b[2]["y"]) if b[2] else None, last, draws[last]["torch_level"] > 0))
    return out


def torch_evidence(back, slots, rng):
    """Does the back camera's picture brighten and dim with the LED's committed
    levels? Judged on the jumps at the level changes, which a moving scene does
    not imitate. None when the challenge set no LED levels."""
    levels = [s.get("torch_level") for s in slots]
    if len(back) < 12 or any(v is None for v in levels) or len(set(levels)) < 2:
        return None
    times = np.array([b[0] for b in back])
    luma = np.array([lin(b[1]) @ np.array([0.2126, 0.7152, 0.0722]) for b in back]) + 1e-4
    starts = np.array([s["t_ms"] for s in slots], dtype=float)
    # draws from before or after the film do not say how long the filmed ones lasted
    side = min(170.0, 0.45 * films.interval(starts[(starts >= times[0]) & (starts <= times[-1])], films.interval(starts, 500.0)))
    at = [k for k in range(1, len(slots)) if levels[k] != levels[k - 1]]
    step = np.array([levels[k] - levels[k - 1] for k in at])
    piece = films.pieces(times / 1000)

    def jumps(offset):
        out = np.full(len(at), np.nan)
        for j, k in enumerate(at):
            t = starts[k] + offset
            a, b = (times >= t - 30 - side) & (times < t - 30), (times >= t + 40) & (times < t + 40 + side)
            if a.sum() < 2 or b.sum() < 2 or piece[a][0] != piece[b][-1]:
                continue
            before, after = luma[a], luma[b]
            # a window that is itself changing shows a moving scene, not the LED
            if max(before.std() / before.mean(), after.std() / after.mean()) < TORCH_STEADY:
                out[j] = np.log(after.mean() / before.mean())
        return out

    seen = {o: jumps(o) for o in range(-100, 401, 33)}
    seen = {o: jump for o, jump in seen.items() if (~np.isnan(jump)).sum() >= TORCH_MIN_CHANGES and np.nanstd(jump) > 0}

    def fits(steps):
        """Correlation with each row of steps, at every delay that shows enough changes"""
        out = {}
        for o, jump in seen.items():
            ok = ~np.isnan(jump)
            x, y = steps[:, ok] - steps[:, ok].mean(axis=1, keepdims=True), jump[ok] - jump[ok].mean()
            size = np.linalg.norm(x, axis=1) * np.linalg.norm(y)
            out[o] = np.where(size > 1e-9, x @ y / np.maximum(size, 1e-9), 0.0)
        return out

    r, offset = max(((float(v[0]), o) for o, v in fits(step[None]).items()), default=(0.0, 0))
    if not r > 0:
        return {"status": "insufficient", "changes_total": len(at), "changes_used": 0, "pass": None}
    used = int((~np.isnan(seen[offset])).sum())
    # enough tries that a chance near the limit does not fall on either side by luck; what no delay could measure is not dealt
    known = np.any([~np.isnan(jump) for jump in seen.values()], axis=0)
    others = np.zeros((10000, len(step)))
    others[:, known] = rng.permuted(np.tile(step[known], (10000, 1)), axis=1)
    null = np.maximum(0.0, np.max(list(fits(others).values()), axis=0))
    p = (1 + int((null >= r - 1e-9).sum())) / (len(null) + 1)
    return {
        "status": "ok",
        "changes_total": len(at),
        "changes_used": used,
        "correlation": round(r, 3),
        "null_p95": round(float(np.percentile(null, 95)), 3),
        "p_value": round(p, 6),
        "latency_ms": int(offset),
        "pass": True if p < 0.01 and r >= TORCH_MIN_CORRELATION else None,
    }


def colour_evidence(samples, slots, rng, keys=("rgb",), torch=False, capture=None, segmented=False, diagonal=False, chroma=False, walls=None):
    """samples: (wall_ms, rgb), `walls` the times of all the film's pictures. Fits observed = A * expected + b per session and
    asks whether the schedule explains the observations better than chance.
    The statistics are over colour runs, not slots. With two keys the sample is
    of something lit by both halves of the screen: expect their mean in linear light."""
    torch = torch and any(s.get("torch_level") for s in slots)
    runs = colour_runs(slots, keys)
    times, picture = np.unique([s[0] for s in samples], return_inverse=True)
    if len(runs) < 6 or len(times) < 12:
        return {"status": "insufficient", "runs_total": len(runs), "runs_used": 0, "slots_used": 0}
    palette = palette_of(slots)
    palette_lin = np.array([lin(c) for c in palette])
    combos = sorted({tuple(sorted(c)) for c in itertools.product(range(len(palette)), repeat=len(keys))})
    candidates = np.array([palette_lin[list(c)].mean(axis=0) for c in combos])
    if chroma:
        # samples are chromaticities already: exposure and distance have dropped out
        candidates = candidates / candidates.sum(axis=1, keepdims=True)
        obs, capture = np.array([s[1] for s in samples], dtype=float), None
    else:
        obs = np.array([lin(s[1]) for s in samples])
    # two readings of one picture are one observation
    obs = np.stack([np.bincount(picture, c) for c in obs.T], axis=1) / np.bincount(picture)[:, None]
    # the phone's own exposure changes are known, so they are divided out, not fitted
    gain, settling = exposure_gain(capture, times)
    times, obs, gain = times[~settling], (obs / gain[:, None])[~settling], gain[~settling]
    walls = times if walls is None else np.asarray(walls, dtype=float)
    # nothing is averaged or compared across an interruption of the camera
    piece = films.pieces(walls / 1000)[np.clip(np.searchsorted(walls, times), 0, len(walls) - 1)] if len(times) else np.zeros(0, dtype=int)
    # what the logged exposure does not explain (a face nearer the screen, a
    # change of scene) is left to one free gain per unbroken piece of footage
    part = np.zeros(len(times), dtype=int)
    if segmented and len(times) > 1:
        part[1:] = np.cumsum((np.diff(times) > SEGMENT_GAP_MS) | (np.diff(gain) != 0) | (np.diff(piece) != 0))
    level = np.array([r["torch"] for r in runs])
    starts = np.array([r["t_ms"] for r in runs], dtype=float)
    slot_starts = np.array([s["t_ms"] for s in slots], dtype=float)
    ends = np.append(starts[1:], slot_starts[-1] + np.median(np.diff(slot_starts)))
    expected = np.array([combos.index(tuple(sorted(palette.index(c) for c in r["rgb"]))) for r in runs])
    width = np.array([r["slots"] for r in runs])

    # skip each run's start, where the previous colour lingers; less of it in a short run
    lead = np.minimum(120.0, 0.35 * (ends - starts))

    def per_run(offset):
        means, idx, seg = [], [], []
        for k in range(len(runs)):
            sel = (times >= starts[k] + offset + lead[k]) & (times < ends[k] + offset - 20)
            if sel.sum() >= 2:
                sel &= piece == np.bincount(piece[sel]).argmax()
                main = np.bincount(part[sel]).argmax()
                sel &= part == main
            if sel.sum() >= 2:
                means.append(obs[sel].mean(axis=0))
                idx.append(k)
                seg.append(main)
        return np.array(means), np.array(idx, dtype=int), np.array(seg, dtype=int)

    def fit(y, exp_idx, lvl, seg):
        # the LED's light is one more known term, in whatever colour it lands
        extra = [lvl[:, None]] if torch else []
        x = np.hstack([candidates[exp_idx]] + extra + [np.ones((len(exp_idx), 1))])

        def solve(x):
            if not diagonal:
                return np.linalg.lstsq(x, y, rcond=None)[0]
            # each channel of the picture answers to its own channel of the light only
            coef = np.zeros((x.shape[1], 3))
            for c in range(3):
                cols = [c] + list(range(3, x.shape[1]))
                coef[cols, c] = np.linalg.lstsq(x[:, cols], y[:, c], rcond=None)[0]
            return coef

        coef = solve(x)
        parts = np.unique(seg)
        if len(parts) > 1:
            g = np.ones(len(y))
            for _ in range(4):
                model = x @ coef
                for q in parts[1:]:
                    m = seg == q
                    g[m] = np.clip((y[m] * model[m]).sum() / max(1e-9, (model[m] ** 2).sum()), 0.25, 4.0)
                coef = solve(x * g[:, None])
            y = y / g[:, None]
        resid = y - x @ coef
        scale = resid.std(axis=0) + 1e-4
        own = (x[:, 3:] @ coef[3:])[:, None, :]
        preds = (candidates @ coef[:3])[None, :, :] + own
        dist = (((y[:, None, :] - preds) / scale) ** 2).sum(axis=2)
        acc = float((dist.argmin(axis=1) == exp_idx).mean())
        ss_tot = ((y - y.mean(axis=0)) ** 2).sum()
        r2 = float(1.0 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0
        return acc, r2

    best, tried = None, []
    for offset in range(-250, 651, 33):
        y, idx, seg = per_run(offset)
        if len(idx) < 6:
            continue
        tried.append((y, idx, seg))
        acc, r2 = fit(y, expected[idx], level[idx], seg)
        if best is None or (r2, acc) > (best[1], best[0]):
            best = (acc, r2, offset, y, idx, seg)
    if best is None:
        return {"status": "insufficient", "runs_total": len(runs), "runs_used": 0, "slots_used": 0}
    acc, r2, offset, y, idx, seg = best

    # what was never filmed says nothing about what was
    observed = np.unique(np.concatenate([i for _, i, _ in tried]))
    # another schedule on the same clock changes where this one merely could have:
    # a run of several slots' length is cut into pieces of the usual length
    usual = float(np.median((ends - starts)[observed]))
    pieces = [(a + j * (b - a) / n, a + (j + 1) * (b - a) / n) for a, b in zip(starts, ends) for n in [max(1, int(round((b - a) / usual)))] for j in range(n)]

    def steps_explain(shift):
        """Share of the samples' variation that is steps at the schedule's change times."""
        within = [(times >= a + shift + min(120.0, 0.35 * (b - a))) & (times < b + shift - 20) for a, b in pieces]
        groups = [obs[k & (piece == np.bincount(piece[k]).argmax())] for k in within if k.any()]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            return 0.0
        every = np.concatenate(groups)
        total = ((every - every.mean(axis=0)) ** 2).sum()
        within = sum(((g - g.mean(axis=0)) ** 2).sum() for g in groups)
        return float(1.0 - within / total) if total > 0 else 0.0

    gap = np.diff(times)
    jump = np.linalg.norm(np.diff(obs, axis=0), axis=1)
    # no jump can be measured across a break in the video or a change of exposure
    joined = (gap <= 2.5 * float(np.median(gap))) & (np.diff(piece) == 0) & (np.diff(part) == 0) & (np.diff(gain) == 0)
    between = (times[1:] + times[:-1]) / 2
    floor = float(np.median(jump[joined])) if joined.any() else 0.0

    def jumps_at_changes(shift):
        """(change times in view, those where the sample jumps): a jump stands
        well clear of the frame-to-frame changes found everywhere else."""
        seen = hit = 0
        for a, _ in pieces[1:]:
            near = joined & (np.abs(between - (a + shift)) <= 50.0)
            if near.sum() >= 2:
                seen += 1
                hit += bool(jump[near].max() > 5.0 * floor + 1e-4)
        return seen, hit

    def swaps(shift):
        """Jumps in which one colour rises while another falls. A light that flickers, sun or lamp, takes all of them up or down
        together, whatever it falls on; a screen that goes from one colour to the next does not."""
        steps, count = np.diff(obs, axis=0), 0
        for a, _ in pieces[1:]:
            near = joined & (np.abs(between - (a + shift)) <= 50.0)
            if near.sum() >= 2:
                d = steps[near][jump[near].argmax()]
                count += bool(jump[near].max() > 5.0 * floor + 1e-4 and min(d.max(), -d.min()) > max(0.1 * np.abs(d).max(), 2.0 * floor))
        return count

    # a tint on another schedule need not share the fit's latency, but its steps and its jumps must share one
    stepped, changes, jumped, shift = max(((steps_explain(o), *jumps_at_changes(o), o) for o in range(-250, 651, 33)),
                                   key=lambda c: (c[1] >= TINT_MIN_CHANGES, c[2] >= TINT_JUMP_SHARE * max(1, c[1]), c[0]))
    # another schedule gets to choose its delay too, or the choice alone would make one in eight look significant
    null = []
    for n in range(1000):
        # up to four measurements share one threshold, so chances are counted finely; with ten hits no more tries can bring them under one in a hundred
        if n >= 300 and sum(r >= r2 for _, r in null) >= 10:
            break
        other = expected.copy()
        other[observed] = rng.permutation(expected[observed])
        null.append(max((fit(y_, other[i_], level[i_], g_) for y_, i_, g_ in tried), key=lambda f: (f[1], f[0])))
    p = (1 + sum(1 for a, r in null if r >= r2)) / (len(null) + 1)
    exact = {"status": "ok", "runs_used": len(idx), "accuracy": acc, "chance": 1.0 / len(candidates), "r2": r2, "p_value": p,
             "steps_explained": stepped, "changes_seen": changes, "changes_with_jump": jumped, "swaps": swaps(shift)}
    return {
        "status": "ok",
        "verdict": colour_verdict(exact),
        "accurate": bool(acc >= 3.0 / len(candidates)),
        "runs_total": len(runs),
        "runs_used": int(len(idx)),
        "pieces_of_footage": int(len(np.unique(seg))),
        "slots_used": int(width[idx].sum()),
        "accuracy": round(acc, 3),
        "chance": round(1.0 / len(candidates), 3),
        "r2": round(r2, 3),
        "null_r2_p95": round(float(np.percentile([r for _, r in null], 95)), 3),
        "p_value": round(p, 6),  # compared with a limit later: not rounded across it
        "display_latency_ms": int(offset),
        "steps_explained": round(stepped, 3),
        "changes_seen": int(changes),
        "changes_with_jump": int(jumped),
        "swaps": int(exact["swaps"]),
    }


def symbol_index(slots):
    """QR text -> (slot position, 0 upper / 1 lower). A revision 2 slot has
    one text and names the symbol that shows it."""
    out = {}
    for k, s in enumerate(slots):
        out[s["qr"]] = (k, int(s.get("symbol", 0)))
        if s.get("qr2"):
            out[s["qr2"]] = (k, 1)
    return out


def display_latency(walls, starts, ends, allowed):
    """The one constant lateness of the picture against the schedule that puts
    the most decodes inside their own slot's time; among equals the one that leaves
    the fewest further outside it than `allowed`, then the nearest to zero."""
    grid = np.arange(-QR_LATENCY_SEARCH_MS, QR_LATENCY_SEARCH_MS + 0.1, 2.0)
    # decode i fits every latency in (wall - end, wall - start]
    first = np.searchsorted(grid, walls - ends, side="right")
    last = np.searchsorted(grid, walls - starts, side="right")
    counts = np.cumsum(np.bincount(first, minlength=len(grid) + 1) - np.bincount(last, minlength=len(grid) + 1))[:-1]
    best = grid[counts == counts.max()]
    late = [int((np.maximum(starts - (walls - d), walls - d - ends) > allowed).sum()) for d in best]
    return float(min(zip(late, np.abs(best), best))[2])


def steady(slots):
    """Does the upper code change with every slot while the lower one stays? Then only the slots that change the lower one have a second text."""
    return any("symbol" in s and s.get("qr2") for s in slots)


def held_until(slots):
    """When the code each slot put on the lower symbol left the screen, NaN for a slot that put none there; of steady() slots."""
    k = np.array([i for i, s in enumerate(slots) if s.get("qr2")])
    starts, out = np.array([s["t_ms"] for s in slots], dtype=float), np.full(len(slots), np.nan)
    out[k[:-1]] = starts[k[1:]]
    out[k[-1]] = max(starts[-1] + films.interval(starts, 500.0), starts[k[-1]] + films.interval(starts[k], 200.0))
    return out


def shown_until(slots):
    """When each slot's code left the screen, the upper one where it has two and the lower stays. A text that takes turns stays up while the other symbol takes the next slot's, however late that comes; the last ones go after slots of the usual length."""
    starts = np.array([s["t_ms"] for s in slots], dtype=float)
    if not len(starts):
        return starts
    hold = 2 if any("symbol" in s for s in slots) and not steady(slots) else 1
    after = starts[-1] + films.interval(starts, 500.0) * np.arange(1, hold + 1)
    return np.append(starts, after)[hold:]


def drawn_spans(capture):
    """[(from, to)] in recorder ms when the phone says its codes were on the screen, or None where usable() left no such history. Unsigned, so it can only leave things open."""
    extra = (capture or {}).get("extra") or {}
    zero, spans = extra.get("first_video_wall_ms"), extra.get("qr_drawn_spans")
    if zero is None or spans is None:
        return None
    out = []
    for a, b in sorted((zero + 1000.0 * q["from_pts_s"], zero + 1000.0 * q["to_pts_s"]) for q in spans):
        if out and a - out[-1][1] <= 50.0:  # the same codes, drawn on under another heading
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def while_drawn(wall, drawn):
    """Can a picture taken then show a code, by what the phone says it drew?"""
    return drawn is None or any(a - QR_DRAWN_SLACK_MS <= wall <= b + QR_DRAWN_SLACK_MS for a, b in drawn)


def drawn_by_app(drawn, begin, end):
    """Can the app have drawn its codes so in a film from `begin` to `end`? Only the film's own end cuts a stretch short."""
    lasted = [(b - a) >= (QR_DRAWN_LEAST_MS if n else QR_DRAWN_FIRST_MS) or b >= end - QR_DRAWN_FIRST_MS for n, (a, b) in enumerate(drawn)]
    away = [c - b >= QR_AWAY_LEAST_MS for (_, b), (c, _) in zip(drawn, drawn[1:])]
    return bool(drawn) and drawn[0][0] <= begin + QR_AWAY_LEAST_MS and drawn[-1][0] < end and all(lasted) and all(away)


def pace_at(walls, at, otherwise):
    """The camera's own interval, in ms, around each of these times: the shorter of those just before and just after, in the same unbroken piece"""
    walls = np.asarray(walls, dtype=float)
    steps, piece, out = np.diff(walls), films.pieces(walls / 1000), []
    for t in at:
        i = int(np.searchsorted(walls, t))
        i = i - 1 if i == len(walls) or i and t - walls[i - 1] < walls[i] - t else i
        first, last = np.searchsorted(piece, piece[i]), np.searchsorted(piece, piece[i], side="right") - 1
        sides = [q[q > 0] for q in (steps[max(first, i - PACE_PICTURES):i], steps[i:min(last, i + PACE_PICTURES)])]
        out.append(min((float(np.median(q)) for q in sides if len(q)), default=otherwise))
    return np.array(out)


def qr_evidence(decodes, slots, session, frame_ms=1000.0 / 30.0, windows=None, walls=None, drawn=None):
    """qr_look() with the drawing history the phone tells and without it. The history is unsigned: what either look finds against the recording
    stands, and codes not read are excused by it only if the app can have drawn them so and it has room for every code read on time.
    `windows` are those seen without a history."""
    whole = qr_look(decodes, slots, session, frame_ms, windows, walls)
    whole.update(drawing_history_fits=None, timing_ok_without_history=None)
    if drawn is None:
        return whole
    out = qr_look(decodes, slots, session, frame_ms, windows, walls, drawn)
    starts, ends = np.array([s["t_ms"] for s in slots], dtype=float), shown_until(slots)
    if steady(slots):
        ends = np.fmax(ends, held_until(slots))
    place = {int(s.get("index", k)): k for k, s in enumerate(slots)}
    begin, end = (starts[0], ends[-1]) if walls is None or not len(walls) else (walls[0], walls[-1])
    fits = drawn_by_app(drawn, begin, end) and all(any(starts[k] < d and ends[k] > c for c, d in drawn) for k in {place[n] for _, n, ok in whole["judged"] if ok})
    if not fits:
        out.update({k: whole[k] for k in ("slots_owed", "coverage", "coverage_required", "coverage_ok")})
        out["coverage_ok"] = out["coverage_ok"] and not out["read_while_not_drawn"]
    out.update(drawing_history_fits=bool(fits), timing_ok_without_history=whole["timing_ok"], timing_ok=out["timing_ok"] and whole["timing_ok"])
    return out


def qr_look(decodes, slots, session, frame_ms, windows, walls, drawn=None):
    """A slot is read when either of its two symbols decodes while it was on
    screen. Slots may be shorter than a frame, so a decode is timed against one
    display latency fitted to the whole recording, not against the slot it lands in.
    `windows` are the (from, to) times the screen was in view: only slots shown
    wholly inside one are owed; None owes them all. `walls` are the times of all
    pictures, `drawn` drawn_spans(). A code read while none was drawn can speak
    against the recording, by being late or nobody's, and never for it."""
    by_text = symbol_index(slots)
    starts, ends = np.array([s["t_ms"] for s in slots], dtype=float), shown_until(slots)
    # a code redrawn at every refresh is half another in many pictures: only those that stay are owed
    stays = held_until(slots) if steady(slots) else np.full(len(slots), np.nan)
    step, hold = films.interval(starts, 500.0), 2 if any("symbol" in s for s in slots) else 1
    pace = lambda at: np.full(len(at), frame_ms) if walls is None else pace_at(walls, at, frame_ms)
    judged, hits = [], []
    for wall, text in decodes:
        if not is_alethes_qr(text, session):
            continue
        if text in by_text:
            hits.append((len(judged), wall, *by_text[text]))
        judged.append([float(wall), -1, False])
    ours, wrong = len(judged), len(judged) - len(hits)
    seen, mistimed, latency, errors, used = {}, 0, None, np.zeros(0), 0.0
    counted = np.array([while_drawn(wall, drawn) for wall, _, _ in judged], dtype=bool)
    may_be_late = QR_MAX_MISTIMED * max(1, int(counted.sum()))
    if hits:
        read = np.array([h[1] for h in hits], dtype=float)
        k, below = np.array([h[2] for h in hits]), np.array([h[3] == 1 for h in hits])
        gone = np.where(below & np.isfinite(stays[k]), stays[k], ends[k])
        fits = counted[[h[0] for h in hits]]
        allowed = pace(read) + QR_TIME_TOLERANCE_MS
        latency = display_latency(read[fits], starts[k[fits]], gone[fits], allowed[fits]) if fits.any() else None
        off = lambda delay: np.maximum(0.0, np.maximum(starts[k] - (read - delay), read - delay - gone))
        far = lambda delay: int((off(delay) > allowed).sum())
        # the allowed delay that explains the most of them: it has to be one for all
        kindest = float(min(np.arange(QR_LATENCY_RANGE_MS[0], QR_LATENCY_RANGE_MS[1] + 0.1, 2.0), key=lambda d: (far(d), abs(d))))
        if latency is not None and QR_LATENCY_RANGE_MS[0] <= latency <= QR_LATENCY_RANGE_MS[1] and far(latency) > may_be_late >= far(kindest):
            latency = kindest  # the best fit is a guess, and one that explains the codes is no worse than one that accuses them
        used = kindest if latency is None else float(np.clip(latency, *QR_LATENCY_RANGE_MS))
        errors = off(used)
        late = (errors > allowed).tolist()
        mistimed = sum(late)
        for (n, _, slot, which), bad in zip(hits, late):
            judged[n][1:] = [int(slots[slot].get("index", slot)), not bad]
            if counted[n] and not bad:
                seen.setdefault(slot, set()).add(which)
    both = sum(1 for v in seen.values() if len(v) == 2)
    # owed: on screen, in view, for three frames or its whole time if that is shorter
    if np.isfinite(stays).any():
        ends, hold = np.where(np.isfinite(stays), stays, ends), float(np.nanmedian(stays - starts)) / step
    own = pace(starts + used)
    owed = np.zeros(len(slots), dtype=bool)
    for a, b in [(-np.inf, np.inf)] if windows is None else windows:
        for c, d in [(-np.inf, np.inf)] if drawn is None else drawn:
            inside = np.minimum(np.minimum(ends, d) + used, b + own) - np.maximum(np.maximum(starts, c) + used, a - own)
            owed |= inside >= np.minimum(ends - starts, 3 * own)
    if np.isfinite(stays).any():
        owed &= np.isfinite(stays)
    frames_per_code = hold * step / max(frame_ms, 1e-3)
    # the measured frame interval is never exactly a third of 100 ms
    need = lambda frames: np.where(np.asarray(frames) > QR_FAST_FRAMES_PER_CODE + 0.1, QR_MIN_COVERAGE, QR_MIN_COVERAGE_FAST)
    # each code by the chances the camera had to read it there
    required = need((ends - starts) / np.maximum(own, 1e-3))[owed]
    got = sum(1 for k in np.flatnonzero(owed) if (1 in seen.get(k, ()) if np.isfinite(stays[k]) else k in seen))
    plausible = latency is None or QR_LATENCY_RANGE_MS[0] <= latency <= QR_LATENCY_RANGE_MS[1]
    return {
        "slots_total": len(slots),
        "slots_seen": len(seen),
        "slots_both_symbols": both,
        "slots_one_symbol": len(seen) - both,
        "slots_no_symbol": len(slots) - len(seen),
        "slots_owed": int(owed.sum()),
        "coverage": round(got / max(1, int(owed.sum())), 3),
        "coverage_required": round(float(required.mean() if len(required) else need(frames_per_code)), 3),
        "coverage_ok": bool(len(required) and got >= required.sum() - 1e-9),
        "slot_ms": round(step, 1),
        "shown_ms": round(hold * step, 1),
        "frames_per_code": round(frames_per_code, 2),
        "decodes": ours,
        "decodes_while_drawn": int(counted.sum()),
        "wrong": wrong,
        "mistimed": mistimed,
        "read_while_not_drawn": int((~counted).sum()),
        "max_time_error_ms": int(errors.max()) if len(errors) else None,
        "latency_ms": latency,
        "delay_used_ms": used,
        "latency_allowed_ms": list(QR_LATENCY_RANGE_MS),
        "latency_plausible": bool(plausible),
        "timing_ok": bool(plausible and mistimed <= may_be_late),
        "judged": judged,
    }


class Flow:
    """Frame-to-frame similarity transform of the whole picture: when, its turning, its shift right and down, all a second, and what a turn of the
    camera about each of its axes adds to that turning where the picture was followed (`turning`)."""

    def __init__(self, capture=None):
        self.capture = capture
        self.prev = None
        self.prev_t = None
        self.size = None
        self.pace = films.Pace()
        self.rows = []
        self.shut = None

    def leave_out(self, quad):
        """The phone's own screen in the picture pushed last, by its corners there: a reflection of what turns the camera stays upright as it rolls, and
        tells nothing of the room. None where it is not seen; then the place it had stands for a few pictures more."""
        if quad is None:
            self.shut = self.shut and self.shut[1] > 0 and (self.shut[0], self.shut[1] - 1) or None
            return
        middle = np.asarray(quad, float).mean(axis=0)
        self.shut = (middle + 1.3 * (np.asarray(quad, float) - middle), TRACK_MAX_FRAMES)  # with its rim

    def push(self, wall, frame):
        """True where nothing before this picture can be compared with it: the camera had stopped, or its size changed"""
        h, w = frame.shape[:2]
        anew = self.pace.broke(wall / 1000.0) or self.size != (h, w)
        self.size = (h, w)
        if anew:
            self.prev = self.shut = None
        scale = 360.0 / max(h, w)
        g = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        if self.prev is not None and wall > self.prev_t:
            open_ = None
            if self.shut:
                open_ = np.full(self.prev.shape, 255, np.uint8)
                cv2.fillConvexPoly(open_, np.round(cv2.convexHull((self.shut[0] * scale).astype(np.float32))).astype(np.int32), 0)
            pts = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 6, mask=open_)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, pts, None)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    m, held = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC)
                    if m is not None:
                        dt = (wall - self.prev_t) / 1000.0
                        c = np.array([g.shape[1] / 2.0, g.shape[0] / 2.0, 1.0])
                        shift = m @ c - c[:2]
                        self.rows.append((
                            (wall + self.prev_t) / 2000.0,
                            math.atan2(m[1, 0], m[0, 0]) / dt,
                            shift[0] / dt,
                            shift[1] / dt,
                            *turning(pts[ok][held.ravel() > 0].reshape(-1, 2), rigid.intrinsics(self.capture, g.shape[1], g.shape[0])[0]),
                        ))
        self.prev, self.prev_t = g, wall
        return anew


def turning(at, k):
    """How much a picture followed at these places turns in itself for a turn of the camera about its x, y and z. About z it is all of it; a pan turns
    the picture too where it is followed away from the middle, and can hide a roll there."""
    x, y = (at[:, 0] - k[0, 2]) / k[0, 0], (at[:, 1] - k[1, 2]) / k[1, 1]
    p, q = x - x.mean(), y - y.mean()
    size = max(float((p * p + q * q).sum()), 1e-12)
    return [float((p * b - q * a).sum()) / size for a, b in ((x * y, 1 + y * y), (-(1 + x * x), -x * y), (y, -x))]


def read_imu(bundle_dir, manifest):
    rows = []
    for _, path in part_files(bundle_dir, manifest, 3):
        data = open(path, "rb").read()
        if data[:4] != b"IMU1":
            continue
        body = data[4:]
        n = len(body) // IMU_RECORD.size
        rows.extend(IMU_RECORD.unpack_from(body, i * IMU_RECORD.size) for i in range(n))
    rows = np.array(rows, float).reshape(-1, 14)
    return orderly(rows)


def orderly(imu):
    """The readings that have a rate and a time among their neighbours' times, each later than the one before: one false time costs one reading"""
    imu = imu[np.isfinite(imu[:, :4]).all(axis=1)]
    if len(imu) < 3:
        return imu
    t = imu[:, 0]
    around = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(t, 5, mode="reflect") if len(t) > 5 else np.pad(t, 5, mode="edge"), 11), axis=1)
    imu = imu[np.abs(t - around) <= 1.0]
    # the most readings that follow one another in time
    ends, last, before = [], [], np.full(len(imu), -1)
    for k, t in enumerate(imu[:, 0].tolist()):
        n = bisect.bisect_left(ends, t)
        before[k] = last[n - 1] if n else -1
        ends[n:n + 1], last[n:n + 1] = [t], [k]
    kept, k = [], last[-1] if last else -1
    while k >= 0:
        kept.append(k)
        k = before[k]
    return imu[kept[::-1]]


def signed_origin(bundle_dir, manifest):
    """(when the file's time began, how far a clock may be from it), both in ms, by the signed start of each stretch of motion and the first reading in it;
    None without any. A stretch signed by itself starts at its first reading, to the millisecond; one signed with film starts at the film's picture."""
    alone, beside = [], []
    for commit, path in part_files(bundle_dir, manifest, 3) if manifest.get("commits") else ():
        with open(path, "rb") as f:
            data = f.read(4 + IMU_RECORD.size)
        if data[:4] == b"IMU1" and len(data) == 4 + IMU_RECORD.size and math.isfinite(t := IMU_RECORD.unpack_from(data, 4)[0]):
            (alone if all(p["kind"] == 3 for p in commit["parts"]) else beside).append(commit["t_start_ms"] - 1000 * t)
    if len(alone) >= 3:
        return float(np.median(alone)) + 0.5, CLOCK_AGREES_ALONE_MS
    return (float(np.median(alone + beside)), CLOCK_AGREES_MS) if alone or beside else None


def clocked(capture, origin=None, earliest=None):
    """The phone's description with a clock that can be the recording's. What the phone tells of it is signed by nobody: where the signed records
    (`origin`, from signed_origin) say otherwise, theirs is taken. Without them it still cannot begin after the earliest picture."""
    told = (capture or {}).get("pts_to_wall_ms")
    if origin is not None:
        at, allowed = origin
        return capture if told is not None and abs(told - at) <= allowed else {**(capture or {}), "pts_to_wall_ms": at, "clock_corrected": told is not None}
    if told is not None and earliest is not None and told > earliest + CLOCK_AGREES_MS:
        return {**capture, "pts_to_wall_ms": earliest, "clock_corrected": True}
    return capture


def motion_evidence(flow_rows, imu, capture=None, first_frame_ms=None):
    """How the picture moved against the gyroscope, both on the recorder's clock: tracking may begin late, and that is no delay"""
    few = "the picture was followed in too few frames" if len(flow_rows) < 30 else "too few readings of the motion sensor" if len(imu) < 100 else None
    if few:
        return {"status": "insufficient", "reason": few, "frames": len(flow_rows), "imu_samples": int(len(imu))}
    f = np.array(flow_rows)
    ft, zero, _ = rigid._frame_clock(1000 * f[:, 0], imu, capture, 1000 * f[0, 0] if first_frame_ms is None else first_frame_ms)
    it = imu[:, 0] - zero
    beside = (it > ft[0] - 60) & (it < ft[-1] + 60)
    if beside.sum() < 100:
        return {"status": "insufficient", "reason": "the motion sensor was not read while the picture was followed", "frames": len(flow_rows), "imu_samples": int(len(imu))}
    imu, it = imu[beside], it[beside]
    gyro = imu[:, 1:4]
    turns = (f[:, 4:7] if f.shape[1] >= 7 else np.tile([0.0, 0.0, -1.0], (len(f), 1))) @ rigid.B  # from the phone's own axes to the picture's turning
    # only what the phone was measured to do while the picture was followed can be compared with it
    known = films.sample(ft, it, gyro)
    both = np.isfinite(known).all(axis=1)
    known = known[both]
    if len(known) < 30:
        return {"status": "insufficient", "reason": "the motion sensor was not read while the picture was followed", "frames": len(flow_rows), "imu_samples": int(len(imu))}
    rms = float(np.sqrt((known ** 2).sum(axis=1).mean()))
    if rms < 0.05:
        return {"status": "insufficient", "reason": "phone barely moved", "gyro_rms": round(rms, 4)}

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        d = math.sqrt(float((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / d) if d > 0 else 0.0

    pairs = {"roll": (2, 1), "pan": (1, 2), "tilt": (0, 3)}
    # both streams are stamped from the same clock, so only a small lag is believable
    lags = np.arange(-0.15, 0.1501, 1.0 / 120.0)
    step = films.interval(it, 0.01)
    n = int(round((it[-1] - it[0]) / step)) + 1

    def own_roll(g, turns):
        """What the phone's roll adds to the picture's turning that its pan and tilt cannot: they turn it too, by an amount that also hangs on how far
        away things are, and may go along with the roll"""
        z = g[:, 2] * turns[:, 2]
        others = np.c_[g[:, :2], (g[:, :2] * turns[:, :2]).sum(axis=1)]
        others = others - others.mean(axis=0)
        z = z - z.mean()
        return z - others @ np.linalg.lstsq(others, z, rcond=1e-6)[0]

    def best_fit(slid=0.0, need=30):
        """The lag that fits best, with the gyro's whole trace `slid` seconds later and its end brought round to the start; and the share of the
        phone's own roll that is in the picture, at the lag where that fits best; and the most that all three axes together tell of any one direction"""
        best, turned, told = None, (-2.0, 0.0), 0.0
        for lag in lags:
            t = ft + lag
            if slid:
                t = np.where((t >= it[0]) & (t <= it[-1]), it[0] + (t - it[0] - slid) % (n * step), np.nan)
            g = films.sample(t, it, gyro)
            ok = np.isfinite(g).all(axis=1)
            if ok.sum() < need:
                continue
            rs = {name: corr(g[ok, gi], f[ok, c]) for name, (gi, c) in pairs.items()}
            score = max(MOTION_SIGN[name] * r for name, r in rs.items())
            if best is None or score > best[0]:
                best = (score, lag, rs, int(ok.sum()))
            a, b = own_roll(g[ok], turns[ok]), f[ok, 1] - f[ok, 1].mean()
            fits = corr(a, b)
            if fits > turned[0]:
                turned = fits, float((a * b).sum() / max((a * a).sum(), 1e-12))
            x, y = g[ok] - g[ok].mean(axis=0), f[ok, 1:4] - f[ok, 1:4].mean(axis=0)
            xy = x.T @ y
            told = max(told, float(((xy * (np.linalg.pinv(x.T @ x, rcond=1e-6, hermitian=True) @ xy)).sum(axis=0) / np.maximum((y * y).sum(axis=0), 1e-12)).max()))
        return best and (*best, turned[1], told)

    best = best_fit()
    if best is None:
        return {"status": "insufficient", "reason": "streams do not overlap"}
    score, lag, rs, used, share, told = best
    # null: the same gyro trace slid out of alignment by more than the lag search can undo
    rng = np.random.default_rng(len(imu))
    second = int(round(1.0 / step))
    null, shares, others = [], [], []
    if n > 6 * second:
        # a few readings match by luck more easily than many
        null = [best_fit(step * int(rng.integers(2 * second, n - 2 * second)), max(30, used // 2)) for _ in range(40)]
        null = [q for q in null if q is not None]
        null, shares, others = [q[0] for q in null], [q[4] for q in null], [q[5] for q in null]
    p = (1 + sum(1 for v in null if v >= score)) / (len(null) + 1) if len(null) >= MOTION_MIN_DISPLACED else None
    # fast shaking the wrong way round fits again half a swing later
    at = films.sample(ft, it, gyro)[both]
    against = max(-MOTION_SIGN[name] * corr(at[:, gi], f[both, c]) for name, (gi, c) in pairs.items() if MOTION_SIGN[name] * rs[name] > score - 1e-9)
    rolled = float(own_roll(known, turns[both]).std())
    by_chance = float(np.percentile(np.abs(shares), 95)) if len(shares) >= MOTION_MIN_DISPLACED else None
    # a picture that follows the phone in any direction, or by any mixture of its turns, better than by luck is its own, whatever became of the roll:
    # moving sideways before something slanted turns the picture too
    follows = p is None or p < 0.05 or (1 + sum(1 for v in others if v >= told)) / (len(others) + 1) < 0.05
    unrelated = by_chance is not None and not follows and rolled >= MOTION_MIN_ROLL and by_chance < MOTION_ROLL_KNOWN and share < MOTION_UNRELATED_ROLL
    return {
        "status": "ok",
        "frames": len(flow_rows),
        "frames_compared": used,
        "imu_samples": int(len(imu)),
        "gyro_rms": round(rms, 4),
        "lag_s": round(float(lag), 3),
        "correlation": {k: round(v, 3) for k, v in rs.items()},
        "best": round(score, 3),
        "null_p95": round(float(np.percentile(null, 95)), 3) if null else None,
        "p_value": round(p, 6) if p is not None else None,
        "roll_rms": round(rolled, 4),
        "roll_share": round(share, 3),
        "roll_share_by_chance": round(by_chance, 3) if by_chance is not None else None,
        "pass": bool(score >= 0.5 and p is not None and p < 0.05 and not unrelated and against < MOTION_REVERSED),
        "unrelated": bool(unrelated),
    }


def seen_mirrored(symbols):
    """Are the two codes, the upper one above the lower, seen as in a mirror? From their corners alone, so nothing the phone says of its layout can hide it. None where that is not told."""
    quads = {which: np.asarray(quad, float) for which, quad in symbols if which is not None}
    if len(quads) < 2:
        return None
    down = quads[1].mean(axis=0) - quads[0].mean(axis=0)
    turns = []
    for q in quads.values():
        right, below = q[1] - q[0], q[3] - q[0]
        # a mirrored code may be reported with these two exchanged
        if right @ down / max(np.linalg.norm(right), 1e-9) > below @ down / max(np.linalg.norm(below), 1e-9):
            right, below = below, right
        turns.append(right[0] * below[1] - right[1] * below[0] if below @ down > 0 else 0.0)
    return bool(turns[0] < 0) if turns[0] * turns[1] > 0 else None


def fits_its_codes(layout, capture):
    """Can a screen of the size told hold codes of the size told? They fill most of its width, one above the other"""
    screen = (capture or {}).get("screen") or {}
    w, h = float(screen.get("width_mm") or 0), float(screen.get("height_mm") or 0)
    return not layout.metric or not w or not h or w * h <= 5 * float(layout.sides.min()) ** 2


def screen_corners(h, layout, capture):
    """Where the corners of the screen are in the picture; `h` maps layout coordinates to it."""
    screen = (capture or {}).get("screen") or {}
    hw = float(screen.get("width_mm") or 0) / 2 if layout.metric else 0.5 * layout.width
    hh = float(screen.get("height_mm") or 0) / 2 if layout.metric else 0
    hw = hw or float(np.abs(layout.centres[:, 0]).max() + layout.sides.max() / 2)
    hh = hh or float(np.abs(layout.centres[:, 1]).max() + layout.sides.max() / 2)
    return rigid.apply_h(h, [(-hw, hh), (hw, hh), (hw, -hh), (-hw, -hh)])


def screen_in_view(h, layout, capture, shape):
    """Is the whole screen inside the picture?"""
    c = screen_corners(h, layout, capture)
    return bool(c[:, 0].min() >= 0 and c[:, 1].min() >= 0 and c[:, 0].max() <= shape[1] - 1 and c[:, 1].max() <= shape[0] - 1)


def observe(bundle_dir, manifest, report, work_dir, capture=None):
    """One pass over the video: what each frame shows, with no judgement."""
    slots = sorted(report["slots"], key=lambda s: s["index"])
    session, capture = report["session"], usable(capture)[0]
    layout = rigid.Layout(capture)
    which_symbol = {text: which for text, (_, which) in symbol_index(slots).items()}
    two_colours = any("rgb2" in s for s in slots)
    squares = newest.points(layout) if layout.metric else None
    flow = Flow(capture)
    frames = []
    # the last frame in which the screen was placed, and the frames since that still wait for it
    last, waiting = None, []
    tracking = {"followed": 0}

    def follow(*args):
        got = follow_screen(*args)
        if isinstance(got, tuple):
            tracking[got[0]] = tracking.get(got[0], 0) + 1
            tracking.setdefault(got[0] + ": counts", []).append(got[1])
            return None
        tracking["followed"] += 1
        return got

    def codes_from(rec, frame, loc):
        rec["squares"] = newest.sample(frame, loc["h"], squares)
        for w in (0, 1):
            got = code_colour(frame, rigid.apply_h(loc["h"], layout.qr_corners(w)))
            if got is not None:
                rec["codes"].append((w, got[0], got[1]))

    for wall, frame in iter_frames(bundle_dir, manifest, work_dir):
        if flow.push(wall, frame):
            last, waiting = None, []
        rec = {"wall": wall, "shape": frame.shape[:2], "texts": [], "ours": 0, "loc": None, "full_view": False,
               "screen": None, "lower": None, "spill": None, "codes": []}
        ours = []
        for text, quad in read_qr(frame):
            rec["texts"].append(text)
            if is_alethes_qr(text, session):
                ours.append((which_symbol.get(text), quad))
        rec["tint"], rec["face"] = face_colour(frame)
        rec["centre"] = centre_colour(frame)
        rec["mirrored"] = seen_mirrored(ours)
        if ours:
            rec["ours"] = len(ours)
            loc = rigid.locate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), ours, layout)
            rec["loc"] = loc
            h = loc["h"] if loc["located"] else rigid.fallback_h(ours, layout)
            if loc["located"] and squares is not None:
                rec["squares"] = newest.sample(frame, h, squares)
            rec["full_view"] = loc["located"] and screen_in_view(h, layout, capture, frame.shape)
            if two_colours:
                if loc["located"]:
                    rec["screen"], rec["lower"] = half_colour(frame, h, layout, 0), half_colour(frame, h, layout, 1)
            else:
                # unsure which symbol this is: the strip beside it is palette colour either way
                rec["screen"] = screen_colour(frame, h, layout, None if loc["located"] else layout.colour_patches[:1])
            rec["spill"] = rec["tint"] if rec["face"] else spill_colour(frame, h, layout)
            for which, quad in ours:
                got = code_colour(frame, quad)
                if got is not None:
                    rec["codes"].append((which, got[0], got[1]))
        if layout.metric:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if rec["loc"] is not None and rec["loc"]["located"]:
                # back through the frames just before, which the decoder could not read
                at = (gray, rec["loc"]["h"], rec["loc"]["mirrored"])
                for old, old_frame, old_gray in reversed(waiting):
                    loc = follow(at[0], old_gray, at[1], at[2], layout)
                    if loc is None:
                        break
                    if old["loc"] is None or not old["loc"]["located"]:
                        old["loc"] = loc
                        codes_from(old, old_frame, loc)
                    at = (old_gray, loc["h"], loc["mirrored"])
                last, waiting = (gray, rec["loc"]["h"], rec["loc"]["mirrored"], 0), []
            else:
                loc = follow(last[0], gray, last[1], last[2], layout) if last is not None and last[3] < TRACK_MAX_FRAMES else None
                if loc is not None:
                    rec["loc"] = loc
                    codes_from(rec, frame, loc)
                    last = (gray, loc["h"], loc["mirrored"], last[3] + 1)
                else:
                    last = None
                    # whole frames are kept for these, so not many
                    waiting = (waiting + [(rec, frame, gray)])[-12:]
        frames.append(rec)
        if ours or rec["loc"] is not None and rec["loc"]["located"]:
            h = rec["loc"]["h"] if rec["loc"]["located"] else rigid.fallback_h(ours, layout)
            flow.leave_out(None if h is None or not fits_its_codes(layout, capture) else screen_corners(h, layout, capture))
        else:
            flow.leave_out(None)
    # a second camera on the back sees what the LED lights
    back = [(wall, cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA).reshape(-1, 3).mean(axis=0)[::-1], led_spot(frame))
            for wall, frame in iter_frames(bundle_dir, manifest, work_dir, 2, 4, "video2.mp4")]
    return {"frames": frames, "flow": flow.rows, "back": back, "tracking": tracking, "origin": signed_origin(bundle_dir, manifest)}


def back_intrinsics(capture):
    """(K, width, height) of the back camera as capture.json gives them, or None."""
    for cam in (capture or {}).get("cameras") or []:
        k = cam.get("intrinsics") or {}
        if cam.get("position") == "back" and all(v in k for v in ("fx", "fy", "cx", "cy")) and cam.get("width") and cam.get("height"):
            return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]), float(cam["width"]), float(cam["height"])
    return None


def tracked_spot(back):
    """[(wall, x, y, area)] of the one spot followed from frame to frame."""
    out, last, pace = [], None, films.Pace()
    for b in back:
        spot = b[2]
        if pace.broke(b[0] / 1000):
            last = None
        if spot and (last is None or b[0] - last[0] > SPOT_VIEW_MS or np.hypot(spot["x"] - last[1], spot["y"] - last[2]) <= SPOT_TRACK_STEP):
            out.append((b[0], spot["x"], spot["y"], spot["area"]))
            last = (b[0], spot["x"], spot["y"])
    return out


def split_stretches(frames):
    """Labels every frame by what the camera faced: 'reflected' between frames
    that read the session's QR, 'undecided' while the phone turns to or from
    the mirror, 'direct' otherwise. Returns (labels, expected-QR windows)."""
    walls = np.array([f["wall"] for f in frames])
    labels = np.array(["direct"] * len(frames), dtype=object)
    seen = [i for i, f in enumerate(frames) if f["ours"]]
    if len(seen) < MIN_QR_FRAMES:
        return labels, []
    groups, piece = [[seen[0]]], films.pieces(walls / 1000)
    for i in seen[1:]:
        if walls[i] - walls[groups[-1][-1]] <= REFLECTED_GAP_MS and piece[i] == piece[groups[-1][-1]]:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups:
        near = (walls >= walls[g[0]] - STRETCH_MARGIN_MS) & (walls <= walls[g[-1]] + STRETCH_MARGIN_MS)
        labels[near & (labels != "reflected")] = "undecided"
        labels[g[0]:g[-1] + 1] = "reflected"
    # coverage is owed only where the whole screen was in the picture
    windows = []
    # known to be cut off, unlike a frame that was merely not read
    cut = [f["loc"] is not None and f["loc"].get("located") and not f["loc"].get("tracked") and not f["full_view"] for f in frames]
    for g in groups:
        # without a located layout (older app, no capture.json) a decode is all there is to go by
        full = [i for i in g if frames[i]["full_view"]] or ([] if any(frames[i]["loc"]["located"] for i in g) else g)
        run = []
        for i in full:
            if run and (walls[i] - walls[run[-1]] > REFLECTED_GAP_MS or any(cut[run[-1] + 1:i])):
                windows.append((walls[run[0]], walls[run[-1]]))
                run = []
            run.append(i)
        if run:
            windows.append((walls[run[0]], walls[run[-1]]))
    return labels, windows


def stretch_list(frames, labels):
    """Unbroken stretches of one situation. Their ends are the frames' own times: a frame at one belongs to it, so they are not rounded."""
    out = []
    t = np.array([(f["wall"] - frames[0]["wall"]) / 1000.0 for f in frames])
    broken = set(films.breaks(t).tolist())
    for i, lab in enumerate(labels):
        if out and out[-1]["situation"] == lab and i not in broken:
            out[-1]["frames"] += 1
            out[-1]["to_s"] = float(t[i])
        else:
            out.append({"situation": lab, "from_s": float(t[i]), "to_s": float(t[i]), "frames": 1})
    return out


def time_of_frames(walls):
    """How long each picture stands for: until the next one, or the usual time before an interruption and at the end"""
    usual = films.interval(walls, 1000.0 / 30.0)
    out = np.append(np.maximum(np.diff(walls), 0.0), usual)
    out[films.breaks(walls / 1000) - 1] = usual
    return out


def colour_verdict(ev):
    """True: follows the committed schedule. False: changes in step with the
    slots but to other colours. None: not checked (nothing to see is not a contradiction)."""
    if ev.get("status") != "ok":
        return None
    if "verdict" in ev:  # made before the numbers were rounded
        return ev["verdict"]
    if ev["p_value"] < 0.01 and ev["accuracy"] >= 3 * ev["chance"]:
        return True
    in_step = ev["changes_seen"] >= TINT_MIN_CHANGES and ev["changes_with_jump"] >= TINT_JUMP_SHARE * ev["changes_seen"]
    unrelated = ev["runs_used"] >= TINT_MIN_RUNS and ev["p_value"] >= TINT_UNRELATED_P
    if in_step and unrelated and ev.get("swaps", ev["changes_seen"]) >= max(3, TINT_SWAPS * ev["changes_seen"]) and ev["steps_explained"] >= TINT_STEP_MIN and ev["r2"] < TINT_OTHER_SCHEDULE * ev["steps_explained"]:
        return False
    return None


def evaluate(obs, imu, report, capture=None):
    """Judges what observe() saw. The declared mode is only a hint: each
    stretch of the recording is checked as what it shows. Only a contradiction
    fails a check; what could not be seen is reported as not checked."""
    frames = obs["frames"]
    if not frames:
        return {"status": "no_video", "pass": None}
    capture, broken = usable(capture)
    capture = clocked(capture, obs.get("origin"), min(q[0] for q in [(frames[0]["wall"],), *obs.get("back", [])[:1]]))
    imu = orderly(np.asarray(imu, float).reshape(-1, 14))
    slots = sorted(report["slots"], key=lambda s: s["index"])
    session, mode = report["session"], report["mode"]
    rng = np.random.default_rng(int(session[:8], 16))
    two_colours = any("rgb2" in s for s in slots)
    lit_by = ("rgb", "rgb2") if two_colours else ("rgb",)
    walls = np.array([f["wall"] for f in frames])
    frame_ms = films.interval(walls, 1000.0 / 30.0)
    # a light that was off can neither confirm nor contradict anything
    lights = 7 if report.get("emitters") is None else report["emitters"]
    coloured, coded = bool(lights & SCREEN_COLOUR), bool(lights & CODES)
    drawn = drawn_spans(capture) if coded else None
    every, qr_frames = frames, sum(1 for f in frames if f["ours"])
    decodes = [(f["wall"], t) for f in frames for t in f["texts"]]
    counted = sum(1 for f in frames if f["ours"] and while_drawn(f["wall"], drawn))
    labels, windows = split_stretches(frames)
    if counted < qr_frames:
        # codes seen when the phone says it drew none: whose screen that is stays open, so nothing seen of it speaks for the recording
        frames = [{**f, "ours": 0, "full_view": False, "loc": None, "screen": None, "lower": None, "spill": None, "codes": [], "squares": None} for f in frames]
        labels[labels != "direct"] = "undecided"
    lasted = time_of_frames(walls)
    share = {k: round(float(lasted[labels == k].sum() / lasted.sum()), 3) for k in ("reflected", "direct", "undecided")}
    reflected = bool((labels == "reflected").any())
    mirror = reflected and coded  # what is seen of the screen in a mirror is found by its codes
    out = {
        "status": "ok",
        "frames": len(frames),
        "mode": mode,
        "emitters": lights,
        "situation": "reflected" if reflected and not (labels == "direct").any() else "mixed" if reflected else "direct",
        "frames_with_qr": qr_frames,
        "situation_basis": f"the session's QR decoded in {qr_frames} of {len(frames)} frames{f', {counted} of them while it was drawn' if counted < qr_frames else ''}; {MIN_QR_FRAMES} make a stretch reflected",
        "time_share": share,
        "stretches": stretch_list(frames, labels),
        "frames_at_ms": [int(round(w)) for w in walls],
    }
    if broken:
        out["capture_unusable"] = broken
    if (capture or {}).get("clock_corrected"):
        out["clock_corrected"] = True  # the phone told another than its signed records
    seen, out["newest"] = newest.find(walls, [f.get("squares") if coded else None for f in frames], slots)
    out["newest_slot"] = [None if k is None else slots[k]["index"] for k in seen]
    pattern = {"pass": None, "checked": {}}
    verdicts = []
    ours = sum(is_alethes_qr(t, session) for _, t in decodes)
    qr = qr_evidence(decodes, slots, session, frame_ms, windows, walls, drawn) if coded and (ours or reflected) else None
    if ours and not coded:
        pattern["qr_not_enabled"] = {"decodes": ours, "frames": qr_frames}
    if qr is not None:
        if qr["wrong"] or not qr["timing_ok"]:
            qr["pass"] = False  # however few were read: too few only leave open whether there is a mirror
        elif reflected and qr["slots_seen"] >= QR_MIN_SLOTS_READ and qr["coverage_ok"]:
            qr["pass"] = True
        else:
            qr["pass"] = None
    if qr is not None and (reflected or qr["pass"] is False):
        verdicts.append(qr["pass"])
        pattern["qr"] = qr
    elif qr is not None:
        pattern["qr_glimpsed"] = qr  # shown, and not a check: the phone never faced a mirror for long
    def half(key, which):
        shown = [(f["wall"], f[which]) for f in frames if f[which] is not None]
        whole = [q for q in shown if min(q[1]) < CLIPPED_LEVEL]
        # the phone also dims its screen, which its exposure does not tell: hence a gain for each piece
        ev = colour_evidence(whole, slots, rng, (key,), capture=capture, segmented=True, walls=walls)
        if shown:
            ev["overexposed_fraction"] = round(1 - len(whole) / len(shown), 3)
        return ev

    if mirror:
        pattern["checked"]["qr"] = share["reflected"]
    if mirror and coloured:
        colour = half("rgb", "screen")
        # informational until tuned on phone footage: does the screen's light reach the scene
        spill = colour_evidence([(f["wall"], f["spill"]) for f in frames if f["spill"] is not None], slots, rng, lit_by, walls=walls)
        spill["lit_by_screen"] = bool(spill.get("status") == "ok" and spill["p_value"] < 0.01)
        pattern.update({"colour": colour, "spill": spill})
        # the same from inside the symbols themselves, which needs no more than one code in view
        for key, name in ((("rgb",), "colour_codes"), (("rgb2",), "colour2_codes")):
            want = 1 if key == ("rgb2",) else 0
            if key == ("rgb2",) and not two_colours:
                continue
            got = [(f["wall"], c[1]) for f in frames for c in f.get("codes", []) if not two_colours or c[0] == want]
            ev = colour_evidence(got, slots, rng, key, chroma=True, walls=walls)
            ev["frames"] = len({t for t, _ in got})
            ev["frames_burnt_out"] = sum(1 for f in frames if any(c[2] for c in f.get("codes", []) if not two_colours or c[0] == want))
            pattern[name] = ev
        if two_colours:
            pattern["colour2"] = half("rgb2", "lower")
    direct = [f for f, lab in zip(frames, labels) if lab == "direct"]
    pattern["frames_with_face"] = sum(1 for f in direct if f["face"])
    if direct and coloured:
        faces = [f for f in direct if f["face"]]
        # a face is the steadier thing to watch the screen's light on, when there mostly is one
        lit = [(f["wall"], f["tint"]) for f in faces] if 2 * len(faces) >= len(direct) else [(f["wall"], f.get("centre", f["tint"])) for f in direct]
        tint = colour_evidence(lit, slots, rng, lit_by, torch=True, capture=capture, segmented=True, diagonal=True, walls=walls)
        tint["pass"] = colour_verdict(tint)
        if (capture or {}).get("exposure_events"):
            # the exposure log is unsigned: colours that are wrong without it stay wrong, and it cannot by itself turn wrong ones right
            plain = colour_evidence(lit, slots, np.random.default_rng(int(session[:8], 16)), lit_by, torch=True, segmented=True, diagonal=True, walls=walls)
            if colour_verdict(plain) is False:
                tint = {**tint, "pass": None} if tint["pass"] else {**plain, "pass": False}
            tint["pass_without_exposure_log"] = colour_verdict(plain)
        tint["sampled_on"] = "face" if 2 * len(faces) >= len(direct) else "frame centre"
        # another tint beside the committed QR is reported, not held against the recording
        verdicts.append(None if tint["pass"] is False and True in verdicts else tint["pass"])
        pattern["colour" if not reflected else "tint"] = tint
        pattern["checked"]["tint"] = share["direct"]
    back = [b if len(b) > 2 else (b[0], b[1], None) for b in obs.get("back") or []]
    held = led_slots(slots) if lights & LED else []
    led = {"light": torch_evidence(back, held, rng), "spot": spot_evidence(back, held, rng)}
    if led["light"] is not None or led["spot"] is not None:
        led["pass"] = True if any(v and v["pass"] for v in (led["light"], led["spot"])) else None
        pattern["led"] = led
        verdicts.append(led["pass"])
    pattern["pass"] = False if False in verdicts else True if True in verdicts else None
    out["pattern"] = pattern
    if ((capture or {}).get("extra") or {}).get("imu_available") is False and not len(imu):
        out["motion"] = {"status": "insufficient", "reason": "the phone reported that it has no motion sensor", "imu_samples": int(len(imu))}
    else:
        out["motion"] = motion_evidence(obs["flow"], imu, capture, frames[0]["wall"])
    front = None

    def gathered(frames, capture=capture):
        got = rigid.Collector(capture)
        for f in frames:
            if f["loc"] is not None:
                got.push(f["wall"], np.empty(tuple(f["shape"]) + (0,)), f["loc"])
        return got

    if mirror:
        collector = gathered(frames)
        out["rigid"] = collector.evidence(imu, frames[0]["wall"])
        out["rigid"]["time_share"] = round(float(lasted[np.isin(walls, [q[0] for q in collector.poses])].sum() / lasted.sum()), 3)
        fit = out["rigid"].get("offset_fit") or {}
        front = rigid.front_normals(collector, fit["c_mm"] if fit.get("plausible") else None)
    if coded and out.get("rigid", {}).get("pass") is not False and (not mirror or counted < qr_frames):
        # what speaks against a reflection does so whenever it was seen, with or without a stretch of it
        whole = gathered(every)
        whole = whole.evidence(imu, frames[0]["wall"]) if whole.located else {}
        if whole.get("pass") is False:
            out["rigid"] = {**{k: v for k, v in out.get("rigid", {}).items() if k == "time_share"}, **whole}
    handed = [f["mirrored"] for f in every if f.get("mirrored") is not None]
    if coded and out.get("rigid", {}).get("pass") is not False and len(handed) >= rigid.MIN_UNMIRRORED_FRAMES and np.mean(handed) <= rigid.MIN_MIRRORED_FRACTION:
        out["rigid"] = {"status": "ok", "pass": False, "failed": ["mirrored"], "mirrored": False, "mirrored_fraction": round(float(np.mean(handed)), 3), "frames_both_symbols": len(handed),
                        "reason": "the two codes in the picture are not mirror-reversed"}
    cam, spot = back_intrinsics(capture), lit_sightings(back, held)
    if mirror and cam is not None and spot:  # without a mirror a light in the picture is only a light
        k, width, height = cam
        out["rigid_back"] = rigid.spot_reflection([t for t, _, _ in spot], [(x * width, y * height) for _, x, y in spot], k, imu, capture,
                                                  frames[0]["wall"], front, jump_px=0.08 * height,
                                                  pictures=[(t, at and (at[0] * width, at[1] * height), n, on) for t, at, n, on in led_pictures(back, held)], size=(width, height))
    out["signals"] = signals(out)
    return out


def signals(found):
    """Each content signal as supports / contradicts / not_enough_evidence, with
    its strength against a recording of some other session. The detail is shown
    to the user as it is: one short plain clause; the numbers are in the evidence."""
    out = []

    def add(name, result, p, detail):
        out.append({"name": name, "result": {True: "supports", False: "contradicts", None: "not_enough_evidence"}[result],
                    "strength": None if p is None else {"p_value": p}, "detail": detail})

    def follows(ev, of=1):  # of: how many were measured, any of which would do
        return ev is not None and ev.get("status") == "ok" and ev["p_value"] * of < 0.01 and ev.get("accurate", ev["accuracy"] >= 3 * ev["chance"])

    pattern = found["pattern"]
    lights = 7 if found.get("emitters") is None else found["emitters"]
    qr = pattern.get("qr")
    if qr is not None:
        if qr["wrong"]:
            add("qr", False, 0.0, "The mirror shows codes never issued for this recording.")
        elif not qr["timing_ok"]:
            add("qr", False, 0.0, "The right codes appear in the mirror at the wrong time.")
        elif qr["pass"]:
            add("qr", True, 0.0, "Every code read in the mirror is right and on time." if not qr["mistimed"]
                else f"Every code read in the mirror is right, and {qr['decodes'] - qr['mistimed']} of {qr['decodes']} were on time.")
        else:
            add("qr", None, None, "Too few codes were read in the mirror.")
    if found["situation"] != "direct" and lights & SCREEN_COLOUR and lights & CODES:
        measured = [pattern.get(k) for k in ("colour", "colour_codes", "colour2", "colour2_codes") if (pattern.get(k) or {}).get("status") == "ok"]
        good = [ev for ev in measured if follows(ev, len(measured))]
        best = min(good or measured, key=lambda ev: ev["p_value"], default=None)
        add("screen_colour", True if good else None, min(1.0, best["p_value"] * len(measured)) if best else None,
            "The screen in the mirror shows the issued colours." if good
            else "The screen's colour in the mirror is unclear." if measured
            else "The screen was in the mirror too briefly to read its colour.")
    tint = pattern.get("tint", pattern.get("colour") if found["situation"] == "direct" else None)
    if tint is not None:
        where = "face" if tint.get("sampled_on") == "face" else "scene"
        if tint.get("status") != "ok":
            add("light_on_face", None, None, "Too little of the screen's light is seen to compare.")
        else:
            add("light_on_face", tint["pass"], tint["p_value"],
                f"The light on the {where} follows the issued colours." if tint["pass"]
                else "The light changes on cue, but to the wrong colours." if tint["pass"] is False
                else f"The light on the {where} does not clearly follow the colours.")
        out[-1]["on"] = where  # the middle of the picture may be a wall: only light measured on a face says anything of a face
    led = pattern.get("led")
    if led is not None:
        ps = [v["p_value"] for v in (led.get("spot") or {}, led.get("light") or {}) if v.get("status") == "ok"]
        by = [k for k in ("light", "spot") if (led.get(k) or {}).get("pass")]
        add("led", led["pass"], min(led[k]["p_value"] for k in by) if by else (min(ps) if ps else None),
            "The back camera's picture brightens and dims with the LED." if "light" in by
            else "The LED's spot in the mirror goes dark when the LED is off." if by and led["spot"]["off_slots_in_view"]
            else "The LED's spot in the mirror grows and shrinks with the issued levels." if by
            else "The LED's light could not be followed.")
    motion = found.get("motion") or {}
    if motion.get("status") == "ok":
        # a recording too short for the null says nothing either way
        short = motion.get("p_value") is None
        unrelated = motion.get("unrelated", False)
        add("motion", True if motion["pass"] else False if unrelated else None, motion.get("p_value"),
            "The picture moves as the motion sensor says." if motion["pass"]
            else "The picture's movement is unrelated to the motion sensor." if unrelated
            else "Too little of the recording can be compared with the motion sensor to rule out luck." if short
            else "The picture follows the motion sensor only weakly.")
    else:
        reason = motion.get("reason", "")
        add("motion", None, None, "The phone reported no motion sensor." if "no motion sensor" in reason
            else "The phone moved too little to compare with its motion sensor." if "barely moved" in reason
            else "The picture could not be followed for long enough to compare it with the motion sensor." if motion.get("frames", 30) < 30
            else "The motion sensor was not read for long enough while the picture moved.")
    rigid_ev, back = found.get("rigid"), found.get("rigid_back") or {}
    if rigid_ev is not None or back:
        rigid_ev = rigid_ev or {}
        with_imu = rigid_ev.get("attitude") if "p_value" in (rigid_ev.get("attitude") or {}) else rigid_ev.get("gravity")
        p = (with_imu or {}).get("p_value") if rigid_ev.get("status") == "ok" else None
        # the back camera counts only when the front camera saw the same mirror
        by_back = rigid_ev.get("pass") is None and back.get("pass") is True
        if by_back:
            p = back.get("p_value")
        failed = rigid_ev.get("failed") or []
        add("own_reflection", True if by_back else rigid_ev.get("pass"), p,
            "The reflected screen moves the way this phone moved." if rigid_ev.get("pass")
            else "The back camera sees a light where this phone's reflection must be." if by_back
            else "The screen in the picture does not look mirror-reversed." if "mirrored" in failed
            else "The reflected screen does not move the way this phone moved." if "unrelated_to_imu" in failed
            else "The screen turns in the picture as a second screen would." if "turns_with_roll" in failed
            else "The reflected screen does not move the way this phone moved." if rigid_ev.get("pass") is False
            else "The app did not describe its screen, so its reflection was not checked." if rigid_ev.get("status") == "no_capture_info"
            else "The light in the mirror does not go on and off with this phone's LED, so it is not taken for its reflection." if "may be another light" in back.get("reason", "") and rigid_ev.get("pass") is None
            else "The phone barely turned, so its reflection could not be checked." if "barely turned" in rigid_ev.get("reason", "")
            else "The phone's reflection was seen too briefly to check." if rigid_ev.get("status") == "insufficient"
            else "Could not confirm the reflection from this footage.")
    return out


def analyze(bundle_dir, manifest, report, work_dir, capture=None):
    """`report` is the structural verifier's JSON and `capture` the phone's
    capture.json, when it sent one."""
    obs = observe(bundle_dir, manifest, report, work_dir, capture)
    return evaluate(obs, read_imu(bundle_dir, manifest), report, capture)
