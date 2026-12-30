"""The film of the camera that saw the person directly, seen from a little to either side: the page's Turn view. Never part of the verdict or the score.

    python -m checks.turned.film RECORDING-FOLDER      runs in .venv-scene on a Mac; writes work/turned.mp4 and turned.json

A learned model gives every picture its depth; the picture is then drawn from VIEWS places side by side, and the page shows one of them. What the camera
filmed is redrawn by the model, close to the film but not the film. What was hidden behind the person is its guess, and beside the picture the rim fades to dark. Method and limits: notes/TURNED.md."""
import hashlib
import json
import os
import subprocess
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np

from checks.head import check as head
from checks.matches.view import lens_told, pictures
from shared import ROOT, films, made

STEP = 0.1                      # seconds between pictures
VIEWS, ROWS, TURN = 15, 3, 13.0  # places, in rows of a grid, from -TURN to TURN degrees; the one in the middle is the camera's own
MADE = 1                        # goes up when the films have to be made anew
WIDE, HIGH = 540, 960
THIRD_PARTY = os.path.join(os.path.dirname(ROOT), "third_party")
WHERE = os.path.join(THIRD_PARTY, "ml-sharp")
SHA256 = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"
INSIDE = 1536                   # the model's own picture size
FADES = 70.0                    # pixels from the picture's rim to where it is a third as bright
C0 = 0.28209479177387814


class Sharp:
    """apple/ml-sharp at aed6527 with its weights as weights.pt (Apple's research licence)"""

    def __init__(self):
        import torch

        with open(os.path.join(WHERE, "weights.pt"), "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise RuntimeError("the depth model's weights are not the ones that were tested")
        sys.path[:0] = [os.path.join(WHERE, "src"), os.path.join(THIRD_PARTY, "metal-gauss")]
        from sharp.models import PredictorParams, create_predictor

        self.net = create_predictor(PredictorParams())
        self.net.load_state_dict(torch.load(os.path.join(WHERE, "weights.pt"), map_location="cpu", weights_only=True))
        self.net.eval().to("mps")

    def __call__(self, picture, k):
        """Places, turns (w first), sizes, opacities and linear colours of the picture's points, in metres before the camera"""
        import torch
        from sharp.utils.gaussians import unproject_gaussians

        h, w = picture.shape[:2]
        x = torch.from_numpy(picture[..., ::-1].copy()).float().to("mps").permute(2, 0, 1)[None] / 255
        x = torch.nn.functional.interpolate(x, size=(INSIDE, INSIDE), mode="bilinear", align_corners=True)
        lens = torch.eye(4)
        lens[0, 0], lens[1, 1], lens[0, 2], lens[1, 2] = k[0, 0] * INSIDE / w, k[1, 1] * INSIDE / h, INSIDE / 2, INSIDE / 2
        with torch.no_grad():
            with torch.autocast("mps", dtype=torch.float16):  # more than twice as fast, and depth differs by less than 0.4 %
                g = self.net(x, torch.tensor([k[0, 0] / w], dtype=torch.float32, device="mps"))
            g = unproject_gaussians(g, torch.eye(4).to("mps"), lens.to("mps"), (INSIDE, INSIDE))
        q = g.quaternions[0]
        return g.mean_vectors[0], q / q.norm(dim=1, keepdim=True), g.singular_values[0], g.opacities[0].reshape(-1), g.colors[0]


def times(a, q):
    """The turns q after the one turn a, both w first"""
    import torch

    v, u = a[1:], q[:, 1:]
    return torch.cat([a[0] * q[:, :1] - (u * v).sum(1, keepdim=True), a[0] * u + q[:, :1] * v + torch.cross(v.expand_as(u), u, dim=1)], 1)


def ended(picture, cover):
    """The picture with its torn rim, where nothing more was filmed, turned into a soft end: what is at the rim goes on, blurred, and fades to dark.
    Only what is missing right from a side on is touched; a small hole inside stays"""
    w, h = WIDE // 6, HIGH // 6
    there = cv2.resize(cover, (w, h), interpolation=cv2.INTER_AREA) >= 0.97
    out = picture
    for flip in (False, True):
        first = there[:, ::-1] if flip else there
        # a run of three, or a stray splat beyond the rim would count as the rim
        solid = first & np.roll(first, -1, 1) & np.roll(first, -2, 1)
        gone = np.where(solid[:, :-2].any(1), solid[:, :-2].argmax(1), w - 3).astype(np.float32)
        if (gone > 1).mean() < 0.02:
            continue
        rim = np.where(gone > 0, gone + 2, 0).astype(np.float32)[:, None]
        rim = cv2.GaussianBlur(cv2.dilate(rim, np.ones((23, 1), np.uint8)), (1, 41), 0, sigmaY=7)
        rim = 6 * cv2.resize(rim, (1, HIGH), interpolation=cv2.INTER_LINEAR)[:, 0]
        from_rim = np.arange(WIDE)[None] - rim[:, None]  # negative beyond it
        side = out[:, ::-1] if flip else out
        at = np.clip(np.round(rim).astype(int) + 4, 0, WIDE - 1)
        ends = cv2.GaussianBlur(side[np.arange(HIGH), at][:, None].astype(np.float32), (1, 61), 0, sigmaY=14).reshape(HIGH, 1, 3)
        beyond = ends * np.exp(np.minimum(from_rim, 0) / FADES)[..., None]
        share = np.where(rim[:, None] < 1, 0, np.clip(0.5 - from_rim / 24, 0, 1))[..., None]
        side = (side * (1 - share) + beyond * share).astype(np.uint8)
        out = side[:, ::-1] if flip else side
    return out


def drawn(points, middle, k, wide):
    """The points from every place on an arc about the person"""
    import torch
    from metal_gauss.metal_backend import render

    x, q, s, o, c = points
    pivot = torch.tensor([0, 0, middle], dtype=torch.float32, device=x.device)
    f = float(k[0, 0]) * WIDE / wide * 1.06  # a little closer, so that the film's own rim stays out of the picture
    lens = torch.tensor([[f, 0, WIDE / 2], [0, f, HIGH / 2], [0, 0, 1]], dtype=torch.float32)
    out = []
    for yaw in np.radians(np.linspace(-TURN, TURN, VIEWS)):
        turn = torch.tensor([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], dtype=torch.float32, device=x.device)
        half = torch.tensor([np.cos(yaw / 2), 0, np.sin(yaw / 2), 0], dtype=torch.float32, device=x.device)
        with torch.no_grad():
            im, cover, _ = render((x - pivot) @ turn.T + pivot, times(half, q), s, o, (c - 0.5)[:, None] / C0, lens, torch.eye(4), WIDE, HIGH, sh_degree=0, near=0.05, far=100.0)
            im = im.clamp(0, 1)
            im = torch.where(im <= 0.0031308, im * 12.92, 1.055 * im.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
            im, cover = (im.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1], cover.reshape(HIGH, WIDE).float().cpu().numpy()
        out.append(ended(im, cover))
    return out


def middle(points):
    """How far away the nearer things in the middle of the picture are: mostly the person"""
    x = points[0]
    m = (x[:, 0].abs() < 0.15 * x[:, 2]) & (x[:, 1].abs() < 0.15 * x[:, 2])
    return float(x[m, 2].quantile(0.25))


def stretches(d):
    """[(from second, front camera saw the person themself)] as the examination found it; what it left undecided goes on as before"""
    out = []
    for q in (made.told(os.path.join(d, "report.json")).get("content") or {}).get("stretches") or []:
        if q.get("situation") in ("direct", "reflected"):
            out.append((-np.inf if not out else q["from_s"], q["situation"] == "direct"))
    return out or [(-np.inf, True)]


def paths(d):
    """The films of both cameras that are there and of which it is known when their pictures were taken"""
    both = {"front": made.film(d), "back": made.film(d, made.BACK)}
    return {k: p for k, p in both.items() if p is not None and films.seconds(p) is not None}


def chosen(d):
    """[(second, camera, picture)]: one every STEP, by the camera that saw the person and not the mirror; none where only the other one filmed"""
    out, parts, all_ = [], stretches(d), paths(d)
    for k, p in all_.items():
        t = films.seconds(p)
        front = np.array([[f for a, f in parts if a <= v][-1] for v in t], bool)
        out += [(float(t[i]), k, i) for i in np.flatnonzero(front == (k == "front"))]
    out.sort()
    some = due([t for t, _, _ in out])
    return [out[i] for i in some]


def source(d):
    """What the Turn film depends on, by which it is known again"""
    return {"films": {k: made.stat(p) for k, p in paths(d).items()}, "seen": [[None if a == -np.inf else a, f] for a, f in stretches(d)], "lens": lens_told(d), "made": MADE}


def due(t):
    """The pictures to turn: one every STEP"""
    out, at = [], -np.inf
    for i, v in enumerate(t):
        if v >= at:
            out.append(i)
            at = v + STEP - 1e-6
    return out


def fits(d, told):
    """Whether what a turned.json holds belongs to the recording as it is now; reads no film. One without pictures says why there are none"""
    return bool(told) and all(told.get(k) == v for k, v in source(d).items()) and (not told.get("t") or os.path.exists(os.path.join(d, "work", "turned.mp4")))


def current(d):
    """Whether there is nothing to do: work/turned.json fits, or none can be made here"""
    return sys.platform != "darwin" or not paths(d) or not os.path.exists(os.path.join(WHERE, "weights.pt")) or fits(d, made.told(os.path.join(d, "work", "turned.json")))


def note(work, told):
    with open(os.path.join(work, "turned.json.part"), "w") as f:
        json.dump(told, f, separators=(",", ":"))
    os.replace(os.path.join(work, "turned.json.part"), os.path.join(work, "turned.json"))


def main(d):
    work, some, about, capture = os.path.join(d, "work"), chosen(d), source(d), made.told(os.path.join(d, "capture.json"))
    from_ = {k: pictures(p, [i for _, c, i in some if c == k]) for k, p in paths(d).items()}
    model, new, out, seen, at, lens = None, os.path.join(work, "turned.part.mp4"), None, [], [], {}
    for t, camera, i in some:
        got = next(from_[camera], None)
        if got is None or got[0] != i:
            if t < some[-1][0] - 0.25:
                out and out.kill()
                raise SystemExit(f"the film cannot be read at {t:.1f} s")
            break  # its last pictures may be missing
        picture = got[1]
        if camera not in lens:
            lens[camera] = head.lens(capture, camera, *picture.shape[1::-1])
            if lens[camera] is None or picture.shape[0] <= picture.shape[1]:
                note(work, {**about, "t": [], "why": "the lens is not known" if lens[camera] is None else "only upright films are turned"})
                raise SystemExit("not turned")
        if out is None:
            model = Sharp()
            out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VIEWS // ROWS * WIDE}x{ROWS * HIGH}", "-r", str(round(1 / STEP)), "-i", "-",
                                    "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-g", "5", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", new], stdin=subprocess.PIPE)
        points = model(picture, lens[camera])
        # turned about a place in its own depth, a picture looks the same whatever scale the model gave it
        seen.append(middle(points))
        tiles, n = drawn(points, seen[-1], lens[camera], picture.shape[1]), VIEWS // ROWS
        out.stdin.write(np.vstack([np.hstack(tiles[r * n:r * n + n]) for r in range(ROWS)]).tobytes())
        at.append(round(t, 4))
    if out is None:
        note(work, {**about, "t": [], "why": "no camera saw the person themself"})
        raise SystemExit("not turned")
    out.stdin.close()
    if out.wait():
        raise SystemExit("the film could not be written")
    made.drop(os.path.join(work, "turned.json"))
    os.replace(new, os.path.join(work, "turned.mp4"))
    note(work, {**about, "t": at, "fps": round(1 / STEP), "views": VIEWS, "rows": ROWS, "turn": TURN, "wide": WIDE, "high": HIGH})
    print(len(at), "pictures; the middle is %.2f to %.2f m away" % (min(seen), max(seen)))


if __name__ == "__main__":
    main(sys.argv[1])
