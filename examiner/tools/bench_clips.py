"""The test set for the detectors: public clips, the same clips under this app's conditions, and genuine recordings.

    python bench_clips.py conditions      # work/detect/clips/<variant>/...
    python bench_clips.py own             # altered copies of the genuine recordings, by face_attacks.py
    python bench_clips.py cache           # crops every model reads, work/detect/cache/*.npz

Genuine recordings and everything made from them stay under work/, which is never synced or published."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"  # the machine is shared

import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from checks.detector import check as detectors

HERE = Path(__file__).resolve().parent.parent
WORK = HERE / "work"
LAB = WORK / "detect"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FPS, SECONDS = 30, 5

# checks/light/check.py's skin response (film blue, green, red to screen red, green, blue) and the app's two palettes
SKIN = np.array([[-0.07, -0.085, 0.635], [-0.125, 0.59, -0.03], [0.46, 0.045, -0.015]])
SKIN = SKIN / np.linalg.norm(SKIN)
PALETTES = {
    1: [(255, 255, 255), (255, 214, 102), (102, 255, 153), (102, 230, 255), (128, 170, 255), (204, 153, 255), (255, 153, 221), (255, 178, 128)],
    2: [(0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248), (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72)],
}
LIN = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)
_INV = np.clip(np.where(np.arange(4096) / 4095 <= 0.0031308, 12.92 * np.arange(4096) / 4095, 1.055 * (np.arange(4096) / 4095) ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)
unlin = lambda x: _INV[(np.clip(x, 0, 1) * 4095 + 0.5).astype(np.int32)]

# `app`: coloured light, a noisy sensor and the bit rate of the app's own recordings (0.07 to 0.19 bits per pixel);
# `hevc` and `phone` squeeze ten and five times harder and are stress tests, not this app
VARIANTS = ("app", "light", "dark", "hevc", "phone", "mirror")


def seed_of(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def cluster_of(row):
    """Clips of one person or one source film count as one."""
    if row.get("cluster"):
        return row["cluster"]
    name = Path(row.get("pair") or row["file"]).name.split("__", 1)[1]
    if m := re.match(r"(id\d+)_", name):
        return "celebdf/" + m[1]
    if row["category"].startswith(("uadfv", "df40_deepfacelab")):
        return "uadfv/" + name[:4]
    if row["category"].startswith("commons"):
        return "commons/" + name.split("__t")[0]
    return row["category"].split("_")[0] + "/" + name[:14]


def rows():
    out = []
    for m in json.loads((WORK / "samples" / "manifest.json").read_text()):
        if m["file"] not in {r["file"] for r in out}:
            out.append({**m, "cluster": cluster_of(m), "phone": bool(m.get("phone")) or m["category"].startswith("commons")})
    return out


def subset():
    """The clips rendered under every condition: one per person or source, balanced over the kinds; FF++ left out as
    most models were trained on it."""
    want = {("real", True): 26, ("real", False): 26, "swap": 13, "lipsync": 10, "still": 16, "t2v": 16}
    out, used = [], set()
    for r in sorted(rows(), key=lambda r: seed_of(r["file"])):
        kind = ("real", r["phone"]) if r["label"] == "real" else {"reenact": "still", "generated": "still"}.get(r["group"], r["group"])
        who = (r["label"], r["cluster"])
        if not r["in_dist"] and who not in used and want[kind]:
            want[kind] -= 1
            used.add(who)
            out.append(r)
    return out


def schedule(name, seconds):
    """Colours as the app draws them: new ones for either half of the screen every 200 to 800 ms."""
    g = np.random.default_rng(seed_of(name))
    pal = LIN[np.array(PALETTES[int(g.integers(1, 3))])]
    step = float(g.choice([0.2, 0.4, 0.5, 0.8]))
    n = int(seconds / step) + 2
    return step, pal[g.integers(0, 8, (n, 2))], float(g.uniform(0.6, 1.7))


def render(job):
    """One clip under one condition. Light adds to the logarithm of linear light, as checks/light/check.py measured it on skin."""
    src, dst, variant, name = job
    dst = Path(dst)
    if dst.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(f".{os.getpid()}.part.mp4")
    cv2.setNumThreads(2)
    cap, g = cv2.VideoCapture(src), np.random.default_rng(seed_of(name + variant))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 < fps < 121 else FPS
    step, colours, size = schedule(name, SECONDS)
    lit, dark = variant in ("app", "light", "phone"), variant in ("app", "dark", "phone")
    level = 0.7 if variant == "app" else 0.3
    p, face, gains, i, shrink = None, None, [], 0, None
    quality = {"app": None, "light": 80, "dark": 65, "hevc": 35, "phone": 50, "mirror": 50}[variant]
    while i < SECONDS * fps:
        ok, im = cap.read()
        if not ok:
            break
        k = 720 / min(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        im = im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2]
        h, w = im.shape[:2]
        if i % 5 == 0 or face is None:
            found = detectors._CROPPER.detect(im)
            if found is not None:
                now = np.array([found[0] + found[2] / 2, found[1] + found[3] / 2, max(found[2:4])])
                face = now if face is None else 0.5 * face + 0.5 * now
        gain = np.zeros(3)
        if lit or dark:
            x = LIN[im]
            if lit:
                a, b = colours[int(i / fps / step)]
                cx, cy, s = (w / 2, h / 2, 0.4 * min(h, w)) if face is None else face
                yy = (np.arange(h, dtype=np.float32)[:, None] - cy) / s
                xx = (np.arange(w, dtype=np.float32)[None] - cx) / s
                near = 0.15 + 0.85 * np.exp(-(xx ** 2 + yy ** 2) / 1.6)
                upper = 1 / (1 + np.exp(4 * yy))
                la, lb = (size * SKIN @ a).astype(np.float32), (size * SKIN @ b).astype(np.float32)
                x = x * np.exp(near[..., None] * (upper[..., None] * la + (1 - upper[..., None]) * lb - 0.35 * size))
                gain = (la + lb) / 2 - 0.35 * size
            if dark:
                x = level * x
                x = x + np.random.default_rng(int(g.integers(1 << 31))).standard_normal(x.shape, np.float32) * np.sqrt(0.0006 * x + 2e-6)
                x = min(1.6, 1 / level) * x
            im = unlin(x)
        if variant == "mirror":
            # the face as small as beside the phone in a mirror, a little soft
            shrink = shrink or min(1.0, 130 / (face[2] if face is not None else 130))
            im = cv2.GaussianBlur(cv2.resize(im[:, ::-1], None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA), (0, 0), 0.7)
            im = im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2]
        if p is None:
            h, w = im.shape[:2]
            p = subprocess.Popen([FFMPEG, "-nostdin", "-threads", "2", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
                                  "-an", "-c:v", "hevc_videotoolbox", *(["-q:v", str(quality)] if quality else ["-b:v", str(int(0.1 * w * h * fps))]), "-tag:v", "hvc1", "-pix_fmt", "yuv420p", str(part)], stdin=subprocess.PIPE)
        p.stdin.write(im.tobytes())
        gains.append(gain.tolist())
        i += 1
    if p is None:
        return f"no frames: {src}"
    p.stdin.close()
    if p.wait():
        return f"ffmpeg failed: {dst}"
    if dst.exists():
        return None
    dst.with_suffix(".json").write_text(json.dumps({"log_gain_bgr": np.round(gains, 4).tolist()}))
    part.rename(dst)
    return None


def conditions():
    jobs = [(str(WORK / "samples" / r["file"]), str(LAB / "clips" / v / Path(r["file"]).with_suffix(".mp4")), v, r["file"]) for r in subset() for v in VARIANTS]
    with ProcessPoolExecutor(1) as pool:
        for k, wrong in enumerate(pool.map(render, jobs)):
            if wrong:
                print(wrong, flush=True)
            if k % 100 == 0:
                print(k, "/", len(jobs), flush=True)


def own_clips():
    """[(id, label, group, path, manipulated from)] of this app's own recordings and the altered copies of them"""
    out = []
    for d in sorted((WORK / "bundles").iterdir()):
        video, capture = d / "work" / "video.mp4", d / "capture.json"
        if video.exists() and capture.exists() and str(json.loads(capture.read_text()).get("device_model", "")).startswith("iPhone"):
            out.append((d.name[:8], "real", "own", str(video), None))
    for p in sorted((LAB / "own").glob("*.mp4")):
        sid, kind = p.stem.split("__")
        out.append((p.stem, "real" if kind == "control" else "fake", "own_" + kind, str(p), sid))
    return out


def everything():
    """One dict per clip and condition: id, path, label, group, category, cluster, phone, variant."""
    out, chosen = [], {r["file"] for r in subset()}
    for r in rows():
        base = {k: r[k] for k in ("label", "group", "category", "cluster", "phone", "in_dist")} | {"file": r["file"], "pair": r.get("pair")}
        out.append({**base, "variant": "base", "id": r["file"] + "@base", "path": str(WORK / "samples" / r["file"])})
        for v in VARIANTS if r["file"] in chosen else ():
            out.append({**base, "variant": v, "id": f"{r['file']}@{v}", "path": str(LAB / "clips" / v / Path(r["file"]).with_suffix(".mp4"))})
    for name, label, group, path, source in own_clips():
        out.append({"label": label, "group": group, "category": group, "cluster": "own/" + (source or name), "phone": True, "in_dist": False,
                    "file": name, "pair": f"{source}__control" if source else None, "variant": "own", "id": name + "@own", "path": path})
    return out


def _fit(im, side):
    k = side / max(im.shape[:2])
    return cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im


def _window(im, cx, cy, side):
    """A square of `side` around a point, shifted to lie inside; mirrored at the edges when the frame is smaller."""
    h, w = im.shape[:2]
    if min(h, w) < side:
        im = cv2.copyMakeBorder(im, 0, max(0, side - h), 0, max(0, side - w), cv2.BORDER_REFLECT_101)
        h, w = im.shape[:2]
    x, y = int(np.clip(cx - side / 2, 0, w - side)), int(np.clip(cy - side / 2, 0, h - side))
    return im[y:y + side, x:x + side]


def cache_path(clip_id):
    return LAB / "cache" / (hashlib.sha256(clip_id.encode()).hexdigest()[:20] + ".npz")


def cache(clip):
    """What the models read, all RGB. `aligned`: detectors.align_face; `loose`: upright square of twice the face's box;
    `native`: 504 pixels as filmed, around the face; `middle`: Community Forensics' own centre crop."""
    out = cache_path(clip["id"])
    if out.exists() or not Path(clip["path"]).exists():
        return None if out.exists() else "missing " + clip["id"]
    from PIL import Image
    cv2.setNumThreads(2)
    n = 32 if clip["variant"] in ("base", "own") else 16
    try:
        frames = detectors._sample_frames(clip["path"], n)
    except ValueError as e:
        return f"{clip['id']}: {e}"
    got = {k: [] for k in ("aligned", "loose", "native", "middle", "box", "at", "face")}
    for i, im in enumerate(frames):
        h, w = im.shape[:2]
        k = 440 / min(h, w)
        small = np.asarray(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((max(384, round(w * k)), max(384, round(h * k))), Image.BILINEAR))
        y, x = (small.shape[0] - 384) // 2, (small.shape[1] - 384) // 2
        got["middle"].append(small[y:y + 384, x:x + 384])
        row = detectors._CROPPER.detect(im)
        if row is None:
            continue
        try:
            crop = detectors.align_face(im, row[4:14].reshape(5, 2))
        except ValueError:
            continue
        bx, by, bw, bh = row[:4]
        cx, cy, side = bx + bw / 2, by + bh / 2, 2 * max(bw, bh)
        s = 512 / side
        m = np.array([[s, 0, 256 - s * cx], [0, s, 256 - s * cy]], np.float32)
        if s < 0.5:  # warpAffine does not average, so shrink first
            q = 2 * s
            pre = cv2.resize(im, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
            loose = cv2.warpAffine(pre, np.array([[0.5, 0, m[0, 2]], [0, 0.5, m[1, 2]]], np.float32), (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        else:
            loose = cv2.warpAffine(im, m, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        crop = rgb(_fit(crop, 448))
        got["aligned"].append(crop if crop.shape[0] == 448 else crop)
        got["loose"].append(rgb(loose))
        got["native"].append(rgb(_window(im, cx, cy, 504)))
        got["box"].append([*row[:14] * s + np.tile(m[:, 2], 7) * np.array([1, 1, 0, 0] + [1] * 10), bw])
        got["at"].append(i / max(1, len(frames) - 1))
        got["face"].append(i)
    sizes = [a.shape[0] for a in got["aligned"]]
    # crops differ in size from frame to frame; stored flat with their sizes
    flat = np.concatenate([a.ravel() for a in got["aligned"]]) if sizes else np.zeros(0, np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, aligned=flat, sizes=np.array(sizes, int), loose=np.array(got["loose"], np.uint8), native=np.array(got["native"], np.uint8),
             middle=np.array(got["middle"], np.uint8), box=np.array(got["box"], np.float32), at=np.array(got["at"]), face=np.array(got["face"], int), frames=len(frames))
    tmp.rename(out)
    return None


def moving_path(clip_id):
    return LAB / "moving" / cache_path(clip_id).name


def moving(clip):
    """For the video models: two runs of 32 consecutive frames, and the face every third of a second.
    `face`: FTCN's 224 px square; `mouth`: LipForensics' 96 px grey one; `spread`: ten frames over 3 s, 1.3 times the face."""
    out = moving_path(clip["id"])
    if out.exists() or not Path(clip["path"]).exists():
        return None if out.exists() else "missing " + clip["id"]
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(clip["path"], cv2.CAP_FFMPEG)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps, frames = (fps if 5 < fps < 121 else FPS), []
    while len(frames) < 10 * fps:
        ok, im = cap.read()
        if not ok:
            break
        k = 540 / min(im.shape[:2])
        frames.append(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im)
    n = len(frames)
    starts = sorted({max(0, min(n - 32, int(q * n) - 16)) for q in (0.33, 0.67)}) if n >= 32 else []
    spread = [int(i * fps / 3) for i in range(10)] if n >= 3 * fps else np.linspace(0, n - 1, 10).round().astype(int).tolist()
    seen = {}

    def points(i):
        if i not in seen:
            row = detectors._CROPPER.detect(frames[i])
            seen[i] = None if row is None else row[4:14].reshape(5, 2)
        return seen[i]
    # FTCN's own template for 224 px, and LipForensics' mean face reduced to the same five points
    ftcn = np.array([[85.82991, 85.7792], [169.0532, 84.3381], [127.574, 137.0006], [90.6964, 174.7014], [167.3069, 173.3733]], np.float32) * 224 / 256
    mean = np.load(LAB / "repos" / "LipForensics" / "preprocessing" / "20words_mean_face.npy")
    lips = np.stack([mean[36:42].mean(0), mean[42:48].mean(0), mean[30], mean[48], mean[54]]).astype(np.float32)
    middle = mean[48:68].mean(0)
    face, mouth, ok_at = [], [], []
    for a in starts:
        pts = [points(i) for i in range(a, a + 32)]
        if any(q is None for q in pts):
            continue
        pts = np.array(pts)
        wide, one = [], cv2.estimateAffinePartial2D(pts.reshape(-1, 2), np.tile(ftcn, (32, 1)), method=cv2.LMEDS)[0]
        if one is None:
            continue
        small = []
        for j in range(32):
            wide.append(cv2.cvtColor(cv2.warpAffine(frames[a + j], one, (224, 224)), cv2.COLOR_BGR2RGB))
            m = cv2.estimateAffinePartial2D(pts[max(0, j - 6):j + 6].mean(0), lips, method=cv2.LMEDS)[0]
            m = m if m is not None else np.eye(2, 3)
            m = m + np.array([[0, 0, 48 - middle[0]], [0, 0, 48 - middle[1]]])
            small.append(cv2.cvtColor(cv2.warpAffine(frames[a + j], m, (96, 96)), cv2.COLOR_BGR2GRAY))
        face.append(wide)
        mouth.append(small)
        ok_at.append((a + 16) / max(1, n - 1))
    tenth = []
    for i in spread:
        q = points(i)
        try:
            tenth.append(cv2.cvtColor(cv2.resize(detectors.align_face(frames[i], q), (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) if q is not None else None)
        except ValueError:
            tenth.append(None)
    tenth = [] if any(q is None for q in tenth) else tenth
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, face=np.array(face, np.uint8), mouth=np.array(mouth, np.uint8), spread=np.array(tenth, np.uint8), at=np.array(ok_at), fps=fps)
    tmp.rename(out)
    return None


def load(clip_id):
    p = cache_path(clip_id)
    if not p.exists():
        return None
    z = dict(np.load(p))
    ends = np.cumsum(z["sizes"] ** 2 * 3)
    z["aligned"] = [z["aligned"][e - s * s * 3:e].reshape(s, s, 3) for s, e in zip(z["sizes"], ends)]
    return z


def main():
    what = sys.argv[1]
    if what == "conditions":
        conditions()
    elif what == "own":
        import face_attacks
        with ProcessPoolExecutor(1) as pool:
            jobs = [(name, path) for name, label, group, path, source in own_clips() if source is None]
            for name in pool.map(face_attacks.alter, jobs):
                print("altered", name, flush=True)
    elif what in ("cache", "moving"):
        clips = everything()
        with ProcessPoolExecutor(2) as pool:
            for k, wrong in enumerate(pool.map({"cache": cache, "moving": moving}[what], clips)):
                if wrong:
                    print(wrong, flush=True)
                if k % 100 == 0:
                    print(k, "/", len(clips), flush=True)


if __name__ == "__main__":
    main()
