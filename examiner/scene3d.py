"""The filmed scene in 3D: the room, which stands still, and the person, who moves in it.

  .venv-scene/bin/python scene3d.py BUNDLE [FOLDER]      writes scene.json and scene.bin to FOLDER, or BUNDLE/work

Both parts are sets of coloured Gaussians fitted to the video itself. The whole recording from both cameras comes
first (WHOLE, the programs in scene/); where that fails, one camera's best ten seconds (STAGES, in this file). Of the
room, what was not filmed is left out. The person is made whole: a learned model guesses the parts no camera saw,
except where the chest is bare or the model fails. Method, numbers and limits: SCENE3D.md.
A picture for people to look at: no verdict rests on it.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from shared import device
from shared import films
from scene.split import put_aside

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE, FPS = 1280, 30.0
MOST_FRAMES, LONGEST, AT_ONCE = 150, 10.0, 36
STEPS, HOLD, THIN, FAINT = 4000, 8, 0.05, 0.02
ROOM, PERSON, SHAPES = 160000, 140000, 6
# below this on frames kept out of the fit, the scene is not shown
WORTH_SHOWING = 22.0
ENOUGH, SEEN = 3, 2000  # pictures the person has to be measured in, and pixels of them for a measurement
WORTH_JOINING = 17.0  # for the body alone, scored before nothing instead of before the picture itself
SEGMENTER = "facebook/sam2.1-hiera-large"
FACES = "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
C0 = 0.28209479177387814


def log(*a, **how):
    print(*a, file=sys.stderr, flush=True, **how)


def pictures(folder, kind="images"):
    return sorted(glob.glob(os.path.join(folder, kind, "*.png")))


def clock(path):
    """When each picture of a film was taken, in seconds from the front camera's first; by its number where that was not kept"""
    t = films.seconds(path)
    return lambda i: float(t[i]) if t is not None and i < len(t) else i / FPS


# ---------- stages that need the face finder (.venv-vitals) ----------


def find(d, w):
    """Which camera filmed a person up close, and when: where a large face is seen from the most sides."""
    import cv2

    from checks.head import check as head3d
    from checks.solid import solid

    with open(os.path.join(d, "capture.json")) as f:
        capture = json.load(f)
    finder, best = solid.FaceFinder(), None
    for camera, name in (("front", "video.mp4"), ("back", "video2.mp4")):
        path = os.path.join(d, "work", name)
        if not os.path.exists(path):
            continue
        cap, i, seen, when = cv2.VideoCapture(path), 0, [], clock(path)
        while cap.grab():
            if i % 5 == 0:
                ok, f = cap.retrieve()
                if not ok:
                    break
                h, wide = f.shape[:2]
                q = 960 / max(h, wide)
                m = finder(cv2.resize(f, None, fx=q, fy=q, interpolation=cv2.INTER_AREA))
                if m is not None and np.ptp(m[:, 1]) / q > 0.22 * h:
                    m = m / q
                    broad = np.linalg.norm(m[454] - m[234]) + 1e-6
                    # where the face is, and which way it looks, in face widths
                    seen.append((when(i), *m[1] / broad, *(m[1] - (m[234] + m[454]) / 2) / broad * 3, i))
            i += 1
        cap.release()
        k = head3d.lens(capture, camera, wide * SIDE / max(h, wide), h * SIDE / max(h, wide)) if i else None
        if k is None or not seen:
            continue
        seen = np.array(seen)
        for a in range(0, len(seen), 3):
            r = seen[a:][seen[a:, 0] <= seen[a, 0] + LONGEST]
            gap = np.flatnonzero(np.diff(r[:, 0]) > 1.0)
            r = r[:gap[0] + 1] if len(gap) else r
            worth = len(r) * (0.2 + np.ptp(np.percentile(r[:, 1:-1], [5, 95], axis=0), axis=0).sum())
            if best is None or worth > best[0]:
                best = worth, {"camera": camera, "video": name, "from": float(r[0, 0]), "to": float(r[-1, 0]), "first": int(r[0, -1]), "last": int(r[-1, -1]), "lens": k.tolist()}
    out = best[1] if best and best[1]["to"] - best[1]["from"] >= 2.0 else {"camera": None}
    with open(os.path.join(w, "stretch.json"), "w") as f:
        json.dump(out, f)


def faces(d, w):
    """The head's place in front of the camera in every frame: triangulated where the whole face shows, then
    from the points still in view where it is partly out of frame."""
    import cv2

    from checks.head import check as head3d
    from checks.solid import solid

    k = np.array(json.load(open(os.path.join(w, "stretch.json")))["lens"])
    finder, use, marks, files = solid.FaceFinder(), head3d.USE, {}, pictures(w)
    for i, f in enumerate(files):
        im = cv2.imread(f)
        h, wide = im.shape[:2]
        for pad in (0, 240, 480):  # the finder wants a whole face, so give it room outside the frame
            m = finder(cv2.resize(cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE), None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC))
            if m is not None:
                marks[i] = m[use] / 1.4 - pad
                break
    inside = {i: ((m > 5) & (m < [wide - 5, h - 5])).all(1) for i, m in marks.items()}
    whole = [i for i in marks if inside[i].mean() > 0.9]
    if len(whole) < 12:
        raise SystemExit("too few frames show the whole face")
    shape, rot, tr, _ = head3d.triangulate(np.array([marks[i] for i in whole]), k)
    s, q, t = head3d.similarity(shape, head3d.C[use])
    points = s * shape @ q.T + t  # one face width = 1, chin down, as the face model's own points
    pose = {i: (r @ q.T, s * v - r @ q.T @ t) for i, r, v in zip(whole, rot, tr)}
    for i in marks:
        if i in pose or inside[i].sum() < 40:
            continue
        x, m = points[inside[i]], marks[i][inside[i]]
        ok, r, v, inl = cv2.solvePnPRansac(x, m, k, None, reprojectionError=9, iterationsCount=300, flags=cv2.SOLVEPNP_SQPNP)
        if ok and len(inl) >= 0.6 * len(x):
            r, v = cv2.solvePnPRefineLM(x[inl[:, 0]], m[inl[:, 0]], k, None, r, v)
            pose[i] = cv2.Rodrigues(r)[0], v[:, 0]
    ids = sorted(pose)
    log(f"head placed in {len(ids)} of {len(files)} frames, {len(whole)} with the whole face")
    np.savez(os.path.join(w, "faces.npz"), ids=ids, rot=[pose[i][0] for i in ids], tr=[pose[i][1] for i in ids], points=points,
             marks=[marks[i] for i in ids], inside=[inside[i] for i in ids])


# ---------- frames and the person's outline (.venv-scene) ----------


def frames(d, w):
    import cv2
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    s = json.load(open(os.path.join(w, "stretch.json")))
    a, b, when = s["first"], s["last"], clock(os.path.join(d, "work", s["video"]))
    step = max(2, math.ceil((b - a) / MOST_FRAMES))
    cap, i, shots, times = cv2.VideoCapture(os.path.join(d, "work", s["video"])), 0, [], []
    while i <= b and cap.grab():
        if i >= a and (i - a) % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            q = SIDE / max(f.shape[:2])
            shots.append(f if q == 1 else cv2.resize(f, None, fx=q, fy=q, interpolation=cv2.INTER_AREA))
            times.append(when(i))
        i += 1
    cap.release()
    h, wide = shots[0].shape[:2]
    start, box = prompt(shots)
    x, y, fw, fh = box
    points = [[x + fw / 2, y + fh / 2], [x + fw / 2, y - 0.12 * fh], [min(wide - 8, max(8, x + fw / 2)), min(h - 10, y + 2.0 * fh)]]
    model = Sam2VideoModel.from_pretrained(SEGMENTER).to(device.name(), dtype=torch.float32).eval()
    tool = Sam2VideoProcessor.from_pretrained(SEGMENTER)
    session = tool.init_video_session(video=[f[:, :, ::-1] for f in shots], inference_device=device.name(), dtype=torch.float32, video_storage_device="cpu", inference_state_device="cpu")
    tool.add_inputs_to_inference_session(inference_session=session, frame_idx=start, obj_ids=1, input_points=[[[[float(u), float(v)] for u, v in points]]], input_labels=[[[1, 1, 1]]])
    masks = {}
    with torch.inference_mode():
        model(inference_session=session, frame_idx=start)
        for back in (False, True):
            for o in model.propagate_in_video_iterator(session, start_frame_idx=start, reverse=back):
                v = tool.post_process_masks([o.pred_masks], original_sizes=[[h, wide]], binarize=False)[0]
                masks[o.frame_idx] = torch.sigmoid(v.squeeze().float()).cpu().numpy()
    for kind in ("images", "person"):
        os.makedirs(os.path.join(w, kind), exist_ok=True)
    for i, f in enumerate(shots):
        cv2.imwrite(os.path.join(w, "images", f"{i:04d}.png"), f)
        cv2.imwrite(os.path.join(w, "person", f"{i:04d}.png"), (masks[i] * 255).astype(np.uint8))
    log(f"{len(shots)} frames of {wide}x{h}, {s['camera']} camera, {s['from']:.1f} to {s['to']:.1f} s")
    np.save(os.path.join(w, "times.npy"), times)


def prompt(shots):
    """The frame with the clearest large face, and where it is."""
    import cv2

    from huggingface_hub import hf_hub_download

    finder, best = hf_hub_download(*FACES[:2], revision=FACES[2]), None
    for i, f in enumerate(shots):
        q = 640 / max(f.shape[:2])
        g = cv2.resize(f, None, fx=q, fy=q)
        found = cv2.FaceDetectorYN.create(finder, "", (g.shape[1], g.shape[0]), 0.6, 0.3, 50).detect(g)[1] if i % 3 == 0 else None
        for r in found if found is not None else []:
            score = r[-1] * min(1, (r[2] * r[3]) ** 0.5 / 120)
            if best is None or score > best[0]:
                best = score, i, [float(v) / q for v in r[:4]]
    if best is None:
        raise SystemExit("no face to start the outline from")
    return best[1:]


def path(d, w):
    """The camera's way through the room, from the room alone: the person is masked out."""
    import cv2
    import pycolmap

    k = np.array(json.load(open(os.path.join(w, "stretch.json")))["lens"])
    c = os.path.join(w, "path")
    shutil.rmtree(c, ignore_errors=True)
    os.makedirs(os.path.join(c, "masks"))
    for f in pictures(w, "person"):
        m = cv2.dilate(cv2.imread(f, 0), np.ones((25, 25), np.uint8))
        cv2.imwrite(os.path.join(c, "masks", os.path.basename(f) + ".png"), np.where(m > 40, 0, 255).astype(np.uint8))
    db, images = os.path.join(c, "db.db"), os.path.join(w, "images")
    reader = pycolmap.ImageReaderOptions(camera_model="PINHOLE", camera_params=f"{k[0, 0]},{k[1, 1]},{k[0, 2]},{k[1, 2]}", mask_path=os.path.join(c, "masks"))
    pick = pycolmap.FeatureExtractionOptions()
    pair, cores = pycolmap.FeatureMatchingOptions(), int(os.environ.get("OMP_NUM_THREADS", 4))  # left alone, colmap takes every core
    pick.sift.max_num_features, pick.sift.peak_threshold, pick.num_threads, pair.num_threads = 6000, 0.0025, cores, cores
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=pick)
    pycolmap.match_exhaustive(db, matching_options=pair)
    names, made = [os.path.basename(f) for f in pictures(w)], {}
    for angle in (4.0, 2.0, 1.0):  # a phone that hardly moved leaves little to go by
        o = pycolmap.IncrementalPipelineOptions()
        o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False
        o.min_num_matches, o.mapper.init_min_tri_angle, o.mapper.abs_pose_min_num_inliers, o.num_threads = 12, angle, 12, cores
        made = pycolmap.incremental_mapping(db, images, c, o)
        if made and max(m.num_reg_images() for m in made.values()) >= 0.6 * len(names):
            break
    else:
        raise SystemExit("the phone moved too little, or the room shows too little, to place the camera")
    rec = max(made.values(), key=lambda m: m.num_reg_images())
    ids, rot, tr, uv, xyz, at = [], [], [], [], [], []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        i, m = names.index(im.name), im.cam_from_world().matrix()
        ids.append(i), rot.append(m[:, :3]), tr.append(m[:, 3])
        for p in im.points2D:
            if p.has_point3D():
                uv.append(p.xy), xyz.append(rec.points3D[p.point3D_id].xyz), at.append(i)
    order = np.argsort(ids)
    log(f"camera placed in {len(ids)} of {len(names)} frames, {rec.num_points3D()} points, {rec.compute_mean_reprojection_error():.2f} px")
    np.savez(os.path.join(w, "path.npz"), ids=np.array(ids)[order], rot=np.array(rot)[order], tr=np.array(tr)[order], uv=uv, xyz=xyz, at=at)
    shutil.rmtree(c)


# ---------- everything in one frame and one scale ----------


def rotations(q):
    """Rotation matrices of quaternions w, x, y, z."""
    w, x, y, z = (np.asarray(q) / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def quaternions(rot):
    """w, x, y, z of each matrix, each on the same side as the one before."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] *= -1
    return q


def over(n, at, v):
    """Values known at some frames, for every frame."""
    return np.stack([np.interp(np.arange(n), at, v[:, j]) for j in range(v.shape[1])], 1)


def sample(a, uv, size):
    x = np.clip(uv[:, 0] * a.shape[1] / size[0], 0, a.shape[1] - 1.001)
    y = np.clip(uv[:, 1] * a.shape[0] / size[1], 0, a.shape[0] - 1.001)
    i, j = y.astype(int), x.astype(int)
    p, q = y - i, x - j
    return a[i, j] * (1 - p) * (1 - q) + a[i, j + 1] * (1 - p) * q + a[i + 1, j] * p * (1 - q) + a[i + 1, j + 1] * p * q


def together(w, n, size):
    """Camera, head and learned depth in one world whose unit is the face's width."""
    cam, face, z = (np.load(os.path.join(w, f)) for f in ("path.npz", "faces.npz", "depth.npz"))
    depth, shots, placed, heads = z["depth"], z["shots"], {int(i): j for j, i in enumerate(cam["ids"])}, {int(i): j for j, i in enumerate(face["ids"])}
    fits, ratio = {}, []
    for k, i in enumerate(shots):
        i = int(i)
        if i not in placed:
            continue
        j, mine = placed[i], cam["at"] == i
        zc = cam["xyz"][mine] @ cam["rot"][j][2] + cam["tr"][j][2]
        ok = zc > 0
        if ok.sum() < 8:
            continue
        u, v = 1 / sample(depth[k], cam["uv"][mine][ok], size), 1 / zc[ok]
        a, wt = np.c_[u, np.ones(len(u))], np.ones(len(u))
        for _ in range(20):
            c = np.linalg.lstsq(a * wt[:, None], v * wt, rcond=None)[0]
            r = v - a @ c
            wt = 1 / (1 + (r / (1.5 * np.median(np.abs(r)) + 1e-9)) ** 2)
        fits[i] = [k, c, np.median(v / u), None]
        if i in heads:
            q = heads[i]
            zf = (face["points"] @ face["rot"][q].T + face["tr"][q])[face["inside"][q], 2]
            zs = sample(depth[k], face["marks"][q][face["inside"][q]], size)
            ratio.append(np.median(zs / fits[i][2] / zf))
            line = np.linalg.lstsq(np.c_[zs, np.ones(len(zs))], zf, rcond=None)[0]
            fits[i][3] = line if line[0] > 0 else np.array([np.median(zf / zs), 0.0])
    if len(ratio) < 5:
        raise SystemExit("the camera's path and the face share too few frames")
    g = float(np.median(ratio))
    log(f"room and face agree on scale within {100 * 1.48 * np.median(np.abs(np.array(ratio) - g)) / g:.0f}%")
    for f in fits.values():
        f[1], f[2] = f[1] * g, f[2] * g
    both = [i for i in sorted(heads) if i in placed]
    rc, tc = cam["rot"], cam["tr"] / g
    rot = np.array([rc[placed[i]].T @ face["rot"][heads[i]] for i in both])
    at = np.array([rc[placed[i]].T @ (face["tr"][heads[i]] - tc[placed[i]]) for i in both])
    ids = np.array(sorted(placed))
    unit = lambda q: q / np.linalg.norm(q, axis=1, keepdims=True)
    qc, cc = unit(over(n, ids, quaternions(rc))), over(n, ids, -np.einsum("nji,nj->ni", rc, tc))
    qh, th = unit(over(n, both, quaternions(rot))), over(n, both, at)
    # the shoulders follow about half of what the head does, and more slowly
    mid = unit(qh.mean(0)[None])[0]
    slow = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2)
    calm = lambda a: np.stack([np.convolve(np.pad(a[:, j], 12, "edge"), slow / slow.sum(), "valid") for j in range(a.shape[1])], 1)
    qt, tt = unit(calm(unit(0.45 * qh * np.sign(qh @ mid)[:, None] + 0.55 * mid))), calm(th)
    return {"depth": depth, "fits": fits, "placed": list(ids), "posed": set(both), "qc": qc, "cc": cc, "qh": qh, "th": th, "qt": qt, "tt": tt}


# ---------- fitting ----------


class Scene:
    """Two sets of Gaussians, the frame-by-frame movement of each, and the light."""

    def __init__(self, w):
        import cv2
        import torch

        self.torch, self.w = torch, w
        np.random.seed(0), torch.manual_seed(0)
        files = pictures(w)
        self.n = len(files)
        self.images = torch.stack([torch.from_numpy(cv2.imread(f)[:, :, ::-1].copy()) for f in files])
        self.masks = torch.stack([torch.from_numpy(cv2.imread(f, 0)) for f in pictures(w, "person")])
        self.high, self.wide = self.images.shape[1:3]
        self.k = np.array(json.load(open(os.path.join(w, "stretch.json")))["lens"])
        self.world = together(w, self.n, (self.wide, self.high))
        self.test = self.world["placed"][HOLD // 2::HOLD]
        self.train = [i for i in self.world["placed"] if i not in self.test]
        self.base = {k: self.t(self.world[k]) for k in ("qc", "cc", "qh", "th", "qt", "tt")}
        self.rates = {"dqc": 2e-4, "dcc": 2e-4, "dqh": 6e-4, "dth": 6e-4, "dqt": 1e-3, "dtt": 1e-3, "coef": 5e-3, "gr": 2e-3, "gp": 2e-3}
        self.move = {k: self.t(np.zeros((self.n, 6 if k in ("gr", "gp") else 3)), True) for k in self.rates if k != "coef"}
        self.move["coef"] = self.t(np.random.randn(self.n, SHAPES) * 0.1, True)
        self.start()

    def t(self, a, grad=False):
        return self.torch.tensor(np.asarray(a), dtype=self.torch.float32, device="mps", requires_grad=grad)

    def start(self):
        """Gaussians where the learned depth puts each picture's surfaces, person and room apart."""
        import cv2

        wd, size, k = self.world, (self.wide, self.high), self.k
        v, u = np.mgrid[2:self.high - 2:8, 2:self.wide - 2:8]
        uv = np.stack([u, v], -1).reshape(-1, 2).astype(np.float32)
        ray = np.c_[(uv[:, 0] + 0.5 - k[0, 2]) / k[0, 0], (uv[:, 1] + 0.5 - k[1, 2]) / k[1, 1], np.ones(len(uv))]
        room, person = [], []
        for i, (j, far, scale, near) in wd["fits"].items():
            if i in self.test:
                continue
            d = wd["depth"][j]
            z, lg = sample(d, uv, size), np.log(d)
            whole = sample(np.hypot(cv2.Sobel(lg, cv2.CV_32F, 1, 0), cv2.Sobel(lg, cv2.CV_32F, 0, 1)), uv, size) < 0.12
            at = uv[:, 1].astype(int), uv[:, 0].astype(int)
            m, colour = self.masks[i].numpy()[at], self.images[i].numpy()[at] / 255.0
            rc, rh = rotations(wd["qc"][i][None])[0], rotations(wd["qh"][i][None])[0]
            q = (m < 20) & whole
            x = (ray / np.clip(far[0] / z + far[1], 1 / 60, None)[:, None])[q] @ rc + wd["cc"][i]
            room.append(np.c_[x, colour[q]])
            if near is not None and i in wd["posed"]:
                q = (m > 235) & whole & (z * near[0] + near[1] > 0)
                x = (ray * (z * near[0] + near[1])[:, None])[q] @ rc + wd["cc"][i]
                person.append(np.c_[(x - wd["th"][i]) @ rh, colour[q]])
        room, person = np.concatenate(room), np.concatenate(person)
        middle = np.median(wd["cc"], 0)
        room = room[np.linalg.norm(room[:, :3] - middle, axis=1) < 60]
        self.span = float(np.median(np.linalg.norm(room[:, :3] - middle, axis=1)))
        self.room, self.nr = self.gaussians(room, ROOM, False)
        self.person, self.np_ = self.gaussians(person, PERSON, True)

    def gaussians(self, x, cap, person):
        from scipy.spatial import cKDTree

        x = x[np.random.permutation(len(x))[:cap // 2]]
        m = len(x)
        gap = np.clip(cKDTree(x[:, :3]).query(x[:, :3], 4)[0][:, 1:].mean(1), 1e-4, None)
        i = np.r_[np.arange(m), np.random.randint(0, m, cap - m)]
        q = {"means": self.t(x[i, :3]), "log_scales": self.t(np.repeat(np.log(gap * 0.8)[:, None], 3, 1)[i]), "quats": self.t(np.tile([1.0, 0, 0, 0], (cap, 1))),
             "logit_opac": self.t(np.r_[np.full(m, -1.0), np.full(cap - m, -9.0)]), "sh": self.t(((x[i, 3:] - 0.5) / C0)[:, None])}
        if person:
            # how much each follows the shoulders rather than the head; the bend lies in the neck
            q["skin"] = self.t(np.clip((x[i, 1] - 0.95) * 6, -6, 6))
            q["bas"] = self.t(np.zeros((cap, SHAPES, 3)))
        for v in q.values():
            v.requires_grad_(True)
        return q, m

    # quaternions here are w, x, y, z
    def mul(self, a, b):
        (aw, ax, ay, az), (bw, bx, by, bz) = a.unbind(-1), b.unbind(-1)
        return self.torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)

    def turn(self, small, q):
        r = self.mul(self.torch.cat([self.torch.ones_like(small[..., :1]), small / 2], -1), q)
        return r / r.norm(dim=-1, keepdim=True)

    def mat(self, q):
        w, x, y, z = q.unbind(-1)
        return self.torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]).reshape(3, 3)

    def state(self, i):
        return {k: v[i] for k, v in self.move.items()}

    def placed(self, i, s, only=None, swing=None):
        """Every Gaussian in front of frame i's camera; swing = a further (rotation, shift) of the view."""
        torch, b = self.torch, self.base
        unit = torch.nn.functional.normalize
        qc, c, out = self.turn(s["dqc"], b["qc"][i]), b["cc"][i] + s["dcc"], []
        rc = self.mat(qc)
        light = lambda sh, g: sh * (1 + g[:3]) + (g[3:] + g[:3] * 0.5) / C0
        if only != "person":
            r, a = self.room, self.nr
            out.append(((r["means"][:a] - c) @ rc.T, self.mul(qc.expand(a, 4), unit(r["quats"][:a], dim=-1)), r["log_scales"][:a], r["logit_opac"][:a], light(r["sh"][:a], s["gr"]), torch.zeros(a, device="mps")))
        if only != "room":
            p, a = self.person, self.np_
            x, f = p["means"][:a] + torch.einsum("nkc,k->nc", p["bas"][:a], s["coef"]), torch.sigmoid(p["skin"][:a])[:, None]
            qh, qt = self.turn(s["dqh"], b["qh"][i]), self.turn(s["dqt"], b["qt"][i])
            qt = qt * torch.sign((qt * qh).sum() + 1e-9)
            y = (1 - f) * (x @ self.mat(qh).T + b["th"][i] + s["dth"]) + f * (x @ self.mat(qt).T + b["tt"][i] + s["dtt"])
            bend = unit((1 - f) * qh + f * qt, dim=-1)
            out.append(((y - c) @ rc.T, self.mul(qc.expand(a, 4), self.mul(bend, unit(p["quats"][:a], dim=-1))), p["log_scales"][:a], p["logit_opac"][:a], light(p["sh"][:a], s["gp"]), torch.ones(a, device="mps")))
        x, q, sc, o, sh, who = map(torch.cat, zip(*out))
        if swing is not None:
            x, q = x @ self.t(swing[0]).T + self.t(swing[1]), self.mul(self.t(quaternions(swing[0][None])[0]).expand(len(q), 4), q)
        return x, q, sc.exp(), torch.sigmoid(o), sh, who

    def shoot(self, a, scale=1.0, sh=None):
        from metal_gauss.metal_backend import render

        k = self.torch.tensor(self.k.copy(), dtype=self.torch.float32)
        k[:2] *= scale
        return render(*a[:4], a[4] if sh is None else sh, k, self.torch.eye(4), int(self.wide * scale), int(self.high * scale), sh_degree=0, near=0.02, far=1e4)

    def truth(self, i, scale=1.0):
        a, m = self.images[i].to("mps").float() / 255, self.masks[i].to("mps").float() / 255
        if scale != 1:
            shrink = lambda v: self.torch.nn.functional.interpolate(v, scale_factor=scale, mode="area")
            a, m = shrink(a.permute(2, 0, 1)[None])[0].permute(1, 2, 0), shrink(m[None, None])[0, 0]
        return a, m

    def likeness(self, a, b):
        """SSIM per pixel."""
        torch = self.torch
        w = torch.exp(-0.5 * ((torch.arange(11.0, device="mps") - 5) / 1.5) ** 2)
        w = w / w.sum()
        conv = torch.nn.functional.conv2d
        blur = lambda x: conv(conv(x, w.view(1, 1, 1, 11).expand(3, 1, 1, 11), padding=(0, 5), groups=3), w.view(1, 1, 11, 1).expand(3, 1, 11, 1), padding=(5, 0), groups=3)
        a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
        ma, mb = blur(a), blur(b)
        va, vb, c = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
        return (((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))[0].mean(0)

    def crispness(self):
        """How much each frame counts: motion-blurred ones less."""
        import cv2

        v = []
        for a, m in zip(self.images.numpy(), self.masks.numpy()):
            g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
            v.append(cv2.Laplacian(g, cv2.CV_32F)[m > 200].std() / (g[m > 200].mean() + 1) if (m > 200).any() else 0)
        v, may = np.array(v), ~np.isin(np.arange(self.n), self.test)
        usual = lambda i: np.percentile(v[max(0, i - 12):i + 13][may[max(0, i - 12):i + 13]], 80)
        return np.clip((v / np.array([usual(i) + 1e-9 for i in range(self.n)])) ** 1.5, 0.15, 1)

    def fit(self, steps):
        from metal_gauss import mcmc

        torch, wd = self.torch, self.world
        rate = {"means": 1.6e-4, "log_scales": 5e-3, "quats": 1e-3, "logit_opac": 4e-2, "sh": 5e-3, "skin": 5e-3, "bas": 3.2e-4}
        begin = lambda: (sets := [(self.room, self.span, ROOM), (self.person, 1.5, PERSON)], [torch.optim.Adam([{"params": [v], "lr": rate[k], "name": k} for k, v in g.items()], eps=1e-15) for g, _, _ in sets])
        sets, opts = begin()
        moves = torch.optim.Adam([{"params": [v], "lr": self.rates[k]} for k, v in self.move.items()])
        weight, late, order, t0 = self.crispness(), [i for i in self.train if i not in wd["posed"]], [], time.time()
        for it in range(1, steps + 1):
            p = it / steps
            if late and it == int(0.4 * steps):
                self.follow(late)
                late = []
            if it == int(0.85 * steps):  # early enough for the rest to close the gaps
                self.leave_out_unseen()
                sets, opts = begin()
            order = order or list(np.random.permutation([i for i in self.train if i not in late]))
            i, scale = int(order.pop()), 0.5 if p < 0.35 else 1.0
            for o, (_, span, _) in zip(opts, sets):
                next(g for g in o.param_groups if g["name"] == "means")["lr"] = 1.6e-4 * span * 0.01 ** p
            a = self.placed(i, self.state(i))
            rgb, alpha, _ = self.shoot(a, scale)
            y, m = self.truth(i, scale)
            loss = float(weight[i]) * (0.8 * (rgb - y).abs().mean() + 0.2 * (1 - self.likeness(rgb, y)).mean()) + 0.02 * (1 - alpha).mean()
            if it % 2 == 0:
                loss = loss + self.shape_loss(i, a, m, p)
            for (g, span, _), n in zip(sets, (self.nr, self.np_)):
                e = g["log_scales"][:n].exp()
                loss = loss + 0.01 * torch.sigmoid(g["logit_opac"][:n]).mean() + 0.01 * (e / span).mean() + 1e-3 * torch.relu(e.max(1).values / e.min(1).values.clamp_min(1e-6) - 12).mean()
            b, c = max(0, i - 1), min(self.n - 1, i + 1)
            loss = loss + 1e-6 * sum(((self.move[k][c] - 2 * self.move[k][i] + self.move[k][b]) / self.rates[k]).pow(2).mean() for k in ("dqh", "dth", "dqt", "dtt", "coef"))
            loss = loss + 3 * self.person["bas"][:self.np_].pow(2).mean()
            loss.backward()
            for o in (*opts, moves):
                o.step()
                o.zero_grad(set_to_none=True)
            if p < 0.8:
                for (g, span, _), n in zip(sets, (self.nr, self.np_)):
                    mcmc.add_noise(g, 1.6e-4 * span * 0.01 ** p, weight=2e3, active=n)
                if it % 100 == 0:
                    n = []
                    for (g, _, cap), o, a_ in zip(sets, opts, (self.nr, self.np_)):
                        mcmc.relocate(g, opt=o, active=a_)
                        n.append(mcmc.grow(g, min(cap, int(a_ * 1.08) + 1), a_, opt=o))
                    self.nr, self.np_ = n
            if it % 500 == 0:
                log(f"step {it}, loss {float(loss):.3f}, {time.time() - t0:.0f} s")

    def shape_loss(self, i, a, mask, p):
        """One extra small picture: who covers each pixel, and how near it is, against the outline and learned depth."""
        import cv2

        torch = self.torch
        near = (2 / a[0][:, 2:3].clamp_min(0.02)).clamp(0, 1.5)
        r = self.shoot(a, 0.5, sh=((torch.cat([a[5][:, None], near, near ** 2], 1) - 0.5) / C0)[:, None])[0]
        m = torch.nn.functional.interpolate(mask[None, None], size=r.shape[:2], mode="area")[0, 0]
        loss = 0.2 * (r[..., 0] - m).abs().mean()
        # a surface is thin: whatever is stacked along one line of sight costs, except across an outline
        spread = (r[..., 2] - r[..., 1] ** 2).clamp(1e-6, 0.01).sqrt() * ((m < 0.05) | (m > 0.95))
        loss = loss + THIN * spread.mean()
        if i in self.world["fits"]:
            j, far, _, face = self.world["fits"][i]
            d = torch.from_numpy(cv2.resize(self.world["depth"][j], (r.shape[1], r.shape[0]))).to("mps")
            loss = loss + 0.1 * (1 - 0.8 * p) * ((r[..., 1] - (2 * (float(far[0]) / d + float(far[1]))).clamp(0, 1.5)).abs() * (m < 0.05)).mean()
            if face is not None:
                loss = loss + 0.1 * (1 - 0.5 * p) * ((r[..., 1] - (2 / (d * float(face[0]) + float(face[1])).clamp_min(0.05)).clamp(0, 1.5)).abs() * (m > 0.95)).mean()
        return loss

    def follow(self, lost):
        """Frames where no face points were found: the head as fitted so far is moved onto the picture."""
        torch, b = self.torch, self.base
        done = [i for i in self.train if i not in lost]
        flip = self.t([1.0, -1, -1, -1])
        for i in sorted(lost, key=lambda i: min(abs(i - j) for j in done)):
            j, best = min(done, key=lambda j: abs(i - j)), None
            for held in (False, True):  # from the path between its neighbours, and from the nearest one's place
                s = {k: (v[j] if k in ("coef", "gr", "gp") else v[i]).detach().clone() for k, v in self.move.items()}
                if held:
                    q = self.mul(self.turn(self.move["dqh"][j].detach(), b["qh"][j]), b["qh"][i] * flip)
                    s["dqh"], s["dth"] = 2 * q[1:] / q[0], b["th"][j] + self.move["dth"][j].detach() - b["th"][i]
                for v in s.values():
                    v.requires_grad_(True)
                o, (y, m) = torch.optim.Adam([{"params": [s["dqh"], s["dth"]], "lr": 1e-2}, {"params": [s["gp"], s["gr"]], "lr": 5e-3}]), self.truth(i, 0.25)
                for _ in range(120):
                    e = ((self.shoot(self.placed(i, s), 0.25)[0] - y).abs().mean(-1) * (0.2 + m)).mean()
                    e.backward()
                    o.step()
                    o.zero_grad()
                if best is None or float(e) < best[0]:
                    best = float(e), {k: v.detach() for k, v in s.items()}
            with torch.no_grad():
                for k in ("dqh", "dth", "gr", "gp", "coef"):
                    self.move[k][i] = best[1][k]
            done.append(i)
        self.forget()
        log(f"{len(lost)} frames without face points followed by the picture")

    def forget(self):
        for g in (self.room, self.person, self.move):
            for v in g.values():
                v.grad = None

    def leave_out_unseen(self):
        """What too few frames looked at is dropped rather than guessed, and so is what is too faint to see."""
        with self.torch.no_grad():
            seen = self.torch.zeros(self.nr, device="mps")
            for i in self.train:
                x = self.placed(i, self.state(i), only="room")[0]
                u, v = x[:, 0] / x[:, 2] * self.k[0, 0] + self.k[0, 2], x[:, 1] / x[:, 2] * self.k[1, 1] + self.k[1, 2]
                seen += (x[:, 2] > 0) & (u > 0) & (u < self.wide) & (v > 0) & (v < self.high)
            keep = seen >= max(3, 0.03 * len(self.train))
            clear = lambda g, n: self.torch.sigmoid(g["logit_opac"][:n]) > FAINT
            keep &= clear(self.room, self.nr)
            self.room = {k: v[:self.nr][keep].detach().requires_grad_(True) for k, v in self.room.items()}
            keep = clear(self.person, self.np_)
            self.person = {k: v[:self.np_][keep].detach().requires_grad_(True) for k, v in self.person.items()}
            self.nr, self.np_ = len(self.room["means"]), len(self.person["means"])

    def check(self):
        """Frames whose colours the fit never saw: only their pose and light are found, then compared. PSNR of person and room, and in how many each could be measured."""
        torch, rows = self.torch, []
        for i in self.test:
            a, b = max((q for q in self.train if q < i), default=self.train[0]), min((q for q in self.train if q > i), default=self.train[-1])
            u = (i - a) / max(1, b - a)
            s = {k: (v[a] * (1 - u) + v[b] * u).detach().clone().requires_grad_(k != "coef") for k, v in self.move.items()}
            o, half = torch.optim.Adam([{"params": [v], "lr": 2 * self.rates[k]} for k, v in s.items() if k != "coef"]), self.truth(i, 0.5)[0]
            for _ in range(60):
                (self.shoot(self.placed(i, s), 0.5)[0] - half).abs().mean().backward()
                o.step()
                o.zero_grad()
            with torch.no_grad():
                y, m = self.truth(i)
                e = ((self.shoot(self.placed(i, s))[0].clamp(0, 1) - y) ** 2).mean(-1)
                rows.append([mean_db(e, v) for v in (m > 0.5, m <= 0.5)])
                for k in s:  # it keeps its place; its light stays that of the pictures around it
                    self.move[k][i] = self.move[k][a] * (1 - u) + self.move[k][b] * u if k in ("gr", "gp") else s[k]
        self.forget()
        quality, self.many = summed(rows)
        return quality

    def save(self, where, quality):
        """scene.json and scene.bin, as viewer/scene.js reads them."""
        torch, n, many = self.torch, np.asarray, self.many
        with torch.no_grad():
            m = {k: v.detach().cpu().numpy() for k, v in self.move.items()}
            pose = lambda d, b: np.stack([self.turn(self.move[d][i], self.base[b][i]).cpu().numpy() for i in range(self.n)])
            qc, qh, qt = pose("dqc", "qc"), pose("dqh", "qh"), pose("dqt", "qt")
        at = {k: self.base[b].cpu().numpy() + m[d] for k, d, b in (("cc", "dcc", "cc"), ("th", "dth", "th"), ("tt", "dtt", "tt"))}
        known = sorted(self.world["placed"])
        fill = lambda v: over(self.n, known, v[known])
        # how far to either side it may be turned: a little past the sides the head was filmed from
        eye = np.einsum("nji,nj->ni", rotations(qh[known]), at["cc"][known] - at["th"][known])
        sides = np.ptp(np.percentile(np.arctan2(eye[:, 0], -eye[:, 2] * np.sign(-np.median(eye[:, 2]))), [5, 95]))
        parts, blob = [], b""
        for g, count, person in ((self.room, self.nr, False), (self.person, self.np_, True)):
            g = {k: v[:count].detach().cpu().numpy() for k, v in g.items()}
            solid = 1 / (1 + np.exp(-g["logit_opac"]))
            low, high = g["means"].min(0), g["means"].max(0)
            rec = np.zeros(len(solid), dtype=[("x", "<u2", 3), ("s", "u1", 3), ("o", "u1"), ("q", "i1", 4), ("c", "u1", 3), ("k", "u1"), ("b", "i1", (SHAPES, 3)), ("_", "u1", 2)] if person
                           else [("x", "<u2", 3), ("s", "u1", 3), ("o", "u1"), ("q", "i1", 4), ("c", "u1", 3), ("k", "u1"), ("_", "u1", 2)])
            rec["x"] = ((g["means"] - low) / (high - low) * 65535).round()
            rec["s"] = ((g["log_scales"] + 12) / 16 * 255).clip(0, 255).round()
            rec["o"] = (solid * 255).round()
            rec["q"] = (g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True) * 127).round()
            rec["c"] = ((g["sh"][:, 0] * C0 + 0.5 + 0.25) / 1.5 * 255).clip(0, 255).round()
            part = {"count": len(rec), "size": rec.itemsize, "low": low.tolist(), "high": high.tolist()}
            if person:
                rec["k"] = (255 / (1 + np.exp(-g["skin"]))).round()
                part["reach"] = float(np.abs(g["bas"]).max()) or 1.0
                rec["b"] = (g["bas"] / part["reach"] * 127).round()
            parts.append(part)
            blob += rec.tobytes()
        s = json.load(open(os.path.join(self.w, "stretch.json")))
        out = {"camera": s["camera"], "size": [self.wide, self.high], "lens": [self.k[0, 0], self.k[1, 1], self.k[0, 2], self.k[1, 2]], "shapes": SHAPES, "limit": round(float(np.clip(0.2 + sides / 2, 0.25, 0.6)), 3),
               "t": np.load(os.path.join(self.w, "times.npy")).round(4).tolist(), "room": parts[0], "person": parts[1],
               "held_out_db": {"person": round(float(quality[0]), 2), "room": round(float(quality[1]), 2)}, "measured": {"person": many[0], "room": many[1]},
               "shown": bool(quality[0] >= WORTH_SHOWING and many[0] >= max(ENOUGH, len(self.test) / 2)),
               **{k: fill(n(v)).round(5).tolist() for k, v in {"qc": qc, "qh": qh, "qt": qt, **at, "coef": m["coef"], "light_room": m["gr"], "light_person": m["gp"]}.items()}}
        write(os.path.join(where, "scene.bin"), blob)
        write(os.path.join(where, "scene.json"), json.dumps(out, allow_nan=False).encode())
        return out


def mean_db(e, on):
    """PSNR where `on` is true, or None where that is too little to measure"""
    return -10 * math.log10(max(1e-9, float(e[on].mean()))) if int(on.sum()) > SEEN else None


def summed(rows):
    """The mean of each column over the pictures in which it was measured, 0 where it never was, and in how many it was"""
    had = [[v for v in c if v is not None] for c in zip(*rows)] or [[], []]
    return [float(np.mean(c)) if c else 0.0 for c in had], [len(c) for c in had]


def write(name, blob):
    with open(name + ".part", "wb") as f:
        f.write(blob)
    os.replace(name + ".part", name)


def fit(d, w, out=None):
    s = Scene(w)
    s.fit(STEPS)
    q = s.check()
    log(f"held-out frames: person {q[0]:.1f} dB in {s.many[0]}, room {q[1]:.1f} dB in {s.many[1]} of {len(s.test)}")
    s.save(out or os.path.join(d, "work"), q)


# ---------- the job ----------


def learned_depth(w):
    """Depth Anything 3 on every frame, only as a guide to where surfaces are. A few at a time, spread over the
    whole stretch, because its memory grows with the square of how many it sees together."""
    files, folder = pictures(w), os.path.join(w, "depth")
    rounds, depth = math.ceil(len(files) / AT_ONCE), {}
    for r in range(rounds):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        pick = list(range(r, len(files), rounds))
        for i in pick:
            os.link(files[i], os.path.join(folder, os.path.basename(files[i])))
        run(".venv-sfm", "depth_job.py", folder)
        with np.load(os.path.join(folder, "depth.npz")) as z:
            depth.update(zip(pick, z["depth"].astype(np.float32)))
    shutil.rmtree(folder)
    np.savez(os.path.join(w, "depth.part.npz"), depth=[depth[i] for i in sorted(depth)], shots=sorted(depth))
    os.replace(os.path.join(w, "depth.part.npz"), os.path.join(w, "depth.npz"))


HUNG = 3600  # seconds a program may run; time that server.py holds it still does not count


RUNNING = set()  # every program now at work: two or three run side by side


def stop_all():
    for p in list(RUNNING):
        if p.poll() is None:
            p.kill()


def run(venv, *command):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "12" if command[0] in WIDE else "4"), VECLIB_MAXIMUM_THREADS=os.environ.get("VECLIB_MAXIMUM_THREADS", "4"))
    p = subprocess.Popen([os.path.join(HERE, venv, "bin", "python"), os.path.join(HERE, command[0]), *command[1:]], stdout=sys.stderr, stderr=subprocess.PIPE, text=True, env=env)
    RUNNING.add(p)
    ran = 0.0
    while True:
        t = time.monotonic()
        try:
            said = [x for x in p.communicate(timeout=1)[1].splitlines() if x.strip()]
            break
        except subprocess.TimeoutExpired:
            # held still, this loop stands still too, and the whole pause is one long turn of it
            ran += min(time.monotonic() - t, 2)
            if ran > HUNG:
                p.kill()
                p.communicate()
                raise SystemExit(f"{command[0]} did not finish within {HUNG} s")
    RUNNING.discard(p)
    if p.returncode < 0:  # stopped from outside, for memory say: the next try goes on from here
        stop_all()
        raise InterruptedError(f"{command[0]} was stopped")
    if p.returncode:
        raise SystemExit(said[-1] if said else f"{command[0]} failed")
    return said


STAGES = [("stretch.json", ".venv-vitals", find), ("times.npy", ".venv-scene", frames), ("path.npz", ".venv-scene", path), ("faces.npz", ".venv-vitals", faces), ("depth.npz", None, None), (None, ".venv-scene", fit)]


WIDE = ("scene/path.py", "scene/wallpath.py", "scene/tiewall.py")  # these are all matching of pictures, on the processor
# The whole recording from both cameras: programs in scene/, each reading what the ones before it left in the
# folder. Those marked False only make the person better, each building on the one before; those marked None stand
# alone. The scene goes on without either. Those in BESIDE run beside the rest, from the first program named there until the second needs them.
WHOLE = [
    (".venv", "scene/film.py", True), (".venv-vitals", "scene/marks.py", True), (".venv", "scene/codes.py", None), (".venv-scene", "scene/people.py", True), (".venv-scene", "scene/parts.py", None),
    (".venv-scene", "scene/path.py", True), (".venv-scene", "scene/tie.py", True), (".venv-scene", "scene/wallpath.py", None), (".venv-scene", "scene/tiewall.py", None), (".venv-scene", "scene/even.py", None),
    (".venv-vitals", "scene/head.py", True),
    (".venv", "scene/depth.py", True), (".venv-scene", "scene/scale.py", True), (".venv-scene", "scene/reflected.py", None),
    (".venv-scene", "scene/wallside.py", None),
    (".venv-scene", "headmodel.py", False), (".venv-david", "scene/shape.py", False), (".venv-scene", "scene/refine.py", False),
    (".venv-david", "scene/relief.py", False), (".venv-scene", "scene/track.py", False),
    (".venv-scene", "scene/fit.py", True), (".venv-scene", "scene/export.py", True),
]
BESIDE = {"scene/codes.py": ("scene/film.py", "scene/tie.py"), "scene/depth.py": ("scene/film.py", "scene/even.py"), "scene/parts.py": ("scene/people.py", "scene/even.py")}
# Both cameras as one rig, the mirror as more cameras: better wherever it works, and nothing in it assumes a head. The
# mouth and eyes come out better in fit.py, so join.py puts that head on this body. Without the rig, or below WORTH_SHOWING, all of it is fit.py's.
HELD = os.environ.get("ALETHES_HELD_ROOM", "1") != "0"  # the room by room.py; 0 leaves it to fit.py, as before
# a whole person learned from many people, fitted to this one: the start of the body, and what no picture shows of it. Without it the unseen is filled in from beside it
LEARNED = [(".venv-scene", "scene/pick.py"), (".venv-person", "scene/person.py"), (".venv-scene", "scene/drawface.py"), (".venv-vitals", "scene/facemarks.py"), (".venv-scene", "scene/dress.py")]
RIG = [(".venv-scene", "scene/views.py"), *[(".venv-scene", "scene/room.py")] * HELD, (".venv-scene", "scene/stand.py"), (".venv-body", "scene/bodies.py"), (".venv-pose", "scene/hands.py"), (".venv-scene", "scene/bodyfit.py"), (".venv-scene", "scene/lay.py"), *LEARNED, (".venv-scene", "scene/net.py"), (".venv-scene", "scene/netexport.py")]
EXTRA = ("scene/bodies.py", "scene/bodyfit.py", "scene/lay.py")  # without the skeleton the body goes as one piece from the shoulders down
COVER = 0.7  # how much of the person must be drawn: in the dark an empty picture is nearly right
BETTER = {"scene/hands.py": "the body model's own hands are used", "scene/room.py": "fit.py makes the room as well"}  # each only makes the pictures say more
# net.py makes the body alone: trained against fit.py's room, its own hung loose in every recording. Only where fit.py has nothing to show does it make one.
OWN_ROOM = [("scene/net.py", "alone=0", "steps=12000"), ("scene/glassmap.py",), ("scene/netexport.py",)]
SHOWN = ("wall.jpg", "wallmask.png", "scene.bin", "scene.json")


def called_flat(d):
    """Whether the examination found a flat face. A model of heads, or depth learned from heads, would make it round."""
    try:
        with open(os.path.join(d, "report.json")) as f:
            return any(q.get("name") == "solid_face" and q.get("result") == "contradicts" for q in (json.load(f).get("content") or {}).get("signals") or [])
    except (OSError, ValueError):
        return False


MADE = 4  # raised when scenes made before should be made anew; the old one is shown until then


def older(done):
    """Whether an earlier version of these programs made a scene"""
    try:
        with open(done) as f:
            return json.load(f).get("made", 1) < MADE
    except (OSError, ValueError):
        return True


def outdated(d, done):
    """Whether a scene was made while the face was thought to be a head and no longer is, or the other way round"""
    try:
        with open(done) as f:
            return bool(json.load(f).get("flat_face", False)) != called_flat(d)
    except (OSError, ValueError):
        return True


def step(w, venv, program, *more, after=()):
    """One program, unless an earlier try got through it"""
    done = os.path.join(w, os.path.basename(program)[:-3] + ".done")
    if os.path.exists(done):
        return
    t = time.time()
    told = run(venv, program, *more, w, *after)
    open(done, "w").close()
    log(f"{program} done in {time.time() - t:.0f} s", *(x for x in told if x.startswith("KEPT OUT")))


def rig(w, roomed=None):
    """Whether the programs in RIG made a body worth showing. `roomed` is told when the room is made, or will not be"""
    skip, plain, hands = False, False, None
    with ThreadPoolExecutor(1) as pool:
        for venv, program in RIG:
            learned = (venv, program) in LEARNED
            if skip and program in EXTRA or learned and (skip or plain):
                continue
            try:
                if program == "scene/bodies.py":  # both only look at the pictures
                    hands = pool.submit(step, w, *next(x for x in RIG if x[1] == "scene/hands.py"))
                if program == "scene/hands.py":
                    hands.result()
                else:
                    step(w, venv, program)
            except (SystemExit, OSError) as e:
                if isinstance(e, InterruptedError):
                    raise
                dressed = os.path.join(w, "views", "dressed.npz")
                if learned or program == "scene/net.py" and os.path.exists(dressed):
                    log(f"{program} failed, the body is made from the pictures alone: {e}")
                    plain = True
                    if os.path.exists(dressed):
                        os.remove(dressed)
                    if learned:
                        continue
                    try:
                        step(w, venv, program)
                        continue
                    except (SystemExit, OSError) as again:
                        if isinstance(again, InterruptedError):
                            raise
                        e = again
                if program in BETTER:
                    log(f"{program} failed, {BETTER[program]}: {e}")
                    continue
                if program in EXTRA:
                    log(f"{program} failed, no skeleton: {e}")
                    skip = True
                    for x in ("body.npz", "skin.npz"):
                        if os.path.exists(os.path.join(w, "views", x)):
                            os.remove(os.path.join(w, "views", x))
                    continue
                log(f"{program} failed, the older fit is used: {e}")
                return False
            finally:
                if program == "scene/room.py" and roomed:
                    roomed.set()
    return fine(w, WORTH_JOINING)


def measured(made):
    """Whether the person was in enough of the pictures the score is from"""
    return "person" in made["held_out_db"] and ("scores" not in made or sum(v[2] for k, v in made["scores"].items() if k.startswith("person")) >= ENOUGH)


def fine(w, least=WORTH_SHOWING):
    with open(os.path.join(w, "net", "scene.json")) as f:
        made = json.load(f)
    if not measured(made):
        log("the person was measured in too few held-out frames")
        return False
    if not all(v >= least for v in made["held_out_db"].values()):  # nor what is no number
        log(f"held-out frames come back at {made['held_out_db']} dB, which is too little")
        return False
    if not made.get("cover", 1.0) >= COVER:
        log(f"only {made['cover']:.2f} of the person in held-out frames is drawn at all")
        return False
    return True


def files_of(w, folder):
    """What the viewer takes. The scene's own file last: it says that the others are there"""
    return [os.path.join(w, folder, x) for x in SHOWN if os.path.exists(os.path.join(w, folder, x))]


def with_room(w):
    """The rig's scene with a room of its own, for want of fit.py's: its files, or None"""
    try:
        for program, *after in () if os.path.exists(os.path.join(w, "own_room.done")) else OWN_ROOM:
            told = run(".venv-scene", program, w, *after)
            log(f"{program} done, now with a room", *(x for x in told if x.startswith("KEPT OUT")))
        open(os.path.join(w, "own_room.done"), "w").close()
    except (SystemExit, OSError) as e:
        if isinstance(e, InterruptedError):
            raise
        log(f"nor does the new fit make a room: {e}")
        return None
    return files_of(w, "net") if fine(w) else None


def whole(d, w, flat):
    """The scene over the whole recording. Its files, or the reason there is none."""
    skip, other, roomed, beside = False, None, None, {}
    os.makedirs(w, exist_ok=True)
    more = lambda program: ([d] if program in ("scene/film.py", "scene/marks.py", "scene/codes.py") else [])

    def failed(program, needed, e):
        """What a program that failed costs: the reason to stop, or None to go on"""
        nonlocal skip
        if isinstance(e, InterruptedError):
            raise e
        if needed:
            return f"{program}: {e}"
        skip = skip or needed is False
        log(f"{program} left out: {e}")

    with ThreadPoolExecutor(4) as pool:
        new = lambda: bool(other and other.result())
        for venv, program, needed in WHOLE:
            for late in [q for q, (_, until) in BESIDE.items() if until == program and q in beside]:
                try:
                    beside.pop(late).result()
                except (SystemExit, OSError) as e:
                    if why := failed(late, next(x[2] for x in WHOLE if x[1] == late), e):
                        return None, why
            if program in BESIDE:
                continue
            if program == "headmodel.py" and not flat:  # what follows serves the older fit alone, and neither needs the other
                if os.path.exists(os.path.join(w, "headpose.npz")):
                    put_aside(os.path.join(w, "headpose.npz"), os.path.join(w, "headpose0.npz"))  # before both read it
                roomed = threading.Event() if HELD else None
                other = pool.submit(rig, w, roomed)
                other.add_done_callback(lambda _: roomed and roomed.set())
            if needed is False and (flat or skip):
                continue
            if program == "scene/fit.py" and roomed:
                roomed.wait()  # it puts the person before the room made there
            try:
                step(w, venv, program, *more(program), after=["flat=1"] if flat and program == "scene/fit.py" else [])
            except (SystemExit, OSError) as e:
                if why := failed(program, needed, e):
                    files = with_room(w) if new() else None
                    return files, None if files else why
            beside |= {q: pool.submit(step, w, v, q, *more(q)) for v, q, _ in WHOLE if q in BESIDE and BESIDE[q][0] == program and not (flat and q == "scene/parts.py")}  # the parts serve the rig alone
        body = new()
    with open(os.path.join(w, "fit", "scene.json")) as f:
        made = json.load(f)
    if not all(v >= WORTH_SHOWING for v in made["held_out_db"].values()) or not measured(made):
        files = with_room(w) if body else None
        return files, None if files else f"held-out frames come back at {made['held_out_db']} dB" + ("" if measured(made) else ", the person in too few of them")
    if body:
        try:
            log(*run(".venv-scene", "scene/join.py", w))
            return files_of(w, "both"), None
        except (SystemExit, OSError) as e:
            if isinstance(e, InterruptedError):
                raise
            log(f"scene/join.py failed, the older fit is shown whole: {e}")
    return files_of(w, "fit"), None


def stretch(d, w, out):
    """The present best view of a person for up to ten seconds, from one camera: for recordings the whole cannot be made of."""
    t = time.time()
    for made, venv, stage in STAGES:
        if made and os.path.exists(os.path.join(w, made)):
            continue
        if stage is None:
            learned_depth(w)
        else:
            told = run(venv, "scene3d.py", stage.__name__, d, w, *([out] if stage is fit else []))
            log(*(x for x in told if x[:1].isdigit() or x.startswith(("head", "camera", "room", "held", "step"))), sep="\n")
        log(f"{stage.__name__ if stage else 'depth'} done at {time.time() - t:.0f} s")
        if made == "stretch.json" and not json.load(open(os.path.join(w, made)))["camera"]:
            raise SystemExit("no stretch of video shows a person up close for two seconds")


def main(d, out=None):
    d = os.path.abspath(d)
    out = os.path.abspath(out) if out else os.path.join(d, "work")
    done, w = os.path.join(out, "scene.json"), os.path.join(out, "scene")
    if os.path.exists(done) and not outdated(d, done) and not older(done):
        return
    os.makedirs(w, exist_ok=True)
    alone = open(os.path.join(w, "lock"), "w")
    try:
        fcntl.flock(alone, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("already being made")
    flat = called_flat(d)
    try:
        failed, made_for = os.path.join(w, "whole.failed"), os.path.join(w, "made_for.json")
        if not os.path.exists(made_for) or open(made_for).read() != json.dumps({"flat_face": flat}):  # what an earlier try left was for another face
            for x in os.listdir(w):
                if x != "lock":
                    x = os.path.join(w, x)
                    shutil.rmtree(x) if os.path.isdir(x) else os.remove(x)
            write(made_for, json.dumps({"flat_face": flat}).encode())
        if not os.path.exists(failed):
            files, why = whole(d, os.path.join(w, "whole"), flat)
            if called_flat(d) != flat:  # examined again meanwhile, and found another face than this was made for
                shutil.rmtree(w)
                alone.close()
                return main(d, out)
            if files:
                if os.path.exists(done):
                    os.remove(done)
                for f in files:
                    with open(f, "rb") as g:
                        data = g.read()
                    if os.path.basename(f) == "scene.json":  # which face it was made for: a new examination may think otherwise
                        data = json.dumps(json.loads(data) | {"flat_face": flat, "made": MADE}).encode()
                    write(os.path.join(out, os.path.basename(f)), data)
            else:
                log(f"not from the whole recording: {why}")
                open(failed, "w").close()
        if os.path.exists(failed):
            if flat:  # this way has learned depth alone to go by, and that makes a head of a photo
                raise SystemExit("the face was found flat, and the short way cannot keep it so")
            stretch(d, w, out)
            with open(done) as f:
                write(done, json.dumps(json.load(f) | {"flat_face": flat, "made": MADE}).encode())
    except SystemExit as e:
        # a recording this cannot be done for is not tried again
        write(done, json.dumps({"shown": False, "why": str(e), "flat_face": flat, "made": MADE}).encode())
        log(f"no scene: {e}")
    except InterruptedError:
        alone.close()  # the next try may come from this same program
        raise
    shutil.rmtree(w)


if __name__ == "__main__":
    stages = {f.__name__: f for _, _, f in STAGES if f}
    if len(sys.argv) > 3 and sys.argv[1] in stages:
        stages[sys.argv[1]](*sys.argv[2:])
    else:
        main(*sys.argv[1:])
