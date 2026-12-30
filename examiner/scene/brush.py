"""The room by Brush (Apache-2.0, github.com/ArthurBrussee/brush): an ordinary Gaussian trainer, given the pictures in which
the room was filmed directly, without the person, and the path the phone took. Used by fit.py, which then fits only the person."""

import os
import shutil
import subprocess

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.environ.get("ALETHES_BRUSH") or os.path.join(HERE, "..", "third_party", "brush", "brush_app")
C0 = 0.28209479177387814


def wxyz(R):
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q[:] = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        a = int(np.argmax(np.diag(R)))
        b, c = (a + 1) % 3, (a + 2) % 3
        s = 2 * np.sqrt(1 + R[a, a] - R[b, b] - R[c, c])
        q[0], q[1 + a], q[1 + b], q[1 + c] = (R[c, b] - R[b, c]) / s, s / 4, (R[b, a] + R[a, b]) / s, (R[c, a] + R[a, c]) / s
    return q


def dataset(at, pictures, cloud):
    """`pictures`: dicts of name, im (H, W, 3 as 0 to 1), use (H, W, true where the room was filmed), K, R (camera to room), C"""
    for a in ("images", "masks", "sparse/0"):
        os.makedirs(os.path.join(at, a))
    cams, poses = [], []
    for n, f in enumerate(pictures, 1):
        cv2.imwrite(f"{at}/images/{f['name']}.png", (f["im"][:, :, ::-1] * 255).round().clip(0, 255).astype(np.uint8))
        cv2.imwrite(f"{at}/masks/{f['name']}.png", f["use"].astype(np.uint8) * 255)
        h, w = f["use"].shape
        K = f["K"]
        cams.append(f"{n} PINHOLE {w} {h} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}")
        poses += [" ".join(map(str, [n, *wxyz(f["R"].T), *(-f["R"].T @ f["C"]), n, f["name"] + ".png"])), ""]
    points = [f"{n} {a[0]} {a[1]} {a[2]} {' '.join(str(int(v)) for v in (a[3:6] * 255).clip(0, 255))} 1" for n, a in enumerate(cloud, 1)]
    for name, rows in (("cameras", cams), ("images", poses), ("points3D", points)):
        with open(f"{at}/sparse/0/{name}.txt", "w") as g:
            g.write("\n".join(rows) + "\n")


def glimpsed(pictures, cloud, near=0.08, size=0.04, by=3):
    """Points to start from on what only the mirror showed, where `by` pictures or more measured something and `cloud` has none within `near`.
    The trainer grows outward from its first points, so a plain floor on which nothing was tracked stayed black though it was filmed.
    `pictures` as for dataset(), with depth: metres at half size, 0 where unknown"""
    x, c, of = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0, int)]
    for n, f in enumerate(pictures):
        K, z = f["K"], f["depth"]
        v, u = np.mgrid[2 : z.shape[0] : 4, 2 : z.shape[1] : 4]
        z = z[v, u]
        s = (z > 0.08) & f["use"][2 * v, 2 * u]
        ray = np.stack([(2 * u + 1 - K[0, 2]) / K[0, 0], (2 * v + 1 - K[1, 2]) / K[1, 1], np.ones(z.shape)], -1)
        x.append((ray * z[..., None])[s] @ f["R"].T + f["C"])
        c.append(f["im"][2 * v, 2 * u][s])
        of.append(np.full(int(s.sum()), n))
    x, c, of = map(np.concatenate, (x, c, of))
    if not len(x):
        return np.zeros((0, 6))
    _, at, many = np.unique(np.floor(x / size).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    at = at.ravel()
    ok = np.bincount(np.unique(np.c_[at, of], axis=0)[:, 0], minlength=len(many)) >= by
    mean = np.stack([np.bincount(at, q) / many for q in np.c_[x, c].T], 1)[ok]
    return mean[cKDTree(cloud[:, :3]).query(mean[:, :3])[0] > near] if len(mean) else mean


def ply(path):
    """the pieces of a Gaussian .ply file"""
    with open(path, "rb") as f:
        names, n = [], 0
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line.startswith("property"):
                kind, name = line.split()[1:]
                assert kind in ("float", "float32"), line
                names.append(name)
        v = np.frombuffer(f.read(4 * n * len(names)), "<f4").reshape(n, len(names))
    g = lambda *a: v[:, [names.index(q) for q in a]].copy()
    r = dict(
        means=g("x", "y", "z"), log_scales=g("scale_0", "scale_1", "scale_2"), quats=g("rot_0", "rot_1", "rot_2", "rot_3"), logit_opac=g("opacity")[:, 0], sh=g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    )
    ok = np.isfinite(v).all(1) & (r["logit_opac"] > -4)
    return {k: a[ok] for k, a in r.items()}


def room(folder, pictures, cloud, steps=7000, most=200000, seed=0):
    at = os.path.join(folder, "brush")
    shutil.rmtree(at, ignore_errors=True)
    cloud = cloud[np.random.default_rng(seed).permutation(len(cloud))[:100000]]
    dataset(at, pictures, cloud)
    told = subprocess.run(
        [APP, at, "--total-steps", str(steps), "--sh-degree", "0", "--max-splats", str(most), "--max-resolution", "1280", "--export-every", str(steps)]
        + ["--export-path", at, "--export-name", "room.ply", "--seed", str(seed), "--growth-stop-iter", str(int(steps * 0.7))],
        capture_output=True,
        text=True,
    )
    if told.returncode or not os.path.exists(at + "/room.ply"):
        raise RuntimeError(f"brush ended with {told.returncode}: {told.stderr[-600:]}")
    got = ply(at + "/room.ply")
    shutil.rmtree(at)
    return got
