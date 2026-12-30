"""Where the phone was before the mirror, from the mirror's side alone. A still room in a still mirror is a still scene behind the wall,
so wall and reflection together place the phone; the person and the phone move and are left out.

.venv-scene: wallpath.py FOLDER      after tie.py. Writes wallpath.npz: places of the pictures in their own space, and its points.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import shutil
import time

import cv2
import numpy as np
import pycolmap as P

from scene import attempts

P.set_random_seed(0)
CORES = int(os.environ.get("OMP_NUM_THREADS", 4))
w = sys.argv[1]
t0 = time.time()
S, Z, T = np.load(w + "/side.npz"), np.load(w + "/marks.npz"), np.load(w + "/poses.npz")
cams = [str(c) for c in T["cams"]]
c_ = w + "/wallpath"
shutil.rmtree(c_, ignore_errors=True)
names = {}
opt = P.FeatureExtractionOptions()
opt.sift.max_num_features, opt.sift.peak_threshold, opt.num_threads = 4000, 0.002, CORES
for j, c in enumerate(cams):
    os.makedirs(f"{c_}/im/{c}")
    os.makedirs(f"{c_}/mk/{c}")
    L = []
    for i in np.flatnonzero(~S[c + "_direct"].astype(bool) & ~(S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False)):
        im = cv2.imread(f"{w}/images/{c}{i:04d}.jpg")
        if im is None:
            continue
        g = cv2.createCLAHE(4.0, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        p = np.zeros(g.shape, np.uint8)
        for f in (f"{w}/person/{c}{i:04d}.png", f"{w}/person/rough_{c}{i:04d}.png"):
            q = cv2.imread(f, 0)
            p = p if q is None else np.maximum(p, q)
        f = f"{c}/{i:04d}.png"
        cv2.imwrite(f"{c_}/im/{f}", g)
        cv2.imwrite(f"{c_}/mk/{f}.png", np.where(cv2.dilate(p, np.ones((35, 35), np.uint8)) > 60, 0, 255).astype(np.uint8))
        names[f] = (j, i)
        L.append(f)
    if L:
        K = Z[c + "_k"]
        r = P.ImageReaderOptions(camera_model="SIMPLE_RADIAL", camera_params=f"{K[0, 0] * T['focal'][j] * T['zoom'][j]},{K[0, 2]},{K[1, 2]},{T['k1'][j]}", mask_path=c_ + "/mk")
        P.extract_features(c_ + "/db.db", c_ + "/im", image_names=L, camera_mode=P.CameraMode.PER_FOLDER, reader_options=r, extraction_options=opt)
D = list(names)
with open(c_ + "/pairs.txt", "w") as f:
    f.write("\n".join(f"{a} {b}" for q, a in enumerate(D) for b in D[q + 1 :] if names[a][0] != names[b][0] and (names[a][1] + names[b][1]) % 3 == 0 or names[a][0] == names[b][0] and (abs(names[a][1] - names[b][1]) < 10 or (names[a][1] + names[b][1]) % 3 == 0)))
o = P.ImportedPairingOptions()
o.match_list_path = c_ + "/pairs.txt"
m = P.FeatureMatchingOptions()
m.num_threads = CORES
attempts.in_order(c_ + "/db.db")
v_ = P.TwoViewGeometryOptions()
v_.ransac.random_seed = 0
P.match_image_pairs(c_ + "/db.db", matching_options=m, pairing_options=o, verification_options=v_)
print("pictures", len(D), "matched", round(time.time() - t0), "s", flush=True)
attempts.upright(c_ + "/db.db", {f: Z[cams[j] + "_gyro"][i] for f, (j, i) in names.items()}, {f: Z[cams[j] + "_k"] for f, (j, i) in names.items()})
m = attempts.best(c_ + "/db.db", c_ + "/im", c_ + "/out", D, {f: Z[cams[j] + "_gyro"][i] for f, (j, i) in names.items()}, seeds=range(8), matches=12, angle=[3.0, 1.5], inliers=15)
r = {0: m} if m is not None else {}
if not r:
    raise SystemExit(print("nothing to go by on the mirror's side"))
out = {"n": len(r)}
for q, m in enumerate(sorted(r.values(), key=lambda m: -m.num_reg_images())):
    ids, R, C, see = [], [], [], []
    num = {k: n for n, k in enumerate(m.points3D)}
    for im in m.images.values():
        if im.has_pose:
            M = im.cam_from_world().matrix()
            ids.append(names[im.name])
            R.append(M[:, :3].T)
            C.append(-M[:, :3].T @ M[:, 3])
            see += [(*names[im.name], num[x.point3D_id], *x.xy) for x in im.points2D if x.has_point3D()]
    out |= {f"ids{q}": np.array(ids), f"R{q}": np.array(R), f"C{q}": np.array(C), f"X{q}": np.array([x.xyz for x in m.points3D.values()]), f"see{q}": np.array(see), f"err{q}": m.compute_mean_reprojection_error()}
    print("part", q, "pictures", {c: sum(a == j for a, _ in ids) for j, c in enumerate(cams)}, "points", len(num), "px %.2f" % m.compute_mean_reprojection_error())
np.savez(w + "/wallpath.npz", **out)
shutil.rmtree(c_)
print("done", round(time.time() - t0), "s")
