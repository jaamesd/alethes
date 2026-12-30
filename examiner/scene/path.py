"""Where the phone was, up to scale: matched room points over direct frames of both cameras, and frames seen in the mirror placed as flipped views.

.venv-scene: path.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, glob, shutil, time, numpy as np, cv2, pycolmap as P
from scene import attempts
from scene.frame import filmed, lens_cover

P.set_random_seed(0)
CORES = int(os.environ.get("OMP_NUM_THREADS", 4))  # left alone, colmap takes every core
w = sys.argv[1]
c = w + "/path"
shutil.rmtree(c, ignore_errors=True)
os.makedirs(c + "/im/direct_f")
for s in ("direct_b", "mirror_f", "mirror_b"):
    os.makedirs(f"{c}/im/{s}")
Z = np.load(w + "/marks.npz")
S = np.load(w + "/side.npz")
n = len(np.load(w + "/times.npz")["t"])
cams = [k for k in "fb" if k + "_k" in Z]
t0 = time.time()
db = c + "/db.db"
names = {}
COVER = {k: lens_cover(w, k) for k in cams}
with np.load(w + "/times.npz") as t_:
    ZOOM = t_["zoomed"] if "zoomed" in t_.files else np.ones((2, n))  # the finger shrank with the picture
for k in cams:
    for i in range(n):
        kind = "direct" if S[k + "_direct"][i] else "mirror"
        im = cv2.imread(f"{w}/images/{k}{i:04d}.jpg")
        m = cv2.imread(f"{w}/person/{k}{i:04d}.png", 0)
        m = np.maximum(m, cv2.imread(f"{w}/person/rough_{k}{i:04d}.png", 0)) if kind == "mirror" else m
        m = np.where(cv2.dilate(m, np.ones((25, 25), np.uint8)) > 40, 0, 255).astype(np.uint8)
        if COVER[k] is not None:
            m[~filmed(ZOOM["fb".index(k), i], Z[k + "_k"][:2, 2], m.shape[::-1], cover=COVER[k])] = 0
        if kind == "mirror":
            im, m = im[:, ::-1], m[:, ::-1]
        f = f"{kind}_{k}/{i:04d}.png"
        cv2.imwrite(f"{c}/im/{f}", im)
        os.makedirs(f"{c}/mk/{kind}_{k}", exist_ok=True)
        cv2.imwrite(f"{c}/mk/{f}.png", m)
        names[f] = (k, i, kind)
ks = {}
for k in cams:
    K = Z[k + "_k"]
    W, H = Z[k + "_size"]
    for kind in ("direct", "mirror"):
        L = [f for f, v in names.items() if v[0] == k and v[2] == kind]
        if not L:
            continue
        cx = K[0, 2] if kind == "direct" else W - 1 - K[0, 2] + 0.0
        ks[k, kind] = np.array([[K[0, 0], 0, cx], [0, K[1, 1], K[1, 2]], [0, 0, 1]])
        r = P.ImageReaderOptions(camera_model="PINHOLE", camera_params=f"{K[0,0]},{K[1,1]},{cx},{K[1,2]}", mask_path=c + "/mk")
        e = P.FeatureExtractionOptions()
        e.sift.max_num_features, e.sift.peak_threshold, e.num_threads = 5000, 0.0025, CORES
        P.extract_features(db, c + "/im", image_names=L, camera_mode=P.CameraMode.PER_FOLDER, reader_options=r, extraction_options=e)
print("features", round(time.time() - t0), "s", flush=True)
D = [f for f, v in names.items() if v[2] == "direct"]
Mi = [f for f, v in names.items() if v[2] == "mirror"]
pairs = (
    [(a, b) for q, a in enumerate(D) for b in D[q + 1 :]]
    + [(a, b) for a in Mi for b in D[::3]]
    + [
        (a, b)
        for q, a in enumerate(Mi)
        for b in Mi[q + 1 :]
        if names[a][0] == names[b][0] and abs(names[a][1] - names[b][1]) <= 24 and (abs(names[a][1] - names[b][1]) <= 6 or (names[a][1] + names[b][1]) % 4 == 0)
    ]
)
open(c + "/pairs.txt", "w").write("\n".join(" ".join(p) for p in pairs))
o = P.ImportedPairingOptions()
o.match_list_path = c + "/pairs.txt"
m = P.FeatureMatchingOptions()
m.num_threads = CORES
attempts.in_order(db)
v_ = P.TwoViewGeometryOptions()
v_.ransac.random_seed = 0
P.match_image_pairs(db, matching_options=m, pairing_options=o, verification_options=v_)
print(len(pairs), "pairs", round(time.time() - t0), "s", flush=True)
os.makedirs(c + "/out")


def one_by_one(ang):
    return attempts.best(db, c + "/im", c + "/out", D, {f: Z[names[f][0] + "_gyro"][names[f][1]] for f in D}, matches=12, angle=ang, inliers=12)


def at_once():  # places pictures the other way cannot reach, but ties them less well: TRIED-3D.md
    o = P.GlobalPipelineOptions()
    o.image_names, o.min_num_matches, o.random_seed = D, 12, 0
    o.num_threads = o.mapper.num_threads = CORES
    q = o.mapper.bundle_adjustment
    q.refine_focal_length = q.refine_principal_point = q.refine_extra_params = False
    m = max(P.global_mapping(db, c + "/im", c + "/all", o).values(), key=lambda m: m.num_reg_images())
    o = P.IncrementalPipelineOptions()  # it keeps few points; with the cameras placed, the rest of the matches give more
    o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False
    o.min_num_matches, o.random_seed, o.num_threads = 12, 0, CORES
    return P.triangulate_points(m, db, c + "/im", c + "/more", clear_points=True, options=o, refine_intrinsics=False)


best = None
for ang in (4.0, 2.0, 1.0):
    r = one_by_one(ang)
    best = max([m for m in (best, r) if m is not None], key=lambda m: m.num_reg_images(), default=None)
    if best is not None and best.num_reg_images() > 0.6 * len(D):
        break
else:
    try:
        os.makedirs(c + "/all"), os.makedirs(c + "/more")
        m = at_once()
        print("one by one", best.num_reg_images() if best else 0, "pictures, all at once", m.num_reg_images())
        best = m if best is None or m.num_reg_images() > best.num_reg_images() else best
    except Exception as e:
        print("all at once failed:", e)
if best is None:
    raise SystemExit("the phone moved too little, or the room shows too little, to place the camera")
rec = best
print("path from", rec.num_reg_images(), "pictures,", rec.num_points3D(), "points", round(time.time() - t0), "s", flush=True)
pose = {}
X3 = {}
for im in rec.images.values():
    if im.has_pose:
        M = im.cam_from_world().matrix()
        k, i, _ = names[im.name]
        pose[k, i] = (M[:, :3], M[:, 3], 1e9)
        X3[im.name] = im
print(
    "direct placed",
    {k: sum(1 for q in pose if q[0] == k) for k in cams},
    "of",
    {k: int(S[k + "_direct"].sum()) for k in cams},
    "err px %.2f" % rec.compute_mean_reprojection_error(),
)
B = P.Database.open(db)
ids = {im.name: im.image_id for im in B.read_all_images()}
virt = {}
vo = []
pid = {q: j for j, q in enumerate(rec.points3D)}
for f in Mi:
    a = ids[f]
    xy = B.read_keypoints(a)[:, :2]
    u, v, pp = [], [], []
    for g, im in X3.items():
        try:
            tv = B.read_two_view_geometry(a, ids[g]).inlier_matches
        except Exception:
            continue
        for p, q in tv:
            pt = im.points2D[int(q)]
            if pt.has_point3D():
                u.append(xy[int(p)])
                v.append(rec.points3D[pt.point3D_id].xyz)
                pp.append(pid[pt.point3D_id])
    if len(u) < 15:
        continue
    u, v = np.array(u, np.float64), np.array(v)
    k, i, _ = names[f]
    try:
        ok, rv, tv, inl = cv2.solvePnPRansac(v, u, ks[k, "mirror"], None, reprojectionError=5, iterationsCount=2000, flags=cv2.SOLVEPNP_AP3P)
    except cv2.error:
        continue
    if ok and inl is not None and len(np.unique(u[inl[:, 0]].round(), axis=0)) >= 12:
        rv, tv = cv2.solvePnPRefineLM(v[inl[:, 0]], u[inl[:, 0]], ks[k, "mirror"], None, rv, tv)
        virt[k, i] = (cv2.Rodrigues(rv)[0], tv[:, 0], len(np.unique(u[inl[:, 0]].round(), axis=0)))
        vo += [(cams.index(k), i, *u[j], pp[j]) for j in inl[:, 0]]
print(
    "mirror views placed",
    {k: sum(1 for q in virt if q[0] == k) for k in cams},
    "of",
    {k: int((~S[k + "_direct"]).sum()) for k in cams},
    "points used",
    np.round(np.percentile([v[2] for v in virt.values()], [10, 50, 90])) if virt else "",
)
pts = np.array([p.xyz for p in rec.points3D.values()])
uv, xyz, at, do = [], [], [], []
for g, im in X3.items():
    k, i, _ = names[g]
    for p in im.points2D:
        if p.has_point3D():
            uv.append(p.xy)
            xyz.append(rec.points3D[p.point3D_id].xyz)
            at.append((cams.index(k), i))
            do.append((cams.index(k), i, *p.xy, pid[p.point3D_id]))
# tracks among the mirror-side views, in flipped pixels: things seen directly there and things seen in the glass
par = {}


def root(a):
    while par.setdefault(a, a) != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


KP = {f: B.read_keypoints(ids[f])[:, :2] for f in Mi}
ms = set(Mi)
for a, b in pairs:
    if a in ms and b in ms:
        try:
            tv = B.read_two_view_geometry(ids[a], ids[b]).inlier_matches
        except Exception:
            continue
        if len(tv) >= 20:
            for q, r_ in tv:
                par[root((a, int(q)))] = root((b, int(r_)))
tr = {}
for a in list(par):
    tr.setdefault(root(a), []).append(a)
mt = []
j = 0
for L in tr.values():
    if len({f for f, _ in L}) == len(L) >= 4:
        mt += [(cams.index(names[f][0]), names[f][1], *KP[f][q], j) for f, q in L]
        j += 1
print("mirror-side tracks", j)
sv = lambda D_: dict(
    key=np.array([(cams.index(k), i) for k, i in D_]),
    R=np.array([v[0] for v in D_.values()]),
    t=np.array([v[1] for v in D_.values()]),
    n=np.array([v[2] for v in D_.values()]),
)
np.savez(
    w + "/path.npz",
    **{"d_" + a: b for a, b in sv(pose).items()},
    **{"v_" + a: b for a, b in sv(virt).items()},
    pts=pts,
    uv=uv,
    xyz=xyz,
    at=at,
    cams=cams,
    do=do,
    vo=vo,
    mt=mt,
)
print("done", round(time.time() - t0), "s")
