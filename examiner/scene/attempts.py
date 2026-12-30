"""Several reconstructions of the same pictures, side by side, and the one the motion sensor agrees with best.

COLMAP places one picture after the other, and where it begins decides much. On several threads it does not even repeat itself; on one it does.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pycolmap as P
from scipy.spatial.transform import Rotation as Ro


def in_order(db):
    """Numbers the pictures by name: features are written as threads get done, and where a reconstruction begins hangs on the numbers"""
    q = sqlite3.connect(db)
    old = [i for (i,) in q.execute("select image_id from images order by name")]
    frame = dict(q.execute("select data_id, frame_id from frame_data"))
    first = 10**6  # out of the way of the numbers there are
    for step in (lambda n: first + n, lambda n: n):
        for n, i in enumerate(old, 1):
            now, to = (i if step(0) else first + n), step(n)
            for t in ("images", "keypoints", "descriptors"):
                q.execute(f"update {t} set image_id=? where image_id=?", (to, now))
            if i in frame:
                q.execute("update frame_data set data_id=? where data_id=?", (to, now))
                now = frame[i] if step(0) else first + n
                q.execute("update frames set frame_id=? where frame_id=?", (to, now))
                q.execute("update frame_data set frame_id=? where frame_id=?", (to, now))
    q.commit()
    q.close()


def lean(a, b, ka, kb, turn, K_a, K_b):
    """By how many degrees each match is turned otherwise than the pictures are. a, b: x, y and the feature's 2 x 2 shape; turn: from the one camera to the other"""
    at = lambda uv: np.c_[(uv - K_a[:2, 2]) / K_a[[0, 1], [0, 1]], np.ones(len(uv))] @ turn.T
    onto = lambda y: y[:, :2] / np.maximum(y[:, 2:], 1e-3) * K_b[[0, 1], [0, 1]]
    a, b = a[ka], b[kb]
    way = a[:, [2, 4]] / np.linalg.norm(a[:, [2, 4]], axis=1, keepdims=True)
    to = onto(at(a[:, :2] + way)) - onto(at(a[:, :2] - way))
    d = np.degrees(np.arctan2(to[:, 1], to[:, 0]) - np.arctan2(b[:, 4], b[:, 2]))
    return np.abs((d + 180) % 360 - 180)


def upright(db, turned, K, most=40, least=12):
    """Takes out matches that are turned otherwise than the motion sensor says: a frame's ornament is the same along its top and down its side.
    turned, K: by picture name"""
    q = sqlite3.connect(db)
    name = dict(q.execute("select image_id, name from images"))
    key = {i: np.frombuffer(d, np.float32).reshape(n, c).astype(float) for i, n, c, d in q.execute("select image_id, rows, cols, data from keypoints") if n}
    had = out = 0
    for pair, n, d in q.execute("select pair_id, rows, data from two_view_geometries where rows > 0").fetchall():
        j = pair % 2147483647
        i = (pair - j) // 2147483647
        if name[i] not in turned or name[j] not in turned:
            continue
        m = np.frombuffer(d, np.uint32).reshape(n, 2)
        ok = lean(key[i], key[j], m[:, 0], m[:, 1], turned[name[j]].T @ turned[name[i]], K[name[i]], K[name[j]]) < most
        had, out = had + n, out + int((~ok).sum())
        if not ok.all():
            m = m[ok] if ok.sum() >= least else m[:0]
            q.execute("update two_view_geometries set rows=?, data=? where pair_id=?", (len(m), m.tobytes(), pair))
    q.commit()
    q.close()
    print("matches turned otherwise than the motion sensor says", out, "of", had, flush=True)


def agree(m, turned):
    """How many of the pictures are turned against each other as the motion sensor says: one that is off by 3 degrees counts half, so that
    a few perfect ones do not beat many fair ones. Their middle error; points seen; how many to 3 degrees.
    turned: by picture name, the camera's turn in the sensor's frame."""
    A = [Ro.from_matrix(q.cam_from_world().matrix()[:, :3].T @ turned[q.name].T) for q in m.images.values() if q.has_pose and q.name in turned]
    if len(A) < 3:
        return 0.0, 180.0, 0, 0
    A = Ro.concatenate(A)
    M = A[len(A) // 2]
    for _ in range(25):
        e = np.degrees((M.inv() * A).magnitude())
        M = A.mean(1 / (1 + (e / max(0.5, 2 * np.median(e))) ** 2))
    e = np.degrees((M.inv() * A).magnitude())
    return float((1 / (1 + (e / 3) ** 2)).sum()), float(np.median(e)), int(m.compute_num_observations()), int((e < 3).sum())


def best(db, images, out, names, turned, seeds=(0, 1, 2, 3), **o):
    """The largest part of each attempt; the best of them"""
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    json.dump(dict(names=names, **o), open(out + "/ask.json", "w"))
    env = os.environ | {k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), db, images, out, str(s)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for s in seeds]
    failed = [s for s, r in zip(seeds, runs) if r.wait()]
    for s in failed:  # one that was killed could change which is best: once more, by itself
        shutil.rmtree(f"{out}/{s}", ignore_errors=True)
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), db, images, out, str(s)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode:
            print("attempt", s, "failed twice, exit", r.returncode, ": the result may not repeat", flush=True)
    got = []
    for s in seeds:
        for f in sorted(os.listdir(f"{out}/{s}")) if os.path.isdir(f"{out}/{s}") else []:
            if os.path.isfile(f"{out}/{s}/{f}/images.bin"):
                m = P.Reconstruction(f"{out}/{s}/{f}")
                got.append((agree(m, turned), -s, m))
    if not got:
        return None
    got.sort(key=lambda g: (g[0][0], g[0][2], g[1]))
    print("attempts, turned as the motion sensor says:", sorted((g[0][3] for g in got), reverse=True)[: len(seeds)], "of", len(names), "taken: %d, of %d placed, middle error deg %.2f" % (got[-1][0][3], got[-1][2].num_reg_images(), got[-1][0][1]), flush=True)
    return got[-1][2]


if __name__ == "__main__":
    db, images, out, seed = *sys.argv[1:4], int(sys.argv[4])
    a = json.load(open(out + "/ask.json"))
    mine = f"{out}/{seed}.db"
    shutil.copy(db, mine)
    P.set_random_seed(seed)
    o = P.IncrementalPipelineOptions()
    o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False
    o.min_num_matches, o.mapper.init_min_tri_angle, o.mapper.abs_pose_min_num_inliers = a["matches"], a["angle"][seed % len(a["angle"])] if isinstance(a["angle"], list) else a["angle"], a["inliers"]
    o.image_names, o.random_seed, o.num_threads = a["names"], seed, 1
    os.makedirs(f"{out}/{seed}")
    P.incremental_mapping(mine, images, f"{out}/{seed}", o)
    os.remove(mine)
