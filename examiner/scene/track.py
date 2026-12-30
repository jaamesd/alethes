"""The head's pose where the face is partly out of the picture: points followed from good frames, whose depth is known.

.venv-scene: track.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, numpy as np, cv2
from scipy.spatial.transform import Rotation as Ro

from scene.split import put_aside, write_anew

w = sys.argv[1]
Z, S, P, T = (np.load(w + f) for f in ("/marks.npz", "/side.npz", "/poses.npz", "/times.npz"))
first, now = w + "/headpose1.npz", w + "/headpose.npz"
put_aside(now, first)
H = dict(np.load(first))
cams = [str(c) for c in P["cams"]]
n = len(T["t"])
pose = {tuple(int(a) for a in k): (R, t) for k, R, t in zip(H["keys"], H["Rc"], H["Tc"])}
h_, s_, d_ = np.load(w + "/head.npz"), np.load(w + "/shape.npz"), np.load(w + "/surface.npz")
own = {tuple(int(a) for a in h_["keys"][v]): q for q, v in enumerate(d_["view"])}
D, B = d_["depth"], s_["box"]
u0 = float(H["width"])


def norm_(j, uv):  # picture to straight rays
    K = Z[cams[j] + "_k"]
    q = (uv - K[[0, 1], 2]) / K[[0, 1], [0, 1]] / P["focal"][j]
    return q / (1 + P["k1"][j] * (q**2).sum(1, keepdims=True))


def even(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.GaussianBlur(g, (0, 0), 12)
    s = np.sqrt(cv2.GaussianBlur((g - m) ** 2, (0, 0), 12)) + 4
    return ((g - m) / s * 42 + 128).clip(0, 255).astype(np.uint8)  # the screen's flashes must not look like movement


new = {}
report = []
for j, c in enumerate(cams):
    W, Hh = Z[c + "_size"]
    idx = [i for i in range(n) if S[c + "_direct"][i] or S[c + "_apart"][i]]
    G = {}
    frac = {}
    for i in idx:
        m = Z[c + "_marks"][i]
        frac[i] = ((m > 6) & (m < [W - 6, Hh - 6])).all(1).mean() if np.isfinite(m[0, 0]) and (j, i) in pose else 0
    good = {i for i in idx if frac[i] >= 0.995 and (j, i) in own and D[own[j, i]].max() > 0}
    weak = [i for i in idx if i not in good]
    g = lambda i: G.setdefault(i, even(cv2.imread(f"{w}/images/{c}{i:04d}.jpg")))
    found = {i: [] for i in idx}
    for a in sorted(good):
        near = [i for i in weak if 0 < abs(i - a) <= 9]
        if not near:
            continue
        q = own[j, a]
        b = B[q]
        z = D[q]
        mask = cv2.warpAffine(
            (cv2.erode((z > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255),
            np.linalg.inv(np.r_[(b.reshape(2, 3) * 0.5), [[0, 0, 1]]])[:2],
            (int(W), int(Hh)),
            flags=cv2.INTER_NEAREST,
        )
        p = cv2.goodFeaturesToTrack(g(a), 500, 0.004, 7, mask=mask)
        if p is None:
            continue
        p = p[:, 0]
        cu, cv_ = ((p[:, 0] + 0.5) * b[0] + b[2]) / 2, ((p[:, 1] + 0.5) * b[4] + b[5]) / 2
        zz = z[cv_.astype(int).clip(0, 255), cu.astype(int).clip(0, 255)]
        ray = norm_(j, p)
        R, t = pose[j, a]
        X = (np.c_[ray, np.ones(len(p))] * zz[:, None] - t) @ R
        ok = (zz > 0) & (X[:, 1] < 0.62)
        p, X = p[ok].astype(np.float32), X[ok]
        for sg in (1, -1):
            cur = p.copy()
            live = np.ones(len(p), bool)
            i = a
            while True:
                k = i + sg
                if k not in frac or abs(k - a) > 9 or live.sum() < 12 or not any((x - a) * sg >= (k - a) * sg for x in near):
                    break
                f, s1, _ = cv2.calcOpticalFlowPyrLK(g(i), g(k), cur, None, winSize=(25, 25), maxLevel=4)
                r, s2, _ = cv2.calcOpticalFlowPyrLK(g(k), g(i), f, None, winSize=(25, 25), maxLevel=4)
                live &= (s1[:, 0] > 0) & (s2[:, 0] > 0) & (np.linalg.norm(r - cur, axis=1) < 1.2) & (f > 3).all(1) & (f < [W - 3, Hh - 3]).all(1)
                cur = f
                i = k
                if k in weak:
                    found[k].append((X[live], norm_(j, cur[live].astype(float)), abs(k - a), a))
    ref = sorted(good)
    K0 = np.array([[1000.0, 0, 0], [0, 1000, 0], [0, 0, 1]])
    for i in weak:
        L = found[i]
        if sum(len(x[0]) for x in L) < 25:
            continue
        X = np.concatenate([x[0] for x in L])
        u = np.concatenate([x[1] for x in L]) * 1000
        try:
            ok, r, t, inl = cv2.solvePnPRansac(X, u, K0, None, reprojectionError=14, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            continue
        if not ok or inl is None or len(inl) < 25:
            continue
        inl = inl[:, 0]
        r, t = cv2.solvePnPRefineLM(X[inl], u[inl], K0, None, r, t)
        e = np.linalg.norm(cv2.projectPoints(X[inl], r, t, K0, None)[0][:, 0] - u[inl], axis=1)
        R = cv2.Rodrigues(r)[0]
        old = pose.get((j, i))
        d = np.degrees(np.linalg.norm(Ro.from_matrix(old[0].T @ R).as_rotvec())) if old else -1
        # a check that owes nothing to this frame: solved from the frames before it alone and after it alone
        half = []
        for sd in (-1, 1):
            Lh = [x for x in L if (x[3] - i) * sd > 0]
            if sum(len(x[0]) for x in Lh) >= 25:
                try:
                    o2, r2, t2, i2 = cv2.solvePnPRansac(
                        np.concatenate([x[0] for x in Lh]),
                        np.concatenate([x[1] for x in Lh]) * 1000,
                        K0,
                        None,
                        reprojectionError=14,
                        iterationsCount=300,
                        flags=cv2.SOLVEPNP_EPNP,
                    )
                    if o2:
                        half.append(cv2.Rodrigues(r2)[0])
                except cv2.error:
                    pass
        gap = np.degrees(np.linalg.norm(Ro.from_matrix(half[0].T @ half[1]).as_rotvec())) if len(half) == 2 else np.nan
        if len(inl) / len(X) < 0.35:
            continue
        new[j, i] = (R, t[:, 0])
        report.append(
            (
                c,
                i,
                round(float((T["t"] if c == "f" else T["tb"])[i]), 2),
                len(inl),
                round(len(inl) / len(X), 2),
                round(float(np.median(e)), 1),
                "marks differ by %.0f deg" % d if old else "had none",
                "before/after differ %.1f" % gap,
            )
        )
for r in report:
    print(*r)
held_ = [(T["t"][i], P["R"][j][i] @ R) for (j, i), (R, _) in pose.items() if (j, i) not in new]
bad = []
for (j, i), (R, _) in new.items():
    d = [np.degrees(np.linalg.norm(Ro.from_matrix((P["R"][j][i] @ R).T @ Q).as_rotvec())) for tq, Q in held_ if abs(tq - T["t"][i]) <= 1.5]
    if len(d) >= 3 and np.median(d) > 75:
        bad.append((j, i))
for k in bad:
    del new[k]
print("tracked poses dropped as impossible", len(bad))
pose.update(new)
I = np.array(sorted({i for _, i in pose}))
Rh = []
Ch = []
for i in I:
    v = [j for j in range(len(cams)) if (j, i) in pose]
    a, _, b = np.linalg.svd(sum(P["R"][j][i] @ pose[j, i][0] for j in v))
    Rh.append(a @ np.diag([1, 1, np.linalg.det(a @ b)]) @ b)
    Ch.append(np.mean([P["C"][j][i] + u0 * P["R"][j][i] @ pose[j, i][1] for j in v], 0))
k = sorted(pose)
from scene.carry import carried

I, Rh, Ch, glass = carried(H, I, Rh, Ch)
H.update(I=I, R=Rh, C=Ch, glass=glass, keys=np.array(k), Rc=np.array([pose[q][0] for q in k]), Tc=np.array([pose[q][1] for q in k]))
write_anew(now, **H)
print("tracked", len(new), "of", sum(1 for c in cams for i in range(n) if S[c + "_direct"][i]), "direct views, instants with a head", len(I))
