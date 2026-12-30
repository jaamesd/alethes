# Is the mirror where the solve says? Room points filmed both directly and in the glass: placed from the direct views alone, then looked for in the glass.
# The plane is found from half of them and tried on the other half, and moved on purpose to see how sharply they pin it.
import sys, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
for w in sys.argv[1:]:
    P = np.load(w + "/poses.npz"); Z = np.load(w + "/marks.npz"); cams = [str(c) for c in P["cams"]]
    if not len(P["mirror"]): print(w, "no mirror"); continue
    m, d = P["mirror"][:3], P["mirror"][3]
    def rays(o):
        c, i = o[:, 0].astype(int), o[:, 1].astype(int); K = np.array([Z[q + "_k"] for q in cams])[c]
        q = np.stack([(o[:, 2] - K[:, 0, 2]) / K[:, 0, 0], (o[:, 3] - K[:, 1, 2]) / K[:, 1, 1]], 1) / P["focal"][c][:, None]
        q = q / (1 + P["k1"][c] * (q**2).sum(1))[:, None]
        r = np.einsum("nij,nj->ni", P["R"][c, i], np.c_[q, np.ones(len(q))]); return P["C"][c, i], r / np.linalg.norm(r, axis=1, keepdims=True), K[:, 0, 0] * P["focal"][c]
    do, vo = P["do"], P["vo"]; ids = np.intersect1d(do[:, 4], vo[:, 4]); Cd, rd, _ = rays(do); Cv, rv, fv = rays(vo); X, keep = {}, []
    for p in ids.astype(int):
        q = do[:, 4] == p
        if q.sum() < 4: continue
        Q = np.eye(3) - np.einsum("ni,nj->nij", rd[q], rd[q]); ev = np.linalg.eigvalsh(Q.sum(0))
        if ev[0] < 0.01: continue
        x = np.linalg.solve(Q.sum(0), np.einsum("nij,nj->i", Q, Cd[q])); e = np.linalg.norm(np.einsum("nij,nj->ni", Q, x - Cd[q]), axis=1) / np.linalg.norm(x - Cd[q], axis=1) * 900
        if np.median(e) < 3: X[p] = x; keep.append(p)
    at = np.isin(vo[:, 4], keep); pv = vo[at, 4].astype(int); XX = np.array([X[p] for p in pv]); Cv, rv, fv = Cv[at], rv[at], fv[at]
    def off(m, d, s=slice(None)):
        y = XX[s] - 2 * ((XX[s] @ m) - d)[:, None] * m - Cv[s]; y /= np.linalg.norm(y, axis=1, keepdims=True); return np.linalg.norm(np.cross(y, rv[s]), axis=1) * fv[s]
    a = np.cross(m, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(m, a)
    def plane(x): n = m + x[0] * a + x[1] * b; n /= np.linalg.norm(n); return n, d + x[2] / 100
    print(f"{w}: {len(keep)} points seen both ways, {len(pv)} looks in the glass; off by px median/p90 {np.percentile(off(m, d), [50, 90]).round(1)}; median px with the mirror moved by cm", {q: round(float(np.median(off(m, d + q / 100))), 1) for q in (-3, -1, 1, 3)})
    rng = np.random.default_rng(0); h = np.array(keep)[rng.permutation(len(keep))]; res = []
    for A, B in ((h[::2], h[1::2]), (h[1::2], h[::2])):
        sa, sb = np.isin(pv, A), np.isin(pv, B); x = least_squares(lambda x: off(*plane(x), sa), np.zeros(3), loss="soft_l1", f_scale=2, x_scale=[0.01, 0.01, 1]).x
        res.append((np.median(off(*plane(x), sb)).round(1), (np.degrees(np.hypot(x[0], x[1]))).round(2), x[2].round(2)))
    print("   plane from half the points: other half off px, plane turned deg, moved cm", res)
