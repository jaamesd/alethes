"""Each frame's own depth, hair and all: the learned directions added up, held to the fitted head only on the face.

.venv-david: relief.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, time, numpy as np, cv2, os

os.environ["OMP_NUM_THREADS"] = "1"
from scipy.sparse import coo_matrix, vstack, diags
from scipy.sparse.linalg import spsolve, cg
from concurrent.futures import ProcessPoolExecutor

d = sys.argv[1]
N = 256


def rast(V, F, u, n=N):
    """Nearest depth of the mesh at every pixel, by filling triangles far to near."""
    z = np.zeros((n, n), np.float32)
    zf = V[F, 2].mean(1)
    for k in np.argsort(-zf):
        cv2.fillConvexPoly(z, np.round(u[F[k]] * 16).astype(np.int32), float(zf[k]), cv2.LINE_8, 4)
    return z


def one(q):
    y, F, face, u, nm, fg, ok, f, c = load(q)
    z0 = rast(y, F, u)
    fz = rast(np.c_[y[:, :2], y[:, 2] + 0 * y[:, 2]], F[face], u)
    near = (fz > 0) & (abs(fz - z0) < 0.02)
    n = np.stack([cv2.resize(a, (N, N), interpolation=cv2.INTER_AREA) for a in nm])
    n /= np.linalg.norm(n, axis=0) + 1e-9
    m = (cv2.resize(fg, (N, N), interpolation=cv2.INTER_AREA) > 0.6) & ok
    k, lab, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    m = lab == lab[tuple(np.round(ce[1 + np.argmax(st[1:, 4])]).astype(int)[::-1])] if k > 1 else m
    if (m & near).sum() < 800:
        return q, None
    X, Y = np.meshgrid((np.arange(N) + 0.5 - c[0]) / f[0], (np.arange(N) + 0.5 - c[1]) / f[1])
    den = n[0] * X + n[1] * Y + n[2]
    den = np.where(abs(den) < 0.06, -0.06, den)
    # d(log z)/du and /dv of a surface with this normal, seen through this lens
    gu, gv = -n[0] / den / f[0], -n[1] / den / f[1]
    idx = -np.ones((N, N), int)
    idx[m] = np.arange(m.sum())
    M = m.sum()
    rows = []
    for g, dy, dx in ((gu, 0, 1), (gv, 1, 0)):
        a, b = idx[: N - dy, : N - dx], idx[dy:, dx:]
        w = (a >= 0) & (b >= 0)
        gg = (g[: N - dy, : N - dx] + g[dy:, dx:])[w] / 2
        rows.append((a[w], b[w], np.clip(gg, -0.08, 0.08), 1 / (1 + (gg / 0.03) ** 2)))
    a = np.concatenate([r[0] for r in rows])
    b = np.concatenate([r[1] for r in rows])
    g = np.concatenate([r[2] for r in rows])
    wt = np.concatenate([r[3] for r in rows])
    E = len(a)
    G = coo_matrix((np.r_[-np.ones(E), np.ones(E)], (np.r_[:E, :E], np.r_[a, b])), (E, M)).tocsr()
    z1 = np.log(np.where(z0 > 0, z0, np.median(z0[near])))[m]
    hold = near[m].astype(float) * 2e-3 + 1e-7
    z = z1.copy()
    w = wt
    for _ in range(4):  # where the surface breaks off, hair over forehead or chin over neck, the link is let go
        A = G.T @ diags(w) @ G + diags(hold)
        z = spsolve(A.tocsc(), G.T @ (w * g) + hold * z1)
        r = G @ z - g
        w = wt / (1 + (r / 0.01) ** 2)
    out = np.zeros((N, N), np.float32)
    out[m] = np.exp(z)
    return q, out


def load(q):
    return DATA["get"](q)


full = lambda f: {k: v for k, v in np.load(f, allow_pickle=True).items()}
h, S, O = (full(f"{d}/{x}.npz") for x in ("head", "shape", "own"))
view = S["view"]
I = d + "/"
Z = full(I + "marks.npz")
P = full(I + "poses.npz")
cams = [str(c) for c in P["cams"]]
nm_, fg_ = S["normal"].astype(np.float32), S["front"].astype(np.float32)


def get(q):
    j, i = h["keys"][view[q]]
    a = O["dr"][q]
    R = (np.eye(3) + np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])) @ h["Rc"][view[q]]
    e = h["coef"][list(h["frames"]).index(i)]
    V = O["V0"] + np.einsum("k,kvc->vc", e, O["basis"])
    y = V @ R.T + h["Tc"][view[q]] + O["dt"][q]
    f, c = O["fx"][q] / 2, O["cx"][q] / 2
    u = y[:, :2] / y[:, 2:]
    u = u * (1 + O["k1"][q] * (u**2).sum(1, keepdims=True)) * f + c
    F = O["F"]
    mid = O["V0"][F].mean(1)
    face = (abs(mid[:, 0]) < 0.38) & (mid[:, 1] > -0.42) & (mid[:, 1] < 0.55) & (mid[:, 2] < np.percentile(mid[:, 2], 35))
    W, H = Z[cams[j] + "_size"]
    b = S["box"][q].reshape(2, 3)
    xx = (np.arange(N) * 2 - b[0, 2]) / b[0, 0]
    yy = (np.arange(N) * 2 - b[1, 2]) / b[1, 1]
    return y, F, face, u, nm_[q] * np.array([1, -1, -1.0])[:, None, None], fg_[q], ((xx > 6) & (xx < W - 6))[None] & ((yy > 6) & (yy < H - 6))[:, None], f, c


DATA = {"get": get}
if __name__ == "__main__":
    import multiprocessing as mp

    t0 = time.time()
    with ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as p:
        r = dict(p.map(one, range(len(view))))
    D = np.stack([r[q] if r[q] is not None else np.zeros((N, N), np.float32) for q in range(len(view))])
    np.savez_compressed(d + "/surface.npz", depth=D, view=view)
    print(d, "views with depth", int((D.max((1, 2)) > 0).sum()), "of", len(view), "%.0f s" % (time.time() - t0))
