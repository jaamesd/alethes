"""Whether the mirror is where the solve put it: room points filmed directly and in the glass. The plane is found from
half of the points and tried on the other half, both ways round."""

import numpy as np
from scipy.optimize import least_squares


def rays(P, K, o):
    c, i = o[:, 0].astype(int), o[:, 1].astype(int)
    k = K[c]
    q = np.stack([(o[:, 2] - k[:, 0, 2]) / k[:, 0, 0], (o[:, 3] - k[:, 1, 2]) / k[:, 1, 1]], 1) / P["focal"][c][:, None]
    q = q / (1 + P["k1"][c] * (q**2).sum(1))[:, None]
    r = np.einsum("nij,nj->ni", P["R"][c, i], np.c_[q, np.ones(len(q))])
    return P["C"][c, i], r / np.linalg.norm(r, axis=1, keepdims=True), k[:, 0, 0] * P["focal"][c]


def check(P, K):
    """(points seen both ways, looks in the glass, pixels by which the half the plane was not found from is missed)."""
    m, d, do, vo = P["mirror"][:3], float(P["mirror"][3]), P["do"], P["vo"]
    Cd, rd, _ = rays(P, K, do)
    X = {}
    for p in np.intersect1d(do[:, 4], vo[:, 4]).astype(int):
        q = do[:, 4] == p
        if q.sum() < 4:
            continue
        Q = np.eye(3) - np.einsum("ni,nj->nij", rd[q], rd[q])
        if np.linalg.eigvalsh(Q.sum(0))[0] < 0.01:
            continue
        x = np.linalg.solve(Q.sum(0), np.einsum("nij,nj->i", Q, Cd[q]))
        if np.median(np.linalg.norm(np.einsum("nij,nj->ni", Q, x - Cd[q]), axis=1) / np.linalg.norm(x - Cd[q], axis=1)) * 900 < 3:
            X[p] = x
    if len(X) < 20:
        return len(X), 0, 99.0
    vo = vo[np.isin(vo[:, 4], list(X))]
    Cv, rv, fv = rays(P, K, vo)
    pv = vo[:, 4].astype(int)
    XX = np.array([X[p] for p in pv])

    def off(m, d, s):
        y = XX[s] - 2 * ((XX[s] @ m) - d)[:, None] * m - Cv[s]
        return np.linalg.norm(np.cross(y / np.linalg.norm(y, axis=1, keepdims=True), rv[s]), axis=1) * fv[s]

    a = np.cross(m, np.eye(3)[np.abs(m).argmin()])
    a /= np.linalg.norm(a)
    b = np.cross(m, a)

    def plane(x):
        n = m + x[0] * a + x[1] * b
        return n / np.linalg.norm(n), d + x[2] / 100

    h, miss = np.array(sorted(X))[np.random.default_rng(0).permutation(len(X))], []
    for A, B in ((h[::2], h[1::2]), (h[1::2], h[::2])):
        x = least_squares(lambda x: off(*plane(x), np.isin(pv, A)), np.zeros(3), loss="soft_l1", f_scale=2, x_scale=[0.01, 0.01, 1]).x
        miss.append(np.median(off(*plane(x), np.isin(pv, B))))
    return len(X), len(pv), float(max(miss))
