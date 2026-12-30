"""Where the body stands in every picture. A learned depth has the person up to 15 cm from where they are, each picture differently, so each is
brought to the tracked face by a factor and a shift, and all are laid onto one surface, the body going rigidly from the shoulders down.

.venv-scene: stand.py FOLDER      after views.py. Writes views/stand.npz and corrects the person's depth in views/depth.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import shutil
import time

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial.transform import Slerp
from scene.split import heads, kept_out

STEP = 5  # pixels of the half-size depth between points


def head_path(hp, n):
    I = hp["I"]
    at = np.clip(np.arange(n), I[0], I[-1])
    return Slerp(I, Ro.from_matrix(hp["R"]))(at).as_matrix(), np.stack([np.interp(np.arange(n), I, hp["C"][:, k]) for k in range(3)], 1)


def smooth(x, wide):
    k = int(3 * wide)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / wide) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(np.pad(x[:, j], k, "edge"), g, "valid") for j in range(x.shape[1])], 1)


def solve(views, n, pivot, start, rounds=24, partners=14, say=print):
    """views: dicts of i, C, R, K, kind, D and N (quarter-size depth and world normals, 0 where nothing is known), ray (world, per unit of depth),
    w (inverse depth), nrm (world), and for the face fw (true inverse depth) and fw0 (learned).
    Every picture is laid onto others chosen anew each round, never onto a sum it is part of. Returns per view (factor, shift) of the inverse depth
    and per instant the body's turn and its move from where it is at the reference instant."""
    rng = np.random.default_rng(0)
    ab = np.array([v["ab"] for v in views], float)
    turn, move = np.zeros((n, 3)), start.copy()
    D, Nm = np.stack([v["D"] for v in views]), np.stack([v["N"] for v in views])
    at, kind = np.array([v["i"] for v in views]), np.array([v["kind"] for v in views])
    Rs, Cs, Ks = (np.stack([v[k] for v in views]) for k in ("R", "C", "K"))
    st, sm = 0.012, 0.004  # how much the body's going may bend from one instant to the next, rad and m
    T2 = sp.diags_array([1.0, -2.0, 1.0], offsets=[0, 1, 2], shape=(n - 2, n))
    L = sp.kron(T2.T @ T2, sp.diags_array([1 / st**2] * 3 + [1 / sm**2] * 3))
    prior = sp.diags_array(np.tile([1 / 0.25**2] * 3 + [1 / 0.12**2] * 3, n))
    for r in range(rounds):
        radius = 0.15 * (0.02 / 0.15) ** min(1, r / (rounds - 6))
        s = max(0.006, radius / 3)
        B = Ro.from_rotvec(turn).as_matrix()
        A, g, inner, near = np.zeros((n, 6, 6)), np.zeros((n, 6)), [], []
        for q, v in enumerate(views):
            i = v["i"]
            w = np.maximum(ab[q, 0] * v["w"] + ab[q, 1], 0.05)
            y = (v["C"] + v["ray"] / w[:, None] - pivot - move[i]) @ B[i] + pivot
            ny = v["nrm"] @ B[i]
            # half of them from any time and side, half from close by
            far = rng.choice(len(views), partners // 2)
            o = np.flatnonzero(np.abs(at - i) <= 40)
            who = np.unique(np.concatenate([far, rng.choice(o, partners - partners // 2)]))
            who = who[who != q]
            Y = np.einsum("pij,mj->pmi", B[at[who]], y - pivot) + pivot + move[at[who]][:, None] - Cs[who][:, None]
            c = np.einsum("pij,pmj->pmi", Rs[who], Y)
            z = np.maximum(c[..., 2], 1e-3)
            uu = np.floor((Ks[who, 0, 0][:, None] * c[..., 0] / z + Ks[who, 0, 2][:, None]) / 4).astype(int)
            vv = np.floor((Ks[who, 1, 1][:, None] * c[..., 1] / z + Ks[who, 1, 2][:, None]) / 4).astype(int)
            ok = (c[..., 2] > 0.08) & (uu >= 0) & (vv >= 0) & (uu < D.shape[2]) & (vv < D.shape[1])
            uu, vv = np.where(ok, uu, 0), np.where(ok, vv, 0)
            wo = D[who[:, None], vv, uu]
            ok &= wo > 0
            zo = 1 / np.maximum(ab[who, 0][:, None] * wo + ab[who, 1][:, None], 0.05)
            m = np.einsum("pji,pmj->pmi", B[at[who]], Nm[who[:, None], vv, uu])
            gap = np.einsum("pji,pmj->pmi", B[at[who]], Y * (1 - zo / z)[..., None])
            e = (gap * m).sum(-1)
            ok &= (np.abs(e) < 2 * radius) & ((m * ny).sum(-1) > 0.4)
            near.append(np.median(np.abs(e[ok])) if ok.any() else np.nan)
            pk, k = np.nonzero(ok)
            e, m = e[pk, k], m[pk, k]
            back = (v["ray"][k] @ B[i]) / w[k][:, None] ** 2  # how the point goes, in the model's frame, as its inverse depth falls
            along = -(back * m).sum(1)
            J = np.concatenate([-np.cross(y[k] - pivot, m), -m, along[:, None] * np.stack([v["w"][k], np.ones(len(k))], 1)], 1)
            wt = 1 / (1 + (e / s) ** 2) / s**2 * 0.1 * 400 / max(400, len(e))  # neighbouring points are wrong together
            H, h = (J * wt[:, None]).T @ J, (J * wt[:, None]).T @ e
            if len(v["fw"]):  # the face says how far this picture is
                sf = 0.004 * v["fw"] ** 2
                fj, fr = np.stack([v["fw0"], np.ones(len(sf))], 1) / sf[:, None], (ab[q, 0] * v["fw0"] + ab[q, 1] - v["fw"]) / sf
                rob = 1 / (1 + (fr / 2) ** 2) * min(1, 60 / len(sf))
                H[6:, 6:] += (fj * rob[:, None]).T @ fj
                h[6:] += (fj * rob[:, None]).T @ fr
            for a, o_ in ((6, v["ab"][0]), (7, v["ab"][1])):
                H[a, a] += 1 / 0.05**2
                h[a] += (ab[q, a - 6] - o_) / 0.05**2
            back_ = np.linalg.inv(H[6:, 6:])  # the picture's own two are solved for along with the body's six
            A[i] += H[:6, :6] - H[:6, 6:] @ back_ @ H[6:, :6]
            g[i] += h[:6] - H[:6, 6:] @ back_ @ h[6:]
            inner.append((back_, H[6:, :6], h[6:]))
        now = np.concatenate([turn, np.einsum("nji,nj->ni", B, move)], 1)
        lean = np.concatenate([np.zeros((n, 3)), np.einsum("nji,nj->ni", B, start)], 1)
        M = sp.block_diag([sp.csr_array(a) for a in A]) + L + prior
        step = spsolve(sp.csc_array(M), -(g.ravel() + L @ now.ravel() + prior @ (now - lean).ravel())).reshape(n, 6)
        step[:, :3], step[:, 3:] = step[:, :3].clip(-0.15, 0.15), step[:, 3:].clip(-0.05, 0.05)
        for q, v in enumerate(views):
            back_, cross, h2 = inner[q]
            ab[q] -= np.clip(back_ @ (h2 + cross @ step[v["i"]]), -0.4, 0.4)
        inside = np.einsum("nji,nj->ni", B, move) + step[:, 3:]
        move = np.einsum("nij,nj->ni", B, inside)
        turn = Ro.from_matrix(np.einsum("nij,njk->nik", B, Ro.from_rotvec(step[:, :3]).as_matrix())).as_rotvec()
        if r % 6 == 0 or r == rounds - 1:
            say(f"round {r}: pictures lie {100 * np.nanmedian(near):.2f} cm apart within {200 * radius:.0f} cm, turn up to {np.degrees(np.linalg.norm(turn, axis=1)).max():.0f} deg", flush=True)
    return ab, turn, move


def read(w):
    src = w + "/views"
    V = dict(np.load(src + "/views.npz", allow_pickle=True))
    hp = np.load(heads(w))
    n, f0, down = len(V["t"]), float(hp["width"]), V["down"]
    Rh, th = head_path(hp, n)
    I = hp["I"]
    ref = int(I[np.argmin(np.linalg.norm(hp["C"] - np.median(hp["C"], 0), axis=1))])
    X = hp["X"] * f0  # kept in face widths
    if not os.path.exists(src + "/depth0"):
        shutil.copytree(src + "/depth", src + "/depth0")
    out = set(np.flatnonzero(kept_out(V["i"])).tolist())
    views, late = [], []
    for q, a in enumerate(V["name"]):
        i = int(V["i"][q])
        at = f"{src}/depth0/{a}.npy"
        if q in out or not V["has"][q] or not os.path.exists(at) or np.abs(I - i).min() > 3:
            continue
        d = np.load(at).astype(np.float32)
        p = cv2.imread(f"{src}/person/{a}.png", 0)[::2, ::2]
        K, R, C = V["K"][q], V["R"][q], V["C"][q]
        y = (X @ Rh[i].T + th[i] - C) @ R.T
        front = ((X - X.mean(0)) @ Rh[i].T @ R.T)[:, 2] < 0.01  # the half of the head that faces the camera
        u, v = ((K[0, 0] * y[:, 0] / y[:, 2] + K[0, 2]) / 2).astype(int), ((K[1, 1] * y[:, 1] / y[:, 2] + K[1, 2]) / 2).astype(int)
        ok = front & (y[:, 2] > 0.08) & (u > 2) & (v > 2) & (u < d.shape[1] - 3) & (v < d.shape[0] - 3)
        ok[ok] &= (p[v[ok], u[ok]] > 200) & (d[v[ok], u[ok]] > 0.05)
        fw, fw0 = 1 / y[ok, 2], 1 / d[v[ok], u[ok]]
        if len(fw) < 15 or V["i"][q] not in I:
            fw, fw0 = np.zeros(0), np.zeros(0)
        m = (cv2.erode(p, np.ones((7, 7), np.uint8)) > 200) & (d > 0.05)
        l = np.log(np.maximum(d, 0.05))
        m &= np.hypot(cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)) < 0.25
        if m.sum() < 1500:
            continue
        views.append(dict(q=q, i=i, C=C, R=R, K=K, d=d, m=m, fw=fw, fw0=fw0, kind=int(V["cam"][q] * 2 + V["mirror"][q])))
    # the factor by the face alone; where it is hidden, as in the pictures of its kind before and after
    for v in views:
        v["ab"] = (float(np.median(v["fw"] / v["fw0"])), 0.0) if len(v["fw"]) else None
    for v in views:
        if v["ab"] is None:
            o = sorted((abs(u["i"] - v["i"]), u["ab"][0]) for u in views if u["kind"] == v["kind"] and len(u["fw"]))[:5]
            late.append(v)
            v["guess"] = float(np.median([b for _, b in o])) if o else 1.0
    for v in late:
        v["ab"] = (v["guess"], 0.0)
    calm = smooth(th, 8)
    pivot = th[ref] + 1.7 * f0 * down
    for v in views:
        d, m, K = v["d"], v["m"], v["K"]
        z = d / v["ab"][0]
        vv, uu = np.mgrid[0 : d.shape[0], 0 : d.shape[1]]
        ray = np.stack([(2 * uu + 1 - K[0, 2]) / K[0, 0], (2 * vv + 1 - K[1, 2]) / K[1, 1], np.ones(d.shape)], -1).astype(np.float32)
        P = ray * cv2.GaussianBlur(z, (0, 0), 2)[..., None]
        nr = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-12
        nr *= -np.sign((nr * ray).sum(-1, keepdims=True))
        g = np.zeros_like(m)
        g[2::STEP, 2::STEP] = 1
        s = m & g
        W = (ray[s] * z[s][:, None]) @ v["R"] + v["C"] - th[v["i"]]
        low = (W @ down / f0 > 1.0) & (np.linalg.norm(W, axis=1) < 6 * f0)
        deep = np.where(m & (((ray * z[..., None]) @ v["R"] + v["C"] - th[v["i"]]) @ down / f0 > 0.9), 1 / np.maximum(d, 0.05), 0)
        v.update(D=deep[1::2, 1::2].astype(np.float32), N=(nr[1::2, 1::2] @ v["R"]).astype(np.float32))
        v.update(ray=ray[s][low] @ v["R"], w=1 / d[s][low], nrm=nr[s][low] @ v["R"])
    views = [v for v in views if len(v["w"]) >= 60]
    return V, hp, views, pivot, calm - calm[ref], ref


if __name__ == "__main__":
    w, t0 = os.path.abspath(sys.argv[1]), time.time()
    V, hp, views, pivot, start, ref = read(w)
    n = len(V["t"])
    print(len(views), "pictures of the body,", sum(len(v["fw"]) > 0 for v in views), "with the face to go by", round(time.time() - t0), "s", flush=True)
    ab, turn, move = solve(views, n, pivot, start)
    print("factor by face alone", np.percentile([v["ab"][0] for v in views], [5, 50, 95]).round(2), "in the end", np.percentile(ab[:, 0], [5, 50, 95]).round(2), "shift 1/m", np.percentile(ab[:, 1], [5, 50, 95]).round(2))
    src = w + "/views"
    done = {v["q"]: ab[k] for k, v in enumerate(views)}
    for q, a in enumerate(V["name"]):
        at = f"{src}/depth0/{a}.npy"
        if not V["has"][q] or not os.path.exists(at):
            continue
        d = np.load(at).astype(np.float32)
        p = cv2.imread(f"{src}/person/{a}.png", 0)[::2, ::2] > 127
        if q in done:
            wd = done[q][0] / np.maximum(d, 0.05) + done[q][1]
            d = np.where(p & (d > 0.05), np.where(wd > 0.1, 1 / np.maximum(wd, 0.1), 0), d)
        else:
            d = np.where(p, 0, d)  # nobody knows how far they are here
        np.save(f"{src}/depth/{a}.npy", d.astype(np.float16))
    np.savez(src + "/stand.npz", turn=turn, move=move, pivot=pivot, ref=ref, q=np.array(list(done)), ab=ab)
    print("done", round(time.time() - t0), "s")
