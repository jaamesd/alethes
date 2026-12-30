"""A whole head fitted to the face marks of every view: one person's shape, and an expression for each instant.

  .venv-scene/bin/python headmodel.py FOLDER      reads marks, poses, times and headpose; writes head.npz and mesh.npz

The head is ICT-FaceKit's (MIT, USC Institute for Creative Technologies): 100 shapes of identity, 53 of expression.
It only guides how deep the filmed face is in the picture of the scene. No verdict may use it: a model of heads
makes a flat photo look round.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "third_party", "ICT-FaceKit", "FaceXModel")
CACHE = os.path.join(HERE, "work", "ict.npz")
KEEP = np.r_[0:11248, 21451:24591]  # skin, then the two eyeballs
SKIN = 9409  # face, ears and the front of the neck
CM = 14.2  # one unit is one face width
# above this many pixels at focal 1000 the head does not follow the face
WORST = 8.0
MARKS = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
         168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
         61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]


def _vertices(name):
    with open(os.path.join(SOURCE, name + ".obj")) as f:
        return np.array([line.split()[1:4] for line in f if line.startswith("v ")], np.float32)


def arrays():
    """The model as arrays, read once from its text files."""
    if not os.path.exists(CACHE):
        with open(os.path.join(SOURCE, "vertex_indices.json")) as f:
            index = json.load(f)
        names = index["expressions"]
        with ProcessPoolExecutor(8) as pool:
            v = list(pool.map(_vertices, ["generic_neutral_mesh"] + [f"identity{i:03d}" for i in range(100)] + names))
        new = -np.ones(len(v[0]), int)
        new[KEEP] = np.arange(len(KEEP))
        faces = []
        with open(os.path.join(SOURCE, "generic_neutral_mesh.obj")) as f:
            for line in f:
                if line.startswith("f "):
                    q = new[[int(t.split("/")[0]) - 1 for t in line.split()[1:]]]
                    if (q >= 0).all():
                        faces += [q[[0, k, k + 1]] for k in range(1, len(q) - 1)]
        lm = next(a for k, a in index.items() if "68" in k or "landmark" in k.lower())
        lm = np.array(lm if isinstance(lm, list) else list(lm.values())).ravel()
        n = v[0][KEEP]
        tmp = CACHE + ".tmp.npz"
        np.savez(tmp, v=n, f=np.array(faces), id=np.stack(v[1:101])[:, KEEP] - n, ex=np.stack(v[101:])[:, KEEP] - n, names=names, lm=new[lm])
        os.replace(tmp, CACHE)
    m = np.load(CACHE)
    flip = np.array([1, -1, -1.0]) / CM  # y down, z away from the camera, as pictures have it
    return m["v"] * flip, m["f"], m["id"] * flip, m["ex"] * flip, m["lm"]


def similar(a, b, w=None, scale=True):
    """s, r, t with b = s a r + t."""
    w = np.ones(len(a)) if w is None else w
    w = w[:, None] / w.sum()
    ma, mb = (w * a).sum(0), (w * b).sum(0)
    u, e, v = np.linalg.svd(((a - ma) * w).T @ (b - mb))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
    r = u @ d @ v
    s = (e * np.diag(d)).sum() / (w * (a - ma) ** 2).sum() if scale else 1.0
    return s, r, mb - s * ma @ r


def _surface(canon, v, lm):
    """Where each of the 468 face marks lies on the head: three vertices and their weights."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree

    at = v[lm]
    s, r, t = similar(canon[MARKS], at, np.r_[np.full(17, 0.15), np.ones(51)])
    c = s * canon @ r + t
    c = c + RBFInterpolator(c[MARKS], at - c[MARKS], kernel="thin_plate_spline", smoothing=1e-3)(c)
    d, i = cKDTree(v[:SKIN]).query(c, 3)
    q = 1 / (d + 1e-4)
    return i, q / q.sum(1, keepdims=True)


def _mat(q):
    import torch

    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def fit(w, steps=1500):
    import torch
    from scipy.spatial.transform import Rotation

    from scene.split import kept_out

    torch.set_num_threads(6)
    v0, faces, ident, express, lm = arrays()
    h, p, z, _ = (np.load(os.path.join(w, f)) for f in ("headpose0.npz" if os.path.exists(os.path.join(w, "headpose0.npz")) else "headpose.npz", "poses.npz", "marks.npz", "times.npz"))
    cams = [str(c) for c in p["cams"]]
    i, wt = _surface(h["canon"], v0, lm)
    on = lambda a: np.einsum("mk,...mkc->...mc", wt, a[..., i, :])
    v, idn, exn = on(v0), on(ident), on(express)
    uv, ok = [], []
    for j, k in h["keys"]:
        c = cams[j]
        lens, m, (wide, high) = z[c + "_k"], z[c + "_marks"][k], z[c + "_size"]
        q = (m - lens[[0, 1], 2]) / lens[[0, 1], [0, 1]] / p["focal"][j]
        uv.append(q / (1 + p["k1"][j] * (q ** 2).sum(1, keepdims=True)))
        ok.append(((m > 4) & (m < [wide - 4, high - 4])).all(1))
    apart = torch.tensor(kept_out(h["keys"][:, 1].astype(int)))[:, None, None]  # views kept out get a pose and an expression, and teach nothing of the face
    t32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    frame, back = np.unique(h["keys"][:, 1], return_inverse=True)
    lone = torch.tensor(kept_out(frame.astype(int)))[:, None]
    s, r, t = similar(h["X"], v[h["use"]])  # the triangulated pose, moved over to the model's origin
    rc = np.einsum("nij,jk->nik", h["Rc"], r)
    tc = (h["Tc"] - np.einsum("nij,j->ni", rc, t) / s) * s
    mid = t32(v.mean(0))  # turning about the head's middle, so that turning and shifting do not fight
    uv, ok, tv, idn, exn, back = t32(uv), t32(ok), t32(v), t32(idn), t32(exn), torch.tensor(back)
    q = t32(Rotation.from_matrix(rc).as_quat()[:, [3, 0, 1, 2]]).requires_grad_()
    at = (t32(tc) + t32(rc) @ mid).requires_grad_()
    a, e = torch.zeros(len(idn), requires_grad=True), torch.full((len(frame), len(exn)), -3.0, requires_grad=True)
    rates = (2e-3, 4e-3, 2e-2, 3e-2)
    o, sig = torch.optim.Adam([{"params": [x], "lr": b} for x, b in zip((q, at, a, e), rates)]), 0.004
    for it in range(steps):
        for g, b in zip(o.param_groups, rates):
            g["lr"] = b * 0.05 ** (it / steps)
        x0, f = tv + torch.einsum("k,kmc->mc", a, idn), torch.sigmoid(e)
        y = (x0 + torch.einsum("fk,kmc->fmc", f, exn))[back]
        y = torch.where(apart, y - x0 + x0.detach(), y)
        y = (y - mid) @ _mat(q).transpose(1, 2) + at[:, None]
        r2 = ((y[..., :2] / y[..., 2:] - uv) ** 2).sum(-1) / sig ** 2
        # neighbouring marks err together, so 468 of them count as far fewer
        loss = 0.1 * (torch.log1p(r2 / 4) * 2 * ok).sum() + 0.5 * (a ** 2).sum() + f.sum() + 20.0 * ((torch.where(lone[:-1], f[1:].detach(), f[1:]) - torch.where(lone[1:], f[:-1].detach(), f[:-1])) ** 2).sum()
        o.zero_grad()
        loss.backward()
        o.step()
        if it in (400, 900):
            sig = float((r2 * sig ** 2)[(ok > 0) & ~apart[..., 0]].median().sqrt().detach()) / 1.177
    with torch.no_grad():
        off = float((r2 * sig ** 2)[ok > 0].median().sqrt()) * 1000
        rot = _mat(q)
        tc, rc, f, a, x0 = (at - rot @ mid).numpy(), rot.numpy(), f.numpy(), a.numpy(), x0.numpy()
    neutral = np.einsum("k,kvc->vc", a, ident) + v0
    own = dict(keys=h["keys"], frames=frame, Rc=rc, Tc=tc, V=neutral, F=faces, basis=express, coef=f, X=x0)
    # into the frame the head already has, so that everything after it stays as it is
    _, r, t = similar(x0[h["use"]], h["X"], scale=False)
    neutral, turn = neutral @ r + t, lambda b: b @ r
    rc = np.einsum("nij,jk->nik", rc, r)
    tc = tc - np.einsum("nij,j->ni", rc, t)
    # the few movements this recording has, largest first, each with unit spread over time
    told = ~kept_out(frame.astype(int))
    mean, flat = f[told].mean(0), express.reshape(len(express), -1)
    neutral = neutral + turn(np.einsum("k,kvc->vc", mean, express))
    u, sv, vt = np.linalg.svd((f[told] - mean) @ flat, full_matrices=False)
    keep = max(1, min(10, int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.995)) + 1))
    spread = np.sqrt(told.sum())
    basis, coef = turn((sv[:keep, None] * vt[:keep] / spread).reshape(keep, -1, 3)), (f - mean) @ flat @ vt[:keep].T / sv[:keep] * spread
    c = v
    s, r, t = similar(x0, c)
    y = s * x0 @ r + t
    return own, dict(keys=h["keys"], frames=frame, Rc=rc, Tc=tc, V=neutral, F=faces, basis=basis, coef=coef, marks_at=i, marks_by=wt, error=off,
                depth=np.polyfit(c[:, 2], y[:, 2], 1)[0], moves=1000 * 0.142 * np.linalg.norm(np.einsum("fk,kvc->fvc", coef, basis[:, :SKIN]), axis=-1))


def main(w):
    if not os.path.isdir(SOURCE):
        print("no head model here")
        return
    own, m = fit(w)
    print(f"head model: {len(m['keys'])} views, off by {m['error']:.1f} px at focal 1000, depth {m['depth']:.2f} of an average head, "
          f"{len(m['basis'])} movements, skin moves {np.percentile(m['moves'], 50):.1f} mm at the median, {np.percentile(m.pop('moves'), 95):.1f} at the 95th")
    if m["error"] > WORST:
        print("the head model does not follow this face and is not used")
        return
    np.savez(os.path.join(w, "head.npz"), **own)  # in the model's own frame, for the stages that reshape it
    np.savez(os.path.join(w, "mesh.npz"), **m)
    # the head's place in the room, from the same fit
    from scene.split import put_aside

    first, now = os.path.join(w, "headpose0.npz"), os.path.join(w, "headpose.npz")
    put_aside(now, first)
    h, p = dict(np.load(first)), np.load(os.path.join(w, "poses.npz"))
    rot, at = [], []
    shown = [i for i, g in zip(h["I"], h.get("glass", np.zeros(len(h["I"]), bool))) if not g]
    for i in shown:
        q = [n for n, (_, k) in enumerate(m["keys"]) if k == i]
        views = [m["keys"][n][0] for n in q]
        a, _, b = np.linalg.svd(sum(p["R"][j][i] @ m["Rc"][n] for j, n in zip(views, q)))
        rot.append(a @ np.diag([1, 1, np.linalg.det(a @ b)]) @ b)
        at.append(np.mean([p["C"][j][i] + h["width"] * p["R"][j][i] @ m["Tc"][n] for j, n in zip(views, q)], 0))
    from scene.carry import carried
    from scene.split import write_anew

    I, R, C, glass = carried(h, shown, rot, at)
    write_anew(now, **h | dict(I=I, R=R, C=C, glass=glass, Rc=m["Rc"], Tc=m["Tc"]))


if __name__ == "__main__":
    main(sys.argv[1])
