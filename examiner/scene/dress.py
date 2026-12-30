"""A whole person from a learned model (LHM++), brought into the pose the body of bodyfit.py has at rest, so that whatever carries the body carries them too.

.venv-scene: dress.py FOLDER      after lay.py and facemarks.py, from views/person.npz. Writes views/dressed.npz, the head fitted to the marks measured on the person.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
sys.path.insert(1, os.path.join(os.path.dirname(sys.path[0]), "third_party", "metal-gauss"))

import cv2
import numpy as np
from scene.split import heads
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro

C0 = 0.28209479177387814
AXES = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # from the model's axes, up along y and facing z, to the body's, up along z and facing -y
# the model's joints (SMPL-X) and the bones that begin there
LIMB = {16: "upperarm01", 18: "lowerarm01", 20: "wrist"}
FINGER = {25: 2, 28: 3, 31: 5, 34: 4, 37: 1}  # its first joint on the left hand: which finger it is
TRUNK = [0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24, 1, 2, 4, 5, 7, 8, 10, 11]


def turn_to(a, b):
    """The smallest turn that takes direction a to direction b"""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    return Ro.from_rotvec(v / max(s, 1e-12) * np.arctan2(s, a @ b)).as_matrix()


def onto(a, b):
    """The turn and move that lay points a on points b best"""
    A, B = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - B).T @ (a - A))
    R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return R, B - R @ A


def stretched(d, k):
    """Longer by k along direction d, as wide as before"""
    d = d / np.linalg.norm(d)
    return np.eye(3) + (k - 1) * np.outer(d, d)


def joints(p, names, rest):
    """Where each of the model's joints takes what hangs on it: (55, 3, 4). rest: where each of the body's bones begins."""
    at, J = dict(zip(names, rest)), p["joints"].astype(float) @ AXES.T
    T = np.zeros((55, 3, 4))
    # the trunk keeps its own length: the hips are seldom filmed, so the body's are a guess
    pair = [(16, "upperarm01.L"), (17, "upperarm01.R"), (23, "eye.L"), (24, "eye.R")]
    R, t = onto(J[[j for j, _ in pair]], np.array([at[b] for _, b in pair]))
    T[TRUNK] = np.c_[R, t]
    for side, s in ((0, ".L"), (1, ".R")):
        arm = [j + side for j in LIMB]
        ends = [at[b + s] for b in LIMB.values()]
        first, up = [j + 15 * side for j in FINGER], R
        for k in (0, 1):  # upper and lower arm: along the body's own, and as long
            a, b = J[arm[k + 1]] - J[arm[k]], ends[k + 1] - ends[k]
            up = turn_to(up @ a, b) @ up
            A = up @ stretched(a, np.linalg.norm(b) / np.linalg.norm(a))
            T[arm[k]] = np.c_[A, ends[k] - A @ J[arm[k]]]
        # the palm lies as the wrist and the four knuckles say
        mine, its = J[[arm[2], *first[:4]]], np.array([ends[2], *(at[f"finger{f}-1{s}"] for f in list(FINGER.values())[:4])])
        H, h = onto(mine, its)
        T[arm[2]] = np.c_[H, h]
        for j, f in zip(first, FINGER.values()):
            turn, long = H, 1.0
            for k in range(3):
                a = J[j + k + 1] - J[j + k] if k < 2 else J[j + 2] - J[j + 1]
                here = at[f"finger{f}-{k + 1}{s}"]
                b = at[f"finger{f}-{k + 2}{s}"] - here if k < 2 else b
                turn = turn_to(turn @ a, b) @ turn
                long = np.linalg.norm(b) / np.linalg.norm(a) if k < 2 else long  # the tip as the joint before it
                A = turn @ stretched(a, np.clip(long, 0.7, 1.4))
                T[j + k] = np.c_[A, here - A @ J[j + k]]
    return T


def at_rest(p, body):
    """The model's pieces on the body at rest: places, turns (w, x, y, z), sizes, how dense, colours"""
    names, size = [str(b) for b in body["names"]], float(body["size"])
    T = joints(p, names, body["bone_rest"] * size)
    N = np.einsum("nj,jab->nab", p["weights"].astype(float), p["null"].astype(float))
    x = np.einsum("nab,nb->na", N[:, :3, :3], p["xyz"].astype(float)) + N[:, :3, 3] + p["blend"]
    W = np.einsum("nj,jab->nab", p["weights"].astype(float), T)
    y = np.einsum("nab,nb->na", W[:, :, :3], x @ AXES.T) + W[:, :, 3]
    A = W[:, :, :3] @ AXES @ N[:, :3, :3] @ Ro.from_quat(p["rot"][:, [1, 2, 3, 0]].astype(float)).as_matrix()
    u, s, vt = np.linalg.svd(A * p["scale"][:, None].astype(float))  # what the stretch makes of each piece
    u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
    J = p["joints"].astype(float) @ AXES.T
    return y, Ro.from_matrix(u).as_quat()[:, [3, 0, 1, 2]], s, p["opacity"][:, 0], p["rgb"], dict(neck=T[12, :, :3] @ J[12] + T[12, :, 3], hips=(T[1, :, :3] @ J[1] + T[1, :, 3] + T[2, :, :3] @ J[2] + T[2, :, 3]) / 2)


FACE, FAR, LENS = 1024, 1.0, 2300.0  # the picture its face marks are found in: pixels across, metres off, focal length


def face_camera(at):
    """Straight before the face at rest, by where the bones begin: (R, C, K)"""
    mid = (at["eye.L"] + at["eye.R"]) / 2 - [0, 0, 0.03]
    return np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), mid - [0, FAR, 0], np.array([[LENS, 0, FACE / 2], [0, LENS, FACE / 2], [0, 0, 1]])


def draw(x, q, s, a, c, R, C, K, H, W):
    """The pieces as a camera sees them: colours before white, and how far off each pixel is"""
    import torch
    from metal_gauss.metal_backend import render

    X = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device="mps")
    y = (x - C) @ R.T
    turned = (Ro.from_matrix(R) * Ro.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    out = []
    for colour in (c, np.repeat(y[:, 2:] / 4, 3, 1)):
        im, al, _ = render(X(y), X(turned), X(s), X(a), X((colour - 0.5) / C0)[:, None], torch.tensor(K, dtype=torch.float32), torch.eye(4), W, H, sh_degree=0, near=0.08, far=100.0)
        out.append((im.cpu().numpy(), al.cpu().numpy()[..., None]))
    (im, al), (z, _) = out
    return im + 1 - al, np.where(al[..., 0] > 0.9, 4 * z[..., 0] / np.maximum(al[..., 0], 1e-6), 0)


def tracked(body, hp):
    """The face marks that were measured on the person, on the body at rest"""
    head = [str(b) for b in body["names"]].index("head")
    X = hp["X"] * float(hp["width"])
    x = np.einsum("nij,mj->nmi", hp["R"], X) + hp["C"][:, None]
    I = hp["I"].astype(int)
    return np.median(np.einsum("nji,nmj->nmi", body["turn"][I, head], x - body["move"][I, head][:, None]), 0)


def similar(a, b, rounds=10):
    """Size, turn and move that lay a on b, with little heed to the points that will not agree"""
    w = np.ones(len(a))
    for _ in range(rounds):
        A, B = (np.average(v, 0, w) for v in (a, b))
        u, d, vt = np.linalg.svd(((b - B) * w[:, None]).T @ (a - A))
        f = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        R = u @ f @ vt
        s = (d * np.diag(f)).sum() / (w * ((a - A) ** 2).sum(1)).sum()
        off = np.linalg.norm(s * (a - A) @ R.T + B - b, axis=1)
        w = 1 / (1 + (off / max(1e-4, np.median(off))) ** 2)
    return s, R, B - s * R @ A, off


SOFT = 0.02  # metres around a mark that go along with it


def own_head(x, q, s, share, mine, its, neck):
    """The model's head turned and sized as the person's, and its face drawn to the marks measured on it. share: how far each piece belongs to the head."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree

    k, R, t, off = similar(mine, its)
    y = k * x @ R.T + t
    on = k * mine @ R.T + t
    move = np.clip(its - on, -0.02, 0.02)
    near = cKDTree(on).query(y)[0]
    to = near < 3 * SOFT
    d = np.zeros_like(y)
    d[to] = RBFInterpolator(on, move, neighbors=40, smoothing=1e-3, kernel="linear")(y[to]) * np.exp(-0.5 * np.maximum(0, near[to] - 0.005)[:, None] ** 2 / SOFT**2)
    y += d
    turn = (Ro.from_matrix(R) * Ro.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    turn *= np.where((turn * q).sum(1) < 0, -1, 1)[:, None]
    w = share[:, None]
    mixed = w * turn + (1 - w) * q
    # where head and trunk meet the trunk comes along: a head of another size would stand on a longer or shorter neck
    lift = np.array([0, 0, np.clip((k * R @ neck + t - neck)[2], -0.06, 0.06)])
    away = np.linalg.norm((x - neck) * [1 / 0.16, 1 / 0.16, 1 / 0.2], axis=1)
    x = x + lift * np.exp(-0.5 * (away / 0.6) ** 2)[:, None]
    print("the collar is raised by mm", round(1000 * float(lift[2]), 1), "head sized", round(float(k), 3))
    return w * y + (1 - w) * x, mixed / np.linalg.norm(mixed, axis=1, keepdims=True), s * (1 + (k - 1) * w), off


def finer(x, q, s, a, most):
    """Pieces larger than `most` across cut in four, in their own plane, to look much as before: a picture has more to say than one colour for each"""
    big = np.sort(s, 1)[:, 1] > most
    order = np.argsort(-s[big], 1)
    axes = Ro.from_quat(q[big][:, [1, 2, 3, 0]]).as_matrix()
    n = np.arange(big.sum())
    u, v = (axes[n, :, order[:, k]] * s[big][n, order[:, k], None] for k in (0, 1))
    parts = [x[big] + 0.6 * (i * u + j * v) for i in (-1, 1) for j in (-1, 1)]
    small = s[big].copy()
    for k in (0, 1):
        small[n, order[:, k]] *= 0.7
    whole = np.flatnonzero(~big)
    j = np.r_[whole, np.tile(np.flatnonzero(big), 4)]
    return np.concatenate([x[whole], *parts]), np.concatenate([s[whole], np.tile(small, (4, 1))]), np.r_[a[whole], np.tile(1 - (1 - a[big]) ** 0.55, 4)], j


FEET = [1, 2, 4, 5, 7, 8, 10, 11]
OUTER = [16, 17, 18, 19, 20, 21, *range(25, 55)]  # arms and hands


def read(src):
    """The learned person on the body at rest, as a dict of rows, and the body's bones by name"""
    p, body = dict(np.load(src + "/person.npz")), dict(np.load(src + "/body.npz", allow_pickle=True))
    body["bone_rest"] = np.load(src + "/bodies.npz", allow_pickle=True)["rest"][:, :3, 3]
    names, rest = [str(b) for b in body["names"]], body["bone_rest"] * float(body["size"])
    x, q, s, a, c, at = at_rest(p, body)
    w = p["weights"].astype(float)
    rows = dict(x=x, q=q, s=s, a=a, c=c, head=w[:, [15, 22, 23, 24]].sum(1), hand=p["lhand"] | p["rhand"], trunk=w[:, OUTER].sum(1) < 0.5)
    keep = (a > 0.02) & (w[:, FEET].sum(1) < 0.9)
    return {k: v[keep] for k, v in rows.items()}, body, dict(zip(names, rest)), at


def bare(skin):
    """Whether the chest was filmed in the face's own colour, or cannot be told. skin: skin.npz"""
    tone = skin["tone"].sum(1)
    of = lambda m: np.median(tone[m, :3] / tone[m, 3:], 0) if m.sum() > 50 else np.full(3, np.nan)
    known = tone[:, 3] > 0
    face, chest = of(known & skin["head"]), of(known & ~skin["head"] & (np.abs(skin["x"][:, 0]) < 0.13) & (skin["x"][:, 2] > 0.1))
    return not np.linalg.norm(face / face.mean() - chest / chest.mean()) >= 0.25  # not known counts as bare


def filmed(skin, trunk):
    """What was filmed of the trunk's own skin, as flat pieces that lie along it. trunk: which places of skin.npz are of it"""
    tone = skin["tone"].sum(1)
    ok = trunk & ~skin["head"] & (tone[:, 3] > 0)
    x, n = skin["x"][ok].astype(float), skin["n"][ok].astype(float)
    up = np.where(np.abs(n[:, 2:]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
    u = np.cross(up, n)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    q = Ro.from_matrix(np.stack([u, np.cross(n, u), n], 2)).as_quat()[:, [3, 0, 1, 2]]
    m = len(x)
    return dict(x=x, q=q, s=np.tile([0.004, 0.004, 0.0012], (m, 1)), a=np.full(m, 0.9), c=tone[ok, :3] / tone[ok, 3:], head=np.zeros(m), hand=np.zeros(m, bool), trunk=np.ones(m, bool))


if __name__ == "__main__":
    w = os.path.abspath(sys.argv[1])
    src = w + "/views"
    P, body, bones, at = read(src)
    if os.path.exists(src + "/face_marks.npy"):
        R, C, K = face_camera(bones)
        z, hp, m = np.load(src + "/face_z.npy"), np.load(heads(w)), np.load(src + "/face_marks.npy")
        m, its = m[hp["use"]], tracked(body, hp)
        d = cv2.remap(z, *m.astype(np.float32).T[:, None], cv2.INTER_NEAREST)[0]
        ok = d > 0.5
        mine = (np.c_[(m - FACE / 2) / LENS, np.ones(len(m))] * d[:, None]) @ R + C
        P["x"], P["q"], P["s"], off = own_head(P["x"], P["q"], P["s"], P["head"], mine[ok], its[ok], at["neck"])
        print("face marks", int(ok.sum()), "off by mm before each is drawn over", round(1000 * float(np.median(off)), 1), "worst tenth", round(1000 * float(np.percentile(off, 90)), 1))
    skin = np.load(src + "/skin.npz")
    of_trunk = P["trunk"][cKDTree(P["x"]).query(skin["x"])[1]]
    keep = np.ones(len(P["x"]), bool)
    # nothing is made up below what was filmed, nor below the hips
    keep &= ~P["trunk"] | (P["x"][:, 2] > max(float(np.percentile(skin["x"][:, 2], 0.5)) - 0.03, at["hips"][2] + 0.02))
    if undressed := bare(skin):  # no model makes up an unclothed body: what was filmed of it, and no more
        keep &= ~P["trunk"] | (P["head"] > 0.3) | (P["x"][:, 2] > at["neck"][2])
        print("a bare chest, or none to be seen: the trunk is left as filmed")
    P = {k: v[keep] for k, v in P.items()}
    if undressed:
        own = filmed(skin, of_trunk)
        above = own["x"][:, 2] > at["hips"][2] + 0.02
        P = {k: np.concatenate([v, own[k][above]]) for k, v in P.items()}
    for most in (0.004, 0.0025):  # the head first of all
        part = P["head"] > 0.5 if most < 0.004 else np.ones(len(P["x"]), bool)
        *new, j = finer(*(P[k][part] for k in "xqsa"), most)
        new = dict(zip("xsa", new))
        P = {k: np.concatenate([v[~part], new.get(k, v[part][j])]) for k, v in P.items()}
    np.savez(src + "/dressed.npz", **{k: v if v.dtype == bool else v.astype(np.float32) for k, v in P.items()})
    print("pieces", len(P["x"]), "of the head", int((P["head"] > 0.5).sum()))
