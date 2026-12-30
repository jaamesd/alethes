"""One body moving through the whole recording: the bodies seen picture by picture laid into the room, under the tracked head, a hand on the phone.

.venv-scene: bodyfit.py FOLDER      after bodies.py. Writes views/body.npz: the body at rest and where each bone takes it at every instant.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import time
import warnings

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Ro
from scene.frame import well_inside
from scene.split import heads, kept_out
from stand import head_path

SIDE = ("clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist")
MAIN = ["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head"] + [f"{b}.{s}" for s in "LR" for b in SIDE]
ARM = [f"{b}.{s}" for s in "LR" for b in SIDE[2:]]
MIDDLE = {"f": (0.006, 0.061), "b": (0.0, 0.041)}  # the phone's middle from each lens, metres, right and down in its picture
LOW = ["root", "spine05", "spine04", "spine03"]
# where each bone begins, as a point of COCO-WholeBody: shoulder, elbow and wrist, then the hand's 21 from 91 (left) and 112 (right)
FINGERS = {f"finger{f}-{k}": 1 + 4 * (f - 1) + k - 1 for f in range(1, 6) for k in range(1, 4)}
POINTS = {f"{b}.{s}": [a + j] for j, s in enumerate("LR") for b, a in (("upperarm01", 5), ("lowerarm01", 7))} | {f"wrist.{s}": [9 + j, 91 + 21 * j] for j, s in enumerate("LR")} | {
    f"{b}.{s}": [91 + 21 * j + k] for j, s in enumerate("LR") for b, k in FINGERS.items()}
REACH = 0.16  # metres from the phone's middle at which a hand can still be holding it


def on_phone(V, hands, phone, hold, h, side):
    """Where that side's hand lies on the phone's own plane, as each picture in which the phone is held so shows it: (pictures, 21, 2) and how sure"""
    R, C, known = phone
    out, sure = [], []
    for q, kp, s in zip(hands["q"], hands["kp"], hands["s"]):
        i = int(V["i"][q])
        if hold[i] != h or not known[i] or not V["mirror"][q]:  # the phone's own cameras do not see where on it a hand lies
            continue
        p = slice(91 + 21 * side, 112 + 21 * side)
        ray = np.c_[(kp[p] - V["K"][q][:2, 2]) / [V["K"][q][0, 0], V["K"][q][1, 1]], np.ones(21)] @ V["R"][q]
        ray, eye = ray @ R[i], (V["C"][q] - C[i]) @ R[i]  # the phone's R leads from it to the room, a view's from the room to it
        with np.errstate(divide="ignore", invalid="ignore"):
            x = eye[:2] - ray[:, :2] * (eye[2] / ray[:, 2])[:, None]
        if np.isfinite(x).all():
            out.append(x)
            sure.append(s[p])
    return np.array(out).reshape(-1, 21, 2), np.array(sure).reshape(-1, 21)


HALF, THICK, SKIN = (0.0358, 0.0738), 0.0078, 0.008  # metres: the phone from its middle to its edges, how thick it is, and a finger's bone under its skin


WRAP = 0.045  # metres a finger of the hand that holds the phone may stand off it, on either side


def before_it(V, hands, phone, hold, h, side, middle, points=slice(None)):
    """Which of a hand's points lie on the near side of the phone, and which behind it, by whether they are seen where it is: (21 of 1, -1, or 0 for
    untold; the side the phone is seen from, 1 where its cameras' lenses look out). `points`: the ones the caller has use for"""
    R, C, known = phone
    told = [np.zeros((0, 21))] * 2
    for q, kp, s, shows in zip(hands["q"], hands["kp"], hands["s"], hands["shows"]):
        i = int(V["i"][q])
        if hold[i] != h or not known[i] or not V["mirror"][q]:  # the phone's own cameras do not see where on it a hand lies
            continue
        p = slice(91 + 21 * side, 112 + 21 * side)
        ray = np.c_[(kp[p] - V["K"][q][:2, 2]) / [V["K"][q][0, 0], V["K"][q][1, 1]], np.ones(21)] @ V["R"][q] @ R[i]
        eye = (V["C"][q] - C[i]) @ R[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = eye[:2] - ray[:, :2] * (eye[2] / ray[:, 2])[:, None]
        on = (np.abs(x - middle) < np.array(HALF) - 0.004).all(1) & (s[p] > 2)
        told[int(eye[2] > 0)] = np.r_[told[int(eye[2] > 0)], np.where(on, shows[p], 0)[None]]
    judged = []
    for t in told:
        many = (t != 0).sum(0)
        mean = t.sum(0) / np.maximum(many, 1)
        judged.append(np.where(many >= 5, np.sign(mean) * (np.abs(mean) > 0.4), 0.0))
    worth = [((j[points] != 0).sum(), (t[:, points] != 0).sum()) for j, t in zip(judged, told)]  # the side that settles more points, then the one that says more
    out = int(worth[1] > worth[0])
    return judged[out], 2 * out - 1


def visible(hands, side):
    """How surely each picture of hands.npz shows that side's lower arm, 0 to 1"""
    p = [7 + side, 9 + side]
    palm = [91 + 21 * side + k for k in (0, 5, 9, 13, 17)]
    s = np.maximum(hands["s"][:, p].max(1), np.median(hands["s"][:, palm], 1))
    return np.clip((s - 1.5) / 1.5, 0, 1)


def inside(hands, edges=None):
    """hands.npz without the points on the rim of what was filmed: what lies outside the picture is put there, and surely so. `edges`: frame.edge_map() of each picture"""
    ok = [well_inside(kp, None if edges is None else edges[k]) for k, kp in enumerate(hands["kp"])]
    return hands | dict(s=np.where(np.array(ok).reshape(hands["s"].shape), hands["s"], 0).astype(np.float32))


def learned(V, hands, src, ab, head):
    """How far the learned depth has each elbow, palm and wrist the mirror's pictures show: rows of (row of hands, side, 0 elbow, 1 palm or 2 wrist, metres, how loosely).
    Beside the face it is right to 3 cm; what is held out toward the glass it puts too near the face, the more the farther out it is."""
    out = []
    for k, (q, kp, s) in enumerate(zip(hands["q"], hands["kp"], hands["s"])):
        q = int(q)
        if not V["mirror"][q] or q not in ab:
            continue
        a = V["name"][q]
        d = np.load(f"{src}/depth0/{a}.npy").astype(float)
        person, use = (cv2.imread(f"{src}/{x}/{a}.png", 0) for x in ("person", "use"))
        face = ((head[int(V["i"][q])] - V["C"][q]) @ V["R"][q].T)[2]
        for side in (0, 1):
            for part, pts, under in ((0, [7 + side], 0.045), (1, [91 + 21 * side + j for j in (0, 5, 9, 13, 17)], 0.035), (2, [9 + side], 0.03)):
                ok = s[pts] > 2.2
                if ok.mean() < 0.6:
                    continue
                u, v = kp[pts][ok].mean(0).astype(int)
                if not (10 < u < 710 and 10 < v < 1270) or person[v, u] < 128 or use[v, u] < 128:
                    continue
                w = d[v // 2 - 4 : v // 2 + 5, u // 2 - 4 : u // 2 + 5]
                if (w > 0.05).sum() < 20:
                    continue
                z = 1 / max(0.1, ab[q][0] / np.median(w[w > 0.05]) + ab[q][1]) + under
                out.append((k, side, part, z, 0.06 + 0.5 * max(0.0, face - z)))
    return np.array(out).reshape(-1, 5)


PALM, FEWEST = [0, 5, 9, 13, 17], 3  # points of a hand, and how many of them tell where it is


def holder(V, hands, phone, hold, h, middle):
    """The hands that keep a place on the phone: {side: (where its 21 points stay on the phone's plane, nan where none was ever sure, how loosely, in how many pictures)}"""
    kept = {}
    for j, side in enumerate("LR"):
        x, s = on_phone(V, hands, phone, hold, h, j)
        s = np.clip((s - 1.5) / 2, 0, 1)
        ok = (s[:, PALM].mean(1) > 0.2) & ((s[:, PALM] > 0).sum(1) >= FEWEST) if len(x) else np.zeros(0, bool)
        if ok.sum() < 5:
            continue
        x = np.where(s[ok][..., None] > 0, x[ok], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a point no picture was sure of
            m = np.nanmedian(x, 0)
            near = np.nanmean(np.linalg.norm(x[:, PALM] - m[PALM], axis=2), 1)
            for _ in range(3):  # most pictures have to agree; those that do not have no say
                m = np.nanmedian(x[near <= np.nanmedian(near)], 0)
                near = np.nanmean(np.linalg.norm(x[:, PALM] - m[PALM], axis=2), 1)
            loose, middle_ = float(np.nanmedian(near)), np.nanmean(m[PALM], 0)
        if np.linalg.norm(middle_ - middle) < REACH and loose < 0.045:
            kept[side] = m, loose, int(ok.sum())
    return kept


def mean_rot(R, wt):
    """The rotation nearest to a weighted sum of rotations; R (..., k, 3, 3), wt (..., k)"""
    u, _, vt = np.linalg.svd((R * wt[..., None, None]).sum(-3))
    d = np.sign(np.linalg.det(u @ vt))
    u[..., :, 2] *= d[..., None]
    return u @ vt


def chain(G, root, rest, parents, scale):
    """Where each bone begins, from how each lies in the world: G (n, b, 3, 3), root (n, 3)"""
    at = [root]
    for b in range(1, len(parents)):
        p = parents[b]
        at.append(at[p] + scale * (G[:, p] @ (rest[p, :3, :3].T @ (rest[b, :3, 3] - rest[p, :3, 3]))))
    return torch.stack(at, 1)


def fit(B, V, head, phone, hold, eyes=None, steps=700, say=print, hands=None, middle=(0.0, 0.0), note=None, deep=None):
    """B: bodies.npz; V: the views; head (R, C) tracked per instant; phone (R, C, known) per instant; hold: which way the phone is held;
    eyes: the left and right eyeball in the tracked head's own frame; hands: hands.npz; middle: of the phone, beside the first lens.
    deep: what learned() says of the arm that does not hold the phone.
    note: a dict that is told which points of the hand lie on which side of the phone.
    Returns the bones' turns (n, b, 3, 3), where they begin (n, b, 3), and the scale."""
    names, parents = [str(b) for b in B["names"]], B["parents"].astype(int)
    n, nb = len(head[1]), len(names)
    ix = {b: k for k, b in enumerate(names)}
    q = B["q"]
    i, mir = V["i"][q], V["mirror"][q]
    world = np.einsum("qji,qbjk->qbik", V["R"][q], B["rot"])  # each bone as that picture has it, in the room
    wt = np.where(mir, 1.0, 0.4)[:, None].repeat(nb, 1) * B["conf"][:, None]
    far = np.array([b in ARM or b in LOW or b.startswith(("finger", "metacarpal", "upperleg", "lowerleg", "pelvis", "foot", "toe")) for b in names])
    wt[~mir] = np.where(far, 0.02, wt[~mir])  # filmed from close by, only head and shoulders are in the picture
    if hands is not None:  # of an arm it cannot see the model makes one up
        row = {int(a): k for k, a in enumerate(hands["q"])}
        for j, s in enumerate("LR"):
            see, its = visible(hands, j), [ix[b] for b in names if b.endswith("." + s) and b.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal"))]
            for k in np.flatnonzero(mir):
                if int(q[k]) in row:
                    wt[k, its] *= max(0.02, see[row[int(q[k])]])
    # to begin with: each instant the middle of the pictures close in time, wider where there are few
    G0 = np.zeros((n, nb, 3, 3))
    told = np.zeros((n, nb))
    for a in range(n):
        for wide, over in ((2, False), (8, False), (40, True)):
            e = np.exp(-0.5 * ((i - a) / wide) ** 2) * (1.0 if over else (hold[i] == hold[a]))
            k = np.flatnonzero(e > 0.01)
            c = wt[k] * e[k, None]
            need = (told[a] < 0.5) & (c.sum(0) > 1e-6)
            if need.any():
                m = mean_rot(world[k].transpose(1, 0, 2, 3), c.T)
                for _ in range(3):  # a picture that got it wrong has little say
                    off = np.linalg.norm(world[k].transpose(1, 0, 2, 3) - m[:, None], axis=(2, 3))
                    m = mean_rot(world[k].transpose(1, 0, 2, 3), c.T / (1 + (off / 0.4) ** 2))
                G0[a, need] = m[need]
                told[a, need] = c.sum(0)[need]
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    rest = f32(B["rest"])
    Rh, th = f32(head[0]), f32(head[1])
    finger = [b for b in names if b.split(".")[0] in FINGERS] if hands is not None else []
    main = [ix[b] for b in MAIN + finger]
    follow = {}  # what is not turned by itself goes with the nearest that is
    for b in range(nb):
        p = b
        while p not in main:
            p = parents[p]
        follow[b] = p
    lead = torch.tensor([follow[b] for b in range(nb)])
    G0t = f32(G0)
    rel = G0t[torch.arange(n)[:, None], lead[None]].transpose(-1, -2) @ G0t
    slot = torch.tensor([main.index(follow[b]) for b in range(nb)])
    d = torch.zeros(n, len(main), 3, requires_grad=True)
    size = torch.zeros(1, requires_grad=True)
    A0 = mean_rot(np.einsum("nji,njk->nik", head[0], G0[:, ix["head"]])[None], np.ones((1, n)))[0]
    turnA, atA = torch.zeros(3, requires_grad=True), torch.zeros(3, requires_grad=True)
    away0 = chain(G0t, torch.zeros(n, 3), rest, parents, 1.0)
    root0 = th - away0[:, ix["head"]]
    root = root0.clone().requires_grad_(True)
    # the hand on the phone: the side whose wrist keeps the steadier distance to it
    pr, pc, known = f32(phone[0]), f32(phone[1]), torch.tensor(phone[2].astype(np.float32))
    H = int(hold.max()) + 1
    sides, there = {}, {}
    at0 = away0 + root0[:, None]
    kept = {h: holder(V, hands, phone, hold, h, np.array(middle)) if hands is not None else {} for h in range(H)}
    # a phone seldom changes hands: the side that holds it best over the whole recording, wherever it holds it at all
    usual = max("LR", key=lambda s: sum(c[s][2] / (c[s][1] + 0.01) for c in kept.values() if s in c))
    for h in range(H):
        k = torch.tensor(np.flatnonzero((hold == h) & phone[2]))
        if len(k) < 5:
            continue
        far_ = {s: (at0[k][:, ix[f"wrist.{s}"]] - pc[k]).norm(dim=1).median().item() for s in "LR"}
        sides[h] = min(far_, key=far_.get)
        got = None
        if kept[h]:
            sides[h] = usual if usual in kept[h] else next(iter(kept[h]))
            got = there[h], *_ = kept[h][sides[h]]
        say(f"hold {h}: wrists from the phone m", {s: round(v, 2) for s, v in far_.items()}, "held by", sides[h], f"seen in {got[2]} pictures, mostly within {100 * got[1]:.1f} cm" if got else "", {s: round(100 * c[1], 1) for s, c in kept[h].items()})
    # the wrist first, then each joint of the fingers: all of them keep their places on the phone
    part = ["wrist"] + sorted({b.split(".")[0] for b in finger})
    grip = torch.zeros(H, len(part), 3)
    for h, s in sides.items():
        k = torch.tensor(np.flatnonzero((hold == h) & phone[2]))
        grip[h] = torch.stack([torch.einsum("nji,nj->ni", pr[k], at0[k][:, ix[f"{b}.{s}"]] - pc[k]).median(0).values for b in part]).clamp(-0.25, 0.25)
        if h in there:
            on = there[h][[0] + [FINGERS[b] for b in part[1:]]]
            told = torch.tensor(np.isfinite(on).all(1))
            grip[h, told, :2] = f32(on)[told]
            grip[h, told, 2] = 0
    # what is seen over the phone lies on it, what it hides lies behind: how high at least, or at most, above the plane of the lenses
    low, high = torch.full((H, len(part)), -9.0), torch.full((H, len(part)), 9.0)
    if hands is not None and "shows" in hands:
        for h in there:
            low[h, 1:], high[h, 1:] = -THICK - WRAP, WRAP
            points = [0] + [FINGERS[b] for b in part[1:]]
            t, near = before_it(V, hands, phone, hold, h, "LR".index(sides[h]), np.array(middle), points)
            t = t[points] * near
            low[h, t > 0], high[h, t < 0] = SKIN, -THICK - SKIN  # and no farther than that on the other side
            say(f"hold {h}: the phone is seen from its {'front' if near > 0 else 'far'} side; of the hand's points {int((t * near > 0).sum())} lie on it, {int((t * near < 0).sum())} behind")
            grip[h, :, 2] = torch.maximum(torch.minimum(grip[h, :, 2], high[h]), low[h])
    if note is not None:
        note.update(grip_part=np.array(part), grip_side=np.array([sides.get(h, "") for h in range(H)]), grip_low=low.numpy().copy(), grip_high=high.numpy().copy())
    grip.requires_grad_(True)
    hand = torch.tensor([[ix[f"{b}.{sides.get(int(h), 'R')}"] for b in part] for h in hold])
    shown = torch.tensor([float(int(h) in there) for h in hold])
    filmed = torch.zeros(n)  # instants with a clear picture of the holding hand within two of them
    if hands is not None:
        for a_, a, s in zip(hands["q"], V["i"][hands["q"]], hands["s"]):
            j = 0 if sides.get(int(hold[a])) == "L" else 1
            if V["mirror"][a_] and (s[91 + 21 * j : 112 + 21 * j] > 2.5).sum() >= 15:
                filmed[max(0, a - 2) : a + 3] = 1
    # where only the motion sensor carries the phone it is less surely there, and in a hand all the same
    use_grip = (0.3 + 0.7 * known) * torch.tensor([float(int(h) in sides) for h in hold])
    # joints in the pictures
    vR, vC, vK = f32(V["R"][q]), f32(V["C"][q]), f32(V["K"][q])
    seen2 = f32(B["j2d"][:, main])
    sure = f32(np.where(mir[:, None], 1.0, [0.02 if (m in ARM or m in LOW or m in finger) else 0.5 for m in MAIN + finger])) * f32(B["conf"])[:, None]
    ii = torch.tensor(i)
    if hands is not None:  # the points of hands.py, and less trust in the other model's arms where they are there
        hq = hands["q"]
        joint = [(ix[b], p) for b, ps in POINTS.items() if b in ix for p in ps]
        hb_, hp_ = torch.tensor([a for a, _ in joint]), [p for _, p in joint]
        h2, hs = f32(hands["kp"][:, hp_]), f32(np.clip((hands["s"][:, hp_] - 1.5) / 2, 0, 1))
        hR, hC, hK, hi = f32(V["R"][hq]), f32(V["C"][hq]), f32(V["K"][hq]), torch.tensor(V["i"][hq])
        many = max(1, int(V["mirror"][hq].sum()))
        each = f32(np.where(V["mirror"][hq], 1 / many, 1 / max(many, int((~V["mirror"][hq]).sum()))))[:, None]  # what was filmed directly never counts for more than the glass would
        see = [visible(hands, j) for j in (0, 1)]
        for k, a in enumerate(q):
            if int(a) in row:
                for m_, b in enumerate(MAIN + finger):
                    if mir[k] and (b in ARM or b in finger):
                        sure[k, m_] *= max(0.02, see["LR".index(b[-1])][row[int(a)]])
                for m_, b in enumerate(MAIN + finger):
                    if b in POINTS:
                        sure[k, m_] *= 1 - 0.9 * float(np.clip((hands["s"][row[int(a)], POINTS[b]].max() - 1.5) / 2, 0, 1))
    if deep is not None and len(deep):
        deep = deep[[sides.get(int(hold[V["i"][hands["q"][int(k)]]]), "") != "LR"[int(j)] for k, j in deep[:, :2]]]
    if deep is not None and len(deep):
        dq_ = hands["q"][deep[:, 0].astype(int)]
        di, dR, dC, dz, ds = torch.tensor(V["i"][dq_]), f32(V["R"][dq_][:, 2]), f32(V["C"][dq_]), f32(deep[:, 3]), f32(deep[:, 4])
        palm = [[("lowerarm01",) * 5, ("wrist", *(f"finger{f}-1" for f in (2, 3, 4, 5))), ("wrist",) * 5][int(p)] for p in deep[:, 2]]
        dj, dw = torch.tensor([[ix.get(f"{b}.{'LR'[int(j)]}", ix[f"wrist.{'LR'[int(j)]}"]) for b in bs] for bs, j in zip(palm, deep[:, 1])]), 0.2
        say(f"learned depth of the free arm: {int((deep[:, 2] == 0).sum())} elbows, {int((deep[:, 2] == 1).sum())} palms, {int((deep[:, 2] == 2).sum())} wrists")
    opt = torch.optim.Adam([dict(params=[d], lr=0.01), dict(params=[root], lr=0.004), dict(params=[turnA, size], lr=0.005), dict(params=[atA, grip], lr=0.004)])

    def rotv(v):
        a = v.pow(2).sum(-1, keepdim=True).add(1e-12).sqrt()[..., None]
        k = torch.zeros(*v.shape[:-1], 3, 3)
        k[..., 0, 1], k[..., 0, 2], k[..., 1, 0], k[..., 1, 2], k[..., 2, 0], k[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]
        return torch.eye(3) + torch.sin(a) / a * k + (1 - torch.cos(a)) / a**2 * (k @ k)

    def pose():
        M = rotv(d) @ G0t[:, main]
        G = M[:, slot] @ rel
        return G, chain(G, root, rest, parents, torch.exp(size))

    # the arm that does not hold the phone, where no picture within a sixth of a second shows it: it is not to be held out for nothing
    lost = torch.zeros(n, 2)
    if hands is not None:
        for j, s in enumerate("LR"):
            at_ = V["i"][hands["q"]][visible(hands, j) > 0.5]
            for a in range(n):
                if sides.get(int(hold[a]), "") != s and (not len(at_) or np.abs(V["t"][at_] - V["t"][a]).min() > 0.17):
                    lost[a, j] = 1
        say("instants without a sight of the free arm", lost.sum(0).int().tolist())
    wrists, chest = [ix["wrist.L"], ix["wrist.R"]], [ix[b] for b in ("upperarm01.L", "upperarm01.R", "root", "neck01")]
    gm = lambda r2: r2 / (1 + r2)
    if eyes is not None:
        ball, look = [ix["eye.L"], ix["eye.R"]], th[:, None] + torch.einsum("nij,ej->nei", Rh, f32(eyes))
    hb = ix["head"]
    A0t = f32(A0)
    same = torch.tensor((hold[1:-1] == hold[2:]) & (hold[1:-1] == hold[:-2])).float()
    for it in range(steps):
        G, at = pose()
        y = torch.einsum("qij,qbj->qbi", vR, at[ii][:, main] - vC[:, None])
        z = y[..., 2].clamp_min(0.05)
        uv = torch.stack([vK[:, 0, 0, None] * y[..., 0] / z + vK[:, 0, 2, None], vK[:, 1, 1, None] * y[..., 1] / z + vK[:, 1, 2, None]], -1)
        e = ((uv - seen2) * z[..., None] / vK[:, 0, 0, None, None]) / 0.02  # metres across, at that distance
        two = (gm(e.pow(2).sum(-1) / 4) * 4 * sure).sum() / len(q)
        if hands is not None:
            y = torch.einsum("qij,qbj->qbi", hR, at[hi][:, hb_] - hC[:, None])
            z = y[..., 2].clamp_min(0.05)
            uv = torch.stack([hK[:, 0, 0, None] * y[..., 0] / z + hK[:, 0, 2, None], hK[:, 1, 1, None] * y[..., 1] / z + hK[:, 1, 2, None]], -1)
            wide = max(0.02, 0.10 * (1 - it / (0.6 * steps)))  # far off at first, then only what agrees
            two = two + 1.5 * (gm((((uv - h2) * z[..., None] / hK[:, 0, 0, None, None]) / wide).pow(2).sum(-1)) * 4 * hs * each).sum()
        if deep is not None and len(deep):
            z = (torch.einsum("kj,kpj->kp", dR, at[di][torch.arange(len(di))[:, None], dj] - dC[:, None]) * dw).sum(1)
            two = two + 25 * gm(((z - dz) / (ds * max(1, 4 * (1 - it / (0.6 * steps))))) ** 2).sum() / many
        want = Rh @ (rotv(turnA) @ A0t)
        hd = ((G[:, hb] - want) / 0.03).pow(2).sum((1, 2)).mean() + ((at[:, hb] - th - torch.einsum("nij,j->ni", Rh, atA)) / 0.006).pow(2).sum(1).mean()
        if eyes is not None:
            hd = hd + 2 * ((at[:, ball] - look) / 0.004).pow(2).sum((1, 2)).mean()
        hw = torch.einsum("nij,nbj->nbi", pr, grip[torch.tensor(hold)]) + pc[:, None]
        g_ = (at[torch.arange(n)[:, None], hand] - hw) / 0.015
        # drawn to the phone from anywhere at first; in the end only pictures of the hand itself may say that it had left it
        far_ = 9 * torch.clamp(12 * (1 - it / (0.6 * steps)) + 1 - filmed, min=1) ** 2 * (1 + 24 * (1 - filmed))
        gp = ((gm(g_.pow(2).sum(-1) / far_[:, None]) * far_[:, None]).mean(1) * use_grip * (1 + 2 * shown)).mean() + 0.05 * (grip[:, 0] / 0.08).pow(2).sum(1).mean() + 0.3 * (grip[..., 2] / 0.03).pow(2).mean()
        up = torch.einsum("nji,nbj->nbi", pr, at[torch.arange(n)[:, None], hand] - pc[:, None])[..., 2]
        th_ = torch.tensor(hold)
        v = (torch.relu(low[th_] - up) + torch.relu(up - high[th_])) / 0.004
        gp = gp + 3 * (torch.where(v < 5, v**2, 10 * v - 25).mean(1) * use_grip).mean()  # a finger does not pass through the phone, filmed or not
        L_, R_, low_, top_ = (at[:, b] for b in chest)
        front = torch.nn.functional.normalize(torch.linalg.cross(L_ - R_, top_ - low_), dim=1)
        front = front * torch.sign((front * (look.mean(1) - at[:, hb])).sum(1, keepdim=True)).detach() if eyes is not None else front
        out_ = torch.relu(((at[:, wrists] - (L_ + R_)[:, None] / 2) * front[:, None]).sum(2) - 0.15) / 0.05
        gp = gp + 4 * (out_.pow(2) * lost).sum(1).mean()
        keep = (d / 0.25).pow(2).sum(-1).mean()
        sm = ((d[2:] - 2 * d[1:-1] + d[:-2]) / 0.03).pow(2).sum(-1).mean(1).mul(same).mean() + ((at[2:, main] - 2 * at[1:-1, main] + at[:-2, main]) / 0.006).pow(2).sum(-1).mean(1).mul(same).mean()
        loss = two + 0.5 * hd + gp + keep + 0.5 * sm + (size / 0.15).pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.996
        if it % 200 == 0 or it == steps - 1:
            with torch.no_grad():
                off = (e.norm(dim=-1) * 0.02 * 100).numpy()
                arm = np.array([m in ARM for m in MAIN])
                say(f"{it}: loss {float(loss):.2f}; joints off by cm in the glass {np.median(off[mir]):.1f}, arms {np.median(off[mir][:, :len(MAIN)][:, arm]):.1f}, direct {np.median(off[~mir][:, 6:10]):.1f}; head {100 * float((at[:, hb] - th - torch.einsum('nij,j->ni', Rh, atA)).norm(dim=1).median()):.1f}; hand from its place on the phone {100 * float(((g_.norm(dim=-1) * 0.015)[use_grip > 0]).median()) if use_grip.sum() else float('nan'):.1f}; size {float(torch.exp(size.detach())[0]):.3f}", flush=True)
    with torch.no_grad():
        G, at = pose()
    return G.numpy(), at.numpy(), float(torch.exp(size.detach())[0]), sides


def ways(V):
    """Which way the phone is held at each instant, as net.py counts it."""
    n = len(V["t"])
    D = np.array([1 if ((V["i"] == i) & (V["cam"] == 0) & ~V["mirror"]).any() else 0 if ((V["i"] == i) & (V["cam"] == 1) & ~V["mirror"]).any() else -1 for i in range(n)])
    for i in range(n):
        if D[i] < 0:
            D[i] = D[i - 1] if i and D[i - 1] >= 0 else next((a for a in D[i:] if a >= 0), 1)
    cut = [0]
    for i in range(1, n):
        if D[i] != D[i - 1] and V["t"][i] - V["t"][cut[-1]] > 0.7:
            cut.append(i)
    return np.searchsorted(np.array(cut), np.arange(n), "right") - 1


def changed_hands(hold, V, hands, phone, middle, least=5):
    """The ways of holding, ended too where the phone went from one hand to the other: there the hand that is on it, by what each picture shows of both, is
    one before and the other after. Pictures in which both or neither are on it say nothing."""
    out, new = hold.copy(), 0
    for h in range(int(hold.max()) + 1):
        said = []
        for r, q in enumerate(hands["q"]):
            i = int(V["i"][q])
            if hold[i] != h or not V["mirror"][q]:
                continue
            near = []
            for side in (0, 1):
                x, s = on_phone(V, {k: v[r : r + 1] for k, v in hands.items()}, phone, hold, h, side)
                sure = np.clip((s[0][PALM] - 1.5) / 2, 0, 1) if len(x) else np.zeros(5)
                near.append(sure.mean() > 0.2 and (sure > 0).sum() >= FEWEST and np.linalg.norm(x[0][PALM][sure > 0].mean(0) - middle) < REACH)
            if near[0] != near[1]:
                said.append((i, int(near[1])))
        at = np.flatnonzero(hold == h)
        out[at] = new
        said.sort()
        cost, back = np.zeros(2), []  # the hand that is on it all along, at the fewest changes and disagreements: a change is worth `least` / 2 pictures
        for _, v in said:
            come = cost[::-1] + least / 2 < cost
            back.append(np.where(come, [1, 0], [0, 1]))
            cost = np.where(come, cost[::-1] + least / 2, cost) + (np.arange(2) != v)
        side = [int(cost.argmin())] if said else []
        for b in back[:0:-1]:
            side.append(int(b[side[-1]]))
        side, saw = np.array(side[::-1]), np.array([v for _, v in said])
        cuts = np.r_[0, np.flatnonzero(np.diff(side)) + 1, len(side)] if said else np.zeros(1, int)
        kept = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= least and (saw[a:b] == side[a]).mean() >= 0.8]  # of one mind, and long enough
        for (a, b), (c, _) in zip(kept, kept[1:]):
            if side[a] != side[c]:
                new += 1
                out[at[at >= (said[b - 1][0] + said[c][0] + 1) // 2]] = new
        new += 1
    return out


if __name__ == "__main__":
    w, t0 = os.path.abspath(sys.argv[1]), time.time()
    src = w + "/views"
    V = dict(np.load(src + "/views.npz", allow_pickle=True))
    B = dict(np.load(src + "/bodies.npz", allow_pickle=True))
    P = np.load(w + "/poses.npz")
    n = len(V["t"])
    out = set(np.flatnonzero(kept_out(V["i"])).tolist())
    ok = np.array([int(q) not in out for q in B["q"]])
    for k in ("q", "conf", "shape", "rot", "at", "j2d"):
        B[k] = B[k][ok]
    hands = dict(np.load(src + "/hands.npz")) if os.path.exists(src + "/hands.npz") else None
    if hands is not None:
        ok = ~kept_out(V["i"][hands["q"]])
        hands = {k: v[ok] for k, v in hands.items()}
        hands = inside(hands, V["edge"][hands["q"]] if "edge" in V else None)
        shows = []  # whether the person is seen at each point, 1 or -1: over the phone, only what lies on it is. 0 where no picture could tell
        for q, kp in zip(hands["q"], hands["kp"]):
            u, v = np.round(kp).astype(int).clip(0, [719, 1279]).T
            at_ = [cv2.imread(f"{src}/{k}/{V['name'][q]}.png", 0) for k in ("person", "use")]
            told = np.full(len(kp), os.path.exists(f"{w}/parts/{V['name'][q]}.png"))  # without its parts named, all that lies over the phone was left out
            if len(P["led"]) and "b" in P["cams"] and str(V["name"][q])[0] == "b":
                j, i = list(P["cams"]).index("b"), int(V["i"][q])
                x = V["K"][q] @ (V["R"][q] @ (P["C"][j, i] + P["R"][j, i] @ P["led"] - V["C"][q]))
                told &= ~(np.hypot(*(kp - x[:2] / x[2]).T) < 70)  # nor does the light show what lies about it
            shows.append(np.where((at_[0][v, u] > 127) & (at_[1][v, u] > 127), 1.0, -1.0) * told)
        hands["shows"] = np.array(shows)
    hp = np.load(heads(w))
    mark = dict(zip(hp["use"].tolist(), hp["X"] * float(hp["width"])))
    eyes = None
    if all(k in mark for k in (33, 133, 362, 263)):  # the corners of the lids; the ball's middle lies 12 mm behind them
        eyes = np.array([(mark[362] + mark[263]) / 2, (mark[33] + mark[133]) / 2])
        across = eyes[0] - eyes[1]
        inward = hp["X"].mean(0) * float(hp["width"]) - np.mean([v for k, v in mark.items() if k in (1, 4, 5, 195, 197)] or [hp["X"].mean(0) * float(hp["width"])], 0)
        inward -= inward @ across / (across @ across) * across
        eyes = eyes + 0.012 * inward / max(1e-9, np.linalg.norm(inward))
        print("eyes apart mm", round(1000 * float(np.linalg.norm(across)), 1), "the body's", round(1000 * float(np.linalg.norm(np.subtract(*(B["rest"][list(B["names"]).index(b), :3, 3] for b in ("eye.L", "eye.R"))))), 1))
    note, way, phone, middle = {}, ways(V), (P["R"][0], P["C"][0], P["seen"].max(0) >= 12), np.array(MIDDLE.get(str(P["cams"][0]), (0.0, 0.0)))
    if hands is not None:
        way = changed_hands(way, V, hands, phone, middle)
    np.save(src + "/ways.npy", way)
    print("ways of holding the phone from s", np.round(V["t"][np.flatnonzero(np.diff(way, prepend=-1))], 1).tolist())
    path, deep = head_path(hp, n), None
    if hands is not None and os.path.exists(src + "/stand.npz"):
        S = np.load(src + "/stand.npz")
        deep = learned(V, hands, src, dict(zip(S["q"].tolist(), S["ab"])), path[1])
    G, at, size, sides = fit(B, V, path, phone, way, eyes, hands=hands, middle=middle, note=note, deep=deep)
    # a place at rest, times size, is taken to turn @ place + move by each bone
    rest, skin = B["rest"], B["skin"] * size
    turn = G @ rest[None, :, :3, :3].transpose(0, 1, 3, 2)
    move = at - np.einsum("nbij,bj->nbi", turn, rest[:, :3, 3] * size)
    np.savez(src + "/body.npz", turn=turn.astype(np.float32), move=move.astype(np.float32), rest=skin.astype(np.float32), weights=B["weights"], bones=B["bones"], faces=B["faces"], names=B["names"], at=at.astype(np.float32), size=size, heldby=np.array(list(sides.values())), **note)
    print("done", round(time.time() - t0), "s")
