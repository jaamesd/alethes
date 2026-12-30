"""The room as still Gaussians, the person as Gaussians carried by a net of small rigid pieces ("nodes"), each with a path of its own through
the recording and held to its neighbours, so that the body bends as a body does. Every picture, direct or in the mirror, is an ordinary view.
Drawn and densified with metal-gauss (MIT). Once each picture's light is known the room is made anew by Brush (Apache-2.0), which does it better.

.venv-scene: net.py FOLDER [name=value ...]      after stand.py. Writes net/duo.pt, net/score.json and pictures of the frames kept out.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
import os, sys, json, math, time, numpy as np, cv2, torch, torch.nn.functional as F
from scipy.spatial import cKDTree
from scene.split import believed, hands_shown, heads, kept_out, tinted
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(1, os.path.join(os.path.dirname(sys.path[0]), "third_party", "metal-gauss"))
from metal_gauss.metal_backend import render as raster
from metal_gauss import mcmc
w = os.path.abspath(sys.argv[1]); src, out = w + "/views", w + "/net"
o = dict(steps=6000, room=350000, person=200000, nodes=900, near=4, hold=8, arap=1.0, calm=1.0, mask=0.3, depth=0.3, seed=0, shot=0, light=1, brush=0.3, skin=0.05, flat=0.02, body=1, lamp=1, along=0.1, face=400, hands=400, grip=4, alone=1)  # alone: the person only, before the pictures themselves, for a scene that takes its room from fit.py; face: nodes more on the features, which move apart from the head; hands: nodes more on them, for fingers are thinner than the rest lie apart; lamp: the phone lights the person as a lamp in their hand would; brush: how far through the room is handed over; body: carried by bodyfit.py's skeleton where there is one
BODY = None
o.update(whole=1, side=1.0)  # whole: begin with the whole person of dress.py, who also teaches what no picture shows, as strongly as side
if os.path.exists(os.path.join(src, "dressed.npz")) and os.path.exists(os.path.join(src, "body.npz")): o.update(steps=2500, person=400000)  # it has its form already
for a in sys.argv[2:]: k, v = a.split("="); o[k] = type(o[k])(float(v))
ALONE = bool(o["alone"])
if ALONE: o["room"], o["brush"] = 3000, 0  # what is left of it is not drawn
os.makedirs(out, exist_ok=True); torch.manual_seed(o["seed"]); np.random.seed(o["seed"]); dev = "mps"; C0 = 0.28209479177387814; t0 = time.time()
X = lambda a, g=False: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev, requires_grad=g)
V = dict(np.load(src + "/views.npz", allow_pickle=True)); N = len(V["name"]); n = len(V["t"]); H, W = 1280, 720; dt = np.diff(V["t"]).mean()
hp = np.load(heads(w)); f0 = float(hp["width"])
IM = [torch.from_numpy(cv2.imread(f"{src}/rgb/{a}.png")[:, :, ::-1].copy()) for a in V["name"]]
PM = [torch.from_numpy(cv2.imread(f"{src}/person/{a}.png", 0)) for a in V["name"]]
US = [torch.from_numpy(cv2.imread(f"{src}/use/{a}.png", 0)) for a in V["name"]]
DP = [np.load(f"{src}/depth/{a}.npy").astype(np.float32) if os.path.exists(f"{src}/depth/{a}.npy") else None for a in V["name"]]
kind = V["cam"] * 2 + V["mirror"]; test = set(np.flatnonzero(kept_out(V["i"], o["hold"])).tolist()); train = [q for q in range(N) if q not in test]
paints = lambda q: not V["apart"][q] and V["seen"][q] >= 12  # may teach the room
dirf = np.array([1 if ((V["i"] == i) & (V["cam"] == 0) & ~V["mirror"]).any() else 0 if ((V["i"] == i) & (V["cam"] == 1) & ~V["mirror"]).any() else -1 for i in range(n)])
for i in range(n):
    if dirf[i] < 0: dirf[i] = dirf[i - 1] if i and dirf[i - 1] >= 0 else next((a for a in dirf[i:] if a >= 0), 1)
cut = [0]
for i in range(1, n):
    if dirf[i] != dirf[i - 1] and V["t"][i] - V["t"][cut[-1]] > .7 or i - cut[-1] == 0: cut.append(i)
if os.path.exists(src + "/ways.npy"): cut = np.flatnonzero(np.diff(np.load(src + "/ways.npy"), prepend=-1)).tolist()  # and where the phone changed hands
hold_of = np.searchsorted(np.array(cut), np.arange(n), "right") - 1; S = len(cut); print("ways the phone was held", S, "from s", np.round(V["t"][cut], 1))
print("views", N, "kept out", len(test), "read", round(time.time() - t0), "s", flush=True)
quat = lambda R: (lambda a: a * np.where(a[..., :1] < 0, -1, 1))(Ro.from_matrix(R).as_quat()[..., [3, 0, 1, 2]])
def mul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)
unit = lambda q: q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9)
def rot(q, x):  # turns x by q
    u, s = q[..., 1:], q[..., :1]; t = 2 * torch.cross(u, x, dim=-1); return x + s * t + torch.cross(u, t, dim=-1)
def mat(q):
    a, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y), 2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x), 2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)
# ---- how the person moves to begin with: the head as it was tracked; below it the body goes along less and turns little
I = hp["I"]; over = lambda v: np.stack([np.interp(np.arange(n), I, v[:, k]) for k in range(v.shape[1])], 1)
qh = quat(hp["R"]);
for i in range(1, len(qh)): qh[i] *= -1 if qh[i] @ qh[i - 1] < 0 else 1
qh = over(qh); qh /= np.linalg.norm(qh, axis=1, keepdims=True); th = over(hp["C"]); Rh = Ro.from_quat(qh[:, [1, 2, 3, 0]]).as_matrix()
ref = int(I[np.argmin(np.linalg.norm(hp["C"] - np.median(hp["C"], 0), axis=1))]); down = V["down"]
g = np.exp(-.5 * (np.arange(-20, 21) / 8) ** 2); g /= g.sum(); calm = np.stack([np.convolve(np.pad(th[:, k], 20, "edge"), g, "valid") for k in range(3)], 1)
Rrel = np.einsum("nij,kj->nik", Rh, Rh[ref]); neck = th[ref] + 0.62 * f0 * down + 0.35 * f0 * Rh[ref][:, 2]  # about the middle of the neck
St = np.load(src + "/stand.npz"); Bb = Ro.from_rotvec(St["turn"]).as_matrix(); pv = St["pivot"]; Bb, sb = np.einsum("nij,kj->nik", Bb, Bb[ref]), St["move"]; sb = sb - np.einsum("nij,j->ni", Bb, sb[ref])  # the body's, from where it is at the reference instant
def headness(x): h = (x - th[ref]) @ down / f0; return 1 / (1 + np.exp((h - 0.85) / 0.08))  # 1 on the head, 0 from the shoulders down
if o["body"] and os.path.exists(src + "/body.npz"):
    from skin import Body

    BODY = Body(src + "/body.npz")
    f_ = BODY.faces; e1_ = np.cross(BODY.rest[f_[:, 1]] - BODY.rest[f_[:, 0]], BODY.rest[f_[:, 2]] - BODY.rest[f_[:, 0]]); BODY.out = np.zeros_like(BODY.rest)
    for k_ in range(3): np.add.at(BODY.out, f_[:, k_], e1_)
    BODY.out /= np.linalg.norm(BODY.out, axis=1, keepdims=True) + 1e-12
    from lay import HEAD
    ISHEAD = np.array([a.startswith(HEAD) for a in BODY.names])
def carry(x, i, back=False):  # reference -> instant i, or back; with a skeleton the reference is the body at rest, arms away from the chest
    if BODY is not None:
        if back: y, d = BODY.back(x, i); return np.where((d < .09)[:, None], y, np.nan)
        return BODY.forth(BODY.share(BODY.tree, x)[0], x, i)[0]
    if not back:
        a = headness(x)[:, None]; return a * ((x - th[ref]) @ Rrel[i].T + th[i]) + (1 - a) * ((x - pv) @ Bb[i].T + pv + sb[i])
    b = (x - pv - sb[i]) @ Bb[i] + pv; y = b; z = (x - th[i]) @ Rrel[i] + th[ref]
    for _ in range(3): a = headness(y)[:, None]; y = a * z + (1 - a) * b
    return y
# ---- start: the room from the depth of every picture, the person from the depth brought to the reference instant
def lift(q, sel, s=1):
    d = DP[q]; vv, uu = np.nonzero(sel); K = V["K"][q]; z = d[vv, uu]; r = np.stack([(2 * uu + 1 - K[0, 2]) / K[0, 0], (2 * vv + 1 - K[1, 2]) / K[1, 1], np.ones(len(uu))], 1)
    return (r * z[:, None]) @ V["R"][q] + V["C"][q], IM[q][2 * vv, 2 * uu].numpy() / 255.0
def edge(d): l = np.log(np.maximum(d, .05)); return (np.hypot(cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)) < .2) & (d > .05)
def thin(x, c, size, most):
    k = np.floor(x / size).astype(np.int64); _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    m = lambda v: np.stack([np.bincount(inv, v[:, j]) / cnt for j in range(3)], 1); x, c = m(x), m(c); ok = cnt >= 2; x, c = x[ok], c[ok]
    if len(x) > most: s = np.random.choice(len(x), most, False); x, c = x[s], c[s]
    return x, c
rx, rc, px, pc, rj, pj, ph_ = [], [], [], [], [], [], []
gain = np.ones((N, 3)); med = {}
for q in train:
    if DP[q] is None: continue
    d = DP[q]; ok = edge(d); p = PM[q][::2, ::2].numpy(); g_ = np.zeros_like(ok); g_[1::4, 1::4] = 1
    if paints(q): a, b = lift(q, ok & g_ & (cv2.dilate(p, np.ones((15, 15), np.uint8)) < 20)); rx.append(a); rc.append(b); rj.append(np.full(len(a), V["cam"][q]))
    if (p > 200).mean() > .01:
        a, b = lift(q, ok & g_ & (cv2.erode(p, np.ones((5, 5), np.uint8)) > 200)); i = V["i"][q]; near = np.linalg.norm(a - calm[i], axis=1) < 6.5 * f0; a, b = a[near], b[near]
        if len(a) and BODY is not None: y_ = carry(a, i, True); fine = np.isfinite(y_).all(1); fine[fine] &= BODY.share(BODY.tree, y_[fine])[0][:, ISHEAD].sum(1) > .5; a, b, y_ = a[fine], b[fine], y_[fine]
        else: y_ = carry(a, i, True) if len(a) else a
        if len(a): px.append(y_); pc.append(b); pj.append(np.full(len(a), V["cam"][q])); ph_.append(np.full(len(a), hold_of[i]))
main = int(np.argmax([(V["cam"] == j).sum() for j in range(2)])) if len(V["cams"]) < 2 else [str(c) for c in V["cams"]].index("b")
def match(x, c, j):  # colour of camera a in the main camera's: c_main = A c + b, from voxels both saw
    k = np.floor(x / .03).astype(np.int64); _, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.ravel(); m_ = inv.max() + 1; a = j == main
    f = lambda sel: (np.bincount(inv[sel], minlength=m_), np.stack([np.bincount(inv[sel], c[sel, k], m_) for k in range(3)], 1)); na, ca = f(a); nb, cb = f(~a); ok = (na >= 4) & (nb >= 4)
    return cb[ok] / nb[ok, None], ca[ok] / na[ok, None]
if BODY is not None:  # below the neck: the skeleton's own skin, where it was filmed
    K_ = np.load(src + "/skin.npz")  # its tones are sums, with their weights last
    for j in range(len(V["cams"])):
        g_ = ~K_["head"] & (K_["tone"][:, j, 3] > 0); px.append(np.repeat(K_["x"][g_], 2, 0).astype(float)); pc.append(np.repeat(K_["tone"][g_, j, :3] / K_["tone"][g_, j, 3:], 2, 0)); pj.append(np.full(2 * g_.sum(), j)); ph_.append(np.zeros(2 * g_.sum(), int))
rx, rc, rj, px, pc, pj = map(np.concatenate, (rx, rc, rj, px, pc, pj)); CA = np.tile(np.c_[np.eye(3), np.zeros(3)], (max(2, len(V["cams"])), 1, 1))  # main -> camera
if len(np.unique(rj)) > 1:
    a, b = match(rx, rc, rj); a2, b2 = match(px, pc, pj); a, b = np.r_[a, a2], np.r_[b, b2]; wt = np.ones(len(a)); Q = np.c_[b, np.ones(len(b))]
    _, k_, c_ = np.unique(np.floor(b / .08).astype(int), axis=0, return_inverse=True, return_counts=True); say = 1 / np.maximum(c_[k_.ravel()], 20) ** .5; say /= say.mean(); wt = say  # pale walls outnumber the clothes forty to one
    for _ in range(20):
        M_ = np.linalg.lstsq(np.r_[Q * wt[:, None], np.eye(4) * [3, 3, 3, .5]], np.r_[a * wt[:, None], np.c_[np.eye(3) * 3, np.zeros(3)].T], rcond=None)[0].T
        e = np.abs(Q @ M_.T - a).max(1); wt = say / (1 + (e / .05) ** 2)
    CA[1 - main] = M_; inv = np.linalg.inv(M_[:, :3]); print("colours matched on", len(a), "places, left over %.3f" % np.median(e), M_.round(2).tolist())
    fix = lambda c, j: np.where((j != main)[:, None], (c - M_[:, 3]) @ inv.T, c).clip(0, 1); rc, pc = fix(rc, rj), fix(pc, pj)
rx, rc = thin(rx, rc, .012, o["room"] // 2); px_all, ph_ = px, np.concatenate(ph_); px, pc = thin(px, pc, .0035, o["person"] // 2)
far = cKDTree(px).query(px, 12)[0][:, -1] < .03; px, pc = px[far], pc[far]
print("start room", len(rx), "person", len(px), "extent m", np.ptp(rx, 0).round(2), np.ptp(px, 0).round(2), round(time.time() - t0), "s", flush=True)
def cloud(x, c, most, cap):
    d = np.clip(cKDTree(x).query(x, 4)[0][:, 1:].mean(1), 1e-4, cap); m = len(x); pad = lambda a, v: np.concatenate([a, np.full((most - m, *a.shape[1:]), v)])
    G = dict(means=pad(x, 0.), quats=np.tile([1., 0, 0, 0], (most, 1)), log_scales=pad(np.log(d)[:, None].repeat(3, 1), -7.), logit_opac=pad(np.full(m, -1.), -9.), sh=pad(((c - .5) / C0)[:, None], 0.))
    return {k: X(v, True) for k, v in G.items()}, m
WHOLE = dict(np.load(src + "/dressed.npz")) if o["whole"] and BODY is not None and os.path.exists(src + "/dressed.npz") else None
def on_arms():  # below the elbow a piece may be there in one way of holding the phone and not in another: hidden, an arm's place is only a guess
    a = np.zeros(o["person"], np.float32); a[:nP] = BODY.share(BODY.tree, Pe["means"][:nP].detach().cpu().numpy().astype(float))[0][:, [q.startswith(("lowerarm", "wrist", "finger", "metacarpal")) for q in BODY.names]].sum(1) > .5; return X(a)
SHOWN = np.ones((S, 2), bool)  # whether a hand, left and right, was in view at all in each way of holding the phone
if BODY is not None and os.path.exists(src + "/hands.npz"):
    h_, g_ = np.load(src + "/hands.npz"), np.load(src + "/body.npz")
    held = [str(a) if (b > -9).any() else "" for a, b in zip(g_["grip_side"], g_["grip_low"])] if "grip_low" in g_.files else []  # where no picture showed it on the phone the side is a guess
    SHOWN = hands_shown(V["i"][h_["q"]], h_["s"], hold_of, S, o["hold"], held)
    if WHOLE is not None: SHOWN[:] = True  # an arm that ends at the wrist is stranger than a hand put where the skeleton has it
    print("hands in view, left and right, by way of holding", SHOWN.tolist(), "held by", held)
@torch.no_grad()
def unseen():  # what is above the elbow is always there; a hand that no picture shows is nowhere to be drawn
    Pe["seg"] *= arms[:, None]; MAY.fill_(1.)
    if SHOWN.all(): return
    w_ = BODY.share(BODY.tree, Pe["means"][:nP].detach().cpu().numpy().astype(float))[0]
    for j, side in enumerate((".L", ".R")):
        own = X(w_[:, [q.startswith(("wrist", "finger", "metacarpal")) and q.endswith(side) for q in BODY.names]].sum(1) > .5) > 0
        for k in np.flatnonzero(~SHOWN[:, j]): Pe["seg"][:nP, k] = torch.where(own, torch.full_like(Pe["seg"][:nP, k], -12.), Pe["seg"][:nP, k]); MAY[:nP, k] *= (~own).float()
    a = Pe["logit_opac"][:nP]; hid = MAY[:nP].amin(1) < 1; a[hid] = a[hid].clamp(max=5.); a[MAY[:nP].amax(1) < 1] = -9.  # else a hidden piece grows ever denser until it shows
if WHOLE is not None: px, pc, px_all, ph_ = WHOLE["x"].astype(float), WHOLE["c"], WHOLE["x"], np.zeros(len(WHOLE["x"]), int)
o["person"] = max(o["person"], len(px)); Rm, nR = cloud(rx, rc, o["room"], .03); Pe, nP = cloud(px, pc, o["person"], .008); sg = np.zeros((o["person"], S)); at = np.stack([cKDTree(px_all[ph_ == h]).query(px, distance_upper_bound=.02)[0] < .02 if (ph_ == h).sum() > .1 * len(ph_) else np.ones(len(px), bool) for h in range(S)], 1)
MAY = torch.ones((o["person"], S), device=dev)  # whether a piece may be seen at all in each way of holding
if WHOLE is not None:
    with torch.no_grad():
        for k_, v_ in dict(quats=WHOLE["q"], log_scales=np.log(WHOLE["s"].clip(3e-4, .02)), logit_opac=np.log(WHOLE["a"].clip(.01, .99) / (1 - WHOLE["a"].clip(.01, .99)))).items(): Pe[k_][:nP] = X(v_)
sg[:len(px)] = np.where(at | ~at.any(1, keepdims=True), 0., -2.); sg = sg * (BODY is None); Pe["seg"] = X(sg, True); arms = on_arms() if BODY is not None else None; BODY is not None and unseen(); print("pieces some hold lacks %.2f" % (~at).any(1).mean())
# ---- the nodes: spread evenly over the person; each knows its neighbours
def spread(x, m):
    x = X(x); i = 0; L = [0]; d = ((x - x[0]) ** 2).sum(1)
    for _ in range(m - 1): i = int(d.argmax()); L.append(i); d = torch.minimum(d, ((x - x[i]) ** 2).sum(1))
    return x[L]
node = spread(px[np.random.permutation(len(px))[:40000]], o["nodes"])
if BODY is not None and o["face"]:
    soft_ = np.array([a.startswith(("jaw", "oris", "levator", "special", "orbic", "tempor", "oculi", "risor", "eye")) for a in BODY.names]); f_ = px[np.random.permutation(len(px))[:60000]]; f_ = f_[BODY.share(BODY.tree, f_)[0][:, soft_].sum(1) > .3]
    if len(f_) > 2000: node = torch.cat([node, spread(f_, int(o["face"]))]); print("nodes on the face", int(o["face"]))
if BODY is not None and o["hands"]:
    f_ = px[np.random.permutation(len(px))]; f_ = f_[BODY.share(BODY.tree, f_)[0][:, [a.startswith(("finger", "metacarpal", "wrist")) for a in BODY.names]].sum(1) > .5]
    if len(f_) > 200: k_ = min(int(o["hands"]), len(f_) // 2); node = torch.cat([node, spread(f_[:60000], k_)]); print("nodes on the hands", k_, "of places", len(f_))
M = len(node); nn_ = node.cpu().numpy(); reach = cKDTree(nn_).query(nn_, 5)[0][:, 1:].mean(1)
Kn = 8; e_ = X(cKDTree(nn_).query(nn_, Kn + 1)[1][:, 1:]).long(); ew = torch.exp(-((node[e_] - node[:, None]) ** 2).sum(-1) / (2 * X(reach)[:, None] ** 2 * 2)); ew = ew / ew.sum(1, keepdim=True)
W_ = BODY.share(BODY.tree, nn_)[0] if BODY is not None else None; a_ = headness(nn_); q0 = np.zeros((n, M, 4)); x0 = np.zeros((n, M, 3)); qr, qb = quat(Rrel), quat(Bb)
for i in range(1, n): qr[i] *= -1 if qr[i] @ qr[i - 1] < 0 else 1; qb[i] *= -1 if qb[i] @ qb[i - 1] < 0 else 1
for i in range(n):
    if BODY is not None:
        x0[i], q0[i] = BODY.forth(W_, nn_, i); q0[i] *= np.where((q0[i] * q0[i - 1]).sum(1) < 0, -1, 1)[:, None] if i else 1; continue
    x0[i] = carry(nn_, i); s = qr[i] * (1 if qr[i] @ qb[i] >= 0 else -1); q_ = a_[:, None] * s + (1 - a_[:, None]) * qb[i]; q0[i] = q_ / np.linalg.norm(q_, axis=1, keepdims=True)
nq, nx = X(q0, True), X(x0, True); rad = X(np.log(np.clip(reach, .004, .06)), True)
def bind(x):  # the nodes that carry each piece, by where it is at the reference instant
    global nrm, near_
    if BODY is not None: d_, j_ = BODY.tree.query(x.detach().cpu().numpy(), workers=-1); nrm = X(BODY.out[BODY.skin[j_]]); near_ = X(d_ < .012)
    with torch.no_grad(): return torch.cat([torch.cdist(a, node).topk(o["near"], largest=False)[1] for a in x.split(20000)])
hold = bind(Pe["means"][:nP])
LARGE = .02 if WHOLE is not None else .014
class Held:  # a learned person has its form already: the pictures may move its pieces a little, and may not thin it out
    def __init__(s): s.x, s.size, s.solid = Pe["means"][:nP].detach().clone(), Pe["log_scales"][:nP].detach().clone(), Pe["logit_opac"][:nP].detach().clone(); s.far, s.tint = X(np.where(WHOLE["head"] > .5, .006, .004))[:, None], X(np.where(WHOLE["head"] > .5, 1., .12))[:, None]; s.dark = X(s.shade(s.x))[:, None]

    @staticmethod
    def shade(x):  # how much darker than its form a piece may get: a watch may be black, but what is dark on a finger is the phone or the gap behind it
        if BODY is None: return np.full(len(x), .6)
        return .6 - .5 * BODY.share(BODY.tree, x.cpu().numpy().astype(float))[0][:, [q.startswith(("finger", "metacarpal")) for q in BODY.names]].sum(1)

    def trust(s, squarely):  # what the pictures saw only at a slant they smear: there the form and colour it came with count for more
        f = believed(squarely)[:, None]; head = X((WHOLE["head"] > .5).astype(np.float32))[:, None] > 0
        for k, least, most in (("far", .002, s.far), ("dark", torch.where(head, .15, s.tint), torch.where(head, 1., s.dark)), ("tint", torch.where(head, .1, s.tint), s.tint)): setattr(s, k, least + (most - least).clamp_min(0) * f)

    @torch.no_grad()
    def __call__(s):
        d = Pe["means"][:nP] - s.x; Pe["means"][:nP] = s.x + d * (s.far / d.norm(dim=1, keepdim=True).clamp_min(1e-9)).clamp(max=1)
        Pe["log_scales"][:nP] = torch.minimum(torch.maximum(Pe["log_scales"][:nP], s.size - .7), s.size + .4); Pe["logit_opac"][:nP] = torch.maximum(Pe["logit_opac"][:nP], s.solid - 1.5)
        if TEACH is not None and TEACH.learned: Pe["sh"][:nP, 0] = (tinted(Pe["sh"][:nP, 0] * C0 + .5, TEACH.G["sh"][:, 0] * C0 + .5, s.tint, s.dark) - .5) / C0
HELD = Held() if WHOLE is not None else None
def moved(x, q, hold, i):
    c = node[hold]; d = x[:, None] - c; w_ = torch.exp(-(d ** 2).sum(-1) / (2 * rad[hold].exp() ** 2)) + 1e-6; w_ = w_ / w_.sum(1, keepdim=True); Q = unit(nq[i])[hold]; T = nx[i][hold]
    y = ((rot(Q, d) + T) * w_[..., None]).sum(1); Q = Q * torch.sign((Q * Q[:, :1]).sum(-1, keepdim=True)).detach(); Q = unit((Q * w_[..., None]).sum(1)); return y, mul(Q, unit(q)), Q
# ---- cameras may move a little; each picture has its own light, room and person apart
qv, Cv = X(quat(V["R"])), X(V["C"]); dq, dc = X(np.zeros((N, 3)), True), X(np.zeros((N, 3)), True); lr_, lp_ = X(np.zeros((N, 6)), True), X(np.zeros((N, 9)), True); eye = torch.eye(4); cam_ = X(CA, True)
PP = np.load(w + "/poses.npz"); lampC = X(PP["C"][0] + np.einsum("nij,j->ni", PP["R"][0], PP["screen"]))
def glow(y, Q, i):  # how strongly the phone lights each piece: by its slant and by how near it is; a screen is wide, so the edge is soft
    l = lampC[i] - y; r = l.norm(dim=1, keepdim=True).clamp_min(.08); return ((rot(Q, nrm[:len(y)]) * l / r).sum(1, keepdim=True) * .8 + .2).clamp_min(0) * (.09 / r ** 2).clamp(max=4.)
def lit(sh, L, j, g=None):
    c = (sh * C0 + .5) @ cam_[j][:, :3].T + cam_[j][:, 3]; k = 1 + L[:3]
    if g is not None: k = k + L[6:9] * g[:, None]
    return (c * k + L[3:6] - .5) / C0
def placed(q, i=None, who="both", s=None):
    s = s or dict(dq=dq[q], dc=dc[q], lr=lr_[q], lp=lp_[q]); Q = unit(mul(torch.cat([torch.ones(1, device=dev), s["dq"] / 2]), qv[q])); R = mat(Q); C = Cv[q] + s["dc"]; L = []
    if who != "person": L.append(((Rm["means"][:nR] - C) @ R.T, mul(Q.expand(nR, 4), unit(Rm["quats"][:nR])), Rm["log_scales"][:nR], Rm["logit_opac"][:nR], lit(Rm["sh"][:nR], s["lr"], int(V["cam"][q])), torch.zeros(nR, device=dev)))
    if who != "room":
        i_ = int(V["i"][q]) if i is None else i; y, r, Q_ = moved(Pe["means"][:nP], Pe["quats"][:nP], hold, i_); g_ = glow(y.detach(), Q_.detach(), i_) if BODY is not None and o["lamp"] else None
        L.append(((y - C) @ R.T, mul(Q.expand(nP, 4), r), Pe["log_scales"][:nP], Pe["logit_opac"][:nP] + Pe["seg"][:nP, hold_of[int(V["i"][q]) if i is None else i]], lit(Pe["sh"][:nP], s["lp"], int(V["cam"][q]), g_), torch.ones(nP, device=dev)))
    x, r, a, b, c, h = map(torch.cat, zip(*L)); return x, r, a.exp(), torch.sigmoid(b), c, h
WHO = "person" if ALONE else "both"
def over(rgb, al, y): return rgb + (1 - al)[..., None] * y if ALONE else rgb  # what the person does not cover is as it was filmed
def shoot(a, K, sc=1.0, sh=None):
    k = torch.tensor(np.array(K), dtype=torch.float32); k[:2] *= sc; return raster(*a[:4], a[4] if sh is None else sh, k, eye, int(W * sc), int(H * sc), sh_degree=0, near=.08, far=100.0)  # as the viewer: nothing closer to a lens than that
_w = torch.exp(-.5 * ((torch.arange(11., device=dev) - 5) / 1.5) ** 2); _w /= _w.sum()
blur = lambda x: F.conv2d(F.conv2d(x, _w.view(1, 1, 1, 11).expand(3, 1, 1, 11), padding=(0, 5), groups=3), _w.view(1, 1, 11, 1).expand(3, 1, 11, 1), padding=(5, 0), groups=3)
def ssim(a, b):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]; ma, mb = blur(a), blur(b); va, vb, c = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))[0].mean(0)
def hands_in(src, wide=26):
    """Where hands are in the pictures: a hand is a hundredth of a picture, and at the weight of its size its fingers run together"""
    if not o["grip"] or not os.path.exists(src + "/hands.npz"): return {}
    h, out = np.load(src + "/hands.npz"), {}
    for q, k, s in zip(h["q"], h["kp"], h["s"]):
        m = np.zeros((H // 4, W // 4), np.uint8)
        for a in (91, 112):
            if (s[a : a + 21] > 2.5).sum() >= 15: cv2.fillConvexPoly(m, cv2.convexHull((k[a : a + 21] / 4).round().astype(np.int32)), 255)
        if m.any(): out[int(q)] = torch.from_numpy(cv2.GaussianBlur(cv2.dilate(m, np.ones((wide // 2 + 1,) * 2, np.uint8)), (0, 0), 3).astype(np.float32) / 255)
    return out
GRIP = hands_in(src)


def truth(q, sc):
    f = lambda a: F.interpolate(a.to(dev).float().reshape(1, -1, H, W) / 255, scale_factor=sc, mode="area")[0] if sc < 1 else a.to(dev).float().reshape(-1, H, W) / 255
    return f(IM[q].permute(2, 0, 1)).permute(1, 2, 0), f(PM[q])[0], (f(US[q])[0] > .99).float()
SPAN = (float(np.linalg.norm(rx.std(0))), .35)
lrs = dict(means=1.6e-4, quats=1e-3, log_scales=5e-3, logit_opac=4e-2, sh=2.5e-3, seg=2e-2)
adam = lambda G, s: torch.optim.Adam([dict(params=[v], lr=lrs[k] * (s if k == "means" else 1), name=k) for k, v in G.items()], eps=1e-15)
oR, oP = adam(Rm, SPAN[0]), adam(Pe, SPAN[1])
class Path:  # the same, but what one instant learns its neighbours in time learn too, over ever shorter stretches
    def __init__(s, **p): s.p, s.m, s.v, s.t = p, {k: torch.zeros_like(a) for k, (a, _) in p.items()}, {k: torch.zeros_like(a) for k, (a, _) in p.items()}, np.zeros(n)
    @torch.no_grad()
    def step(s, i, f, wide):
        L = [a for a in (i - 1, i, i + 1) if 0 <= a < n]; s.t[L] += 1; R_ = max(1, int(3 * wide))
        for k, (a, lr) in s.p.items():
            g = a.grad[L]; s.m[k][L] = .8 * s.m[k][L] + .2 * g; s.v[k][L] = .98 * s.v[k][L] + .02 * g * g
            for b in L:
                t = float(s.t[b]); d = lr * f * (s.m[k][b] / (1 - .8 ** t)) / ((s.v[k][b] / (1 - .98 ** t)).sqrt() + 1e-12)
                if b != i: a[b] -= .5 * d; continue
                J = np.arange(max(0, b - R_), min(n, b + R_ + 1)); J = J[hold_of[J] == hold_of[b]]; e = np.exp(-.5 * ((J - b) / max(wide, .05)) ** 2)
                if k == "nq": q = a[torch.as_tensor(J, device=dev)]; sg = torch.sign((q * a[b]).sum(-1, keepdim=True)); a[torch.as_tensor(J, device=dev)] = q - sg * d * X(e)[:, None, None]
                else: a[torch.as_tensor(J, device=dev)] -= d * X(e)[:, None, None]
            a.grad = None
class Each:  # Adam that moves only the rows just used
    def __init__(s, **p): s.p, s.m, s.v, s.t = p, {k: torch.zeros_like(a) for k, (a, _) in p.items()}, {k: torch.zeros_like(a) for k, (a, _) in p.items()}, {k: torch.zeros(len(a), device=dev) for k, (a, _) in p.items()}
    @torch.no_grad()
    def step(s, rows, f):
        for k, (a, lr) in s.p.items():
            if a.grad is None: continue
            for r in rows[k]:
                g = a.grad[r]; s.t[k][r] += 1; t = float(s.t[k][r]); s.m[k][r] = .8 * s.m[k][r] + .2 * g; s.v[k][r] = .98 * s.v[k][r] + .02 * g * g
                a[r] -= lr * f * (s.m[k][r] / (1 - .8 ** t)) / ((s.v[k][r] / (1 - .98 ** t)).sqrt() + 1e-12)
            a.grad = None
own = Each(dq=(dq, 4e-4), dc=(dc, 3e-4), lr=(lr_, 1.5e-2), lp=(lp_, 1.5e-2)); path = Path(nq=(nq, 2.5e-3), nx=(nx, 5e-4)); oN = torch.optim.Adam([dict(params=[rad], lr=1e-3), dict(params=[cam_], lr=2e-4)])
def stiff(i):  # neighbours keep their distance and turn alike; over time each node goes smoothly
    q, x = unit(nq[i]), nx[i]; d = node[e_] - node[:, None]; r = rot(q[:, None].expand(-1, Kn, -1), d) + x[:, None] - x[e_]; same = 1 - (q[:, None] * q[e_]).sum(-1).pow(2)
    a, b = max(0, i - 1), min(n - 1, i + 1); s = (nx[b] - 2 * x + nx[a]); qs = unit(nq[a]) * torch.sign((nq[a] * q).sum(-1, keepdim=True)).detach() + unit(nq[b]) * torch.sign((nq[b] * q).sum(-1, keepdim=True)).detach() - 2 * q
    return ((r / .004).pow(2).sum(-1).add(1e-6).sqrt() * ew).sum(1).mean() * .02 * o["arap"] + (same * ew).sum(1).mean() * 2 * o["arap"], ((s / .002).pow(2).sum(-1).add(1e-6).sqrt().mean() * .004 + (qs / .01).pow(2).sum(-1).add(1e-6).sqrt().mean() * .004) * o["calm"]
order, log_t = [], time.time(); steps = o["steps"]; DONE = False


def by_brush():  # an ordinary trainer, given every picture of the room in one light, without person, phone and wall
    import shutil
    import subprocess

    from brush import HERE, ply

    app = os.environ.get("ALETHES_BRUSH_MAIN") or os.path.join(HERE, "..", "third_party", "brush-main", "brush")
    if not os.path.exists(app): return None
    at = out + "/room"; shutil.rmtree(at, ignore_errors=True)
    for a in ("images", "masks", "sparse/0"): os.makedirs(f"{at}/{a}")
    L, A = lr_.detach().cpu().numpy(), cam_.detach().cpu().numpy(); turned = unit(mul(torch.cat([torch.ones(N, 1, device=dev), dq.detach() / 2], 1), qv)).cpu().numpy(); spot = (Cv + dc.detach()).cpu().numpy(); cam, img = [], []
    for q in train:
        if not paints(q): continue
        m = (US[q].numpy() > 127) & (cv2.dilate((PM[q].numpy() > 60).astype(np.uint8), np.ones((21, 21), np.uint8)) == 0)
        if m.mean() < .04: continue
        a = A[int(V["cam"][q])]; y = ((IM[q].numpy() / 255.0 - L[q, 3:]) / (1 + L[q, :3]) - a[:, 3]) @ np.linalg.inv(a[:, :3]).T; k = len(cam) + 1; K = V["K"][q]; name = str(V["name"][q]); t = -Ro.from_quat(turned[q][[1, 2, 3, 0]]).apply(spot[q])
        cv2.imwrite(f"{at}/images/{name}.png", (y.clip(0, 1) * 255).round().astype(np.uint8)[:, :, ::-1]); cv2.imwrite(f"{at}/masks/{name}.png", m.astype(np.uint8) * 255)
        cam.append(f"{k} PINHOLE {W} {H} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}"); img.append(f"{k} " + " ".join(f"{v}" for v in [*turned[q], *t]) + f" {k} {name}.png\n")
    g = {k: v[:nR].detach().cpu().numpy() for k, v in Rm.items()}; J = np.flatnonzero(1 / (1 + np.exp(-g["logit_opac"])) > .1); J = np.random.default_rng(0).permutation(J)[:150000]; c = ((g["sh"].reshape(-1, 3)[J] * C0 + .5).clip(0, 1) * 255).astype(int)
    open(at + "/sparse/0/cameras.txt", "w").write("\n".join(cam) + "\n"); open(at + "/sparse/0/images.txt", "w").write("\n".join(img)); np.savetxt(at + "/sparse/0/points3D.txt", np.c_[np.arange(1, len(J) + 1), g["means"][J], c, np.ones(len(J))], fmt="%d %.5f %.5f %.5f %d %d %d %.1f")
    t1 = time.time(); told = subprocess.run([app, at, "--total-train-iters", "10000", "--sh-degree", "0", "--max-splats", str(o["room"]), "--max-resolution", "1280", "--growth-stop-iter", "7000", "--export-every", "10000", "--export-path", at, "--export-name", "room.ply"], capture_output=True, text=True, timeout=1500)
    if not os.path.exists(at + "/room.ply"): print("brush made no room:", told.stderr[-300:], flush=True); return None
    G = ply(at + "/room.ply"); shutil.rmtree(at); print("room by brush", len(cam), "pictures", len(G["means"]), "pieces %.0f s" % (time.time() - t1), flush=True); return G


class Unfilmed:
    """The learned person as it came, moved as the person moves. Seen from where no camera was it says what the pictures do not: the form everywhere, the colour of what they never showed."""

    def __init__(s):
        s.G = {k: v[:nP].detach().clone() for k, v in Pe.items() if k != "seg"}; s.hold = hold.clone(); s.colour, s.learned = s.G["sh"][:, 0] * C0 + .5, False; s.rng = np.random.default_rng(1); s.shown, s.squarely = torch.zeros(nP, device=dev), torch.zeros(nP, device=dev)
        for q in train[::2]:
            if not hasP[q]: continue
            c = s.colour.clone().requires_grad_(True); y, r, a, b = s.at(int(V["i"][q])); Q = unit(qv[q]); R = mat(Q)
            with torch.no_grad(): square = ((F.cosine_similarity(rot(moved(s.G["means"], s.G["quats"], s.hold, int(V["i"][q]))[2], nrm[:nP]), Cv[q] - y) - .35) / .35).clamp(0, 1)
            rgb = raster((y - Cv[q]) @ R.T, mul(Q.expand(len(y), 4), r), a, b, ((c - .5) / C0)[:, None], X_K(V["K"][q], .5), eye, W // 2, H // 2, sh_degree=0, near=.08, far=100.)[0]
            _, pm, u = truth(q, .5); (rgb.sum(-1) * u * (pm > .5)).sum().backward(); g_ = c.grad.abs().sum(1) / 3; s.shown += g_; s.squarely += g_ * square
        size = s.G["log_scales"].exp().sort(1).values; area = (size[:, 1] * size[:, 2] / .004 ** 2).clamp_min(.2); s.shown /= area; s.squarely /= area  # a large piece fills more pixels, and is no better known for it
        s.new = 1 - believed(s.squarely); print("of the learned person never filmed %.2f, nor squarely %.2f" % (float((s.shown < 3).float().mean()), float((s.new > .5).float().mean())), flush=True)

    @torch.no_grad()
    def at(s, i):
        y, r, _ = moved(s.G["means"], s.G["quats"], s.hold, i); return y, r, s.G["log_scales"].exp(), torch.sigmoid(s.G["logit_opac"])

    def camera(s, i):  # anywhere around, at all of the person or closely at the head or a hand
        with torch.no_grad():
            w = s.rng.random(); L = s.close[0 if w < .35 else 1 + int(s.rng.integers(2)) if w < .6 else 3]; at_ = moved(s.G["means"][L], s.G["quats"][L], s.hold[L], i)[0].mean(0).cpu().numpy()
        far = s.rng.uniform(.45, .8) if w < .6 else s.rng.uniform(.8, 1.5); yaw, up_ = s.rng.uniform(-np.pi, np.pi), s.rng.uniform(-.35, .7); d = np.array(V["down"], float); a = np.cross(d, [1, 0, 0] if abs(d[0]) < .7 else [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
        C = at_ + far * (np.cos(up_) * (np.cos(yaw) * a + np.sin(yaw) * b) - np.sin(up_) * d); z = at_ - C; z /= np.linalg.norm(z); x = np.cross(d, z); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z]), C

    @torch.no_grad()
    def learn(s):  # its colours as the pictures have them: what was filmed nearby, of the same sort, says how far they are off
        known = (s.shown > 6).cpu().numpy(); x = s.G["means"].cpu().numpy(); c = s.colour.cpu().numpy(); own = (Pe["sh"][:nP, 0] * C0 + .5).cpu().numpy(); solid_ = (torch.sigmoid(Pe["logit_opac"][:nP]) > .3).cpu().numpy(); d, j = cKDTree(Pe["means"][:nP].cpu().numpy()[solid_]).query(x[known], 6, workers=-1)
        ok = (d[:, 0] < .01) & np.isfinite(d[:, -1])
        if ok.sum() < 300: return  # too little was filmed to go by
        now = own[solid_][j[ok]].mean(1); was = c[known][ok];
        # over a wide patch, as light changes: over a narrow one, what lay behind a finger or an arm would colour it
        g_ = np.random.default_rng(0); few = g_.permutation(len(was))[:30000]; at_ = g_.permutation(nP)[:20000]; T = cKDTree(np.c_[x[known][ok][few] / .12, was[few] / .1]); _, j = T.query(np.c_[x[at_] / .12, c[at_] / .1], min(300, len(few)), workers=-1)
        by = ((np.median(now[few][j], 1) + .03) / (np.median(was[few][j], 1) + .03)).clip(.5, 2); hand_ = WHOLE["hand"]
        for a in (True, False):  # a hand is small and held before all sorts of things: one light for all of it
            m, n = hand_[at_] & ((x[at_, 0] > 0) == a), (h_ := hand_[known][ok] & ((x[known][ok][:, 0] > 0) == a)).sum()
            if n > 50: by[m] = ((np.median(now[h_], 0) + .03) / (np.median(was[h_], 0) + .03)).clip(.5, 2)
        d, j = cKDTree(np.c_[x[at_] / .03, c[at_] / .1]).query(np.c_[x / .03, c / .1], 8, workers=-1); f = 1 / (d + .05); by = (by[j] * f[..., None]).sum(1) / f.sum(1, keepdims=True); s.learned = True; s.G["sh"][:, 0] = X((c * by - .5) / C0)

    def loss(s, i):
        R, C = s.camera(i); R_, C_ = X(R), X(C); K = [[620., 0, 256], [0, 620., 256], [0, 0, 1]]; Q = X(quat(R)); back = float(s.rng.random())
        def look(y, r, a, b, sh, extra):
            y = (y - C_) @ R_.T; f = lambda c: raster(y, mul(Q.expand(len(y), 4), r), a, b, c, X_K(K, 1), eye, 512, 512, sh_degree=0, near=.08, far=100.); rgb, al, _ = f(sh); two = f(((torch.stack([(1 / y[:, 2].clamp_min(.08)) / 4, extra, extra], 1) - .5) / C0)[:, None])[0]; return rgb + (1 - al)[..., None] * back, al, two[..., 0], two[..., 1]
        with torch.no_grad(): y, r, a, b = s.at(i); t, ta, tz, new = look(y, r, a, b, s.G["sh"], s.new); new = (new / ta.clamp_min(.1)).clamp(0, 1) * (ta > .1); new = F.max_pool2d(new[None, None], 5, 1, 2)[0, 0]
        y, r, _ = moved(Pe["means"][:nP], Pe["quats"][:nP], hold, i); m, ma, mz, _ = look(y, r, Pe["log_scales"][:nP].exp(), torch.sigmoid(Pe["logit_opac"][:nP] + Pe["seg"][:nP, hold_of[i]]), Pe["sh"][:nP], torch.zeros(nP, device=dev))
        k = .15 + .85 * new; e = (m - t).abs().mean(-1) * new; return .8 * e.mean() + .2 * ((1 - ssim(m, t)) * new).mean() + .4 * ((ma - ta).abs() * k).mean() + .3 * (((mz - tz) / tz.clamp_min(.05)).abs().clamp(max=.4) * k * (ta > .9)).mean()


X_K = lambda K, sc: torch.tensor(np.diag([sc, sc, 1.]) @ np.array(K, float), dtype=torch.float32)
hasP = {q: float((PM[q] > 127).float().mean()) > .004 for q in range(N)}
TEACH = Unfilmed() if WHOLE is not None and o["side"] else None
if TEACH is not None and BODY is not None: HELD.trust(TEACH.squarely)
if TEACH is not None:
    f_ = [WHOLE["head"] > .5] + [WHOLE["hand"] & ((WHOLE["x"][:, 0] > 0) == a) for a in (True, False)] + [WHOLE["x"][:, 2] > .15]; TEACH.close = [X(np.random.default_rng(0).choice(np.flatnonzero(a if a.any() else np.ones(len(a), bool)), 400)).long() for a in f_]
for it in range(1, steps + 1):
    p = it / steps
    if TEACH is not None and (it == 200 or it % 500 == 0 and it <= .6 * steps): TEACH.learn()
    if o["brush"] and it == int(o["brush"] * steps):
        G = by_brush()
        if G is not None:
            Rm = {k: X(G[k].reshape(-1, 1, 3) if k == "sh" else G[k], True) for k in Rm}; nR, DONE = len(G["means"]), True
            oR = torch.optim.Adam([dict(params=[Rm["sh"]], lr=5e-4, name="sh"), dict(params=[Rm["logit_opac"]], lr=2e-3, name="logit_opac")], eps=1e-15)  # its shape stays
    if not order: order = list(np.random.permutation(train))
    q = int(order.pop()); i = int(V["i"][q]); sc = .5 if p < .4 else 1.0
    for O, s in ((oR, SPAN[0]), (oP, SPAN[1])):
        for G in O.param_groups:
            if G["name"] == "means": G["lr"] = 1.6e-4 * s * .01 ** p
    y, pm, u = truth(q, sc); teach = u if paints(q) or ALONE else u * (F.max_pool2d((pm > .3).float()[None, None], 9, 1, 4)[0, 0])
    if q in GRIP: teach = teach * (1 + o["grip"] * F.interpolate(GRIP[q].to(dev)[None, None], size=teach.shape, mode="bilinear")[0, 0])
    a = placed(q, who=WHO); rgb, al, _ = shoot(a, V["K"][q], sc); rgb = over(rgb, al, y); paint = torch.where((pm > .5)[..., None], rgb, rgb.detach()) if HELD is not None and ALONE else rgb  # beside the person there is only wall to learn a colour from
    e = (paint - y).abs().mean(-1); loss = .8 * (e * teach).mean() + .2 * ((1 - ssim(paint, y)) * teach).mean() + .02 * ((1 - al) * u).mean() * (paints(q) and not ALONE)
    if it % 2 == 0:
        inv = (1 / a[0][:, 2:3].clamp_min(.08)).clamp(0, 8) / 4; r2 = shoot(a, V["K"][q], .5, sh=((torch.cat([a[5][:, None], inv, inv ** 2], 1) - .5) / C0)[:, None])[0]; h2 = r2.shape[:2]
        m2 = F.interpolate(pm[None, None], size=h2, mode="area")[0, 0]; u2 = F.interpolate(u[None, None], size=h2, mode="nearest")[0, 0]
        heavy = 1 + o["grip"] * F.interpolate(GRIP[q].to(dev)[None, None], size=h2, mode="bilinear")[0, 0] if q in GRIP else 1
        loss = loss + o["mask"] * ((r2[..., 0] - m2).abs() * u2 * heavy).mean() + ((r2[..., 2] - r2[..., 1] ** 2).clamp(1e-6, .02).sqrt() * u2 * (.05 * (m2 < .05) + o["skin"] * (m2 > .95))).mean()
        if DP[q] is not None:
            d = X(DP[q]); ok = (d > .08) * u2 * ((m2 < .05).float() * (paints(q) and not ALONE) + (2 + 4 * p) * (m2 > .95).float()); tg = (1 / d.clamp_min(.08)).clamp(0, 8) / 4; rel = (r2[..., 1] - tg) / tg.clamp_min(.02)
            loss = loss + o["depth"] * (1 - .7 * p) * .12 * (rel.abs().clamp(max=.4) * ok).mean(); er = r2[..., 1] - tg
            loss = loss + .05 * sum(((er[a1] - er[b1]) / tg[a1].clamp_min(.02)).abs().clamp(max=.3).mul(ok[a1] * ok[b1]).mean() for a1, b1 in ((np.s_[:, 4:], np.s_[:, :-4]), (np.s_[4:], np.s_[:-4])))
    for G, c, cap in ((Rm, nR, 4.), (Pe, nP, 3.))[ALONE:]:
        s = G["log_scales"][:c].exp(); z = s.sort(1).values; col = G["sh"][:c, 0] * C0 + .5
        loss = loss + (.003 * (torch.sigmoid(G["logit_opac"][:c]) * MAY[:c, hold_of[i]]).mean() if G is Pe else .01 * torch.sigmoid(G["logit_opac"][:c]).mean()) + .01 * s.mean() / (.3 if G is Pe else 1.) + .004 * F.relu(z[:, 2] / z[:, 1].clamp_min(1e-5) - cap).mean() + .2 * (F.relu(-col) + F.relu(col - 1.1)).mean()
    if it % 2:  # skin is a surface: its pieces are discs that lie along it, and no piece reaches far along the line of sight
        at_p = a[0][-nP:]; qt_p = a[1][-nP:]; sz_p = a[2][-nP:]; dr_p = F.normalize(at_p.detach(), dim=1); in_p = rot(qt_p * torch.tensor([1., -1, -1, -1], device=dev), dr_p); rc_p = ((in_p * sz_p) ** 2).sum(1).clamp_min(1e-14).sqrt(); mid = sz_p.sort(1).values
        if BODY is not None:  # and along the skin the skeleton has there; hair stands off it and is let be
            tn_p = ((rot(unit(Pe["quats"][:nP]) * torch.tensor([1., -1, -1, -1], device=dev), nrm[:nP]) * sz_p) ** 2).sum(1).clamp_min(1e-14).sqrt(); loss = loss + o["along"] * (F.relu(tn_p / mid[:, 1].detach().clamp_min(1e-5) - .35) * a[3][-nP:].detach() * near_[:nP]).mean()
        loss = loss + o["flat"] * (F.relu(rc_p / mid[:, 1].detach().clamp_min(1e-5) - .8) * a[3][-nP:].detach()).mean() + .1 * o["flat"] * (mid[:, 0] / mid[:, 1].clamp_min(1e-5)).mean()
    st, sm = stiff(i); loss = loss + st + sm + .001 * (lr_[q].pow(2).mean() + .5 * lp_[q].pow(2).mean()) + 1e-3 * ((dc[q] / .006).pow(2).mean() + (dq[q] / .006).pow(2).mean())
    may = MAY[:nP]; mid_ = (Pe["seg"][:nP] * may).sum(1, keepdim=True) / may.sum(1, keepdim=True).clamp_min(1)
    loss = loss + .004 * ((Pe["seg"][:nP] - mid_) * may).abs().mean() + .002 * mid_.pow(2).mean()  # the same person all along, unless the pictures say otherwise
    if it % 10 == 0: loss = loss + .01 * (lr_[train].mean(0).pow(2).mean() + lp_[train].mean(0).pow(2).mean())
    if TEACH is not None and it % 2: loss = loss + o["side"] * TEACH.loss(i)
    loss.backward(); f = 1 - .85 * p
    cam_.grad[main] = 0
    own.step(dict(dq=[q], dc=[q], lr=[q], lp=[q]), f if p > .05 else 0.); path.step(i, f, 8 * max(0., 1 - p / .5) ** 1.5 + .01); oN.step(); oN.zero_grad()
    if paints(q) and not ALONE: oR.step()
    for v in Rm.values(): v.grad = None
    if BODY is not None and Pe["seg"].grad is not None: Pe["seg"].grad *= arms[:, None]
    oP.step(); oR.zero_grad(set_to_none=True); oP.zero_grad(set_to_none=True)
    with torch.no_grad():
        if not DONE: Rm["log_scales"].clamp_(max=math.log(.08))
        Pe["log_scales"].clamp_(max=math.log(LARGE - .002 * min(1., p / .3)))
        z = Pe["log_scales"]; z.copy_(torch.minimum(z, z.sort(1).values[:, 1:2] + math.log(1.8)))  # no needles: along the line of sight no picture would show them
    if HELD is not None: HELD()
    if p < .8 and (HELD is None or not ALONE):
        if not DONE and not ALONE: mcmc.add_noise(Rm, 1.6e-4 * SPAN[0] * .01 ** p, weight=2e3, active=nR)
        if HELD is None: mcmc.add_noise(Pe, 1.6e-4 * SPAN[1] * .01 ** p, weight=2e3, active=nP)
        if it % 100 == 0:
            for G, O in ((Rm, oR), (Pe, oP))[DONE or ALONE:2 - (HELD is not None)]: mcmc.relocate(G, .005 if G is Rm else .02, opt=O, active=nR if G is Rm else nP)
            if not DONE and not ALONE: nR = mcmc.grow(Rm, min(o["room"], int(nR * 1.05) + 1), nR, opt=oR)
            if HELD is None: nP = mcmc.grow(Pe, min(o["person"], int(nP * 1.05) + 1), nP, opt=oP)
    if it % 100 == 0:
        hold = bind(Pe["means"][:nP].detach())
        if BODY is not None:
            arms = on_arms()
            unseen()
    if it % 250 == 0: torch.mps.empty_cache()
    if it % 1000 == 0 or it == 50: print(it, "loss %.4f stiff %.3f calm %.3f" % (float(loss), float(st), float(sm)), nR, nP, "%.0f s" % (time.time() - log_t), flush=True)
if BODY is not None: arms = on_arms(); unseen()
with torch.no_grad():  # what no picture taught sits between its neighbours in time
    for A in (nq, nx):
        a = A.detach().cpu().numpy(); ok = np.isin(np.arange(n), V["i"][train]); J = np.flatnonzero(ok)
        for i in np.flatnonzero(~ok): b = np.clip(np.searchsorted(J, i), 1, len(J) - 1); f = np.clip((i - J[b - 1]) / (J[b] - J[b - 1]), 0, 1); a[i] = a[J[b - 1]] * (1 - f) + a[J[b]] * f
        A.copy_(X(a))
with torch.no_grad():
    if BODY is not None and o["lamp"]: Pe["glow"] = torch.stack([glow(*moved(Pe["means"][:nP], Pe["quats"][:nP], hold, int(V["i"][q]))[::2], int(V["i"][q])) for q in train[::12]]).mean(0)[:, 0]
shown = torch.zeros(nP, device=dev)  # how many pixels each piece of the person colours in a picture, at half size: what is under the skin coloured none, and its own colour is chance
for q in train[::3]:
    with torch.no_grad(): a = placed(q, who=WHO)
    c = a[4].detach().clone().requires_grad_(True); shoot(a, V["K"][q], .5, sh=c)[0].sum().backward(); shown += c.grad[-nP:].abs().sum((1, 2)) / (3 * C0)
Pe["shown"] = shown / len(train[::3])
torch.save(dict(R={k: v[:nR].detach().cpu() for k, v in Rm.items()}, P={k: v[:nP].detach().cpu() for k, v in Pe.items()}, node=node.cpu(), nq=nq.detach().cpu(), nx=nx.detach().cpu(), rad=rad.detach().cpu(), hold=hold.cpu(), dq=dq.detach().cpu(), dc=dc.detach().cpu(), lr=lr_.detach().cpu(), lp=lp_.detach().cpu(), opt=o, whole=WHOLE is not None, ref=ref, cam=cam_.detach().cpu(), hold_of=hold_of, main=main), out + "/duo.pt")
# ---- pictures kept out: only the camera and the light are found again; the person stands where the neighbouring instants put them
psnr = lambda e, m: -10 * math.log10(max(float((e * m).sum() / m.sum().clamp_min(1)), 1e-9)); rows, sheet, cover, unscored = {}, [], [], []; names = {0: "f direct", 1: "f mirror", 2: "b direct", 3: "b mirror"}
for q in sorted(test, key=lambda q: (kind[q], q)):
    same = [t for t in train if kind[t] == kind[q]]
    if not same: unscored.append(str(V["name"][q])); continue  # nothing like it was learned from: there is no light to begin with
    k = min(same, key=lambda t: abs(t - q)); s = {a: b[k].detach().clone().requires_grad_(True) for a, b in (("dq", dq), ("dc", dc), ("lr", lr_), ("lp", lp_))}
    O = torch.optim.Adam([dict(params=[s["dq"]], lr=6e-4), dict(params=[s["dc"]], lr=5e-4), dict(params=[s["lr"], s["lp"]], lr=1e-2)]); y, pm, u = truth(q, .5)
    for _ in range(50): e = ((over(*shoot(placed(q, who=WHO, s=s), V["K"][q], .5)[:2], y) - y).abs().mean(-1) * u).mean(); e.backward(); O.step(); O.zero_grad()
    for G in (Rm, Pe):
        for v in G.values(): v.grad = None
    nq.grad = nx.grad = rad.grad = cam_.grad = None
    with torch.no_grad():
        y, pm, u = truth(q, 1.); r, al_ = shoot(placed(q, who=WHO, s=s), V["K"][q])[:2]; r = r.clamp(0, 1); # before nothing, not before the picture itself: what is not drawn is an error
        e = ((r - y) ** 2).mean(-1); S = ssim(r, y)
        for a, m in (("person", u * (pm > .5)), ("room", u * (pm < .02) * paints(q)))[: 2 - ALONE]:
            if m.sum() > 2000 and a == "person": cover.append(float((al_ * m).sum() / m.sum()))
            if m.sum() > 2000: rows.setdefault(f"{a} {names[int(kind[q])]}", []).append((psnr(e, m), float((S * m).sum() / m.sum())))
        sheet.append((int(kind[q]), np.vstack([cv2.resize(t.cpu().numpy() * 255, (270, 480), interpolation=cv2.INTER_AREA) for t in (y, r * 1.0)])))
res = {"cover": [round(float(np.mean(cover or [0])), 3), round(float(np.min(cover or [0])), 3), len(cover)]} | {k: [round(float(a), 3) for a in np.mean(v, 0)] + [len(v)] for k, v in sorted(rows.items())}; json.dump(res, open(out + "/score.json", "w"))
print("KEPT OUT", " | ".join(f"{k} {v[0]:.2f} {v[1]:.3f} ({v[2]})" for k, v in res.items()), "%.0f s" % (time.time() - t0))
if unscored: print("not scored, as no picture of their kind may teach:", *unscored)
for k in range(4):
    S_ = [a for b, a in sheet if b == k]
    if S_: cv2.imwrite(f"{out}/heldout{k}.jpg", np.hstack(S_[::max(1, len(S_) // 8)][:8])[:, :, ::-1])
