"""The fit as the files the viewer reads: 30 samples a second, turning between them by the motion sensor.

.venv-scene: export.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys, json, pickle, cv2, numpy as np, torch
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.spatial import cKDTree

w, name = sys.argv[1], (sys.argv[4:] or ["fit"])[0]
q = pickle.load(open(f"{w}/{name}/fit.pkl", "rb"))
P = np.load(w + "/poses.npz")
Z = np.load(w + "/marks.npz")
T = np.load(w + "/times.npz")
S = np.load(w + "/side.npz")
H = np.load(w + "/headpose.npz")
f0 = q["f0"]
cams = q["cams"]
n = len(T["t"])
ti = T["t"]
mv = {k: v.numpy() for k, v in q["mv"].items()}
bs = {k: v.numpy() for k, v in q["base"].items()}


# nothing was fitted at the frames kept out for the score: there the movement is taken from the instants around them
def between(v, ok):
    I = np.flatnonzero(ok)
    s = v.reshape(len(v), -1)
    return v if len(I) < 2 else np.stack([np.interp(np.arange(len(v)), I, s[I, k]) for k in range(s.shape[1])], 1).reshape(v.shape)


as_filmed = {k: mv[k].copy() for k in ("gr", "gp")}  # each picture's own brightness, the mirror's side too, before the gaps are filled from the direct views
if "train" in q:
    lit_ = np.zeros((len(cams), n), bool)
    any_ = lit_.copy()
    for j_, i_, d_ in q["train"]:
        any_[j_, i_] = True
        lit_[j_, i_] |= d_
    taught = lit_.any(0)
    taught[[i_ for _, i_ in q.get("mine", [])]] = True  # by the glass too
    for k in ("dqh", "dth", "dqt", "dtt", "coef"):
        mv[k] = between(mv[k], taught)
    if "dqg" in mv:
        for k in ("dqg", "dtg"):
            mv[k] = between(mv[k], (any_ & ~lit_).any(0))
    for k in ("dqc", "dcc"):
        mv[k] = np.stack([between(mv[k][j_], any_[j_]) for j_ in range(len(cams))])
        if "joint" in P.files and bool(P["joint"]):  # at the wall the joint solve stands, as in fit.py
            for j_, c_ in enumerate(cams):
                mv[k][j_][~S[c_ + "_direct"].astype(bool) & ~(S[c_ + "_apart"].astype(bool) if c_ + "_apart" in S.files else False)] = 0
    sc_ = np.load(w + "/scale.npz")
    tied = np.zeros_like(lit_)
    for (j_, i_), v_ in zip(sc_["keys"], sc_["v"]):
        tied[j_, i_] = not v_[3]  # only these frames said anything of the room's light
    mv["gp"] = np.stack([between(mv["gp"][j_], lit_[j_]) for j_ in range(len(cams))])
    mv["gr"] = np.stack([between(mv["gr"][j_], lit_[j_] & tied[j_]) for j_ in range(len(cams))])


def turn(s, b):
    a = np.concatenate([np.ones_like(s[..., :1]), s / 2], -1)
    R = Ro.from_quat(a[..., [1, 2, 3, 0]].reshape(-1, 4)) * Ro.from_quat(b[..., [1, 2, 3, 0]].reshape(-1, 4))
    return R


C0 = 0.28209479177387814
count = {c: int(sum(S[c + "_direct"][i] for (j, i) in map(tuple, H["keys"]) if cams[j] == c)) for c in cams}
main = max(cams, key=lambda c: count[c])
jm = cams.index(main)
t = np.arange(ti[0], ti[-1] + 1e-6, 1 / 30.0)
# rotation between instants from the motion sensor itself, the solved poses only correct it
imu = Z["imu"]
G = Slerp(imu[:, 0], Ro.from_matrix(Z["imu_R"]))
ax = Ro.from_matrix(np.diag([-1.0, -1, 1]) if main == "f" else np.diag([1.0, -1, -1]))
cl = lambda x: np.clip(x, imu[0, 0], imu[-1, 0])
g = lambda x: G(cl(x)) * ax
Rcw = turn(mv["dqc"][jm], q["qcw"].numpy()[jm]).inv()
fix = Rcw * g(ti).inv()
mean = fix.mean()
d = (mean.inv() * fix).as_rotvec()
dd = np.stack([np.interp(t, ti, np.convolve(np.pad(d[:, k], 2, "edge"), np.ones(5) / 5, "valid")) for k in range(3)], 1)
Rw = mean * Ro.from_rotvec(dd) * g(t)
from scipy.interpolate import CubicSpline, PchipInterpolator

from scene.rim import ends
from scene.split import kept_out

cc = (q["cw"].numpy() + mv["dcc"])[jm]
cc = PchipInterpolator(ti, cc)(t)
sl = lambda R: Slerp(ti, R)(np.clip(t, ti[0], ti[-1]))
lin = lambda v: np.stack([np.interp(t, ti, v[:, k]) for k in range(v.shape[1])], 1)
wxyz = lambda R: (lambda a: (lambda b: b * np.where(np.cumprod(np.r_[1, np.sign((b[1:] * b[:-1]).sum(1))])[:, None] < 0, -1, 1))(a[:, [3, 0, 1, 2]]))(R.as_quat())
qc = wxyz(Rw.inv())
qh = wxyz(sl(turn(mv["dqh"], bs["qh"])))
qt = wxyz(sl(turn(mv["dqt"], bs["qt"])))
th = lin(bs["th"] + mv["dth"])
tt = lin(bs["tt"] + mv["dtt"])
# the arm that holds the phone, as it was held at each moment
holds = [h for h in (0, 1) if f"qg{h}" in bs]
arm = None
if holds:
    direct_ = {c: S[c + "_direct"].astype(bool) for c in cams}
    way = np.where(direct_["f"], 0, np.where(direct_["b"] if "b" in direct_ else ~direct_["f"], 1, -1))
    of = way[np.abs(t[:, None] - ti[None]).argmin(1)]
    qg, tg, on = np.tile([1.0, 0, 0, 0], (len(t), 1)), np.zeros((len(t), 3)), np.zeros(len(t))
    for h in holds:
        a_, b__ = wxyz(sl(turn(mv["dqg"], bs[f"qg{h}"]))), lin(bs[f"tg{h}"] + mv["dtg"])
        k_ = of == h
        qg[k_], tg[k_], on[k_] = a_[k_], b__[k_], 1.0
    turned = np.convolve(np.pad((np.diff(of, prepend=of[0]) != 0).astype(float), 4, "constant"), np.ones(9), "valid") > 0
    arm = dict(qg=qg, tg=tg, on=np.convolve(np.pad(on * ~turned, 3, "edge"), np.ones(7) / 7, "valid"), of=np.maximum(of, 0))


def tethered(seen, t):  # whether the phone's place at each instant is held by the pictures: near a fix, or between two not far apart
    a = np.flatnonzero(np.atleast_2d(seen).sum(0) >= 12)
    ok = np.zeros(len(t), bool)
    if len(a) == 0:
        return ok
    for x, y in zip(a[:-1], a[1:]):
        ok[x : y + 1] = t[y] - t[x] <= 2.5
    return ok | (np.abs(t[:, None] - t[a][None]).min(1) <= 0.4)


by_all = P["seen"] + (P["on_wall"] if "on_wall" in P.files and P["on_wall"].size else 0)
held = tethered(by_all, ti)
STAND = P["stand"] if "stand" in P.files else np.zeros(n, bool)
kn = np.interp(t, ti, held.astype(float))
kp = np.interp(t, ti, (held | STAND).astype(float))
J = np.flatnonzero(kp > 0.5)
near = J[np.abs(np.arange(len(t))[:, None] - J[None]).argmin(1)]
cc = cc[near]
qc = qc[near]  # past the last fix it stays where it was
# the person is seen where a camera filmed them directly and the head was found
seen = np.zeros(n)
taught_ = lambda i_: np.asarray(i_, int)[~kept_out(np.asarray(i_, int))]  # a picture kept out does not say that anyone was there
seen[taught_(H["I"])] = 1
if "there" in H.files:  # or showed them in the glass, standing where they stood
    seen[taught_(H["there"])] = 1
seen = np.convolve(np.pad(seen, 1, "edge"), [1, 1, 1], "valid") >= 2
ps = np.interp(t, ti, seen.astype(float))
k = np.ones(7) / 7
ps = np.clip(np.convolve(np.pad(ps, 3, "edge"), k, "valid"), 0, 1)


# light: what flickers with the screen stays, what differs because another camera took over does not
def lights(L, have, alone, room):  # alone: frames of the person before another wall, which have their own exposure and say nothing of the room's light
    out = np.zeros((n, 6))
    ref = None
    for j, h, skip in [(j, have[j] & ~alone[j], False) for j in sorted(range(len(cams)), key=lambda j: -(have[j] & ~alone[j]).sum())] + [
        (j, have[j] & alone[j], room) for j in range(len(cams))
    ]:
        if skip:
            continue
        if h.sum() < 3:
            continue
        mg = np.median(1 + L[j][h][:, :3], 0)
        mo = np.median(L[j][h][:, 3:] + 0.5 * 0, 0)
        if ref is None:
            ref = (mg, mo)
        gg = (1 + L[j][h][:, :3]) / mg
        oo = L[j][h][:, 3:] - mo * gg
        out[h] = np.c_[gg - 1, oo]
    return out, ref


used = [np.array([bool(S[c + "_direct"][i]) or (c + "_apart" in S.files and bool(S[c + "_apart"][i])) for i in range(n)]) for c in cams]
apart_ = [
    (np.array(S[c + "_apart"], bool) & ~np.array(S[c + "_direct"], bool) if c + "_apart" in S.files else np.zeros(n, bool)) | (np.array(S[c + "_direct"], bool) & STAND)
    for c in cams
]
lr_, ref = lights(mv["gr"], used, apart_, True)
lp, refp = lights(mv["gp"], used, apart_, False)
fill = lambda L: np.where((used[0] | used[-1])[:, None], L, np.nan)


def gaps(L):
    L = fill(L)


def steady(
    room, person
):  # room and person share each frame's exposure: how bright the still room came out is the exposure, and what remains on the person is the light that fell on them
    y = np.maximum((1 + room[:, :3]).mean(1), 0.05)[:, None]
    out = [np.c_[(1 + L[:, :3]) / y - 1, L[:, 3:] / y] for L in (room, person)]
    p_ = (1 + out[1][:, :3]).mean(1)
    p_ = (np.clip(p_ / np.median(p_), 0.6, 1.5) / p_)[:, None]
    out[1] = np.c_[(1 + out[1][:, :3]) * p_ - 1, out[1][:, 3:] * p_]
    return out


def glare():  # a large piece far brighter than all that lies round it is background caught at the outline
    p_ = q["P"]
    x = p_["means"].numpy()
    c_ = (p_["sh"][:, 0] * C0 + 0.5).numpy().mean(1)
    o_ = 1 / (1 + np.exp(-p_["logit_opac"].numpy()))
    r_ = np.exp(p_["log_scales"].numpy()).max(1)
    J = np.flatnonzero(o_ > 0.15)
    nb = np.median(c_[J][cKDTree(x[J]).query(x, k=24)[1]], 1)
    g = (c_ > nb + 0.3) & (r_ > 0.009)
    p_["logit_opac"][torch.from_numpy(g)] -= 4.0
    print("bright pieces faded", int(g.sum()))


LINK, TINT = 0.02, 0.08


def body():  # person pieces: none that hangs apart from the body
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    p_ = q["P"]
    x = p_["means"].numpy()
    o_ = 1 / (1 + np.exp(-p_["logit_opac"].numpy()))
    # a piece reaches as far as it is large: the chest, seen only in the glass, is made of few and large ones
    wide = np.exp(np.sort(p_["log_scales"].numpy(), 1)[:, 1]).clip(0, 0.02)
    of = p_["hold"].numpy().round() if "hold" in p_ else np.zeros(len(x))
    near = np.zeros(len(x), bool)
    for h in np.unique(of):  # each way the arm was held lies somewhere of its own while at rest
        L = np.flatnonzero(of == h)
        J = L[o_[L] > 0.1]
        if len(J) < 50:
            continue
        link = LINK if h == 0 else 1.5 * LINK
        e = cKDTree(x[J]).query_pairs(link + 0.04, output_type="ndarray")
        e = e[np.linalg.norm(x[J[e[:, 0]]] - x[J[e[:, 1]]], axis=1) < link + wide[J[e]].sum(1) * (h == 0)]
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(J), len(J))), directed=False)
        size = np.bincount(lab)[lab]
        big_ = J[size >= 0.05 * len(J)]
        d_, k_ = cKDTree(x[big_]).query(x[L])
        near[L] = d_ < link + (wide[L] + wide[big_][k_]) * (h == 0)
        if h > 0 and len(big_) > 40:  # a hand is solid: flecks spread thinly beside it are not part of it
            near[L] &= cKDTree(x[big_]).query(x[L], k=7)[0][:, -1] < 0.011
        print("  hold", int(h), "pieces", len(L), "in parts of", np.sort(np.unique(size))[::-1][:4].tolist(), "kept", int(near[L].sum()))
    print("person pieces apart from the body", int((~near).sum()), "of", len(x))
    return near


def tint():  # the screen's flashes leave odd colours on pieces few frames saw: those take the tone of what lies round them and keep their brightness
    p_ = q["P"]
    x = p_["means"].numpy()
    c_ = p_["sh"][:, 0].numpy() * C0 + 0.5
    J = np.flatnonzero(1 / (1 + np.exp(-p_["logit_opac"].numpy())) > 0.1)
    y = c_.mean(1, keepdims=True)
    h = c_ - y
    m = np.median(h[J][cKDTree(x[J]).query(x, k=32)[1]], 1)
    far = np.linalg.norm(h - m, axis=1)
    dark = np.median(y[J][cKDTree(x[J]).query(x, k=32)[1]], 1)[:, 0]
    k = (np.clip((far - TINT) / TINT, 0, 1) * np.clip((0.28 - dark) / 0.08, 0, 1))[:, None]
    p_["sh"][:, 0] = torch.from_numpy(((y + h * (1 - k) + m * k - 0.5) / C0).astype(np.float32))
    print("person pieces retoned", int((k > 0.5).sum()))


def clean():  # which room pieces to keep: not where the head has been, and not scraps that hang on their own
    x = q["R"]["means"].numpy()
    o_ = 1 / (1 + np.exp(-q["R"]["logit_opac"].numpy()))
    keep = o_ > 0.02
    Rh = turn(mv["dqh"], bs["qh"])
    hd = bs["th"] + mv["dth"]
    for i in H["I"]:
        y = Rh[int(i)].inv().apply(x - hd[int(i)]) / f0
        keep &= ~((abs(y[:, 0]) < 0.5) & (y[:, 1] > -0.8) & (y[:, 1] < 0.65) & (y[:, 2] > -0.12) & (y[:, 2] < 0.75))
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    J = np.flatnonzero(keep & (o_ > 0.1))
    e = cKDTree(x[J]).query_pairs(0.15, output_type="ndarray")
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(J), len(J))), directed=False)
    size = np.bincount(lab)[lab]
    big_ = size >= 0.03 * len(J)
    near = cKDTree(x[J[big_]]).query(x, distance_upper_bound=0.18)[0] < 0.18
    near |= (
        cKDTree(P["C"].reshape(-1, 3)[::3]).query(x, distance_upper_bound=0.7)[0] > 0.7
    )  # only by the phone's own path do scraps get in the way; further off a lone patch is wall between gaps
    print("room pieces kept %.3f, of them dropped as scraps %d" % (float((keep & near).mean()), int((keep & ~near).sum())))
    return keep & near


def octa(v):  # a direction in two bytes, 1..255; 0,0 would mean not known
    v = v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-9)
    a, b = v[:, 0], v[:, 1]
    low = v[:, 2] < 0
    u = np.where(low, (1 - abs(b)) * np.where(a >= 0, 1, -1), a)
    w_ = np.where(low, (1 - abs(a)) * np.where(b >= 0, 1, -1), b)
    return (128 + 127 * np.stack([u, w_], 1)).round().clip(1, 255).astype(np.uint8)


PALE = (sys.argv[3:] or ["fade"])[0]
if q.get("pale") is not None and PALE == "fade":
    q["P"]["logit_opac"][q["pale"][0]] -= 1.5  # what shows between strands is the room, not hair
if q.get("pale") is not None and PALE == "paint":
    q["P"]["sh"][q["pale"][0], 0] = (q["pale"][1] - 0.5) / C0


def packed(G, face, person, ref):
    g = {k: v.numpy() for k, v in G.items()}
    x = g["means"] / f0
    ls = g["log_scales"] - np.log(f0)
    op = 1 / (1 + np.exp(-g["logit_opac"]))
    if not person and q["opt"].get("brush", 0) < 2 and not q["opt"].get("finished"):  # thin where little was filmed; what fills a gap has no near neighbours by nature
        far = cKDTree(g["means"][g["fill"] < 0.5] if "fill" in g else g["means"]).query(g["means"], k=min(17, len(x)))[0][:, -1]
        op = op * np.maximum(np.clip((0.20 - far) / 0.07, 0, 1), g["fill"] if "fill" in g else 0)
    keep = op > 0.02
    g = {k: v[keep] for k, v in g.items()}
    x = x[keep]
    ls = ls[keep]
    op = op[keep]
    face = face[keep]
    sh = g["sh"][:, 0] * C0 + 0.5
    sh = sh + (g["shf"][:, 0] * C0 if main == "f" else 0)
    sh = sh * ref[0] + ref[1]
    lo, hi = x.min(0), x.max(0)
    r = np.zeros(
        len(x),
        dtype=[("x", "<u2", 3), ("s", "u1", 3), ("o", "u1"), ("q", "i1", 4), ("c", "u1", 3), ("k", "u1")]
        + ([("b", "i1", (g["bas"].shape[1], 3))] if person else [])
        + ([("h", "u1"), ("g", "u1")] if person and "hold" in g else [])
        + ([("l", "u1", 3)] if person and "lamp" in g else [])
        + [("_", "u1", 2)],
    )
    r["x"] = ((x - lo) / (hi - lo) * 65535).round()
    r["s"] = ((ls + 12) / 16 * 255).clip(0, 255).round()
    r["o"] = (op * 255).round()
    r["q"] = (g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True) * 127).round()
    r["c"] = ((sh + 0.25) / 1.5 * 255).clip(0, 255).round()
    r["_"] = octa(face)
    p = dict(count=len(r), size=r.itemsize, low=lo.tolist(), high=hi.tolist())
    if person:
        r["k"] = (255 / (1 + np.exp(-g["skin"]))).round()
        b = g["bas"] / f0
        p["reach"] = float(abs(b).max()) or 1.0
        r["b"] = (b / p["reach"] * 127).round()
        if "lamp" in g:
            p["lamp"] = float(np.percentile(g["lamp"], 99.8)) or 1.0
            r["l"] = (g["lamp"] / p["lamp"] * 255).clip(0, 255).round()
        if "hold" in g:
            r["h"] = g["hold"].round()
            r["g"] = np.where(g["hold"] > 0, 255 / (1 + np.exp(-g["grip"])), 0).round()
    return p, r.tobytes()


glare()
b_ = torch.from_numpy(body())
q["P"] = {k: v[b_] for k, v in q["P"].items()}
q["face"][1] = q["face"][1][b_]
tint()
ok_ = clean()
q["R"] = {k: v[torch.from_numpy(ok_)] for k, v in q["R"].items()}
q["face"][0] = q["face"][0][torch.from_numpy(ok_)]
# every shape gets the whole range of its bytes: what its pieces lose in size its amount over time gains
big = q["P"]["bas"].abs().amax((0, 2)).clamp_min(1e-9)
full = float(big.max())
q["P"]["bas"] = q["P"]["bas"] * (full / big)[None, :, None]
mv["coef"] = mv["coef"] * (big.numpy() / full)
pr, br = packed(q["R"], q["face"][0].numpy(), False, ref)
pp, bp = packed(q["P"], q["face"][1].numpy(), True, refp)
K = q["KK"]
rd = lambda v, k=5: np.round(v, k).tolist()
sc = json.load(open(f"{w}/{name}/score.json"))
lens = lambda j: [K[j][0, 0], K[j][1, 1], K[j][0, 2], K[j][1, 2]]
nm = dict(f="front", b="back")
lights_ = steady(lin(lr_), lin(lp))
wall = {}
at_ = np.load(w + "/times.npz")["t"]
nm_ = dict(f="front", b="back")
if os.path.exists(w + "/wallside.npz") and len(P["mirror"]):
    Ws = np.load(w + "/wallside.npz")
    a_ = cv2.imread(w + "/wall.png")
    size_ = np.array(a_.shape[1::-1]) * float(Ws["grain"]) / f0
    cv2.imwrite(f"{w}/{name}/wall.jpg", a_, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(f"{w}/{name}/wallmask.png", cv2.imread(w + "/wallmask.png"))
    # before the wall each camera's place is known from the wall itself, far better than from the room behind it
    eyes, joint = {}, "joint" in P.files and bool(P["joint"])
    for j_, c_ in enumerate(cams):
        own_ = [(at_[i_], R_, C_) for (k_, i_), R_, C_ in zip(Ws["ids"], Ws["R"], Ws["C"]) if k_ == j_] if not joint else []
        if joint or j_ != jm:
            Ra_, Ca_ = turn(mv["dqc"][j_], q["qcw"].numpy()[j_]).as_matrix().transpose(0, 2, 1), (q["cw"].numpy() + mv["dcc"])[j_]
            own_ += [(at_[i_], Ra_[i_], Ca_[i_]) for i_ in np.flatnonzero(by_all.max(0) >= 12 if joint else S[c_ + "_direct"].astype(bool) & (P["seen"][j_] >= 12))]
        if len(own_) < 8:
            continue
        own_.sort(key=lambda q_: q_[0])
        ta = np.array([q_[0] for q_ in own_])
        lag = np.array([abs(ta - x_).min() for x_ in t])
        turn_ = Slerp(ta, Ro.from_matrix(np.array([q_[1].T for q_ in own_])))(np.clip(t, ta[0], ta[-1])).as_quat()[:, [3, 0, 1, 2]]
        spot_ = np.array([np.interp(t, ta, np.array([q_[2] for q_ in own_])[:, a_]) for a_ in range(3)]).T / f0
        far_ = np.array([min([x_ - ta[ta <= x_].max() if (ta <= x_).any() else 9, ta[ta >= x_].min() - x_ if (ta >= x_).any() else 9]) for x_ in t])
        on_ = (far_ < 0.12).astype(float)
        ramp = np.clip(np.array([abs(t[on_ < 0.5] - x_).min() if (on_ < 0.5).any() else 9 for x_ in t]) / 0.2, 0, 1) * on_
        eyes[nm_[c_]] = dict(qc=rd(turn_), cc=rd(spot_), on=rd(ramp, 3))
    # the light on the wall over time, against its usual, as each camera saw it; the usual where none did
    shone = np.zeros((len(t), 3))
    if "lit" in Ws.files and len(Ws["lit"]):
        L_ = np.log(np.maximum(Ws["light"], 1e-3))
        by_ = Ws["ids"][Ws["lit"]]
        for j_ in range(len(cams)):
            q_ = by_[:, 0] == j_
            L_[q_] -= np.median(L_[q_].mean(1)) if q_.any() else 0  # each camera's own exposure, not its colour: that is against the wall's picture
        as_seen = [float(np.median(np.log(np.maximum(Ws["light"], 1e-3))[by_[:, 0] == j_].mean(1))) for j_ in ([cams.index("f")] if "f" in cams else []) + [jm] if (by_[:, 0] == j_).sum() >= 5]
        o_ = np.argsort(at_[by_[:, 1]])
        tl, L_ = at_[by_[:, 1]][o_], L_[o_]
        if as_seen and "raised" in Ws.files:  # as bright as the front camera, which has the wall before it, filmed it
            L_ += as_seen[0] - np.log(float(Ws["raised"]))
        else:
            L_ -= np.percentile(L_.mean(1), 85)
        near_ = np.clip(1.5 - np.abs(t[:, None] - tl[None]).min(1) / 0.2, 0, 1)
        usual_l = np.median(L_, 0)  # where nothing tells, the wall's usual light, not the tint its picture happens to have
        shone = usual_l + (np.stack([np.interp(t, tl, L_[:, a_]) for a_ in range(3)], 1) - usual_l) * near_[:, None]
    shone = np.exp(np.clip(shone, np.log(0.35), np.log(1.8)))
    wall = dict(eyes=eyes, joint=joint, wall=dict(light=rd(shone, 3), corner=rd((Ws["o"] + Ws["lo"][0] * Ws["h"] + Ws["lo"][1] * Ws["v"]) / f0), right=rd(Ws["h"] * size_[0]), down=rd(Ws["v"] * size_[1])))
if len(P["mirror"]):
    # how bright each camera filmed room and person in the glass, against how they are drawn: never so dark that nothing is left to see
    dim, base_ = {}, [np.maximum((1 + L_[:, :3]).mean(1), 0.05) for L_ in lights_]

    def looked(ob_):  # how bright each room point was filmed: camera, instant, point, brightness, colours
        out_ = []
        for j_, i_ in sorted({(int(a_), int(b_)) for a_, b_ in ob_[:, :2]}):
            im_ = cv2.imread(f"{w}/images/{cams[j_]}{i_:04d}.jpg", 0)
            if im_ is None:
                continue
            r_ = ob_[(ob_[:, 0] == j_) & (ob_[:, 1] == i_)]
            u_, v_ = r_[:, 2].astype(int).clip(4, im_.shape[1] - 5), r_[:, 3].astype(int).clip(4, im_.shape[0] - 5)
            im_, of_ = cv2.blur(im_, (9, 9)), cv2.blur(cv2.imread(f"{w}/images/{cams[j_]}{i_:04d}.jpg"), (9, 9))[:, :, ::-1]
            out_.append(np.c_[r_[:, 0], r_[:, 1], r_[:, 4], im_[v_, u_].astype(float) + 1, of_[v_, u_].astype(float) + 1])
        return np.concatenate(out_) if out_ else np.zeros((0, 7))

    # the room's: from its points filmed both ways
    may_ = lambda ob_: ob_[~kept_out(ob_[:, 1].astype(int))]  # the pictures kept out tell nothing of brightness either
    direct_, glass_ = looked(may_(P["do"][np.isin(P["do"][:, 4], P["vo"][:, 4])])), looked(may_(P["vo"]))
    even_ = np.array([(1 + as_filmed["gr"][int(a_), int(b_), :3]).mean() / np.mean(ref[0]) for a_, b_ in direct_[:, :2]]).clip(0.05) if len(direct_) else np.zeros(0)
    usual_ = {k_: np.median((direct_[:, 3] / even_)[direct_[:, 2] == k_]) for k_ in np.unique(direct_[:, 2])}
    of_even = np.array([(1 + as_filmed["gr"][int(a_), int(b_), :3]) / ref[0] for a_, b_ in direct_[:, :2]]).reshape(-1, 3).clip(0.05)
    usual_of = {k_: np.median((direct_[:, 4:] / of_even)[direct_[:, 2] == k_], 0) for k_ in usual_}
    ok_ = np.array([usual_.get(k_, 0) > 12 for k_ in glass_[:, 2]], bool)
    glass_ = glass_[ok_]
    was_ = np.array([usual_[k_] for k_ in glass_[:, 2]]) if len(glass_) else np.zeros(0)
    hue_ = np.log(glass_[:, 4:] / np.array([usual_of[k_] for k_ in glass_[:, 2]]).reshape(-1, 3).clip(1))
    hue_, burnt_ = hue_ - hue_.mean(1, keepdims=True), glass_[:, 4:].max(1) > 244

    def toned(x_, y_):  # the camera deepens the shadows and keeps the lights: a factor and a shift, held to (1, 0) where little tells them
        c_, wt_ = np.array([1.0, 0.0]), np.ones(len(x_))
        for _ in range(20):
            # a burnt-out point says only that it was at least that bright; left out, it would make the picture look flat and hazy
            due_ = np.where(y_ > 244, np.maximum(y_, c_[0] * x_ + c_[1]), y_)
            c_ = np.linalg.lstsq(np.r_[np.c_[x_, np.ones(len(x_))] * wt_[:, None], [[30, 0], [0, 0.3]]], np.r_[due_ * wt_, 30.0, 0.0], rcond=None)[0]
            wt_ = 1 / np.sqrt(1 + ((c_[0] * x_ + c_[1] - due_) / 12) ** 2)
        return c_[0], c_[1] / 255

    for j_, c_ in enumerate(cams):
        h_ = np.flatnonzero(~S[c_ + "_direct"].astype(bool) & ~(S[c_ + "_apart"].astype(bool) if c_ + "_apart" in S.files else False) & (P["seen"][j_] >= 12))
        mine_ = glass_[:, 0] == j_
        at_room = np.array([b_ for b_ in np.unique(glass_[mine_, 1]) if (mine_ & (glass_[:, 1] == b_)).sum() >= 12], int)
        h_ = np.array([b_ for b_ in h_ if (j_, int(b_)) in {(int(x_), int(y_)) for x_, y_ in q.get("mine", [])}], int)  # only these told how bright the person was
        if len(h_) >= 5 or len(at_room) >= 5:
            room_ = np.array([toned(was_[mine_ & (glass_[:, 1] == b_)], glass_[mine_ & (glass_[:, 1] == b_), 3]) for b_ in at_room]).reshape(-1, 2)
            person_ = (np.maximum(1 + as_filmed["gp"][j_][h_, :3], 0.02) / refp[0]).mean(1) / np.interp(at_[h_], t, base_[1])

            def smooth_(k_, v_, usual_):  # over a fifth of a second, however many pictures that is: a turn towards a window is quick
                if len(k_) < 5:
                    return np.full(len(t), usual_)
                x_ = at_[k_]
                near_ = np.exp(-0.5 * ((x_[:, None] - x_[None]) / 0.08) ** 2) * (np.abs(x_[:, None] - x_[None]) < 0.25)
                mid_ = np.array([np.median(v_[np.abs(x_ - a_) < 0.11]) for a_ in x_])
                return np.interp(t, x_, (near_ * np.where(np.abs(v_ - mid_) < 0.2, v_, mid_)[None]).sum(1) / near_.sum(1))

            tint_ = lambda b_: np.median(hue_[mine_ & (glass_[:, 1] == b_) & ~burnt_], 0) if (mine_ & (glass_[:, 1] == b_) & ~burnt_).sum() >= 8 else np.full(3, np.nan)
            warm_ = np.array([tint_(b_) for b_ in at_room]).reshape(-1, 3)
            warm_at, warm_ = at_room[np.isfinite(warm_).all(1)], warm_[np.isfinite(warm_).all(1)]
            warm_p = np.log(np.maximum(1 + as_filmed["gp"][j_][h_, :3], 0.02) / refp[0] / np.stack([np.interp(at_[h_], t, 1 + lights_[1][:, a_]) for a_ in range(3)], 1).clip(0.05))
            warm_p = warm_p - warm_p.mean(1, keepdims=True)
            deeper_ = (as_filmed["gp"][j_][h_, 3:] - refp[1] * (1 + as_filmed["gp"][j_][h_, :3]) / refp[0]).mean(1) - person_ * np.interp(at_[h_], t, lights_[1][:, 3:].mean(1))  # against the light the person's shadows sink too
            dim[nm_[c_]] = rd(
                np.stack(
                    [
                        smooth_(at_room, room_[:, 0], 1.0).clip(0.1, 1.3),
                        smooth_(h_, person_, 1.0).clip(0.06, 1.5),
                        smooth_(at_room, room_[:, 1], 0.0).clip(-0.25, 0.25),
                        smooth_(h_, deeper_, 0.0).clip(-0.15, 0.15),
                    ]
                    + [np.exp(smooth_(warm_at, warm_[:, a_], 0.0).clip(-0.7, 0.7)) for a_ in range(3)]
                    + [np.exp(smooth_(h_, warm_p[:, a_], 0.0).clip(-0.7, 0.7)) for a_ in range(3)],
                    1,
                ),
                3,
            )
    wall |= dict(glass=dim) if dim else {}
# through each camera's own eyes the scene is as bright, and as warm, as that camera filmed it: gains of room and person against how they are drawn, and what is added
own_, taken_ = {}, np.load(w + "/times.npz")["t"]
for j_, c_ in enumerate(cams):
    i_ = np.array([int(v_[1]) for v_ in q["train"] if v_[0] == j_ and S[c_ + "_direct"][int(v_[1])] and not kept_out(int(v_[1]))], int)
    if len(i_) < 5:
        continue
    row_, tk_ = [], taken_[i_]
    for k_, r_, L_ in (("gr", ref, lights_[0]), ("gp", refp, lights_[1])):
        g_ = (1 + as_filmed[k_][j_][i_, :3]) / r_[0]
        there_ = np.stack([np.interp(tk_, t, L_[:, a_]) for a_ in range(6)], 1)  # what the drawing does by itself at that moment: a gain, and something added
        gain_ = g_ / np.maximum(1 + there_[:, :3], 0.05)
        row_ += [gain_, (as_filmed[k_][j_][i_, 3:] - r_[1] * g_ - there_[:, 3:] * gain_).mean(1, keepdims=True)]
    row_ = np.concatenate(row_, 1)
    row_ = np.array([np.median(row_[np.abs(tk_ - x_) < 0.11], 0) for x_ in tk_])
    all_ = np.stack([np.interp(t, tk_, row_[:, a_]) for a_ in range(8)], 1)
    all_[:, [0, 1, 2, 4, 5, 6]] = all_[:, [0, 1, 2, 4, 5, 6]].clip(0.1, 3)
    all_[:, [3, 7]] = all_[:, [3, 7]].clip(-0.15, 0.15)
    own_[nm[c_]] = rd(all_, 3)
    print("own brightness", c_, len(i_), "room", np.median(row_[:, :3], 0).round(2).tolist(), "person", np.median(row_[:, 4:7], 0).round(2).tolist())
# how much the lens had zoomed in on the wall, which tiewall.py took out of the pictures: each camera's own view has it still
zoomed_ = P["zoomed"] if "zoomed" in P.files else np.ones(len(cams))
told_ = np.load(w + "/times.npz")
told_ = told_["zoomed"] if "zoomed" in told_.files else np.ones((2, n))  # and what the phone itself said, taken out by film.py
near_ = [(~S[c + "_direct"].astype(bool) & ~(S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False)).astype(float) for c in cams]
zoom = {nm[c]: (1 + (float(zoomed_[j]) - 1) * np.interp(t, ti, near_[j])) * np.interp(t, ti, told_["fb".index(c)]) for j, c in enumerate(cams)}
zoom = {k: rd(v, 4) for k, v in zoom.items() if np.abs(v - 1).max() > 1e-4}
# the middle of the phone's screen as the main camera has it: the solve found it from the codes in the glass, a few mm from the usual
middle = None
if "f" in cams and len(P["codes"]) and P["codes"][0] >= 40 and P["codes"][1] < 4:
    jf_, ok_ = cams.index("f"), np.flatnonzero((P["seen"].sum(0) >= 12))
    at_mid = P["C"][jf_][ok_] + np.einsum("nij,j->ni", P["R"][jf_][ok_], P["screen"]) - P["C"][jm][ok_]
    middle = np.median(np.einsum("nji,nj->ni", P["R"][jm][ok_], at_mid), 0)
    usual_m = np.array([0.0061, 0.061, 0.0]) if main == "f" else None
    middle = None if usual_m is not None and np.abs(middle - usual_m).max() > 0.008 else rd(middle / f0)


def worst(who):  # the camera that comes off worst decides, unless it had too few pictures to tell
    of = [v for k, v in sc.items() if k.startswith(who + " ")]
    return min([v[0] for v in of if v[2] >= 3] or [v[0] for v in of] or [0])


json.dump(
    dict(
        camera=nm[main],
        size=[720, 1280],
        lens=lens(jm),
        shapes=q["P"]["bas"].shape[1],
        t=rd(t, 4),
        room=pr,
        person=pp,
        shown=True,
        facing=True,
        held_out_db={k: worst(k) for k in ("person", "room")},
        limit=0.6,
        scores=sc,
        down=rd(q["down"]),
        unit_m=round(f0, 4),
        person_seen=rd(ps * (kp > 0.5), 3),
        phone_known=rd(kn, 3),
        cameras=[dict(name=nm[c], size=[720, 1280], lens=lens(j)) for j, c in enumerate(cams)],
        qc=rd(qc),
        cc=rd(cc / f0),
        qh=rd(qh),
        th=rd(th / f0),
        qt=rd(qt),
        tt=rd(tt / f0),
        coef=rd(lin(mv["coef"]), 6),
        light_room=rd(lights_[0]),
        light_person=rd(lights_[1]),
    )
    | ({"arm": dict(qg=rd(arm["qg"]), tg=rd(arm["tg"] / f0), on=rd(arm["on"], 3), of=arm["of"].tolist())} if arm else {})
    | ({"phone": json.load(open(w + "/shown.json"))} if os.path.exists(w + "/shown.json") else {})
    | wall
    | ({"middle": middle} if middle else {})
    | ({"zoom": zoom} if zoom else {})
    | ({"own": own_} if own_ else {})
    | ({"mirror": dict(normal=rd(q["m"]), d=round(q["dd"] / f0, 4), **ends(w, f0))} if len(P["mirror"]) else {}),
    open(f"{w}/{name}/scene.json", "w"),
    allow_nan=False,
)
open(f"{w}/{name}/scene.bin", "wb").write(br + bp)
print("camera", main, count, "samples", len(t), "bytes", len(br) + len(bp), "seen", np.round(ps.mean(), 2))
