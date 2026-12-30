"""The room and the person as coloured Gaussians, fitted to both cameras' pictures over the whole recording.

.venv-scene: fit.py FOLDER [flat=1] [glass=0]      flat: the shape check called the face flat, so nothing learned may round it
                                                      glass: 0 leaves the person's reflection out, for comparison
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, json, math, time, numpy as np, cv2, torch
import torch.nn.functional as F

sys.path.insert(1, os.path.join(sys.path[0], "scene"))
sys.path.insert(1, os.path.join(os.path.dirname(sys.path[0]), "third_party", "metal-gauss"))
from metal_gauss.metal_backend import render as raster
from metal_gauss import mcmc
from scene import glance
from scene.frame import before_glass, filmed, lens_cover, passing, zooms
from scene.split import kept_out

w = sys.argv[1]
o = dict(
    flat=0,
    steps=0,  # 0: thirty looks at every picture, from 8000 to 14000
    room=300000,
    person=130000,
    basis=14,
    mesh=1,
    wp=0.5,
    ff=1.0,
    own=1,
    nn=0.05,
    two=1,
    ws=2e-3,
    wa=2e-3,
    wd=0.6,
    wn=0.05,
    thin=0.05,
    use="fbm",
    big=0.03,
    ts=0.05,
    op=0.05,
    wr=1.0,
    near=1,
    free=1.0,
    calm=1.0,
    ratio=4.0,
    pbig=0.012,
    pratio=3.0,
    wl=1.0,
    seed=0,
    hold=8,
    wm=0.2,
    soft=1,
    rim=0.5,
    lone=0.06,
    front=1,
    glass=1,
    mirrored=2.0,  # how sure the mirror must be, 0 to 1, to paint the room too: never, it leaves blobs
    tied=8,
    brush=1,
    passing=1,
    held=1,  # take the room that room.py made, if it did
    through=1,  # let the mirror show the room where no picture did directly
    ring=41,
    room_of="",
    poses_of="",
    again="",
    lamps=1,
    beyond=1.6,  # times the person's distance, from which on the room's learned depth is believed
    name="fit",
)
for a in sys.argv[2:]:
    k, v = a.split("=")
    o[k] = type(o[k])(v) if isinstance(o[k], str) else type(o[k])(float(v))
name = o["name"]
out = f"{w}/{name}"
os.makedirs(out, exist_ok=True)
torch.manual_seed(o["seed"])
np.random.seed(o["seed"])
dev = "mps"
C0 = 0.28209479177387814
t0 = time.time()
Z = np.load(w + "/marks.npz")
Sd = np.load(w + "/side.npz")
P = np.load(w + "/poses.npz")
E = np.load(w + "/deep.npz")
Hd = np.load(w + "/headpose.npz")
Sc = np.load(w + "/scale.npz")
T = np.load(w + "/times.npz")
cams = [str(c) for c in P["cams"]]
n = P["C"].shape[1]
mir = len(P["mirror"]) > 0
shrunk = zooms(T, P, Sd, cams)
m, dd = (P["mirror"][:3], float(P["mirror"][3])) if mir else (np.zeros(3), 0.0)
H, W = 1280, 720
side = np.sign(np.median(P["C"][0] @ m - dd)) if mir else 1
if mir:
    m, dd = m * side, dd * side  # the normal now points into the room
KK = []
maps = []
for j, c in enumerate(cams):
    K = Z[c + "_k"].copy()
    K2 = K.copy()
    K2[0, 0] *= P["focal"][j]
    K2[1, 1] *= P["focal"][j]
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    a, b = (u - K2[0, 2]) / K2[0, 0], (v - K2[1, 2]) / K2[1, 1]
    q = 1 + P["k1"][j] * (a * a + b * b)
    maps.append(((a * q * K2[0, 0] + K2[0, 2]).astype(np.float32), (b * q * K2[1, 1] + K2[1, 2]).astype(np.float32)))
    KK.append(K2)
SURE = float(P["sure"]) if "sure" in P.files else 1.0
CODES = "codes" in P.files and P["codes"][0] >= 30 and P["codes"][1] < 4  # the phone's own codes say where the mirror is
# the person's reflection counts as a second view of them, where the room confirms the mirror: a doubtful one blurs both (glass=2 uses it all the same)
GM = bool(mir and os.path.exists(w + "/glass.npz") and (o["glass"] > 1 or (o["glass"] and SURE >= 0.05)))
line = {}
if GM:
    from mirror import Mirror

    MR = Mirror(w)
    Gl_ = np.load(w + "/glass.npz")
    line = {(int(a), int(b)): (*v, 0.0, 1.0) for (a, b), v in zip(Gl_["keys"], Gl_["v"])}
    o["person"] = int(o["person"] * 1.35)
R, C = P["R"], P["C"]
ev = [(j, i) for i in range(n) for j in range(len(cams))]
D = {k: d for k, d in zip(E["names"], E["depth"])}
scale = {(int(a), int(b)): v for (a, b), v in zip(Sc["keys"], Sc["v"])}
AP = {(j, i) for j, c in enumerate(cams) if c + "_apart" in Sd.files for i in np.flatnonzero(Sd[c + "_apart"])}
STAND = P["stand"] if "stand" in P.files else np.zeros(n, bool)
AP |= {(j, i) for j, c in enumerate(cams) for i in np.flatnonzero(Sd[c + "_direct"] & STAND)}  # placed by the head alone: good for the person, never for the room
direct = {(j, i): bool(Sd[c + "_direct"][i]) or (j, i) in AP for j, c in enumerate(cams) for i in range(n)}
TIED = sum(direct[k] and not v[3] for k, v in scale.items()) >= 10  # enough frames whose depth is tied to the room to paint it from them alone
GL = np.load(w + "/glass_rect.npz") if mir else None
vv, uu = np.mgrid[0:H, 0:W]
rays = [np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1) for K in KK]
img = {}
msk = {}
zone = {}
dep = {}  # zone: 0 ignore, 1 seen directly, 2 seen in the glass
crisp = T["crisp"]
mine = set()  # mirror pictures in which the person is outlined


def spot(j, i, X_):  # where room points show in the mirror, in the picture without lens distortion
    y = (X_ - 2 * ((X_ @ m) - dd)[:, None] * m - C[j, i]) @ R[j, i]
    return y[:, :2] / np.maximum(y[:, 2:], 0.03) * [KK[j][0, 0], KK[j][1, 1]] + KK[j][:2, 2], y[:, 2]


def fill(uv):
    a = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(a, cv2.convexHull(uv.clip(-4000, 5000).astype(np.int32)), 255)
    return a


PASS, usual_z = set(), {}
if mir and TIED and o["passing"]:
    for j in range(len(cams)):
        r_ = [v[2] for (a, _), v in scale.items() if a == j and not v[3]]
        if len(r_) >= 5:  # their learned depth has no scale of its own: the usual one of this camera
            usual_z[j] = float(np.median(r_))
            PASS |= {(j, i) for i in passing(P["seen"], T["t"]) if not direct[j, i]}
    direct |= {k: True for k in PASS}
posed = {(int(a), int(b)) for a, b in Hd["keys"]}
EDGE = GL["edge"] if mir and "edge" in GL.files else np.full(4, np.nan)


def round_glass(j, i, d):
    """How far the mirror's plane is where a picture has its frame, or the bare wall round it; 0 elsewhere. Only beside an edge that was filmed"""
    ray = rays[j] @ R[j, i].T
    to = ray @ m
    t = (dd - C[j, i] @ m) / np.where(abs(to) < 1e-6, 1e-6, to)
    at = C[j, i] + ray * t[..., None] - GL["ref"]
    a, b = at @ GL["h"], at @ GL["v"]
    past = np.stack([EDGE[0] - a, EDGE[1] - b, a - EDGE[2], b - EDGE[3]])
    past = np.where(np.isfinite(past), past, -9).max(0)
    beside = (a > GL["inner"][0] - 0.35) & (a < GL["inner"][2] + 0.35) & (b > GL["inner"][1] - 0.35) & (b < GL["inner"][3] + 0.35)
    off = d / usual_z[j] / np.maximum(t, 1e-3) if j in usual_z else np.full(t.shape, 9.0)
    # learned depth takes a frame round a deep room for a part of it, but not the wall farther out
    return np.where((t > 0.05) & (t < 2.5) & beside & (past > 0.004) & ((past < 0.06) | (off > 0.75) & (off < 1.45)), t, 0)


def in_glass(j, i, rim=0.01):
    ray = rays[j] @ R[j, i].T
    to = ray @ m
    t = (dd - C[j, i] @ m) / np.where(abs(to) < 1e-6, 1e-6, to)
    at = C[j, i] + ray * t[..., None] - GL["ref"]
    a, b, I = at @ GL["h"], at @ GL["v"], GL["inner"]
    return (t > 0) & (t < 4) & (a > I[0] + rim) & (a < I[2] - rim) & (b > I[1] + rim) & (b < I[3] - rim)


def reflected(j, i, far=0.35, most=6.0):
    """The scale of learned depth in the glass for a picture filmed in passing, if one beside it that the room places shows that it stands right; None if not"""
    grey = lambda a: cv2.remap(cv2.imread(f"{w}/images/{cams[j]}{a:04d}.jpg", 0), *maps[j], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    firm = [a for a in range(n) if not direct[j, a] and P["seen"][j, a] >= 12 and abs(T["t"][a] - T["t"][i]) < far]  # one kept out too: it tells a place, no colour
    of = {a: s_ for a in firm for s_ in (scale.get((j, a)), line.get((j, a))) if s_ is not None and s_[3]}
    firm = sorted(of, key=lambda a: abs(T["t"][a] - T["t"][i]))
    if not firm or kept_out(i, o["hold"]):
        return None
    mine_, theirs = grey(i), {a: grey(a) for a in firm}
    if glance.sharp(mine_) < min(map(glance.sharp, theirs.values())):
        return None
    for a in firm:
        miss = glance.off(mine_, theirs[a], KK[j], R[j, a].T @ R[j, i])
        if miss is not None:
            print("in passing %s%04d stands %.1f px from where %04d has it" % (cams[j], i, miss, a))
            return of[a] if miss < most else None
    return None


COVER = {c: lens_cover(w, c) for c in cams}
CHECKED = set()  # pictures filmed in passing that were found to stand right
through = {}  # the glass in the pictures of the mirror, turned over as if seen from behind it: where it is clear, how far, the picture
for j, i in ev:
    c = cams[j]
    rm = lambda a, f: cv2.remap(a, *maps[j], f, borderMode=cv2.BORDER_REPLICATE)
    im = rm(cv2.imread(f"{w}/images/{c}{i:04d}.jpg"), cv2.INTER_LINEAR)[:, :, ::-1].copy()
    p = rm(cv2.imread(f"{w}/person/{c}{i:04d}.png", 0), cv2.INTER_LINEAR)
    d = rm(cv2.resize(D[f"{c}{i:04d}"], (W, H), interpolation=cv2.INTER_LINEAR), cv2.INTER_LINEAR)
    s = scale.get((j, i))
    z = np.ones((H, W), np.uint8)
    md = None
    if (j, i) in PASS:
        md = d / usual_z[j]
        rim_ = round_glass(j, i, d) if np.isfinite(EDGE).any() else np.zeros_like(md)
        z = ((before_glass(md, rays[j] @ R[j, i].T, C[j, i], m, dd) | (rim_ > 0)) & (cv2.dilate(p, np.ones((45, 45), np.uint8)) < 40)).astype(np.uint8)
        md = np.where(rim_ > 0, rim_, md)
        s = reflected(j, i) if o["through"] and SURE >= 0.05 and np.isfinite(EDGE).any() else None
        if s is not None:
            far = 1 / np.clip(s[0] / d + s[1], 1 / 14.0, None)
            clear_ = in_glass(j, i) & (cv2.dilate(p, np.ones((61, 61), np.uint8)) < 40) & (far < 11.5)
            if clear_.mean() > 0.03:
                through[j, i] = (clear_[:, ::-1].copy(), cv2.resize(np.where(clear_, far, 0).astype(np.float32)[:, ::-1], (W // 2, H // 2), interpolation=cv2.INTER_NEAREST), im[:, ::-1].copy())
                CHECKED.add((j, i))
        p = np.zeros_like(p)
    elif direct[j, i]:
        if s is not None and not s[3]:
            md = 1 / np.clip(s[0] / d + s[1], 1 / 12.0, None)
            if (p > 127).mean() > 0.02:  # learned depth takes a bare wall round a head for part of it: a room hardly farther than the person is not measured
                md = np.where((p <= 127) & (d < o["beyond"] * np.median(d[p > 127])), 0, md)
        if (j, i) in AP or (md is None and TIED and P["seen"][j, i] < o["tied"]):  # enough room points place the camera even where the learned depth fails
            z = (p > 127).astype(np.uint8)
            md = None  # another wall behind, or one nothing ties to the room: left free it would be painted anywhere, so only the person counts
    else:
        if (len(cams) < 2 or SURE < 0.05) and not CODES:
            continue  # unless what hangs by the mirror confirms its place, glass and frame cannot be told apart, and the mirror's side is left out
        near_ = [cv2.imread(f"{w}/person/rough_{c}{a:04d}.png", 0) for a in range(max(0, i - 2), min(n, i + 3)) if (j, a) in direct and not direct[j, a]]
        p = np.maximum(p, rm(np.max(near_, 0), cv2.INTER_LINEAR))
        bad = cv2.dilate(p, np.ones((45, 45), np.uint8)) > 40
        seen_ = (p > 127).mean() > 0.01
        me = cv2.imread(f"{w}/glass/{c}{i:04d}.png", 0) if GM and MR.known[i] else None
        s = line.get((j, i)) if s is None or not s[3] else s
        if s is None:
            me = None
        if mir:
            r = rays[j] @ R[j, i].T
            rn = r @ m
            t = (dd - C[j, i] @ m) / np.where(abs(rn) < 1e-6, 1e-6, rn)
            hp = C[j, i] + r * t[..., None] - GL["ref"]
            a, b = hp @ GL["h"], hp @ GL["v"]
            on = (t > 0) & (t < 4)
            I, O = GL["inner"], GL["outer"]
            inn = on & (a > I[0]) & (a < I[2]) & (b > I[1]) & (b < I[3])
            ot = on & (a > O[0]) & (a < O[2]) & (b > O[1]) & (b < O[3])
            z = np.where(inn, 2, np.where(ot, 0, 1)).astype(np.uint8)
            q = (z == 1) & on & (t < 2.5) & ~bad  # the wall the mirror hangs on gives the scale of what is near
            if q.sum() > 8000:
                rr = (t / d)[q][::17]
                g = np.geomspace(max(np.percentile(rr, 2), 1e-3), np.percentile(rr, 98) + 1e-3, 60)
                sc = np.array([(abs(rr / x - 1) < 0.08).mean() for x in g])
                if sc.max() > 0.35:
                    md = d * g[sc.argmax()]
                    md = np.where(z == 1, md, 0)
            if s is not None and s[3]:
                far = 1 / np.clip(s[0] / d + s[1], 1 / 14.0, None)
                md = np.where(z == 2, far, 0 if md is None else md)
            if np.isfinite(EDGE).any():
                rim_ = round_glass(j, i, d)
                md = np.where((z == 1) & (rim_ > 0), rim_, 0 if md is None else md)
            # the phone itself is always there in the glass, at a place its own position gives
            b_ = np.array([(x_, y_, 0.0) for x_ in (-0.065, 0.065) for y_ in (-0.04, 0.175)])
            q_ = C[j, i] + b_ @ R[j, i].T
            q_ = q_ - 2 * ((q_ @ m) - dd)[:, None] * m
            q_ = (q_ - C[j, i]) @ R[j, i]
            if (q_[:, 2] > 0.05).all():
                cv2_ = np.zeros((H, W), np.uint8)
                cv2.fillConvexPoly(cv2_, cv2.convexHull((q_[:, :2] / q_[:, 2:] * [KK[j][0, 0], KK[j][1, 1]] + KK[j][:2, 2]).astype(np.int32)), 255)
                bad = bad | (cv2_ > 0)
            if me is not None:
                me = rm(me, cv2.INTER_LINEAR)
                near = rm(cv2.imread(f"{w}/near/{c}{i:04d}.png", 0), cv2.INTER_NEAREST) > 127
                phone = fill(spot(j, i, MR.body(i))[0]) > 0
                seen_ = (me > 127).mean() > 0.01
                hung = near & (inn | ot) & (me < 40) & ~phone  # it hangs before the mirror, and is seen directly
                z[hung] = 1
                md = np.where(hung, far, np.where(z == 2, far, 0 if md is None else md))
                # two outlines that disagree say nothing, nor does what flashes: the screen, or the LED and its glare
                bad = ((p > 127) & (me < 64) | (p < 30) & (me > 127)) & ~phone & ~hung
                bad = cv2.dilate(cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), np.ones((13, 13), np.uint8)) > 0
                bad |= (z == 2) & (me < 40) & ~phone & (far < 2.8 * t)  # the back of what hangs there: nothing else shows it
                if c == "f":
                    bad |= fill(spot(j, i, MR.phone(i, [(x_, y_, 0) for x_ in (-0.0345, 0.0345) for y_ in (-0.0725, 0.0725)]))[0]) > 0
                elif len(MR.P["led"]):
                    lx, ly = spot(j, i, (C[j, i] + R[j, i] @ MR.P["led"])[None])[0][0]
                    if 0 <= lx < W and 0 <= ly < H and im[max(0, int(ly) - 8) : int(ly) + 9, max(0, int(lx) - 8) : int(lx) + 9].min(2).max() > 225:
                        bad |= np.hypot(uu - lx, vv - ly) < 90
                warm = cv2.blur(im, (7, 7)).astype(int)  # fingers lie across the phone's dark back; the phone itself is known and drawn as it is
                warm = (warm[..., 0] > 1.15 * warm[..., 1]) & (warm[..., 1] > warm[..., 2]) & (warm[..., 0] > 60)
                bad |= phone & ~(warm & (me > 127) if c == "b" else np.zeros_like(phone))
                me = np.where((z == 2) & ~bad, me, 0).astype(np.uint8)
                mine.add((j, i))
            if not seen_:
                z[z == 2] = 0
        z[bad] = 0
        p = me if (j, i) in mine else np.zeros_like(p)
        if o["through"] and (j, i) in mine and SURE >= 0.05 and s is not None and s[3]:
            # the room in the glass, without the person: too faint a proof to paint over what was filmed directly, good enough where nothing was
            clear_ = (z == 2) & (cv2.dilate((me > 12).astype(np.uint8), np.ones((31, 31), np.uint8)) == 0) & (far < 11.5)
            if clear_.mean() > 0.03:
                through[j, i] = (clear_[:, ::-1].copy(), cv2.resize(np.where(clear_, far, 0).astype(np.float32)[:, ::-1], (W // 2, H // 2), interpolation=cv2.INTER_NEAREST), im[:, ::-1].copy())
        if SURE < o["mirrored"] or len(cams) < 2:  # the codes place the mirror well enough for the person, not for a whole room
            z[(z == 1) | ((z == 2) & (p < 200))] = 0
            md = None
    if not mir and not direct[j, i]:
        z[:] = np.where(bad, 0, 1)
    if (c == "f" and "f" not in o["use"]) or (c == "b" and "b" not in o["use"]):
        z[:] = 0
    if "m" not in o["use"]:
        z[z == 2] = 0
    if shrunk[j, i] > 1 or COVER[c] is not None:
        z[rm(filmed(shrunk[j, i], Z[c + "_k"][:2, 2], (W, H), cover=COVER[c]).astype(np.uint8), cv2.INTER_NEAREST) == 0] = 0
    if (z > 0).mean() < 0.02:
        continue
    img[j, i], msk[j, i], zone[j, i] = torch.from_numpy(im), torch.from_numpy(p), torch.from_numpy(z)
    dep[j, i] = (
        None if md is None else torch.from_numpy(cv2.resize(np.where((z > 0) & (md < 11.5), md, 0).astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
    )
# each frame's exposure, from the colours of room points matched across frames: colour = point's colour x frame's gain
ob = []
for O_ in (P["do"], P["vo"]):
    for j, c in enumerate(cams):
        for i in range(n):
            q = O_[(O_[:, 0] == j) & (O_[:, 1] == i)] if len(O_) else O_
            if len(q) < 8 or kept_out(i, o["hold"]):  # a picture kept out gets the exposure of those around it
                continue
            a = cv2.blur(cv2.imread(f"{w}/images/{c}{i:04d}.jpg"), (5, 5))[:, :, ::-1]
            v = a[q[:, 3].clip(0, H - 1).astype(int), q[:, 2].clip(0, W - 1).astype(int)].astype(float)
            ok = (v.max(1) < 245) & (v.min(1) > 8)
            ob.append(np.c_[np.full(ok.sum(), j * n + i), q[ok, 4], np.log(v[ok] / 255.0)])
ob = np.concatenate(ob)
fr_, pt_ = ob[:, 0].astype(int), ob[:, 1].astype(int)
lg = np.zeros((len(cams) * n, 3))
from scipy.sparse import coo_matrix

wt = np.ones(len(ob))
cnt_ = np.bincount(fr_, minlength=len(lg))
for _ in range(60):
    s_ = np.maximum(np.bincount(pt_, wt), 1e-6)
    pc = np.stack([np.bincount(pt_, wt * (ob[:, 2 + q] - lg[fr_, q])) for q in range(3)], 1) / s_[:, None]
    s_ = np.maximum(np.bincount(fr_, wt, minlength=len(lg)), 1e-6)
    lg = np.stack([np.bincount(fr_, wt * (ob[:, 2 + q] - pc[pt_, q]), minlength=len(lg)) for q in range(3)], 1) / s_[:, None]
    r_ = np.abs(ob[:, 2:] - pc[pt_] - lg[fr_]).max(1)
    wt = 1 / (1 + (r_ / 0.15) ** 2)
lg = lg.reshape(len(cams), n, 3)
cnt_ = cnt_.reshape(len(cams), n)
ref = np.median(lg[cnt_ >= 12], 0)
gain0 = np.ones((len(cams), n, 3))
for j in range(len(cams)):
    h_ = np.flatnonzero(cnt_[j] >= 12)
    gain0[j] = np.exp(np.stack([np.interp(np.arange(n), h_, lg[j, h_, q] - ref[q]) for q in range(3)], 1)) if len(h_) > 2 else 1
lum = {k: float(np.median(img[k].numpy()[msk[k].numpy() > 200])) for k in img if direct[k] and (msk[k].numpy() > 200).sum() > 5000}
usual = np.median([v / gain0[k[0], k[1]].mean() for k, v in lum.items() if k not in AP and not kept_out(k[1], o["hold"])]) if any(k not in AP for k in lum) else None
for k in AP:  # no room point tells the exposure there: the person's own brightness does
    if usual and k in lum:
        gain0[k[0], k[1]] = np.clip(lum[k] / usual, 0.03, 3)
print(
    "exposure over the recording", {c: np.round(np.percentile(gain0[j].mean(1), [5, 50, 95]), 2).tolist() for j, c in enumerate(cams)}, "left over %.3f" % np.median(r_)
)


def tethered(seen, t):  # whether the phone's place at each instant is held by the pictures: near a fix, or between two not far apart
    a = np.flatnonzero(np.atleast_2d(seen).sum(0) >= 12)
    ok = np.zeros(len(t), bool)
    if len(a) == 0:
        return ok
    for x, y in zip(a[:-1], a[1:]):
        ok[x : y + 1] = t[y] - t[x] <= 2.5
    return ok | (np.abs(t[:, None] - t[a][None]).min(1) <= 0.4)


held = tethered(P["seen"] + (P["on_wall"] if "on_wall" in P.files and P["on_wall"].size else 0), T["t"]) | STAND
print("instants whose place is known %d of %d" % (held.sum(), n))
for k in [k for k in img if not held[k[1]]]:
    del img[k]
for k in [k for k in through if not held[k[1]] or k not in img or (P["seen"][k] < o["tied"] and k not in CHECKED)]:  # only cameras the room itself places may show it
    del through[k]
views = sorted(img, key=lambda k: (k[1], k[0]))
vd = [k for k in views if direct[k]]
vm = [k for k in views if not direct[k]]
test = {k for k in views if kept_out(k[1], o["hold"])}
train = [k for k in views if k not in test]
print("filmed in passing, placed by the motion sensor alone", sum(k in PASS for k in views))
print(
    "views",
    len(views),
    {("direct" if d else "mirror side") + " " + c: sum(1 for k in views if direct[k] == d and cams[k[0]] == c) for d in (True, False) for c in cams},
    "depth on",
    sum(dep[k] is not None for k in views),
    "glass share",
    np.round(np.mean([float((zone[k] == 2).float().mean()) for k in vm]), 3) if vm else "",
    round(time.time() - t0),
    "s",
    flush=True,
)


def quat(M):
    from scipy.spatial.transform import Rotation as Ro

    q = Ro.from_matrix(M).as_quat()[..., [3, 0, 1, 2]]
    for i in range(1, len(q)):
        q[i] *= -1 if q[i] @ q[i - 1] < 0 else 1
    return q


X = lambda a, g=False: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev, requires_grad=g)


def over(at, v):
    return np.stack([np.interp(np.arange(n), at, v[:, q]) for q in range(v.shape[1])], 1)


unit = lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)
f0 = float(Hd["width"])
I = Hd["I"]
Cn = Hd["C"]
qh = unit(over(I, quat(Hd["R"])))
th = over(I, Cn)
g5 = np.exp(-0.5 * (np.arange(-15, 16) / 6.0) ** 2)
g5 /= g5.sum()
calm = lambda a: np.stack([np.convolve(np.pad(a[:, q], 15, "edge"), g5, "valid") for q in range(a.shape[1])], 1)
md_ = unit(qh.mean(0))
qt = unit(calm(unit(0.4 * qh * np.sign(qh @ md_)[:, None] + 0.6 * md_)))
tt = calm(th)


def mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1
    )


def turn(s, q):
    r = mul(torch.cat([torch.ones_like(s[..., :1]), s / 2], -1), q)
    return r / r.norm(dim=-1, keepdim=True)


def mat(q):
    a, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - a * z),
            2 * (x * z + a * y),
            2 * (x * y + a * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - a * x),
            2 * (x * z - a * y),
            2 * (y * z + a * x),
            1 - 2 * (x * x + y * y),
        ]
    ).reshape(3, 3)


# the hand and the arm that hold the phone go with it: from the way they were held at one instant of each hold
HOLD = [0 if c == "b" else 1 for c in cams]  # seen from behind, the screen is towards the person; seen from the front, away from them
jf = cams.index("f") if "f" in cams else 0
Rh_ = MR.turn if GM else None
ph, REST = {}, {}
if GM:
    for h in (0, 1):
        J_ = [i for j, i in mine if HOLD[j] == h and (j, i) in line]
        if len(J_) < 5:
            continue
        rel = np.array([(C[jf, i] - th[i]) @ Rh_[i] for i in J_])
        r0 = J_[int(np.argmin(np.linalg.norm(rel - np.median(rel, 0), axis=1)))]
        A_ = np.einsum("nij,jk->nik", R[jf], R[jf, r0].T @ Rh_[r0])
        REST[h] = r0
        ph[h] = (A_, C[jf] + np.einsum("nij,j->ni", R[jf], R[jf, r0].T @ (th[r0] - C[jf, r0])))
    print("mirror pictures of the person", len(mine), "holds", {h: sum(HOLD[j] == h for j, _ in mine) for h in ph})
# what shone on the person at each instant: the screen's two halves on the front side, the LED on the back one
SHOWN = json.load(open(w + "/shown.json")) if o["lamps"] and os.path.exists(w + "/shown.json") else None
lamps = np.zeros((len(cams), n, 3, 3))
if SHOWN and SHOWN["t"]:
    top_ = max(max(SHOWN["led"]), 1e-6)
    for j, c in enumerate(cams):
        for i in range(n):
            q = int(np.clip(np.searchsorted(SHOWN["t"], (T["t"] if c == "f" else T["tb"])[i] - SHOWN.get("late", 0.005) + 1e-4) - 1, 0, None))
            if c == "f":
                lamps[j, i, :2] = np.array(SHOWN["rgb"][q]) / 255.0
            else:
                lamps[j, i, 2] = SHOWN["led"][q] / top_
nc = len(cams)
qcw = X(np.stack([quat(np.transpose(R[j], (0, 2, 1))) for j in range(nc)]))
cw = X(C)
base = dict(qh=X(qh), th=X(th), qt=X(qt), tt=X(tt))
for h, (A_, b_) in ph.items():
    base[f"qg{h}"], base[f"tg{h}"] = X(quat(A_)), X(b_)
ME = np.load(w + "/mesh.npz") if o["mesh"] and not o["flat"] and os.path.exists(w + "/mesh.npz") else None
NM = len(ME["basis"]) if ME is not None else 0
NB = NM + o["basis"]  # movements of the face the head model found, then free ones
coef0 = np.random.randn(n, NB) * 0.1
if NM:
    told_ = ~kept_out(ME["frames"].astype(int), o["hold"])
    for q in range(NM):
        coef0[:, q] = np.interp(np.arange(n), ME["frames"][told_], ME["coef"][told_, q])  # those of instants kept out lie between their neighbours'
mv = dict(
    dqc=X(np.zeros((nc, n, 3)), True),
    dcc=X(np.zeros((nc, n, 3)), True),
    dqh=X(np.zeros((n, 3)), True),
    dth=X(np.zeros((n, 3)), True),
    dqt=X(np.zeros((n, 3)), True),
    dtt=X(np.zeros((n, 3)), True),
    dqg=X(np.zeros((n, 3)), True),
    dtg=X(np.zeros((n, 3)), True),
    coef=X(coef0, True),
    gr=X(np.concatenate([gain0 - 1, np.zeros((nc, n, 3))], 2), True),
    gp=X(np.concatenate([gain0 - 1, np.zeros((nc, n, 3))], 2), True),
)
rate = dict(dqc=1e-3, dcc=8e-4, dqh=4e-3 * o["free"], dth=8e-4 * o["free"], dqt=6e-3 * o["free"], dtt=1e-3 * o["free"], dqg=6e-3, dtg=1e-3, coef=5e-2 * o["free"], gr=1.5e-2, gp=1.5e-2)
if "joint" in P.files and bool(P["joint"]):  # a hand's breadth from the wall, millimetres show: there the joint solve knows better than the picture does
    sd_ = np.load(w + "/side.npz")
    loose_ = X(np.stack([sd_[c + "_direct"].astype(bool) | (sd_[c + "_apart"].astype(bool) if c + "_apart" in sd_.files else False) for c in cams]).astype(np.float32))[..., None]
    for q in ("dqc", "dcc"):
        mv[q].register_hook(lambda g: g * loose_)
lead = max(cams, key=lambda c: sum(1 for k in vd if cams[k[0]] == c))  # the camera that filmed the person longest
# ---- start from depth in metres
from scipy.spatial import cKDTree

hp = Hd
near = {}
canon = Hd["X"]
RHO = []
PER = []
LEADS = []
for k in train:
    if dep[k] is None:
        continue
    j, i = k
    d = dep[k].numpy()
    z = zone[k][::2, ::2].numpy()
    p = msk[k][::2, ::2].numpy()
    c = (img[k][::2, ::2].numpy() / 255.0) / gain0[j, i]
    gx = cv2.Sobel(np.log(np.maximum(d, 0.05)), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(np.log(np.maximum(d, 0.05)), cv2.CV_32F, 0, 1, ksize=3)
    ok = (d > 0.05) & (np.hypot(gx, gy) < 0.25)
    st = np.zeros_like(ok)
    st[1::4, 1::4] = True
    ok &= st
    r = rays[j][::2, ::2] @ R[j, i].T
    for zz in (1, 2):
        q = ok & (z == zz) & (p < 20)
        x = C[j, i] + r[q] * d[q][:, None]
        if zz == 2:
            x = x - 2 * ((x @ m) - dd)[:, None] * m
        if mir:
            g = (x @ m - dd) > (-0.10 if zz == 1 else 0.25)
            x = x[g]
            cc = c[q][g]
        else:
            cc = c[q]
        RHO.append(np.c_[x, cc])
        if cams[j] == lead:
            LEADS.append(x)
nr_, n_ = 0, 0
Hr = [cv2.Rodrigues(np.zeros(3))[0]]
from scipy.spatial.transform import Rotation as Ro

Rhead = Ro.from_quat(qh[:, [1, 2, 3, 0]]).as_matrix()
if NM:
    MV, MB, MF = ME["V"], ME["basis"], ME["F"]
    X_ = ME["V"][ME["marks_at"]][:, 0]
    hull = cv2.convexHull((X_[:, :2] * 1000).astype(np.float32))
    face_ = np.array(
        [v < 9409 and cv2.pointPolygonTest(hull, (float(p_[0] * 1000), float(p_[1] * 1000)), False) >= 0 and p_[2] < X_[:, 2].max() + 0.05 for v, p_ in enumerate(MV)]
    )
    MF = MF[face_[MF].all(1)]
    bary = np.array([(a_, b_, 1 - a_ - b_) for a_ in np.arange(0.06, 1, 0.17) for b_ in np.arange(0.06, 1 - a_, 0.17)])

    def meshdepth(j, i, r_, t_):  # the head model's own depth where it covers the face, half size, metres
        x = (MV + np.einsum("k,kvc->vc", coef0[i, :NM], MB)) @ r_.T + t_
        q = np.einsum("sb,fbc->fsc", bary, x[MF]).reshape(-1, 3)
        fn = np.cross(x[MF[:, 1]] - x[MF[:, 0]], x[MF[:, 2]] - x[MF[:, 0]])
        u = ((q[:, 0] / q[:, 2] * KK[j][0, 0] + KK[j][0, 2]) / 2).astype(int)
        v = ((q[:, 1] / q[:, 2] * KK[j][1, 1] + KK[j][1, 2]) / 2).astype(int)
        g = (u >= 0) & (v >= 0) & (u < W // 2) & (v < H // 2) & (q[:, 2] > 0.05)
        z_ = np.full((H // 2) * (W // 2), np.inf)
        np.minimum.at(z_, v[g] * (W // 2) + u[g], q[g, 2] * f0)
        return z_.reshape(H // 2, W // 2)

    where_ = cKDTree(MV[face_])
    vid = np.flatnonzero(face_)
own = {}
pn = {}
pw = {}  # each frame's own surface, hair included, from the normals seen in it
if o["own"] and not o["flat"] and os.path.exists(w + "/surface.npz"):
    h_, s_, d_ = np.load(w + "/head.npz"), np.load(w + "/shape.npz"), np.load(w + "/surface.npz")
    own = {tuple(int(a) for a in h_["keys"][v]): q for q, v in enumerate(d_["view"])}
    Od, On, Of, Ob = d_["depth"], s_["normal"], s_["front"], s_["box"]


def surface(k):  # depth in metres, normals and where they hold, at half size in the picture without lens distortion
    j, i = k
    q = own.get(k)
    if q is None or Od[q].max() == 0:
        return None
    b = Ob[q]
    x, y = maps[j][0][::2, ::2] + 0.5, maps[j][1][::2, ::2] + 0.5
    u = (b[0] * x + b[2]).astype(np.float32)
    v = (b[4] * y + b[5]).astype(np.float32)
    dd_ = Od[q]
    ok = (dd_ > 0).astype(np.float32)
    f_ = cv2.remap(ok, u / 2, v / 2, cv2.INTER_LINEAR)
    z_ = cv2.remap(dd_, u / 2, v / 2, cv2.INTER_LINEAR) / np.maximum(f_, 1e-3)
    n_ = cv2.remap(On[q].transpose(1, 2, 0).astype(np.float32), u, v, cv2.INTER_LINEAR) * np.array([1, -1, -1], np.float32)
    n_ /= np.linalg.norm(n_, axis=2, keepdims=True) + 1e-6
    return np.where(f_ > 0.98, z_ * f0, 0).astype(np.float32), n_, (f_ > 0.98)


for k in (vd if o["soft"] else []):  # hair is partly see-through: near the outline the person covers as much as the picture says, not all or nothing
    q = own.get(k)
    if q is None:
        continue
    j, i = k
    b = Ob[q]
    x, y = maps[j][0] + 0.5, maps[j][1] + 0.5
    u = (b[0] * x + b[2]).astype(np.float32)
    v = (b[4] * y + b[5]).astype(np.float32)
    f_ = cv2.remap(Of[q].astype(np.float32), u, v, cv2.INTER_LINEAR, borderValue=-1)
    m_ = msk[k].numpy()
    hard = (m_ > 127).astype(np.uint8)
    band = (
        (cv2.dilate(hard, np.ones((61, 61), np.uint8)) > 0)
        & (cv2.erode(hard, np.ones((41, 41), np.uint8), borderValue=1) == 0)
        & (u > 6)
        & (v > 6)
        & (u < 505)
        & (v < 470)
        & (f_ >= 0)
    )
    msk[k] = torch.from_numpy(np.where(band, (f_ * 255).clip(0, 255), m_).astype(np.uint8))
poseT = {(int(a), int(b)): (r_, t_) for (a, b), r_, t_ in zip(Hd["keys"], Hd["Rc"], Hd["Tc"])}
pd = {}
for k in vd:  # the head's own scale for the learned depth, from the face points
    if k not in poseT:
        continue
    j, i = k
    r_, t_ = poseT[k]
    x = canon @ r_.T + t_
    K = KK[j]
    uv = np.stack([x[:, 0] / x[:, 2] * K[0, 0] + K[0, 2], x[:, 1] / x[:, 2] * K[1, 1] + K[1, 2]], 1)
    ok = (uv > 4).all(1) & (uv < [W - 4, H - 4]).all(1)
    c = cams[j]
    if ok.sum() < 40:
        continue
    dl = cv2.remap(cv2.resize(D[f"{c}{i:04d}"], (W, H), interpolation=cv2.INTER_LINEAR), *maps[j], cv2.INTER_LINEAR)
    zs = dl[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
    zt = x[ok, 2] * f0
    co = np.linalg.lstsq(np.c_[zs, np.ones(len(zs))], zt, rcond=None)[0]
    co = co if o["flat"] or co[0] > 0.3 * np.median(zt / zs) else np.array([np.median(zt / zs), 0])
    pd[k] = torch.from_numpy(cv2.resize((dl * co[0] + co[1]).astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
    if NM:
        zm = meshdepth(j, i, r_, t_)
        on_ = np.isfinite(zm) & (msk[k][::2, ::2].numpy() > 200)
        if on_.sum() < 400:
            continue
        dh = cv2.resize(dl, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        dh = dh * np.median(zm[on_] / dh[on_])
        core = cv2.erode(on_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        core = core if core.sum() > 200 else on_
        _, lab = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        off_ = np.zeros(lab.max() + 1, np.float32)
        off_[lab[core]] = (zm - dh)[core]
        sp = cv2.blur(off_[lab], (41, 41))
        pd[k] = torch.from_numpy((dh + sp).astype(np.float32))
        pw[k] = torch.full((H // 2, W // 2), 0.5)
        sf = surface(k)
        if sf is not None:
            zs_, ns_, ok_ = sf
            ok_ = ok_ & (msk[k][::2, ::2].numpy() > 200)
            if ok_.sum() > 800:  # the frame's own surface where it reaches; below it the learned depth goes on from its edge
                dh = dh * np.median(zs_[ok_] / dh[ok_])
                _, lab = cv2.distanceTransformWithLabels((~ok_).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                off_ = np.zeros(lab.max() + 1, np.float32)
                off_[lab[ok_]] = cv2.blur(np.where(ok_, zs_ - dh, 0).astype(np.float32), (15, 15))[ok_] / np.maximum(
                    cv2.blur(ok_.astype(np.float32), (15, 15))[ok_], 0.05
                )
                sp = cv2.blur(off_[lab], (31, 31))
                pd[k] = torch.from_numpy(np.where(ok_, zs_, dh + sp).astype(np.float32))
                pw[k] = torch.from_numpy(np.where(on_ & ok_, 1.0, np.where(ok_, 0.35, 0.25)).astype(np.float32))
                pn[k] = torch.from_numpy(np.where(ok_[..., None], ns_, 0).astype(np.float32))
        # the model only bends the learned depth slowly; every detail comes from the pictures
    if k in test:
        continue
    d = pd[k].numpy()
    p = msk[k][::2, ::2].numpy()
    q = (p > 235) & (d > 0.05)
    st = np.zeros_like(q)
    st[1::3, 1::3] = True
    q &= st
    cc = img[k][::2, ::2].numpy()[q] / 255.0 / gain0[j, i]
    x = C[j, i] + (rays[j][::2, ::2] @ R[j, i].T)[q] * d[q][:, None]
    x = (x - th[i]) @ Rhead[i]
    if NM:
        dn, at_ = where_.query(x / f0)
        x = x - np.einsum("k,vkc->vc", coef0[i, :NM], MB[:, vid[at_]].transpose(1, 0, 2)) * f0 * np.exp(-((dn / 0.15) ** 2))[:, None]
    PER.append(np.c_[x, cc, np.zeros((len(x), 1)), np.full((len(x), 1), -9.0)])
from mirror import HEAD_AT  # noqa: E402

TWO, HAND, GLASS = 0, 0.16, []
for k in [k for k in vm if k in mine]:  # what only the mirror shows: shoulders, arms, the hand
    j, i = k
    h = HOLD[j]
    raw = cv2.resize(D[f"{cams[j]}{i:04d}"], (W, H), interpolation=cv2.INTER_LINEAR)
    dl = cv2.remap(raw, *maps[j], cv2.INTER_LINEAR)
    uv, zt = spot(j, i, MR.head(i, HEAD_AT))
    ok = (uv > 6).all(1) & (uv < [W - 6, H - 6]).all(1)
    ok[ok] &= msk[k].numpy()[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] > 200
    phone = fill(spot(j, i, MR.body(i, 0.004))[0]) > 0
    ok[ok] &= ~phone[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
    if ok.sum() < 2:
        zone[k][zone[k] == 2] = 0
        continue
    # the head's place is known from the other camera and the phone's from its codes: the arm lies between the two
    ih = np.median(1 / dl[uv[ok, 1].astype(int), uv[ok, 0].astype(int)])
    up, zp_ = spot(j, i, MR.phone(i, [(x_, y_, 0) for x_ in np.linspace(-0.025, 0.025, 5) for y_ in np.linspace(-0.06, -0.01, 6)]))
    on = (up > 4).all(1) & (up < [W - 4, H - 4]).all(1)
    zh = np.median(zt[ok])
    a, b = 1 / (zh * ih), 0.0
    if on.sum() >= 8:
        ip, zp_ = np.median(1 / dl[up[on, 1].astype(int), up[on, 0].astype(int)]), np.median(zp_[on])
        if ip > 1.1 * ih and zp_ < 0.95 * zh:
            a = (1 / zp_ - 1 / zh) / (ip - ih)
            b = 1 / zh - a * ih
            if not 0.3 < a * zh * ih < 3:
                a, b = 1 / (zh * ih), 0.0
            else:
                TWO += 1
    z_ = 1 / np.clip(a / np.maximum(dl, 1e-3) + b, 1 / (1.6 * zh), 1 / (0.9 * min(zh, zp_ if np.ndim(zp_) == 0 else zh)))
    q = (msk[k].numpy() > 235) & (zone[k].numpy() == 2)
    pd[k] = torch.from_numpy(np.where(q, z_, 0)[::2, ::2].astype(np.float32))
    gx, gy = cv2.Sobel(np.log(z_).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(np.log(z_).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    q &= np.hypot(gx, gy) < 0.15
    st = np.zeros_like(q)
    st[2::5, 2::5] = True
    q &= st
    if q.sum() < 50:
        pd.pop(k, None)
        continue
    two = b != 0.0  # both ends of the distance known: only then may this picture say how deep anything is
    if not two:
        del pd[k]
    x = C[j, i] + (rays[j] @ R[j, i].T)[q] * z_[q][:, None]
    x = x - 2 * ((x @ m) - dd)[:, None] * m
    y = (x - th[i]) @ Rh_[i]
    zp = ((MR.phone(i, (0, 0, 0))[0] - th[i]) @ Rh_[i])[2]
    fwd = (0.3 * f0 - y[:, 2]) / (0.3 * f0 - zp)  # 0 at the trunk, 1 at the phone
    vq, uq = np.nonzero(q)
    face = fill(spot(j, i, MR.head(i, np.r_[1.1 * HEAD_AT, [(0, 0.62, 0.0), (-0.35, 0.5, 0.1), (0.35, 0.5, 0.1)]]))[0])[vq, uq] > 0
    near_ = np.linalg.norm(x - MR.phone(i, (0, 0.04, 0))[0], axis=1) < HAND
    hand = near_ & (fwd > 0.6) & (h in ph) & two
    trunk = face | (fwd < 0.3)
    # the arm between them bends in ways nothing here tells: its pixels say nothing
    arm_ = np.zeros((H // 5, W // 5), np.uint8)
    np.maximum.at(arm_, (np.minimum(vq[~hand & ~trunk] // 5, H // 5 - 1), np.minimum(uq[~hand & ~trunk] // 5, W // 5 - 1)), 1)
    arm_ = cv2.resize(cv2.morphologyEx(arm_, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    keep_ = np.zeros((H, W), bool)
    keep_[vq[hand], uq[hand]] = True
    zone[k][torch.from_numpy(arm_ & (msk[k].numpy() > 40) & ~cv2.dilate(keep_.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool))] = 0
    if hand.any():
        A_, b_ = ph[h][0][i], ph[h][1][i]
        y[hand] = (x[hand] - b_) @ A_
    use_ = hand | (trunk & (np.linalg.norm(y, axis=1) < 0.95))
    if k in test:
        pd.pop(k, None)
        continue
    cc = img[k].numpy()[q] / 255.0 / gain0[j, i]
    GLASS.append(np.c_[y, cc, np.where(hand, h + 1.0, 0.0), np.where(hand, 6.0, -9.0), np.full(len(y), i)][use_])
GLASS = np.concatenate(GLASS) if GLASS else np.zeros((0, 9))
HAND_AT = {}
for h in (1, 2):  # the hand lies over the phone like a relief: at each place the middle of what the pictures said counts
    g_ = np.flatnonzero(GLASS[:, 6] == h)
    if len(g_) < 300:
        GLASS = np.delete(GLASS, g_, 0)
        ph.pop(h - 1, None)
        continue
    r0 = REST[h - 1]
    v_ = (GLASS[g_, :3] @ Rh_[r0].T + th[r0] - C[jf, r0]) @ R[jf, r0]
    c_ = np.floor((v_[:, :2] - MR.screen[:2]) / 0.006).astype(int) + 40
    in_ = ((c_ >= 0) & (c_ < 80)).all(1)
    key_ = c_[:, 1] * 80 + c_[:, 0]
    top_, many = np.full(6400, np.nan), np.zeros(6400, int)
    for q in np.unique(key_[in_]):
        k_ = in_ & (key_ == q)
        many[q] = len(np.unique(GLASS[g_[k_], 8]))
        if many[q] >= 6:
            top_[q] = np.median(v_[k_, 2])
    known = np.isfinite(top_).reshape(80, 80)
    if known.sum() < 40:
        GLASS = np.delete(GLASS, g_, 0)
        ph.pop(h - 1, None)
        continue
    top_ = cv2.medianBlur(np.where(known, top_.reshape(80, 80), np.nanmedian(top_)).astype(np.float32), 5)
    _, lab = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    full_ = np.zeros(lab.max() + 1, np.float32)
    full_[lab[known]] = top_[known]
    top_ = full_[lab]
    ok_ = in_.copy()
    ok_[in_] &= (np.abs(v_[in_, 2] - top_[c_[in_, 1], c_[in_, 0]]) < 0.012) & known[c_[in_, 1], c_[in_, 0]]
    HAND_AT[h] = (X(top_), torch.from_numpy(known).to(dev), X(Rh_[r0]), X(th[r0]), X(C[jf, r0]), X(R[jf, r0]))
    GLASS = np.delete(GLASS, g_[~ok_], 0)
    print("hand as one surface:", int(known.sum()), "places of 6 mm, points kept %.2f" % ok_.mean())
for h, cell in ((0, 0.02), (1, 0.012), (2, 0.012)):  # a place counts when several pictures put something there
    g_ = GLASS[GLASS[:, 6] == h]
    if len(g_):
        _, at_ = np.unique(np.floor(g_[:, :3] / cell).astype(np.int64), axis=0, return_inverse=True)
        at_ = at_.ravel()
        said = np.bincount(np.unique(np.c_[at_, g_[:, 8]], axis=0)[:, 0].astype(int), minlength=at_.max() + 1)
        PER.append(g_[said[at_] >= 6][:, :8])
        print("from the mirror:", ("body", "hand, screen to the face", "hand, screen to the mirror")[h], int((said >= 6).sum()), "places of", len(said))
print("mirror pictures whose depth is set by head and phone both", TWO)
LEADS = np.concatenate(LEADS) if LEADS else np.zeros((1, 3))
LEADS = LEADS[np.unique(np.floor(LEADS / 0.03).astype(np.int64), axis=0, return_index=True)[1]]
led = cKDTree(LEADS)
theirs = {}
for k in train:  # the other camera's pixels that show something the leading one filmed count only a little
    if cams[k[0]] == lead or len(cams) < 2:
        continue
    if dep[k] is None:
        continue
    j, i = k
    d = dep[k].numpy()[::4, ::4]
    r = rays[j][::8, ::8] @ R[j, i].T
    x = C[j, i] + r * d[..., None]
    z_ = zone[k][::8, ::8].numpy()
    if mir:
        x = np.where((z_ == 2)[..., None], x - 2 * ((x @ m) - dd)[..., None] * m, x)
    near_ = (led.query(x.reshape(-1, 3), distance_upper_bound=0.08)[0].reshape(d.shape) < 0.08) & (d > 0.05)
    theirs[k] = torch.from_numpy(cv2.resize(cv2.dilate(near_.astype(np.float32), np.ones((3, 3))), (W, H), interpolation=cv2.INTER_LINEAR))
print("the other camera repeats the leading one on %.2f of its pixels" % (np.mean([float(v.mean()) for v in theirs.values()]) if theirs else 0))
RHO = np.concatenate(RHO)
PER = np.concatenate(PER)
mid = np.median(C[0], 0)
RHO = RHO[np.linalg.norm(RHO[:, :3] - mid, axis=1) < 9]
PER = PER[np.linalg.norm(PER[:, :3], axis=1) < (1.2 if GM else 0.6)]


# evenly over space, not over pixels: a wall seen a hundred times needs no more points than one seen twice
def even(x, cell, cap):
    x = x[np.random.permutation(len(x))]
    _, q = np.unique(np.floor(x[:, :3] / cell).astype(np.int64), axis=0, return_index=True)
    x = x[q]
    return x[np.random.permutation(len(x))[:cap]]


RHO = even(RHO, 0.014, int(o["room"] * 0.7))
PER = np.concatenate([even(PER[PER[:, 6] == h], 0.0035 if h == 0 else 0.005, int(o["person"] * (0.4 if h == 0 else 0.08))) for h in (0, 1, 2)])
print("start", len(RHO), len(PER), "room extent m", np.round(np.ptp(np.percentile(RHO[:, :3], [1, 99], axis=0), axis=0), 2), round(time.time() - t0), "s", flush=True)


def group(x, cap, person):
    k = len(x)
    gap = np.clip(cKDTree(x[:, :3]).query(x[:, :3], 4)[0][:, 1:].mean(1), 1e-4, 0.05)
    i = np.r_[np.arange(k), np.random.randint(0, k, cap - k)]
    q = dict(
        means=X(x[i, :3]),
        log_scales=X(np.repeat(np.log(gap * 0.7)[:, None], 3, 1)[i]),
        quats=X(np.tile([1.0, 0, 0, 0], (cap, 1))),
        logit_opac=X(np.r_[np.full(k, -0.5), np.full(cap - k, -9.0)]),
        sh=X(((x[i, 3:6] - 0.5) / C0)[:, None]),
    )
    if person:
        q["skin"] = X(np.clip((x[i, 1] / f0 - 0.95) * 6, -6, 6))
        q["lamp"] = X(np.full((cap, 3), 0.02))
        q["hold"], q["grip"] = X(x[i, 6]), X(x[i, 7].clip(-6, 6))
        b0 = np.zeros((cap, NB, 3))
    if person and NM:
        dn, at_ = where_.query(x[i, :3] / f0)
        b0[:, :NM] = MB[:, vid[at_]].transpose(1, 0, 2) * f0 * np.exp(-((dn / 0.15) ** 2))[:, None, None]
    if person:
        q["bas"] = X(b0)
    q["shf"] = X(np.zeros((cap, 1, 3)))
    for v in q.values():
        v.requires_grad_(True)
    return q, k


if o["poses_of"]:  # where another run found the cameras to stand
    import pickle

    was = pickle.load(open(f"{w}/{o['poses_of']}/fit.pkl", "rb"))["mv"]
    with torch.no_grad():
        for q_ in ("dqc", "dcc"):
            mv[q_].copy_(was[q_].to(dev))


def stood(k):  # camera to room, and where it was, with what the fit has found so far
    with torch.no_grad():
        return mat(turn(mv["dqc"][k], qcw[k])).cpu().numpy().T.astype(float), (cw[k] + mv["dcc"][k]).cpu().numpy().astype(float)


def freed():  # what the steps before still hold of the graphics memory
    import gc

    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()


def tint(c):
    return np.stack([c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], c[:, 2] - c[:, 1]], 1)


HUES = None  # the least and greatest tint of the room, as filmed


def by_brush():
    """The room as brush makes it, from where the cameras stand now; None without the program."""
    import brush

    if not os.path.exists(brush.APP):
        print("no brush: gaps in the room stay")
        return None
    pics = []
    for k in train:
        use_ = (zone[k].numpy() == 1) & (cv2.dilate((msk[k].numpy() > 12).astype(np.uint8), np.ones((int(o["ring"]),) * 2, np.uint8)) == 0)
        if direct[k] and use_.mean() > 0.03:
            pics.append(dict(name=f"{cams[k[0]]}{k[1]:04d}", im=np.clip(img[k].numpy() / 255.0 / gain0[k], 0, 1), use=use_, K=KK[k[0]], **dict(zip("RC", stood(k)))))
    M_, F_ = SM.cpu().numpy().astype(float) if through else None, np.diag([-1.0, 1, 1])
    for k in sorted(set(through) - set(test)):
        R_, C_ = stood(k)
        pics.append(dict(name=f"m{cams[k[0]]}{k[1]:04d}", im=np.clip(through[k][2] / 255.0 / gain0[k], 0, 1), use=through[k][0], depth=through[k][1], K=Kf(k[0]), R=M_ @ R_ @ F_, C=M_ @ C_ + 2 * float(dd) * mt_.cpu().numpy()))
    global HUES
    HUES = np.percentile(np.concatenate([tint(f["im"][f["use"]][::97]) for f in pics]), [0.1, 99.9], 0)
    more = brush.glimpsed([f for f in pics if "depth" in f], RHO)
    freed()
    tb_ = time.time()
    got = dict(np.load(f"{w}/{o['room_of']}/room.npz")) if o["room_of"] else brush.room(out, pics, np.r_[RHO[:, :6], more])
    np.savez(out + "/room.npz", **got)
    print("room by brush:", len(pics), "pictures, through the mirror", len(set(through) - set(test)), len(got["means"]), "pieces, started from", len(RHO), "points and", len(more), "seen only in the glass", round(time.time() - tb_), "s", flush=True)
    G = {k: X(v) for k, v in got.items()}
    G["shf"] = X(np.zeros((len(got["means"]), 1, 3)))
    return G


FIXED = False
FILLING = False
def held_room():
    """The room of room.py, held to the measured depth; None where there is none"""
    if not o["held"] or not os.path.exists(w + "/room/room.npz"):
        return None
    G = {k: X(v) for k, v in np.load(w + "/room/room.npz").items()}
    G["shf"] = torch.zeros_like(G["sh"])
    print("the room of room.py:", len(G["means"]), "pieces", flush=True)
    return G


first = by_brush() if o["brush"] > 1 else held_room()
if first is not None:
    Ro_, nR = {k: v.requires_grad_(True) for k, v in first.items()}, len(first["means"])
    FIXED, o["finished"] = True, "brush" if o["brush"] > 1 else "held"  # only the person is fitted from here on, in front of it; the colours of room.py's still settle with this fit's light
else:
    Ro_, nR = group(RHO, o["room"], False)
Pe, nP = group(PER, o["person"], True)
unit_t = F.normalize
FL = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=dev))
mt_ = X(m)
SM = torch.eye(3, device=dev) - 2 * torch.outer(mt_, mt_)


def qof(M):  # w,x,y,z of a rotation, on the device, for the virtual camera
    return X(quat(M.detach().cpu().numpy()[None])[0])


def light(sh, g):
    return sh * (1 + g[:3]) + (g[3:] + g[:3] * 0.5) / C0


def state(k):
    j, i = k
    return {a: (v[j, i] if v.dim() == 3 else v[i]) for a, v in mv.items()}


lampX = X(lamps)


def lamplit(sh, answer, away, E):  # lamps held beside the lens: what each piece throws back, less with the square of its distance
    return sh + ((sh * C0 + 0.5) * ((answer @ E) * (0.09 / away.pow(2).sum(1, keepdim=True).clamp_min(0.02)))[:, None]) / C0


def placed(k, s, refl=False, who="both"):
    j, i = k
    qc = turn(s["dqc"], qcw[j, i])
    c = cw[j, i] + s["dcc"]
    Rq = mat(qc)
    L = []
    r = Ro_
    x = r["means"][:nR]
    op = r["logit_opac"][:nR]
    if refl:  # the same room, seen by the camera's mirror image; the pinhole picture comes out flipped
        c = SM @ c + 2 * dd * mt_
        Rq = FL @ Rq @ SM
        qc = qof(Rq)
        op = torch.where(x @ mt_ - dd < 0.12, torch.full_like(op, -20.0), op)
    if who != "person":
        L.append(
            (
                (x - c) @ Rq.T,
                mul(qc.expand(nR, 4), unit_t(r["quats"][:nR], dim=-1)),
                r["log_scales"][:nR],
                op,
                light(r["sh"][:nR] + (r["shf"][:nR] if cams[j] == "f" and o["two"] else 0), s["gr"]),
                torch.zeros(nR, device=dev),
            )
        )
    if (k in mine if refl else direct[k]) and who != "room":
        p = Pe
        a = nP
        x = p["means"][:a] + torch.einsum("nkc,k->nc", p["bas"][:a], s["coef"])
        f = torch.sigmoid(p["skin"][:a])[:, None]
        q1, q2 = turn(s["dqh"], base["qh"][i]), turn(s["dqt"], base["qt"][i])
        q2 = q2 * torch.sign((q1 * q2).sum() + 1e-9)
        y = (1 - f) * (x @ mat(q1).T + base["th"][i] + s["dth"]) + f * (x @ mat(q2).T + base["tt"][i] + s["dtt"])
        sh = p["sh"][:a] + (p["shf"][:a] if cams[j] == "f" else 0)
        qb = (1 - f) * q1 + f * q2
        op = p["logit_opac"][:a]
        if ph:
            h = HOLD[j] if refl else 1 - HOLD[j]
            of = p["hold"][:a]
            if h in ph:
                g = torch.sigmoid(p["grip"][:a])[:, None] * (of > 0)[:, None]
                q3 = turn(s["dqg"], base[f"qg{h}"][i])
                y = (1 - g) * y + g * (x @ mat(q3).T + base[f"tg{h}"][i] + s["dtg"])
                qb = (1 - g) * unit_t(qb, dim=-1) + g * q3 * torch.sign((qb.detach() * q3.detach()).sum(1, keepdim=True) + 1e-9)
            # an arm belongs to its hold, and the camera beside the hand never sees it directly
            op = torch.where((of == 0) | ((of == h + 1) & (refl | (p["grip"][:a] < 0))), op, torch.full_like(op, -20.0))
        L.append(
            (
                (y - c) @ Rq.T,
                mul(qc.expand(a, 4), mul(unit_t(qb, dim=-1), unit_t(p["quats"][:a], dim=-1))),
                p["log_scales"][:a],
                op,
                light(sh if refl or SHOWN is None else lamplit(sh, p["lamp"][:a], y - c, lampX[j, i]), s["gp"]),
                torch.ones(a, device=dev),
            )
        )
    x, q, sc, op, sh, wh = map(torch.cat, zip(*L))
    return x, q, sc.exp(), torch.sigmoid(op), sh, wh


eye = torch.eye(4)


def shoot(a, K, sc=1.0, sh=None, size=(W, H)):
    k = torch.tensor(K.copy(), dtype=torch.float32)
    k[:2] *= sc
    return raster(*a[:4], a[4] if sh is None else sh, k, eye, int(size[0] * sc), int(size[1] * sc), sh_degree=0, near=0.03, far=100.0)


def Kf(j):
    K = KK[j].copy()
    K[0, 2] = W - K[0, 2]
    return K


_w = torch.exp(-0.5 * ((torch.arange(11.0, device=dev) - 5) / 1.5) ** 2)
_w /= _w.sum()


def blur(x):
    x = F.conv2d(x, _w.view(1, 1, 1, 11).expand(3, 1, 1, 11), padding=(0, 5), groups=3)
    return F.conv2d(x, _w.view(1, 1, 11, 1).expand(3, 1, 11, 1), padding=(5, 0), groups=3)


def ssim(a, b):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    ma, mb = blur(a), blur(b)
    va, vb, c = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))[0].mean(0)


def gt_small(a, sc):
    a = a.to(dev)
    return a if sc == 1 else a[:: int(1 / sc), :: int(1 / sc)]


def gt(k, sc):
    a = img[k].to(dev).float() / 255
    p = msk[k].to(dev).float() / 255
    z = zone[k].to(dev)
    if sc != 1:
        a = F.interpolate(a.permute(2, 0, 1)[None], scale_factor=sc, mode="area")[0].permute(1, 2, 0)
        p = F.interpolate(p[None, None], scale_factor=sc, mode="area")[0, 0]
        q = int(1 / sc)
        z = z[::q, ::q]
    return a, p, z


bl = np.array([crisp[k[1], k[0]] for k in views])
fw = {}
for q, k in enumerate(views):
    if k in test:
        continue
    same = [bl[r] for r, l in enumerate(views) if l not in test and l[0] == k[0] and direct[l] == direct[k] and abs(l[1] - k[1]) <= 15]
    fw[k] = float(np.clip((bl[q] / (np.percentile(same, 80) + 1e-9)) ** 1.5, 0.1, 1))
lr = dict(means=1.6e-4, log_scales=5e-3, quats=1e-3, logit_opac=4e-2, sh=5e-3, skin=5e-3, lamp=5e-3, grip=0.0, hold=0.0, bas=3.2e-4 * f0, shf=2e-3)
SPAN = {0: 1.2, 1: f0 * 1.5}


def begin():
    return [
        torch.optim.Adam([dict(params=[v], lr=0.0 if FIXED and g == 0 and k != "shf" else lr[k] * (SPAN[g] if k == "means" else 1), name=k) for k, v in G.items()], eps=1e-15)
        for g, G in enumerate((Ro_, Pe))
    ]


class PerFrame:
    """Adam that moves only the frame just shown, each with its own history: elsewhere stale momentum would keep pushing."""

    def __init__(s):
        s.m = {k: torch.zeros_like(v) for k, v in mv.items()}
        s.v = {k: torch.zeros_like(v) for k, v in mv.items()}
        s.t = {k: torch.zeros(v.shape[:-1], device=dev) for k, v in mv.items()}

    @torch.no_grad()
    def step(s, j, i, scale):
        for k, p in mv.items():
            if p.grad is None:
                continue
            q = (j, i) if p.dim() == 3 else (i,)
            g = p.grad[q]
            if not bool(g.abs().sum() > 0):
                continue
            s.t[k][q] += 1
            t = s.t[k][q]
            s.m[k][q] = 0.8 * s.m[k][q] + 0.2 * g
            s.v[k][q] = 0.98 * s.v[k][q] + 0.02 * g * g
            p[q] -= rate[k] * scale * (s.m[k][q] / (1 - 0.8**t)) / ((s.v[k][q] / (1 - 0.98**t)).sqrt() + 1e-12)
        for p in mv.values():
            p.grad = None


@torch.no_grad()
def spacing():  # where little was filmed the pieces lie far apart, and may be as large as the gaps between them
    y = Ro_["means"][:nR].cpu().numpy()
    g = cKDTree(y).query(y, k=min(9, nR))[0][:, -1]
    L = torch.full((len(Ro_["means"]), 1), math.log(o["big"]), device=dev)
    L[:nR, 0] = torch.as_tensor(np.log(np.clip(g * 0.6, o["big"], o["lone"])), dtype=torch.float32, device=dev)
    return L


@torch.no_grad()
def follow():  # each piece moves with the part of the head it lies on, less the further off it is
    dn, at_ = where_.query(Pe["means"][:nP].cpu().numpy() / f0)
    Pe["bas"][:nP, :NM] = torch.as_tensor(MB[:, vid[at_]].transpose(1, 0, 2) * f0 * np.exp(-((dn / 0.15) ** 2))[:, None, None], dtype=torch.float32, device=dev)


opts = begin()
capR = None if FIXED else spacing()
om = PerFrame()
order = []


def support(G, cnt, which):  # how much each Gaussian adds to the pictures, summed over views
    tot = torch.zeros(cnt, device=dev)
    fr = torch.zeros(cnt, device=dev)
    fc = torch.zeros(cnt, 3, device=dev)
    for n_, k in enumerate(train):
        if n_ % 40 == 39:
            freed()
        if which == 0 and not direct[k] and (SURE < o["mirrored"] or len(cams) < 2):
            continue  # of the glass only the person was kept: a room seen through them there is no proof of one
        for refl in ((False, True) if (not direct[k] and mir) else (False,)):
            z = zone[k].to(dev)[::2, ::2]
            free = (
                torch.ones_like(z, dtype=torch.float32)
                if which == 1 or not direct[k]
                else 1 - F.max_pool2d((msk[k].to(dev)[::2, ::2] > 12).float()[None, None], 25, 1, 12)[0, 0]
            )  # hair at the outline must not vouch for the room behind it
            with torch.no_grad():
                a = [t.detach() for t in placed(k, {q: v.detach() for q, v in state(k).items()}, refl)]
            sh = torch.zeros_like(a[4]).requires_grad_(True)
            r = shoot(a, Kf(k[0]) if refl else KK[k[0]], 0.5, sh=sh)[0]
            r = r.flip(1) if refl else r
            (r[..., 0] * (z == (2 if refl else 1)) * free).sum().backward()
            g = sh.grad[:, 0, 0] / C0
            sel = a[5] == which
            if sel.any():
                g = g[sel]
                tot += g
                fr += g > (0.001 if which else 0.02)
                s_ = state(k)
                j, i = k
                Rq = mat(turn(s_["dqc"], qcw[j, i])).detach()
                v_ = -F.normalize(a[0][sel], dim=1)  # from each towards the camera that saw it
                Rq = FL @ Rq @ SM if refl else Rq
                v_ = v_ @ Rq  # in the room
                if which == 1:
                    v_ = v_ @ mat(turn(s_["dqh"], base["qh"][i])).detach()  # and turning with the head
                fc += g[:, None] * v_
    for k in sorted(set(through) - set(test)) if which == 0 else ():  # the side from which the mirror showed it
        s_ = {q: v.detach() for q, v in state(k).items()}
        with torch.no_grad():
            a = [t.detach() for t in placed(k, s_, refl=True, who="room")]
        sh = torch.zeros_like(a[4]).requires_grad_(True)
        (shoot(a, Kf(k[0]), 0.5, sh=sh)[0][..., 0] * X(through[k][0].astype(np.float32))[::2, ::2]).sum().backward()
        fc += (sh.grad[:, 0, 0] / C0)[:, None] * (-F.normalize(a[0], dim=1) @ (FL @ mat(turn(s_["dqc"], qcw[k])) @ SM))
    return tot, fr, F.normalize(fc, dim=1)


def rims():  # pieces whose colour comes only from the see-through rim would keep the ceiling in the hair: they take it from the solid ones beside them
    a_ = torch.zeros(nP, 2, device=dev)
    for k in vd[::2]:
        if k in test:
            continue
        m2 = F.interpolate(msk[k].to(dev).float()[None, None] / 255, scale_factor=0.5, mode="area")[0, 0]
        core = -F.max_pool2d(-(m2 > 0.97).float()[None, None], 7, 1, 3)[0, 0]
        edge = (1 - core) * (m2 > 0.02)
        with torch.no_grad():
            a = [t.detach() for t in placed(k, {q: v.detach() for q, v in state(k).items()}, False)]
        sh = torch.zeros_like(a[4]).requires_grad_(True)
        r = shoot(a, KK[k[0]], 0.5, sh=sh)[0]
        (r[..., 0] * core + r[..., 1] * edge).sum().backward()
        a_ += sh.grad[a[5] == 1][:, 0, :2] / C0
    with torch.no_grad():
        only = ((a_[:, 1] > 4 * a_[:, 0]) | (a_.sum(1) < 0.5)) & (Pe["means"][:nP, 1] < -0.25 * f0) & (torch.sigmoid(Pe["skin"][:nP]) < 0.5)
        solid_ = (a_[:, 0] > a_[:, 1]) & (torch.sigmoid(Pe["logit_opac"][:nP]) > 0.2)
        hair = (Pe["means"][:nP, 1] < -0.25 * f0) & (torch.sigmoid(Pe["skin"][:nP]) < 0.5)
        rgb = (Pe["sh"][:nP, 0] * C0 + 0.5).cpu().numpy()
        x = Pe["means"][:nP].cpu().numpy()
        sv = np.flatnonzero(solid_.cpu().numpy())
        q = np.flatnonzero(hair.cpu().numpy())
        of = only.cpu().numpy()[q]
        if len(sv) < 50 or not len(q):
            return None
        _, nb = cKDTree(x[sv]).query(x[q], k=8)
        want = np.median(rgb[sv][nb], 1)
        own_ = rgb[q]
        g = (of & ((own_.mean(1) > want.mean(1) + 0.08) | (np.ptp(own_, 1) > np.ptp(want, 1) + 0.2))) | (np.ptp(own_, 1) > np.ptp(want, 1) + 0.3)
        q, want = q[g], want[g]  # lighter or more coloured than what they lie on
        if not len(q):
            return None
        return torch.as_tensor(q, device=dev), torch.as_tensor(want, dtype=torch.float32, device=dev)


@torch.no_grad()
def stray():  # room pieces that hang in front of the surface measured behind them, or alone in the air
    x = Ro_["means"][:nR]
    his = torch.from_numpy(led.query(x.cpu().numpy(), distance_upper_bound=0.1)[0] < 0.1).to(dev)
    bad = torch.zeros(nR, device=dev)
    ok = torch.zeros(nR, device=dev)
    for k in train:
        j, i = k
        s = state(k)
        d = dep[k].to(dev) if dep[k] is not None else None
        z = zone[k].to(dev)[::2, ::2]
        pm = F.max_pool2d((msk[k].to(dev)[::2, ::2] > 12).float()[None, None], 15, 1, 7)[0, 0]
        for refl in ((False, True) if (z == 2).any() and not direct[k] else (False,)):
            Rq = mat(turn(s["dqc"], qcw[j, i]))
            c = cw[j, i] + s["dcc"]
            K = KK[j]
            if refl:
                c = SM @ c + 2 * dd * mt_
                Rq = FL @ Rq @ SM
                K = Kf(j)
            y = (x - c) @ Rq.T
            u = y[:, 0] / y[:, 2] * K[0, 0] + K[0, 2]
            v = y[:, 1] / y[:, 2] * K[1, 1] + K[1, 2]
            u = (W - u if refl else u) / 2
            v = v / 2
            inn = (y[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < W // 2 - 1) & (v < H // 2 - 1)
            a, b = u.clamp(0, W // 2 - 1).long(), v.clamp(0, H // 2 - 1).long()
            inn &= (z[b, a] == (2 if refl else 1)) & (pm[b, a] < 0.5)
            inn &= (x @ mt_ - dd > 0.12) if refl else torch.ones_like(inn)
            if d is None:
                ok += 0.5 * inn
                continue
            q = y[:, 2] / d[b, a].clamp_min(0.05)
            inn &= d[b, a] > 0.08
            bad += inn & (q < 0.72) & (~his if cams[j] != lead and len(cams) > 1 else True)
            ok += inn & (q > 0.8) & (q < 1.3)  # either camera may vouch for a piece, only the one that saw the place well may condemn it
    y = x.cpu().numpy()
    tr_ = cKDTree(y)
    lone = torch.from_numpy(tr_.query(y, k=min(13, len(y)))[0][:, -1] > 0.10).to(dev)  # fewer than twelve others within a hand's breadth
    print("    stray rules: in front %.3f unconfirmed %.3f alone %.3f" % tuple(float(q.float().mean()) for q in (bad > 1.5 * ok + 1, ok < 2, lone)))
    return (bad > 1.5 * ok + 1) | (ok < 2) | lone, bad > 4 * ok + 4  # the second: where the frames that measured it all but agree it cannot be


@torch.no_grad()
@torch.no_grad()
def vouched():  # pieces that at least two measured depths confirm; a trainer also spreads faint ones over what nobody filmed
    x = Ro_["means"][:nR]
    ok = torch.zeros(nR, device=dev)
    for k in train:
        if not direct[k]:
            continue
        j, i = k
        y = (x - cw[j, i] - mv["dcc"][j, i]) @ mat(turn(mv["dqc"][j, i], qcw[j, i])).T
        K = KK[j]
        u = (y[:, 0] / y[:, 2] * K[0, 0] + K[0, 2]) / 2
        v = (y[:, 1] / y[:, 2] * K[1, 1] + K[1, 2]) / 2
        inn = (y[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < W // 2 - 1) & (v < H // 2 - 1)
        a, b = u.clamp(0, W // 2 - 1).long(), v.clamp(0, H // 2 - 1).long()
        inn &= (zone[k].to(dev)[::2, ::2][b, a] == 1) & (msk[k].to(dev)[::2, ::2][b, a] < 12)
        if dep[k] is None:
            ok += 0 if FILLING else 0.5 * inn
            continue
        d = dep[k].to(dev)[b, a]
        inn &= d > 0.08
        q = y[:, 2] / d.clamp_min(0.05)
        ok += inn & (q > 0.8) & (q < 1.3)
    if FILLING:
        for k in set(through) - set(test):
            j, i = k
            y = (x - (SM @ (cw[j, i] + mv["dcc"][j, i]) + 2 * dd * mt_)) @ (FL @ mat(turn(mv["dqc"][j, i], qcw[j, i])) @ SM).T
            K = Kf(j)
            u = (y[:, 0] / y[:, 2] * K[0, 0] + K[0, 2]) / 2
            v = (y[:, 1] / y[:, 2] * K[1, 1] + K[1, 2]) / 2
            inn = (y[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < W // 2 - 1) & (v < H // 2 - 1) & (x @ mt_ - dd > 0.12)
            d = X(through[k][1])[v.clamp(0, H // 2 - 1).long(), u.clamp(0, W // 2 - 1).long()]
            q = y[:, 2] / d.clamp_min(0.05)
            ok += inn & (d > 0.08) & (q > 0.8) & (q < 1.3)
    return ok >= 2


def between(far=0.85, x=None):  # nothing of the room can hang between a camera and the person it filmed: it would have hidden them
    x = Ro_["means"][:nR] if x is None else x
    hit = torch.zeros(nR, device=dev)
    for k in vd:
        if k not in pd or k in test or STAND[k[1]]:
            continue
        j, i = k
        s = state(k)
        y = (x - cw[j, i] - s["dcc"]) @ mat(turn(s["dqc"], qcw[j, i])).T
        K = KK[j]
        u = (y[:, 0] / y[:, 2] * K[0, 0] + K[0, 2]) / 2
        v = (y[:, 1] / y[:, 2] * K[1, 1] + K[1, 2]) / 2
        inn = (y[:, 2] > 0.02) & (u >= 0) & (v >= 0) & (u < W // 2 - 1) & (v < H // 2 - 1)
        a, b = u.clamp(0, W // 2 - 1).long(), v.clamp(0, H // 2 - 1).long()
        hit += inn & (msk[k].to(dev)[::2, ::2][b, a] > 245) & (y[:, 2] < far * pd[k].to(dev)[b, a])
    clear = torch.zeros(nR, device=dev)
    for k in vm:  # nor between it and the glass it looks into, nor between the glass and the person seen there
        if k not in mine or k in test:
            continue
        j, i = k
        s = state(k)
        z = zone[k].to(dev)[::2, ::2] == 2
        Rq, c = mat(turn(s["dqc"], qcw[j, i])), cw[j, i] + s["dcc"]
        for refl in (False, True):
            y = ((x - 2 * (x @ mt_ - dd)[:, None] * mt_ if refl else x) - c) @ Rq.T
            K = KK[j]
            u = (y[:, 0] / y[:, 2] * K[0, 0] + K[0, 2]) / 2
            v = (y[:, 1] / y[:, 2] * K[1, 1] + K[1, 2]) / 2
            inn = (y[:, 2] > 0.02) & (u >= 0) & (v >= 0) & (u < W // 2 - 1) & (v < H // 2 - 1)
            a, b = u.clamp(0, W // 2 - 1).long(), v.clamp(0, H // 2 - 1).long()
            if not refl:
                clear += inn & z[b, a] & (x @ mt_ - dd > 0.10)
            else:  # nearer to the mirror than the head by a good deal, and on the way to it
                head_ = (base["th"][i] + s["dth"]) @ mt_ - dd
                clear += inn & z[b, a] & (msk[k].to(dev)[::2, ::2][b, a] > 245) & (x @ mt_ - dd > 0.10) & (x @ mt_ - dd < 0.7 * head_)
    return (hit >= 2) | (clear >= 4)


def poking(long=0.05):  # long pieces of which an end hangs there, wherever their middle is
    e, k = Ro_["log_scales"][:nR].detach().exp().max(1)
    at = torch.nonzero(e > long)[:, 0]
    axis = torch.stack([mat(q)[:, a] for q, a in zip(Ro_["quats"][at].detach().cpu(), k[at].cpu())]).to(dev) * e[at, None] if len(at) else torch.zeros(0, 3, device=dev)
    out = torch.zeros(nR, dtype=torch.bool, device=dev)
    for q in (-1.5, -0.75, 0.75, 1.5):
        x = Ro_["means"][:nR].detach().clone()
        x[at] += q * axis
        out |= between(x=x)
    return out & (e > long)


def holes(base_, keep):  # removed pieces that were the only thing covering something filmed: nothing stands behind them, so they stay
    G = Ro_
    own = G["logit_opac"]
    need = torch.zeros(nR, device=dev)
    off = torch.full((nR,), -20.0, device=dev)
    for k in train:
        if not direct[k] and (SURE < o["mirrored"] or len(cams) < 2):
            continue  # of the glass only the person was kept: a room seen through them there is no proof of one
        for refl in ((False, True) if (not direct[k] and mir) else (False,)):
            z = zone[k].to(dev)[::2, ::2]
            K = Kf(k[0]) if refl else KK[k[0]]
            q = (z == (2 if refl else 1)).float()
            if q.mean() < 0.004:
                continue
            al = []
            with torch.no_grad():
                for m_ in (keep, base_):
                    Ro_["logit_opac"] = torch.where(m_, own[:nR].detach(), off)
                    a = [t.detach() for t in placed(k, {u: v.detach() for u, v in state(k).items()}, refl)]
                    r_ = shoot(a, K, 0.5)[1]
                    al.append(r_.flip(1) if refl else r_)
            if direct[k]:  # hair at the outline vouches for no room behind it, nor does a picture kept for the person alone
                q = q * (1 - F.max_pool2d((msk[k].to(dev)[::2, ::2] > 12).float()[None, None], 25, 1, 12)[0, 0])
            gone = ((al[1] > 0.5) & (al[0] < 0.6 * al[1])).float() * q
            if gone.sum() < 20:
                continue
            sh = torch.zeros_like(a[4]).requires_grad_(True)
            r = shoot(a, K, 0.5, sh=sh)[0]
            r = r.flip(1) if refl else r
            (r[..., 0] * gone).sum().backward()
            need += (sh.grad[:nR, 0, 0] / C0 > 0.5).float()
    Ro_["logit_opac"] = own
    return base_ & ~keep & (need > 0)


def unlike(r, al, im, z):
    """Where a room drawn as r, as opaque as al, leaves a picture empty or is clearly not as bright as was filmed"""
    al = al.reshape(z.shape)
    full = (al > 0.5).float() * z
    d = (r.mean(-1) / al.clamp_min(0.5) - im) * full
    d = d - d[full > 0].median() if (full > 0).sum() > 500 else d * 0  # a picture's exposure is known to a few hundredths alone
    return ((al < 0.5) | (gaussian(d).abs() > 0.05 * gaussian(full).clamp_min(0.3)) & (full > 0)).float()


def gaussian(v, r=12):  # v (h, w) blurred over some 12 pixels
    x = torch.arange(-2 * r, 2 * r + 1, device=v.device).float()
    g = torch.exp(-0.5 * (x / r) ** 2)
    g = g / g.sum()
    return F.conv2d(F.conv2d(v[None, None], g[None, None, None], padding=(0, 2 * r)), g[None, None, :, None], padding=(2 * r, 0))[0, 0]


def fill():  # what was filmed but is empty in the room made here, from brush's room; nothing else of it
    global Ro_, nR, FILLING
    G = by_brush()
    if G is None:
        return
    own, n_ = Ro_, nR
    x = own["means"][:n_].detach().cpu().numpy()
    thin = X(np.clip((0.20 - cKDTree(x).query(x, k=min(17, n_))[0][:, -1]) / 0.07, 0, 1))  # as export.py will show it
    seen_ = {k: v[:n_].detach().clone() for k, v in own.items()}
    seen_["logit_opac"] = torch.logit((torch.sigmoid(seen_["logit_opac"]) * thin).clamp(1e-6, 1 - 1e-6))
    m_ = len(G["means"])
    gap, all_, lum_ = (torch.zeros(m_, device=dev) for _ in range(3))
    bright = lambda im, k: X((im / 255.0 / gain0[k]).mean(-1).astype(np.float32))[::2, ::2]
    for k in train:
        if not direct[k]:
            continue
        s_ = {q: v.detach() for q, v in state(k).items()}
        z = (zone[k].to(dev)[::2, ::2] == 1).float() * (1 - F.max_pool2d((msk[k].to(dev)[::2, ::2] > 12).float()[None, None], 21, 1, 10)[0, 0])
        with torch.no_grad():
            Ro_, nR = seen_, n_
            al = shoot(placed(k, s_, who="room"), KK[k[0]], 0.5)[1]
            Ro_, nR = G, m_
            a = placed(k, s_, who="room")
        sh = torch.zeros_like(a[4]).requires_grad_(True)
        r = shoot(a, KK[k[0]], 0.5, sh=sh)[0]
        empty = z * (al.reshape(z.shape) < 0.5).float()
        (r[..., 0] * empty + r[..., 1] * z + r[..., 2] * z * bright(img[k].numpy(), k)).sum().backward()
        gap += sh.grad[:, 0, 0] / C0
        all_ += sh.grad[:, 0, 1] / C0
        lum_ += sh.grad[:, 0, 2] / C0
    plain = gap.clone(), all_.clone()
    for k in sorted(set(through) - set(test)):
        s_ = {q: v.detach() for q, v in state(k).items()}
        z = X(through[k][0].astype(np.float32))[::2, ::2]
        with torch.no_grad():
            Ro_, nR = seen_, n_
            r, al = shoot(placed(k, s_, refl=True, who="room"), Kf(k[0]), 0.5)[:2]
            bare = unlike(r, al, X((through[k][2] / 255.0).mean(-1).astype(np.float32))[::2, ::2], z)  # the room was not made from these
            Ro_, nR = G, m_
            a = placed(k, s_, refl=True, who="room")
        sh = torch.zeros_like(a[4]).requires_grad_(True)
        r = shoot(a, Kf(k[0]), 0.5, sh=sh)[0]
        (r[..., 0] * z * bare + r[..., 1] * z + r[..., 2] * z * bright(through[k][2], k)).sum().backward()
        gap += sh.grad[:, 0, 0] / C0
        all_ += sh.grad[:, 0, 1] / C0
        lum_ += sh.grad[:, 0, 2] / C0
    Ro_, nR = G, m_
    print("pieces in gaps: seen directly %d, with the mirror %d" % (int(((plain[0] > 1) & (plain[0] > 0.5 * plain[1])).sum()), int(((gap > 1) & (gap > 0.5 * all_)).sum())))
    FILLING = True
    take = vouched() & ~between(1.15) & (gap > 1) & (gap > 0.5 * all_)
    take &= ~((plain[1] > 1) & (plain[0] <= 0.5 * plain[1]))  # where a direct picture has the room already, the mirror has no say
    needle = take & poking()
    print("reaching into where the person or the phone was %d" % int(needle.sum()))
    take &= ~needle
    FILLING = False
    hue = tint(G["sh"].reshape(m_, -1, 3)[:, 0].detach().cpu().numpy() * C0 + 0.5)
    odd = X(((hue < HUES[0] - 0.12) | (hue > HUES[1] + 0.12)).any(1).astype(np.float32)) > 0  # at the edge of all pictures a trainer invents colours
    print("of a colour nowhere in the room as filmed %d" % int((take & odd).sum()), "tints", HUES.round(2).tolist())
    take &= ~odd
    wide = G["log_scales"].detach().exp().sort(1).values[:, 1] > 0.08  # one that wide is no detail: it is as bright as what was filmed there, or made up
    wrong = wide & ((G["sh"].reshape(m_, -1, 3)[:, 0].detach().mean(1) * C0 + 0.5 - lum_ / all_.clamp_min(1e-6)).abs() > 0.2)
    print("wide ones %d, of another brightness than was filmed there %d" % (int((take & wide).sum()), int((take & wrong).sum())))
    take &= ~wrong
    Ro_, nR = own, n_
    print("gaps in the room filled by %d of %d pieces" % (int(take.sum()), m_))
    Ro_ = {k: torch.cat([v[:n_].detach(), G[k][take]]).requires_grad_(True) for k, v in own.items()}
    Ro_["fill"] = torch.cat([torch.zeros(n_, device=dev), torch.ones(int(take.sum()), device=dev)])
    nR = n_ + int(take.sum())


def prune(p):
    global Ro_, Pe, nR, nP, opts
    for which, (G, cnt) in enumerate(((Ro_, nR), (Pe, nP))):
        if FIXED and which == 0:
            continue
        t, f, _ = support(G, cnt, which)
        op = torch.sigmoid(G["logit_opac"][:cnt].detach())
        e = G["log_scales"][:cnt].detach().exp().max(1).values
        keep = (
            (op > (0.02 if p < 0.8 or which else o["op"]))
            & (t > (0.004 if which else 3 * o["ts"]))
            & (f >= (1 if which else 3))
            & (e < (3 * o["lone"] if which == 0 else 3 * o["pbig"]))
        )
        if which == 0 and o["near"]:
            some = op > 0.02
            st_, no_ = stray()
            keep = keep & ~st_
            back = holes(some, keep) & ~no_
            print("  stray %.3f, put back %.3f" % (float(st_.float().mean()), float(back.float().mean())))
            keep = (keep | back) & ~between()
        cap = (o["room"], o["person"])[which] if p < 0.8 else int(keep.sum())
        G2 = {}
        for k, v in G.items():  # room is kept for new ones until the last prune
            q = v[:cnt][keep].detach()
            pad = torch.zeros((max(0, cap - len(q)), *q.shape[1:]), device=dev)
            pad = pad - 9.0 if k == "logit_opac" else pad + torch.tensor([1.0, 0, 0, 0], device=dev) if k == "quats" else pad
            G2[k] = torch.cat([q, pad]).requires_grad_(True)

        if which == 0:
            print("  room kept %.2f" % float(keep.float().mean()), int(keep.sum()))
            Ro_ = G2
            nR = int(keep.sum())
        else:
            print("  person kept %.2f" % float(keep.float().mean()), int(keep.sum()))
            Pe = G2
            nP = int(keep.sum())
    opts = begin()


if FIXED:
    with torch.no_grad():
        sure_, his_ = vouched(), between(1.15)
        print("room pieces confirmed %.3f, where the person was %.3f" % (float(sure_.float().mean()), float(his_.float().mean())))
    back = holes(~his_, sure_ & ~his_)  # what alone covers something filmed stays, confirmed or not: depth is poor on bare walls
    print("put back %.3f" % float(back.float().mean()))
    with torch.no_grad():
        keep = (sure_ & ~his_) | back
        Ro_ = {k: v[:nR][keep].detach().clone().requires_grad_(True) for k, v in Ro_.items()}
        nR = int(keep.sum())
    opts = begin()
    train_ = [k for k in train if direct[k] or k in mine]  # a picture without the person has nothing left to teach
else:
    train_ = train
lit0 = mv["gr"].detach().clone()
lite = {q: [None] * nc for q in ("gr", "gp")}
inc = [torch.tensor([i for i in range(n) if (j, i) in img], device=dev) for j in range(nc)]
tl = time.time()
steps = o["steps"] or int(np.clip(18 * len(train), 5000, 8500))
if o["again"]:  # an earlier fit taken up where it ended
    import pickle

    was = pickle.load(open(f"{w}/{o['again']}/fit.pkl", "rb"))
    Ro_, Pe = ({k: v.to(dev).requires_grad_(True) for k, v in was[q].items()} for q in "RP")
    nR, nP = len(Ro_["means"]), len(Pe["means"])
    base = {k: v.to(dev) for k, v in was["base"].items()}
    with torch.no_grad():
        for k, v in was["mv"].items():
            mv[k].copy_(v.to(dev))
    steps = 0
for it in range(1, steps + 1):
    p = it / steps
    if it in (int(0.5 * steps), int(0.85 * steps)):
        prune(p)
        capR = None if FIXED else spacing()
    if it % 500 == 0 and not FIXED:
        capR = spacing()
    if not order:
        order = list(np.random.permutation(len(train_)))
    k = train_[int(order.pop())]
    j, i = k
    sc = 0.5 if p < 0.35 else 1.0
    for g, O in enumerate(opts):
        for G in O.param_groups:
            if o.get("finished") == "held" and not g and G["name"] in ("sh", "shf"):
                G["lr"] = 5e-4 * 0.02**p  # faster, those of pieces that hardly show wander off, and leave stains where another comes to lie on top
            if G["name"] == "means" and (g or not FIXED):
                G["lr"] = 1.6e-4 * SPAN[g] * (0.01**p)
    s = state(k)
    y, pm, z = gt(k, sc)
    modes = [False] + ([True] if (z == 2).any() else []) if not direct[k] else [False]
    loss = 0
    for refl in modes:
        a = placed(k, s, refl)
        K = Kf(j) if refl else KK[j]
        rgb, al, _ = shoot(a, K, sc)
        rgb, al = (rgb.flip(1), al.flip(1)) if refl else (rgb, al)
        zm = (z == (2 if refl else 1)).float()
        share = zm.mean()
        if share < 0.004:
            continue
        e = (rgb - y).abs().mean(-1)
        ww = zm
        if not direct[k]:  # something may hang before the glass or the wall: the worst tenth does not count
            q = torch.quantile(e[zm > 0][::7].detach(), 0.9)
            ww = zm * (e.detach() <= q).float()
        ww = ww if k not in theirs else ww * (1 - (1 - o["ff"]) * (gt_small(theirs[k], sc) * (pm <= 0.5)))
        loss = loss + fw[k] * (0.8 * (e * ww).mean() + 0.2 * ((1 - ssim(rgb, y)) * ww).mean()) + 0.02 * ((1 - al) * zm).mean()
        if it % 2 == 0:
            nearr = (1 / a[0][:, 2:3].clamp_min(0.08)).clamp(0, 8.0) / 4
            r2 = shoot(a, K, 0.5, sh=((torch.cat([a[5][:, None], nearr, nearr**2], 1) - 0.5) / C0)[:, None])[0]
            r2 = r2.flip(1) if refl else r2
            h2 = r2.shape[:2]
            m2 = F.interpolate(pm[None, None], size=h2, mode="area")[0, 0]
            z2 = (F.interpolate(z[None, None].float(), size=h2, mode="nearest")[0, 0] == (2 if refl else 1)).float()
            loss = loss + (o["wm"] * ((r2[..., 0] - m2).abs() * z2).mean() if direct[k] or k in mine else 0)
            inside = ((m2 < 0.05) | (m2 > 0.95)).float() * z2
            loss = loss + o["thin"] * ((r2[..., 2] - r2[..., 1] ** 2).clamp(1e-6, 0.02).sqrt() * inside).mean()
            if dep[k] is not None:
                d = dep[k].to(dev)
                ok = (d > 0.08).float() * z2 * (m2 < 0.05).float()
                tg = (1 / d.clamp_min(0.08)).clamp(0, 8) / 4
                er = r2[..., 1] - tg
                rel = er / tg.clamp_min(0.02)
                loss = loss + o["wd"] * (1 - 0.6 * p) * 0.12 * ((rel.abs().clamp(max=0.5) + 0.15 * (rel.abs() - 0.5).clamp(0, 6)) * ok).mean()
                gx = ((er[:, 4:] - er[:, :-4]) / tg[:, 4:].clamp_min(0.02)).abs().clamp(max=0.3) * ok[:, 4:] * ok[:, :-4]
                gy = ((er[4:] - er[:-4]) / tg[4:].clamp_min(0.02)).abs().clamp(max=0.3) * ok[4:] * ok[:-4]
                loss = loss + o["wn"] * (gx.mean() + gy.mean())
            if k in pd and (refl or direct[k]):
                d = pd[k].to(dev)
                loss = (
                    loss
                    + o["wp"] * (1 - 0.5 * p) * ((r2[..., 1] - (1 / d.clamp_min(0.08)).clamp(0, 8) / 4).abs() * (m2 > 0.95) * (d > 0) * (pw[k].to(dev) if k in pw else 0.5)).mean()
                )
            if k in pn and p > 0.1:  # a plane's inverse depth is linear over the picture, so its slope is the surface's direction
                nt = pn[k].to(dev)
                w_ = r2[..., 1] * 4
                gu = (w_[1:-1, 2:] - w_[1:-1, :-2]) / 2 * KK[j][0, 0] / 2
                gv = (w_[2:, 1:-1] - w_[:-2, 1:-1]) / 2 * KK[j][1, 1] / 2
                ra = torch.as_tensor(rays[j][::2, ::2][1:-1, 1:-1], dtype=torch.float32, device=dev)
                nr = torch.stack([gu, gv, w_[1:-1, 1:-1] - ra[..., 0] * gu - ra[..., 1] * gv], -1)
                nr = F.normalize(nr, dim=-1)
                t_ = nt[1:-1, 1:-1]
                on2 = (t_.abs().sum(-1) > 0).float() * (m2[1:-1, 1:-1] > 0.97).float() * pw[k].to(dev)[1:-1, 1:-1]
                loss = loss + o["nn"] * ((1 + (nr * t_).sum(-1)) * on2).sum() / on2.numel()
    if not torch.is_tensor(loss):
        continue
    for g, (G, cnt) in enumerate(((Ro_, nR), (Pe, nP))):
        if FIXED and g == 0:
            continue
        e = G["log_scales"][:cnt].exp()
        srt = e.sort(1).values
        cap = o["big"] if g == 0 else o["pbig"]
        rgb_ = G["sh"][:cnt, 0] * C0 + 0.5
        loss = loss + 0.2 * (F.relu(-rgb_) + F.relu(rgb_ - 1.1)).mean() + (0.01 * (rgb_.max(1).values - rgb_.min(1).values).mean() if g == 0 else 0)
        loss = (
            loss
            + 0.01 * torch.sigmoid(G["logit_opac"][:cnt]).mean()
            + 0.01 * (e / SPAN[g]).mean()
            + 0.004 * F.relu(srt[:, 2] / srt[:, 1].clamp_min(1e-5) - (o["ratio"] if g == 0 else o["pratio"])).mean() * (1 if g == 0 else 4)
        )
    for q in ("gr", "gp"):
        lite[q][j] = mv[q][j][inc[j]]  # the average light is the room's own colour; single frames are free
    if it % 2 and (direct[k] or k in mine):  # nothing measures how far a piece reaches along the line of sight, so it may not reach far
        a = placed(k, s, not direct[k])
        dr = F.normalize(a[0], dim=1)
        q = F.normalize(a[1], dim=1)
        qv = q[:, 1:]
        t_ = 2 * torch.cross(-qv, dr, dim=1)
        lo_ = dr + q[:, :1] * t_ + torch.cross(-qv, t_, dim=1)
        ext = ((lo_ * a[2]) ** 2).sum(1).clamp_min(1e-14).sqrt()
        flat = ext / a[2].sort(1).values[:, 1].detach().clamp_min(1e-5)
        wh = a[5]
        loss = loss + o["wr"] * (0.002 * (F.relu(flat - 1.5) * ((1 - wh) if direct[k] else wh * (a[3] > 0.01))).mean())
    if direct[k]:  # what the shapes add may not imitate the head or the body moving as a whole
        ba = Pe["bas"][:nP]
        dm = torch.einsum("nkc,k->nc", ba, s["coef"])
        df = torch.einsum("nkc,k->nc", ba[:, NM:], s["coef"][NM:])
        xm = Pe["means"][:nP].detach()
        hd = (Pe["skin"][:nP].detach() < 0).float()
        wo = torch.sigmoid(Pe["logit_opac"][:nP]).detach()
        loss = loss + o["ws"] * ((df / 0.006).pow(2).sum(1) * wo).sum() / wo.sum()
        for pt in (hd, 1 - hd):
            u_ = (pt * wo)[:, None]
            tw = u_.sum().clamp_min(1)
            xc_ = xm - (xm * u_).sum(0) / tw
            rr = (xc_.pow(2) * u_).sum() / tw
            loss = loss + o["wa"] * (((dm * u_).sum(0) / tw / 0.001).pow(2).sum() + ((torch.cross(xc_, dm, dim=1) * u_).sum(0) / tw / rr.sqrt() / 0.001).pow(2).sum())
    for h, (top_, known, Rr, tr, Cr, Pr) in HAND_AT.items():
        of = Pe["hold"][:nP].detach().round() == h
        if of.any():
            v_ = (Pe["means"][:nP][of] @ Rr.T + tr - Cr) @ Pr
            g_ = (v_[:, :2] - X(MR.screen[:2])) / 0.006 + 40
            c_ = g_.detach().floor().long().clamp(0, 79)
            off_ = (v_[:, 2] - top_[c_[:, 1], c_[:, 0]]).abs()
            loss = loss + 0.05 * (F.relu(off_ - 0.005) / 0.01).clamp(max=4).mean() + 0.02 * (torch.sigmoid(Pe["logit_opac"][:nP][of]) * (~known[c_[:, 1], c_[:, 0]]).float()).mean()
    b, c = max(0, i - 1), min(n - 1, i + 1)
    loss = loss + 1e-6 * o["calm"] * sum(
        ((mv[q][c] - 2 * mv[q][i] + mv[q][b]) / dict(dqh=6e-4, dth=1e-4, dqt=8e-4, dtt=1.2e-4, dqg=8e-4, dtg=1.2e-4, coef=1.5e-2)[q]).pow(2).mean()
        for q in ("dqh", "dth", "dqt", "dtt", "dqg", "dtg", "coef")
    )
    loss = (
        loss
        + 3 * (Pe["bas"][:nP, NM:] / f0).pow(2).mean()
        + 0.02 * Pe["shf"][:nP].pow(2).mean()
        + (0.002 * Pe["lamp"][:nP].pow(2).mean() + 0.2 * F.relu(-Pe["lamp"][:nP]).mean() if SHOWN else 0)
        + 0.02 * Ro_["shf"][:nR].pow(2).mean()
        + o["wl"]
        * (
            0.001 * (s["gr"] - lit0[j, i]).pow(2).mean()
            + 0.0005 * (s["gp"] - lit0[j, i]).pow(2).mean()
            + 0.3 * (lite["gr"][j] - lit0[j][inc[j]]).mean(0).pow(2).mean()
            + 0.02 * (s["gr"][:3] - lit0[j, i, :3]).pow(2).mean() * (0 if direct[k] else 1)
        )
        + 1e-3 * ((s["dcc"] / 0.01).pow(2).mean() + (s["dqc"] / 0.01).pow(2).mean())
    )
    loss.backward()
    if NM:
        Pe["bas"].grad[:, :NM] = 0  # these are the head model's to give, not the fit's to bend
    om.step(j, i, 1 - 0.85 * p)
    rests = not direct[k] and (SURE < o["mirrored"] or len(cams) < 2)  # a picture that shows only the person in the glass says nothing of the room
    for g, O in enumerate(opts):
        if g or not rests:
            O.step()
        O.zero_grad(set_to_none=True)
    with torch.no_grad():
        if not FIXED:
            torch.minimum(Ro_["log_scales"], capR, out=Ro_["log_scales"])
        Pe["log_scales"].clamp_(max=math.log(o["pbig"]))
        if HAND_AT:
            Pe["log_scales"][Pe["hold"] > 0.5] = Pe["log_scales"][Pe["hold"] > 0.5].clamp(max=math.log(0.0045))
    if p < 0.8:
        for g, (G, cnt) in enumerate(((Ro_, nR), (Pe, nP))):
            if g or not (FIXED or rests):
                mcmc.add_noise(G, 1.6e-4 * SPAN[g] * (0.01**p), weight=2e3, active=cnt)
        if it % 100 == 0:
            v = []
            for G, O, cnt, cap in ((Ro_, opts[0], nR, o["room"]), (Pe, opts[1], nP, o["person"])):
                if FIXED and G is Ro_:
                    v.append(nR)
                    continue
                mcmc.relocate(G, opt=O, active=cnt)
                v.append(mcmc.grow(G, min(cap, int(cnt * 1.06) + 1), cnt, opt=O))
            nR, nP = v
            if NM:
                follow()
    if it % 250 == 0 and dev == "mps":
        torch.mps.empty_cache()  # buffers of every size the scene has had pile up otherwise
    if it % 1000 == 0:
        print(it, "loss %.4f" % float(loss), nR, nP, "%.0f s" % (time.time() - tl), flush=True)
opts = om = None  # their moments are as large as the scene twice over
freed()
with torch.no_grad():
    gone = between()
    Ro_["logit_opac"][:nR][gone] = -12.0
    print("pieces in front of the person %.4f" % float(gone.float().mean()))
if o["brush"] == 1:
    own_ = Ro_, nR
    try:
        fill()
    except RuntimeError as e:  # the scene stands without it
        Ro_, nR = own_
        FILLING = False
        print("gaps in the room stay:", e)
pale = rims()  # pieces of hair that carry the ceiling's colour: left as they are here, dealt with on export
sec = time.time() - tl
face = [support(G, c, q)[2].cpu() for q, (G, c) in enumerate(((Ro_, nR), (Pe, nP)))]
import pickle

pickle.dump(
    dict(
        train=[(int(a), int(b), bool(direct[a, b])) for a, b in train],
        mine=[(int(a), int(b)) for a, b in train if (a, b) in mine and bool((zone[a, b] == 2).any())],
        R={k: v[:nR].detach().cpu() for k, v in Ro_.items()},
        P={k: v[:nP].detach().cpu() for k, v in Pe.items()},
        mv={k: v.detach().cpu() for k, v in mv.items()},
        base={k: v.cpu() for k, v in base.items()},
        qcw=qcw.cpu(),
        cw=cw.cpu(),
        KK=KK,
        f0=f0,
        m=m,
        dd=dd,
        cams=cams,
        down=P["down"],
        opt=o,
        face=face,
        pale=None if pale is None else [a.cpu() for a in pale],
    ),
    open(out + "/fit.pkl", "wb"),
)
# ---- how well the frames it was fitted to come back, and how far poses had to move
with torch.no_grad():
    tr = {}
    for k in [k for k in train if direct[k]][::5]:
        y, pm, z = gt(k, 1.0)
        r = shoot(placed(k, state(k)), KK[k[0]])[0].clamp(0, 1)
        e = ((r - y) ** 2).mean(-1)
        q = (z == 1).float() * (pm <= 0.5)
        tr.setdefault(cams[k[0]], []).append(-10 * math.log10(float((e * q).sum() / q.sum().clamp_min(1)) + 1e-9))
        q = (z == 1).float() * (pm > 0.5)
        tr.setdefault("person " + cams[k[0]], []).append(-10 * math.log10(float((e * q).sum() / q.sum().clamp_min(1)) + 1e-9))
    print(
        "KEPT train room",
        {c: round(float(np.mean(v)), 2) for c, v in tr.items()},
        "poses moved mm",
        {c: np.round(1000 * np.percentile(np.linalg.norm(mv["dcc"][j].cpu().numpy(), axis=1), [50, 90]), 1).tolist() for j, c in enumerate(cams)},
        "deg",
        {c: np.round(np.degrees(np.percentile(np.linalg.norm(mv["dqc"][j].cpu().numpy(), axis=1), [50, 90])), 2).tolist() for j, c in enumerate(cams)},
    )
# ---- kept-out frames: pose and light found, then compared
psnr = lambda e, q: -10 * math.log10(max(1e-9, float((e * q).sum() / q.sum().clamp_min(1))))
rows = {}
sheet = []
each = []
unscored = []
for k in sorted(test, key=lambda k: (k[1], k[0])):
    j, i = k
    L = [t for t in train if t[0] == j and direct[t] == direct[k]]
    if not L:  # nothing like it was learned from: there is no light to begin with
        unscored.append(f"{cams[j]}{i:04d}")
        continue
    a_ = max((t for t in L if t[1] < i), default=L[0], key=lambda t: t[1])
    b_ = min((t for t in L if t[1] > i), default=L[-1], key=lambda t: t[1])
    u = (i - a_[1]) / max(1, b_[1] - a_[1])
    sa, sb = state(a_), state(b_)
    s = {q: (sa[q] * (1 - u) + sb[q] * u).detach().clone().requires_grad_(q != "coef") for q in sa}
    O = torch.optim.Adam([dict(params=[v], lr=0.5 * rate[q]) for q, v in s.items() if q != "coef"])
    y, pm, z = gt(k, 0.5)
    modes = [q for q in (False, True) if (z == (2 if q else 1)).float().mean() > 0.004] if not direct[k] else [False]
    if not modes:
        continue
    freed()
    for _ in range(120):
        e = 0
        for refl in modes:
            r = shoot(placed(k, s, refl), Kf(j) if refl else KK[j], 0.5)[0]
            r = r.flip(1) if refl else r
            q = (z == (2 if refl else 1)).float()
            d_ = (r - y).abs().mean(-1)
            d_ = d_ * (d_.detach() <= torch.quantile(d_[q > 0][::5].detach(), 0.9)).float() if not direct[k] else d_
            e = e + (d_ * q).mean()
        e.backward()
        O.step()
        O.zero_grad()
    with torch.no_grad():
        y, pm, z = gt(k, 1.0)
        show = torch.zeros_like(y)
        mine_ = {}
        for refl in modes:
            r = shoot(placed(k, s, refl), Kf(j) if refl else KK[j])[0].clamp(0, 1)
            r = r.flip(1) if refl else r
            q = (z == (2 if refl else 1)).float()
            show += r * q[..., None]
            e = ((r - y) ** 2).mean(-1)
            sm = ssim(r, y)
            c = cams[j]
            for nm, qq in ((("person " + c, q * (pm > 0.5)), ("room " + c, q * (pm <= 0.5))) if direct[k] else (("reflected person " + c, q * (pm > 0.5)), ("in the glass " + c, q * (pm <= 0.5))) if refl else (("mirror wall " + c, q),)):
                if qq.sum() > 2000:
                    mine_[nm] = psnr(e, qq), float((sm * qq).sum() / qq.sum())
        for nm, v in mine_.items():
            rows.setdefault(nm, []).append(v)
        if direct[k]:
            each.append((c, round(float((T["t"] if c == "f" else T["tb"])[i]), 1), *(round(mine_[q + c][0], 1) if q + c in mine_ else 0 for q in ("person ", "room "))))
        sheet.append((k, np.vstack([cv2.resize(t.cpu().numpy() * 255, (216, 384), interpolation=cv2.INTER_AREA) for t in (y, show)])))
for G in (Ro_, Pe, mv):
    for v in G.values():
        v.grad = None
res = {k: [round(float(q), 3) for q in np.mean(v, 0)] + [len(v)] for k, v in rows.items()}
print("KEPT OUT", name, " | ".join(f"{k} {v[0]:.2f} {v[1]:.3f} ({v[2]})" for k, v in sorted(res.items())), "| fit %.0f s" % sec, flush=True)
print("KEPT each (person, room)", each)
if unscored:
    print("not scored, as no picture of their kind may teach:", *unscored)
json.dump(res, open(out + "/score.json", "w"))
json.dump(each, open(out + "/each.json", "w"))
q = sheet[:: max(1, len(sheet) // 12)][:12]
cv2.imwrite(out + "/heldout.jpg", np.hstack([a for _, a in q])[:, :, ::-1])
