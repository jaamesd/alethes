"""The fit of net.py as the files the viewer reads.

.venv-scene: netexport.py FOLDER      writes scene.json, scene.bin and, with a mirror, wall.jpg and wallmask.png to FOLDER/net
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
import json

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial.transform import Slerp

from scene.frame import outlined
from scene.rim import ends
from scene.split import heads, kept_out


def path(w, f0):
    """Where phone and head were, 30 times a second: the solve's places, turned between them by the motion sensor."""
    P, Z, T, S = (np.load(f"{w}/{q}.npz") for q in ("poses", "marks", "times", "side"))
    H = np.load(heads(w))
    cams = [str(c) for c in P["cams"]]
    ti, n = T["t"], len(T["t"])
    rd = lambda v, k=5: np.round(v, k).tolist()
    count = {c: int(sum(S[c + "_direct"][i] for (j, i) in map(tuple, H["keys"]) if cams[j] == c)) for c in cams}
    main = max(cams, key=lambda c: count[c])
    jm = cams.index(main)
    t = np.arange(ti[0], ti[-1] + 1e-6, 1 / 30.0)
    G = Slerp(Z["imu"][:, 0], Ro.from_matrix(Z["imu_R"]))
    ax = Ro.from_matrix(np.diag([-1.0, -1, 1]) if main == "f" else np.diag([1.0, -1, -1]))
    g = lambda x: G(np.clip(x, Z["imu"][0, 0], Z["imu"][-1, 0])) * ax
    fix = Ro.from_matrix(P["R"][jm]) * g(ti).inv()
    mean = fix.mean()
    d = (mean.inv() * fix).as_rotvec()
    d = np.stack([np.interp(t, ti, np.convolve(np.pad(d[:, k], 2, "edge"), np.ones(5) / 5, "valid")) for k in range(3)], 1)
    Rw = mean * Ro.from_rotvec(d) * g(t)
    wxyz = lambda R: (lambda a: (lambda b: b * np.where(np.cumprod(np.r_[1, np.sign((b[1:] * b[:-1]).sum(1))])[:, None] < 0, -1, 1))(a[:, [3, 0, 1, 2]]))(R.as_quat())
    cc, qc = PchipInterpolator(ti, P["C"][jm])(t), wxyz(Rw.inv())
    I = H["I"]
    lin = lambda at, v: np.stack([np.interp(t, at, v[:, k]) for k in range(v.shape[1])], 1)
    qh = wxyz(Slerp(ti[I], Ro.from_matrix(H["R"]))(np.clip(t, ti[I[0]], ti[I[-1]])))
    th = lin(ti[I], H["C"])

    def tethered(seen):  # whether the phone's place is held by the pictures: near a fix, or between two not far apart
        a = np.flatnonzero(np.atleast_2d(seen).sum(0) >= 12)
        ok = np.zeros(n, bool)
        if len(a) == 0:
            return ok
        for x, y in zip(a[:-1], a[1:]):
            ok[x : y + 1] = ti[y] - ti[x] <= 2.5
        return ok | (np.abs(ti[:, None] - ti[a][None]).min(1) <= 0.4)

    held = tethered(P["seen"] + (P["on_wall"] if "on_wall" in P.files and P["on_wall"].size else 0))
    stand = P["stand"] if "stand" in P.files else np.zeros(n, bool)
    kn, kp = np.interp(t, ti, held.astype(float)), np.interp(t, ti, (held | stand).astype(float))
    J = np.flatnonzero(kp > 0.5)
    near = J[np.abs(np.arange(len(t))[:, None] - J[None]).argmin(1)]
    cc, qc = cc[near], qc[near]  # past the last fix it stays where it was
    # the person is there where either camera shows them, directly or in the glass
    V = np.load(w + "/views/views.npz", allow_pickle=True)
    seen = np.zeros(n)
    seen[V["i"][V["has"] & ~kept_out(V["i"])]] = 1
    seen[[i for i in outlined(w, cams, n) if not kept_out(i)]] = 1
    seen = np.convolve(np.pad(seen, 1, "edge"), [1, 1, 1], "valid") >= 2
    J = np.flatnonzero(seen)
    for x, y in zip(J[:-1], J[1:]):  # nobody vanishes while the phone is turned over; they go from the last sighting to the next
        if 0 < ti[y] - ti[x] <= 1.5:
            seen[x : y + 1] = 1
    ps = np.clip(np.convolve(np.pad(np.interp(t, ti, seen.astype(float)), 3, "edge"), np.ones(7) / 7, "valid"), 0, 1)
    K = [Z[c + "_k"].copy() for c in cams]
    for j in range(len(cams)):
        K[j][0, 0] *= P["focal"][j]
        K[j][1, 1] *= P["focal"][j]
    lens = lambda j: [K[j][0, 0], K[j][1, 1], K[j][0, 2], K[j][1, 2]]
    nm = dict(f="front", b="back")
    direct = {c: S[c + "_direct"].astype(bool) | (S[c + "_apart"].astype(bool) if c + "_apart" in S.files else False) for c in cams}
    told = T["zoomed"] if "zoomed" in T.files else np.ones((2, n))
    zoomed = P["zoomed"] if "zoomed" in P.files else np.ones(len(cams))
    zoom = {nm[c]: (1 + (float(zoomed[j]) - 1) * np.interp(t, ti, (~direct[c]).astype(float))) * np.interp(t, ti, told["fb".index(c)]) for j, c in enumerate(cams)}
    s = dict(camera=nm[main], size=[720, 1280], lens=lens(jm), t=rd(t, 4), shown=True, facing=True, limit=0.6, down=rd(P["down"]), unit_m=round(f0, 4), person_seen=rd(ps * (kp > 0.5), 3), phone_known=rd(kn, 3),
             cameras=[dict(name=nm[c], size=[720, 1280], lens=lens(j)) for j, c in enumerate(cams)], qc=rd(qc), cc=rd(cc / f0), qh=rd(qh), th=rd(th / f0), qt=rd(qh), tt=rd(th / f0), joint=True)
    zoom = {k: rd(v, 4) for k, v in zoom.items() if np.abs(v - 1).max() > 1e-4}
    if zoom:
        s["zoom"] = zoom
    if os.path.exists(w + "/shown.json"):
        with open(w + "/shown.json") as f:
            s["phone"] = json.load(f)
    if len(P["mirror"]):
        s["mirror"] = dict(normal=rd(P["mirror"][:3]), d=round(float(P["mirror"][3]) / f0, 4), **ends(w, f0))
    # the middle of the screen as the main camera has it: found from the codes in the glass, a few mm from the usual
    if "f" in cams and len(P["codes"]) and P["codes"][0] >= 40 and P["codes"][1] < 4:
        jf, ok = cams.index("f"), np.flatnonzero(P["seen"].sum(0) >= 12)
        at = P["C"][jf][ok] + np.einsum("nij,j->ni", P["R"][jf][ok], P["screen"]) - P["C"][jm][ok]
        middle = np.median(np.einsum("nji,nj->ni", P["R"][jm][ok], at), 0)
        if main != "f" or np.abs(middle - [0.0061, 0.061, 0.0]).max() < 0.008:
            s["middle"] = rd(middle / f0)
    return s


w = sys.argv[1]; src, duo, out = w + "/views", w + "/net", w + "/net"; o = dict(a.split("=") for a in sys.argv[2:]); C0 = 0.28209479177387814
q = torch.load(duo + "/duo.pt", map_location="cpu", weights_only=False);  V = dict(np.load(src + "/views.npz", allow_pickle=True)); f0 = float(np.load(heads(w))["width"])
s = path(w, f0)
P = {k: v.numpy() for k, v in q["P"].items()}; R = {k: v.numpy() for k, v in q["R"].items()} if "room" not in o else dict(np.load(o["room"]))
alpha = lambda G: 1 / (1 + np.exp(-G["logit_opac"])); jm = [i for i, c in enumerate(V["cams"]) if dict(f="front", b="back")[str(c)] == s["camera"]][0]
# the light on room and person: how each picture had it, from the leading camera where it filmed directly, else from the other
t = np.array(s["t"]); T_ = V["t"]; L = {}
for k in ("lr", "lp"):
    a = q[k].numpy(); ok = ~V["mirror"] & ~kept_out(V["i"]); same = {}  # a picture kept out never had its light found
    for j in range(len(V["cams"])):
        r = np.flatnonzero(ok & (V["cam"] == j)); same[j] = np.median(a[r], 0) if len(r) else np.zeros(a.shape[1])
    ref = same[q["main"]] if len(np.flatnonzero(ok & (V["cam"] == q["main"]))) else same[jm]; r = np.flatnonzero(ok); gm_ = float(np.median(P["glow"])) if "glow" in P and k == "lp" else 0.; all_ = lambda v: 1 + v[:3] + (gm_ * v[6:9] if gm_ else 0); x = np.array([all_(a[i]) / np.maximum(all_(same[int(V["cam"][i])]), .05) - 1 for i in r]); ti = T_[V["i"][r]]; p = np.argsort(ti)
    L[k] = (ref, np.stack([np.interp(t, ti[p], x[p, c]) for c in range(3)], 1))
even = (1 + L["lr"][1]).mean(1, keepdims=True); lp = (1 + L["lp"][1]) / even; m = lp.mean(1, keepdims=True); lp = lp / m * np.clip(m / np.median(m), .75, 1.3)
def tone(G, k): A = q["cam"].numpy()[q["main"]]; c = (G["sh"].reshape(-1, 3) * C0 + .5) @ A[:, :3].T + A[:, 3]; ref = L[k][0]; g = G["glow"][:, None] * ref[6:9] if "glow" in G and len(ref) > 6 else 0; return c * (1 + ref[:3] + g) + ref[3:6]
def octa(v):
    v = v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-9); a, b = v[:, 0], v[:, 1]; low = v[:, 2] < 0
    return (128 + 127 * np.stack([np.where(low, (1 - abs(b)) * np.where(a >= 0, 1, -1), a), np.where(low, (1 - abs(a)) * np.where(b >= 0, 1, -1), b)], 1)).round().clip(1, 255).astype(np.uint8)
def alone(x, a, link, least, wide=None):  # pieces apart from the main body of them; a piece reaches as far as it is large
    J = np.flatnonzero(a > .1); r_ = np.zeros(len(x)) if wide is None else 1.5 * wide; e = cKDTree(x[J]).query_pairs(link + 2 * r_.max(), output_type="ndarray"); e = e[np.linalg.norm(x[J[e[:, 0]]] - x[J[e[:, 1]]], axis=1) < link + r_[J[e]].sum(1)]; _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(J), len(J))), directed=False); n = np.bincount(lab)[lab]
    big = J[n >= least * len(J)]; far, k = cKDTree(x[big]).query(x); return far > link + r_ + r_[big][k]
def pack(G, col, face, spare=0):
    x = G["means"] / f0; ls = G["log_scales"] - np.log(f0); lo, hi = x.min(0), x.max(0); r = np.zeros(len(x), [("x", "<u2", 3), ("s", "u1", 3), ("o", "u1"), ("q", "i1", 4), ("c", "u1", 3), ("k", "u1"), ("_", "u1", 2)])
    r["x"] = ((x - lo) / (hi - lo) * 65535).round(); r["s"] = ((ls + 12) / 16 * 255).clip(0, 255).round(); r["o"] = (alpha(G) * 255).round(); r["q"] = (G["quats"] / np.linalg.norm(G["quats"], axis=1, keepdims=True) * 127).round(); r["c"] = ((col + .25) / 1.5 * 255).clip(0, 255).round(); r["_"] = face; r["k"] = spare
    return dict(count=len(r), size=r.itemsize, low=lo.tolist(), high=hi.tolist()), r.tobytes()
# which side each piece was filmed from
Cs, Rs, Ks = V["C"], V["R"], V["K"]
def faces(x_at, use):
    acc = 0
    for i in use:
        x = x_at(i); y = (x - Cs[i]) @ Rs[i].T; u = y[:, :2] / np.maximum(y[:, 2:], .02) * [Ks[i][0, 0], Ks[i][1, 1]] + Ks[i][:2, 2]; on = (y[:, 2] > .05) & (u > 0).all(1) & (u < [720, 1280]).all(1); d = Cs[i] - x; acc = acc + d / np.linalg.norm(d, axis=1, keepdims=True) * on[:, None]
    return acc
from scipy.spatial.transform import Rotation as Ro
hold = q["hold"].numpy(); node, rad = q["node"].numpy(), np.exp(q["rad"].numpy()); nq = q["nq"].numpy(); nq = nq / np.linalg.norm(nq, axis=2, keepdims=True); nx = q["nx"].numpy()
def bent(i, d=None, J=slice(None)):
    k = hold[J]; c = node[k]; e = P["means"][J][:, None] - c; g = np.exp(-(e ** 2).sum(-1) / (2 * rad[k] ** 2)) + 1e-6; g /= g.sum(1, keepdims=True); M = Ro.from_quat(nq[i][:, [1, 2, 3, 0]]).as_matrix()
    if d is not None: return (np.einsum("nkij,ni->nkj", M[k], d) * g[..., None]).sum(1)  # a direction back to rest
    return ((np.einsum("nkij,nkj->nki", M[k], e) + nx[i][k]) * g[..., None]).sum(1)
def off_the_phone(off=.003, far=50, rounds=4):
    """Brings pieces of a finger that is seen over the phone, and yet lie within it or beyond, out to `off` above it, and back those that it hides.
    far: of the instants at which they are over the phone, in percent, how many it is to hold for"""
    if not os.path.exists(src + "/body.npz"): return
    from bodyfit import HALF, MIDDLE, SKIN, THICK
    from skin import Body
    N, Z = np.load(src + "/body.npz", allow_pickle=True), np.load(w + "/poses.npz")
    if "grip_low" not in N.files: return
    B_ = Body(src + "/body.npz"); names = [str(a) for a in B_.names]; own = B_.share(B_.tree, P["means"])[0].argmax(1); way = np.asarray(q["hold_of"]); known = Z["seen"].max(0) >= 12
    a_ = 1 / (1 + np.exp(-P["logit_opac"][:, None] - P["seg"])); mid = np.array(MIDDLE.get(str(Z["cams"][0]), (0., 0.))); before = P["means"].copy(); ways = []
    for h, side in enumerate(N["grip_side"]):
        I = np.flatnonzero((way == h) & known); I = I[:: max(1, len(I) // 24)]
        if not side or len(I) < 5: continue
        lo_, hi_ = np.full(len(own), -9.), np.full(len(own), 9.)
        for k, b in enumerate(N["grip_part"]):
            if f"{b}.{side}" in names and str(b) != "wrist": on = own == names.index(f"{b}.{side}"); lo_[on], hi_[on] = N["grip_low"][h, k], N["grip_high"][h, k]
        lo_, hi_ = np.where(lo_ > 0, lo_ - SKIN + off, -9.), np.where(hi_ < 0, hi_ + SKIN - off, 9.)  # told to lie on it; how far off a finger may be is no reason to move it
        J = np.flatnonzero(((lo_ > -1) | (hi_ < 1)) & (a_[:, min(h, a_.shape[1] - 1)] >= .5 * a_.max(1)))
        if len(J): ways.append((I, J, lo_[J], hi_[J]))
    def asked(first=None):  # how far each piece has to go and which way in the person at rest, in the way of holding that asks most of it; never back from its first way
        need, to = np.zeros(len(own)), np.zeros((len(own), 3))
        for I, J, lo_, hi_ in ways:
            x = np.array([(bent(i, J=J) - Z["C"][0][i]) @ Z["R"][0][i] for i in I]); over = (np.abs(x[..., :2] - mid) < np.array(HALF) + .004).all(2); ok = over.sum(0) >= max(2, .1 * len(I)); J, lo_, hi_ = J[ok], lo_[ok], hi_[ok]
            if not len(J): continue
            least, most = np.nanpercentile(np.where(over[:, ok], x[:, ok, 2], np.nan), [100 - far, far], 0); up = np.maximum(lo_ - least, 0) - np.maximum(most - hi_, 0)
            unit_ = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            out = np.sign(up)[:, None] * unit_(sum(unit_(bent(i, np.broadcast_to(Z["R"][0][i][:, 2], (len(J), 3)), J)) * on[:, None] for i, on in zip(I, over[:, ok])))
            ok = np.abs(up) > np.maximum(need[J], 2e-4)
            if first is not None: ok &= (out * first[J]).sum(1) >= 0
            need[J[ok]], to[J[ok]] = np.abs(up[ok]), out[ok]
        return need, to
    first = np.zeros((len(own), 3))
    for _ in range(rounds):  # a piece that was moved goes with the nodes nearest to it now, on the page too
        need, to = asked(first); J = np.flatnonzero(need)
        if not len(J): break
        first[J] = np.where(first[J].any(1, keepdims=True), first[J], to[J]); P["means"][J] += to[J] * need[J, None].clip(0, .05); hold[J] = cKDTree(node).query(P["means"][J], hold.shape[1])[1]
    far_ = np.linalg.norm(P["means"] - before, axis=1); J = far_ > 0; need = asked()[0]
    print("pieces of fingers brought to the phone's surface", int(J.sum()), "mostly by mm", round(1000 * float(np.median(far_[J])), 1) if J.any() else 0, "still off", int((need > 0).sum()), "by at most", round(1000 * float(need.max()), 1))
off_the_phone(.001, 90) if q.get("whole") else off_the_phone()  # a learned hand has its form already: only what would stand in the phone gives way
use = np.arange(0, len(Cs), 6); fp = 0
for i in use:
    x = bent(int(V["i"][i])); y = (x - Cs[i]) @ Rs[i].T; u = y[:, :2] / np.maximum(y[:, 2:], .02) * [Ks[i][0, 0], Ks[i][1, 1]] + Ks[i][:2, 2]; on = (y[:, 2] > .05) & (u > 0).all(1) & (u < [720, 1280]).all(1); d = Cs[i] - x; fp = fp + bent(int(V["i"][i]), d / np.linalg.norm(d, axis=1, keepdims=True)) * on[:, None]
fr = faces(lambda i: R["means"], [i for i in range(len(Cs)) if V["seen"][i] >= 12][::3])
a_ = 1 / (1 + np.exp(-P["logit_opac"][:, None] - P["seg"])); group = np.arange(a_.shape[1])
while a_.shape[1] > 4:  # the file has room for four ways of holding: the two that show most nearly the same pieces become one
    x_, y_ = min(((i, j) for j in range(a_.shape[1]) for i in range(j)), key=lambda k: np.abs(a_[:, k[0]] - a_[:, k[1]]).sum()); a_[:, x_] = np.maximum(a_[:, x_], a_[:, y_]); a_ = np.delete(a_, y_, 1); group = np.where(group == y_, x_, group - (group > y_))
top = a_.max(1); P["logit_opac"] = np.log(top / (1 - top).clip(1e-6)); part = (a_ / top[:, None] * 3).round().astype(int)[:, :4]; P["part"] = (part << (2 * np.arange(part.shape[1]))).sum(1)
def on_skin(x):  # a hand whose arm was hidden hangs apart from the rest and is no stray: it lies where the skeleton has a hand
    if not os.path.exists(src + "/body.npz"): return np.zeros(len(x), bool)
    from skin import Body
    return Body(src + "/body.npz").tree.query(x)[0] < .02
keep = (alpha(P) > .02) & (bool(q.get("whole")) | (np.linalg.norm(fp, axis=1) > 0)) & (on_skin(P["means"]) | ~alone(P["means"], alpha(P), .02, .02, np.exp(P["log_scales"]).max(1))); P = {k: v[keep] for k, v in P.items()}; fp = fp[keep]; hold = hold[keep]
def confirmed(x, wide):  # how often a place of the room is where a picture's depth has something, and how often it hangs in front of it
    on, front = np.zeros(len(x)), np.zeros(len(x))
    for i in np.flatnonzero(~V["apart"] & (V["seen"] >= 12) & ~kept_out(V["i"])):
        at = f"{src}/depth/{V['name'][i]}.npy"
        if not os.path.exists(at): continue
        D = np.load(at).astype(np.float32); p = cv2.imread(f"{src}/person/{V['name'][i]}.png", 0)[::2, ::2]; D[cv2.dilate(p, np.ones((9, 9), np.uint8)) > 60] = 0
        y = (x - Cs[i]) @ Rs[i].T; z = np.maximum(y[:, 2], .02); u, v = ((Ks[i][0, 0] * y[:, 0] / z + Ks[i][0, 2]) / 2).astype(int), ((Ks[i][1, 1] * y[:, 1] / z + Ks[i][1, 2]) / 2).astype(int); ok = (y[:, 2] > .05) & (u >= 0) & (v >= 0) & (u < 360) & (v < 640); d = np.zeros(len(x)); d[ok] = D[v[ok], u[ok]]; ok &= d > .05; slack = .12 * d + 2 * wide
        on += ok & (np.abs(y[:, 2] - d) < slack); front += ok & (y[:, 2] < .7 * d - 2 * wide)
    return on, front
o_ = alpha(R); on, front = confirmed(R["means"], np.exp(R["log_scales"]).max(1)); real = (front < 2) | (front <= on); print("room pieces confirmed by two depths or more %.2f; left out as they hang far in front of what is there %.2f" % ((on >= 2).mean(), (~real).mean())); o_ = o_ * real; far = cKDTree(R["means"]).query(R["means"], k=17)[0][:, -1]; kr = (o_ * np.clip((.25 - far) / .08, 0, 1) > .02) & (np.linalg.norm(fr, axis=1) > 0) & ~alone(R["means"], o_, .15, .03); R = {k: v[kr] for k, v in R.items()}; fr = fr[kr]
skin_, face_ = tone(P, "lp"), None
if os.path.exists(src + "/skin.npz") and not q.get("whole") and float(o.get("hue", 1)):  # below the neck the hue is what the well-lit pictures had about there; how bright stays as fitted
    from lay import HEAD
    from skin import Body
    B_ = Body(src + "/body.npz"); K_ = np.load(src + "/skin.npz"); on_ = B_.share(B_.tree, P["means"])[0][:, [a.startswith(HEAD) for a in B_.names]].sum(1) < .5; A_ = q["cam"].numpy(); lit_ = lambda c: c @ A_[q["main"]][:, :3].T + A_[q["main"]][:, 3]
    c_, g_ = 0, 0
    for j in range(len(V["cams"])):
        a, g = K_["tone"][:, j, :3], K_["tone"][:, j, 3:]; c_ = c_ + lit_((a / np.maximum(g, 1e-9) - A_[j][:, 3]) @ np.linalg.inv(A_[j][:, :3]).T).clip(.002, 1) * g; g_ = g_ + g
    neck_ = B_.share(B_.tree, K_["x"].astype(float))[0][:, [a.startswith("neck") for a in B_.names]].sum(1) > .5; J = np.flatnonzero((~K_["head"] | neck_) & (g_[:, 0] > 0))
    if on_.sum() > 200 and len(J) > 400:
        d_, k_ = cKDTree(K_["x"][J]).query(P["means"][on_], 200, workers=-1); own_ = c_[J] / g_[J]; own_ = own_ / own_.mean(1, keepdims=True).clip(.002); fit_ = skin_[on_].clip(.002); fit_ = fit_ / fit_.mean(1, keepdims=True)
        # what is near and of a like colour: skin beside a collar or a sleeve does not take the cloth's
        like = np.exp(-.5 * (d_ / float(o.get("reach", .012))) ** 2 - .5 * ((own_[k_] - fit_[:, None]) ** 2).sum(-1) / float(o.get("like", .2)) ** 2) + 1e-6; m_ = (c_[J][k_] * like[..., None]).sum(1); hue = m_ / np.maximum(m_.mean(1, keepdims=True), 1e-9); hue = hue.clip(.3, 2.2)
        # a hand is the colour of its owner's face, and is often filmed in the screen's light alone
        F_ = np.flatnonzero(K_["head"] & (g_[:, 0] > np.percentile(g_[K_["head"], 0], 50))) if K_["head"].any() else []
        hand_ = np.zeros(len(hue), bool)
        if len(F_) > 200:
            f_ = c_[F_] / g_[F_]; f_ = np.median(f_[f_.mean(1) > np.percentile(f_.mean(1), 60)], 0); face_ = f_; hand_ = B_.share(B_.tree, P["means"][on_])[0][:, [a.startswith(("finger", "metacarpal", "wrist")) for a in B_.names]].sum(1) > .5; hue[hand_] = .2 * hue[hand_] + .8 * f_ / f_.mean()
        # a place that most of its pictures had well lit was fitted in good light, and needs none of this; but the screen, too, lights a hand well
        lit = (g_[:, 0] / K_["times"].clip(1))[J]; lit = (lit[k_] * like).sum(1) / like.sum(1); was, doubt = skin_[on_].copy(), 1 - np.clip((lit - .04) / .06, 0, 1)[:, None] * float(o.get("trust", 1)); doubt[hand_] = 1; print("below the neck fitted in good light %.2f" % (doubt < .5).mean())
        b_ = skin_[on_].mean(1, keepdims=True).clip(.02); skin_[on_] = np.where(m_.sum(1, keepdims=True) > 0, b_ * hue, skin_[on_])
        # a piece much darker than what the well-lit pictures had at that place is one that was only filmed in the dark
        ref = m_.mean(1) / (g_[J][k_][..., 0] * like).sum(1).clip(1e-9); b_ = skin_[on_].mean(1); skin_[on_] *= np.where(m_.sum(1) > 0, np.maximum(1, float(o.get("floor", 0.75)) * ref / b_.clip(.02)), 1)[:, None]; skin_[on_] = was + (skin_[on_] - was) * doubt
def bare_arms(face, usual=.75, most=2.2):
    """How much brighter each node's pieces are to be drawn from where no camera stood: an arm held out is often filmed in its own shade alone, in the
    glass, and beside a chest filmed in full light its skin looks like dirt on the shirt. The cameras' own views keep it as filmed"""
    sh, b = B_.share(B_.tree, P["means"])[0], skin_.mean(1).clip(.02); bare = np.linalg.norm(skin_ / b[:, None] - face / face.mean(), axis=1) < .25
    a, up = alpha(P), np.ones(len(b))
    for side in (".L", ".R"):
        for part in (("lowerarm",), ("wrist", "finger", "metacarpal")):
            on = bare & (a > .3) & (sh[:, [q.startswith(part) and q.endswith(side) for q in B_.names]].sum(1) > .5)
            if on.sum() > 40: up[on] = np.clip(usual * face.mean() / np.median(b[on]), 1, most); print("bare skin", part[0] + side, int(on.sum()), "as bright as the face %.2f, from the side by %.2f" % (np.median(b[on]) / face.mean(), up[on][0]))
    whole = np.bincount(hold[:, 0], a, len(node)); return np.where(whole > 0, np.bincount(hold[:, 0], a * up, len(node)) / whole.clip(1e-9), 1)
if "shown" in P and not q.get("whole") and float(o.get("unseen", 1)):  # a piece under the skin, or behind a limb, has whatever colour it fell to: it takes that of the seen ones next to it
    size_ = np.sort(np.exp(P["log_scales"]), 1)[:, 1:].prod(1) * 1e6; see = P["shown"] / (np.maximum(size_, .3) * alpha(P)); J = np.flatnonzero(see > .1); least = float(o.get("least", .08))  # pixels a picture for each square millimetre: about a third where a piece is in full view
    if len(J) >= 1000:
        d_, k_ = cKDTree(P["means"][J]).query(P["means"], 24, workers=-1); near = np.exp(-.5 * (d_ / np.maximum(.004, d_[:, 5:6])) ** 2) * np.sqrt(P["shown"][J][k_]) + 1e-9
        own = np.clip(2 * see / least - 1, 0, 1)[:, None]; skin_ = own * skin_ + (1 - own) * (skin_[J][k_] * near[..., None]).sum(1) / near.sum(1, keepdims=True); print("coloured by their neighbours, as hardly seen %.2f" % (own < .5).mean(), "of the solid ones %.2f" % (own[alpha(P) > .5] < .5).mean())
        if face_ is not None:  # a few seen pieces in deep shade would make a dark spot of a whole palm: it is as light as the seen part of its hand, and so are large pieces; shadow between fingers is made of small ones
            for side in (".L", ".R"):
                on = B_.share(B_.tree, P["means"])[0][:, [a.startswith(("finger", "metacarpal", "wrist")) and a.endswith(side) for a in B_.names]].sum(1) > .5; plain = on & (own[:, 0] > .5) & (alpha(P) > .3)
                if plain.sum() > 40: b_ = skin_[on].mean(1).clip(.02); up = np.maximum(1, np.median(skin_[plain].mean(1)) / b_); skin_[on] *= 1 + (up[:, None] - 1) * np.maximum(1 - own[on], (size_[on, None] > 90) * .6); print("hand" + side, "hardly seen and too dark %.2f" % ((up > 1.1) & (own[on, 0] < .5)).mean())
fill = np.ones(len(node)) if face_ is None else bare_arms(face_)
pr, br = pack(R, tone(R, "lr"), octa(fr)); pp, bp = pack(P, skin_, octa(fp) * (not q.get("whole")), P["part"])
A = nx / f0; lo, hi = A.min((0, 1)), A.max((0, 1)); sg = np.sign((nq[1:] * nq[:-1]).sum(-1)); sg = np.concatenate([np.ones((1, nq.shape[1])), np.cumprod(np.where(sg == 0, 1, sg), 0)]); nq = nq * sg[..., None]
net = np.concatenate([(nq * 32767).round(), ((A - lo) / (hi - lo) * 65534 - 32767).round()], -1).astype("<i2").tobytes()
pad = b"\0" * ((len(br) + len(bp)) % 2)
for k in ("arm", "coef"): s.pop(k, None)
if os.path.exists(out + "/glass.json"):
    g_ = json.load(open(out + "/glass.json")); s["wall"] = {k: (np.array(v) / f0).round(5).tolist() for k, v in g_.items()}; s["joint"] = True; s.pop("glass", None)
sc = json.load(open(duo + "/score.json")); worst = lambda who: min([v[0] for k, v in sc.items() if k.startswith(who) and v[2] >= 3] or [v[0] for k, v in sc.items() if k.startswith(who)] or [0])
every = lambda who: float(np.average([v[0] for k, v in sc.items() if k.startswith(who)] or [0], weights=[v[2] for k, v in sc.items() if k.startswith(who)] or [1]))
s.update(whole=bool(q.get("whole")), held_out_db={k: round(every(k), 3) for k in ("person", "room") if any(a.startswith(k) for a in sc)}, cover=sc.get("cover", [1.])[0], worst_db=round(min(worst(k) for k in ("person", "room") if any(a.startswith(k) for a in sc)), 3), loose_room=round(float((~real).mean()), 3), room=pr, person=pp, shapes=2, scores=sc, light_room=np.zeros((len(t), 6)).tolist(), light_person=np.round(np.c_[lp - 1, np.zeros((len(t), 3))], 4).tolist(),
    nodes=dict(count=len(node), **({} if fill.max() < 1.02 else dict(fill=np.round(fill, 2).tolist())), rest=np.round(node / f0, 5).ravel().tolist(), reach=np.round(rad / f0, 5).tolist(), times=np.round(T_, 4).tolist(), hold=group[np.asarray(q["hold_of"])].tolist(), low=lo.tolist(), high=hi.tolist()))
json.dump(s, open(out + "/scene.json", "w")); open(out + "/scene.bin", "wb").write(br + bp + pad + net)
print("room", pr["count"], "person", pp["count"], "MB", round((len(br) + len(bp) + len(net)) / 1e6, 1))
