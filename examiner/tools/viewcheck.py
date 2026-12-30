"""What the finished page shows against what was filmed, through its own cameras: is the glass where things were reflected, and is the phone rigid?

.venv-scene: viewcheck.py FOLDER
"""

import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

w = sys.argv[1]
P, Q, S, Z, T = (dict(np.load(f"{w}/{f}.npz")) for f in ("poses", "wallside", "side", "marks", "times"))
J = json.load(open(w + "/fit/scene.json"))
cams, u, t = [str(c) for c in P["cams"]], J["unit_m"], np.array(J["t"])
mask = cv2.imread(w + "/fit/wallmask.png").astype(float) / 255
eyes = {}
for c, name in (("f", "front"), ("b", "back")):
    e = J if J["camera"] == name else J.get("eyes", {}).get(name)
    if c in cams and e:
        at = T["t"].clip(t[0], t[-1])
        eyes[c] = Slerp(t, Rotation.from_quat(np.roll(np.array(e["qc"]), -1, 1)))(at).as_matrix().transpose(0, 2, 1), np.stack([np.interp(at, t, a) for a in np.array(e["cc"]).T], 1) * u, np.interp(at, t, e["on"]) if "on" in e else np.ones(len(at))
near = {c: ~S[c + "_direct"].astype(bool) for c in cams}


def glass(j, i, uv):
    """How much glass the page has where the picture shows uv, and how much of it is wall at all"""
    c = cams[j]
    R, C, on = eyes[c]
    K, f, k1 = Z[c + "_k"], P["focal"][j], P["k1"][j]
    a = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]] / f
    r2 = (a * a).sum(1)
    a = a / (1 + k1 * np.minimum(r2 / (1 + k1 * r2) ** 2, 2.0))[:, None]
    d = np.einsum("nij,nj->ni", R[i], np.c_[a, np.ones(len(a))])
    n = np.cross(Q["h"], Q["v"])
    X = C[i] + d * (((Q["o"] - C[i]) @ n) / (d @ n))[:, None] - Q["o"]
    x, y = ((X @ Q["h"] - Q["lo"][0]) / Q["grain"] - 0.5).round().astype(int), ((X @ Q["v"] - Q["lo"][1]) / Q["grain"] - 0.5).round().astype(int)
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0]) & near[c][i] & (on[i] > 0.99)
    x, y = x.clip(0, mask.shape[1] - 1), y.clip(0, mask.shape[0] - 1)
    return mask[y, x, 1], mask[y, x, 2], ok


def tell(name, j, i, uv, inside):
    j, i = j.astype(int), i.astype(int)
    g, cover, ok = (np.zeros(len(j)) for _ in range(3))
    for c in np.unique(j):
        if cams[c] in eyes:
            k = j == c
            g[k], cover[k], ok[k] = glass(c, i[k], uv[k])
    ok = (ok > 0) & (cover > 0.9)
    if ok.sum() < 20:
        return print(" ", name, "too few")
    bad = ((g < 0.5) if inside else (g > 0.5)) & ok
    where = T["t"][i[bad]]
    h = np.histogram(where, np.arange(t[0], t[-1] + 0.5, 0.5))
    top = np.argsort(-h[0])[:4]
    print(f"  {name}: {bad.sum()} of {int(ok.sum())} on the wrong side ({100 * bad.sum() / ok.sum():.1f} %)", "most at", [(round(float(h[1][q]), 1), int(h[0][q])) for q in top if h[0][q]])


print(w)
v = P["vo"]
if len(v):
    tell("room seen in the glass", v[:, 0], v[:, 1], v[:, 2:4], True)
if len(P.get("wallsee", [])):
    v = P["wallsee"]
    tell("things on the wall", v[:, 0], v[:, 1], v[:, 2:4], False)
q = np.load(w + "/codes.npz")["marks"]
if len(q) and "f" in cams:
    tell("codes in the glass", np.full(len(q), cams.index("f")), q[:, 0], q[:, 1:3], True)
if len(eyes) == 2:
    (Rf, Cf, of), (Rb, Cb, ob) = eyes["f"], eyes["b"]
    k = (of > 0.99) & (ob > 0.99) & (T["t"] > t[0]) & (T["t"] < t[-1])
    d = 1000 * np.einsum("nij,ni->nj", Rf, Cb - Cf)[k]
    R = Rotation.from_matrix(np.einsum("nji,njk->nik", Rf, Rb)[k])
    a, b = np.linalg.norm(d - np.median(d, 0), axis=1), np.degrees((R.mean().inv() * R).magnitude())
    # what the solve itself says of the lens that moves to steady the picture
    ds = 1000 * np.einsum("nij,ni->nj", P["R"][cams.index("f")], P["C"][cams.index("b")] - P["C"][cams.index("f")])[k]
    s_ = np.linalg.norm(ds - np.median(ds, 0), axis=1)
    print("  phone bends by mm median / p90 / worst", np.percentile(a, [50, 90, 100]).round(1).tolist(), "(solve", np.percentile(s_, [50, 90, 100]).round(1).tolist(), ") deg", np.percentile(b, [50, 90, 100]).round(2).tolist(), "worst at", T["t"][k][np.argsort(-a)[:4]].round(1).tolist())
