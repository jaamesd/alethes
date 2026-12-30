"""How far the finished wall, seen from where the solve has the camera, is from the wall as it was filmed.

.venv-scene: wallcheck.py FOLDER [CAMERA [FROM TO PICTURE.png]]      mm on the wall for every picture; with times also draws them
"""

import sys

import cv2
import numpy as np

w, c = sys.argv[1], (sys.argv[2:] or ["f"])[0]
P, Q, S, Z = (dict(np.load(f"{w}/{f}.npz")) for f in ("poses", "wallside", "side", "marks"))
T = np.load(w + "/times.npz")["t" if c == "f" else "tb"]
SHOWN = "shown" in sys.argv  # through the camera as the page has it, not as the solve left it
sys.argv = [e for e in sys.argv if e != "shown"]
if SHOWN:
    import json

    from scipy.spatial.transform import Rotation, Slerp

    J = json.load(open(w + "/fit/scene.json"))
    e_ = J if J["camera"][0] == c else J["eyes"][{"f": "front", "b": "back"}[c]]
    t_ = np.array(J["t"])
    k_ = [str(e) for e in P["cams"]].index(c)
    P["R"][k_] = Slerp(t_, Rotation.from_quat(np.roll(np.array(e_["qc"]), -1, 1)))(np.clip(T, t_[0], t_[-1])).as_matrix().transpose(0, 2, 1)
    P["C"][k_] = np.stack([np.interp(T, t_, a_) for a_ in np.array(e_["cc"]).T], 1) * J["unit_m"]
j = [str(e) for e in P["cams"]].index(c)
K, f = Z[c + "_k"], float(P["focal"][j])
pic, mask = cv2.imread(w + "/fit/wall.jpg"), cv2.imread(w + "/fit/wallmask.png")[..., 2]
grain, lo, G = float(Q["grain"]), Q["lo"], Q["glass"]
o, h, v = Q["o"], Q["h"], Q["v"]
even = lambda g, s=9: (g - cv2.GaussianBlur(g, (0, 0), s)) / (np.sqrt(cv2.GaussianBlur((g - cv2.GaussianBlur(g, (0, 0), s)) ** 2, (0, 0), s)) + 4)
q = 0.5
if "wallsee" in P and len(P["wallsee"]):  # what was followed there by itself, not what was matched to it later
    num = np.bincount(P["wallsee"][P["wallsee"][:, 0] == j][:, 1].astype(int), minlength=len(T))
else:
    num = P["on_wall"][j]
moved = {}
rows, draw = [], []
for i in np.flatnonzero(~S[c + "_direct"].astype(bool) & np.isfinite(P["C"][j, :, 0])):
    im = cv2.imread(f"{w}/images/{c}{i:04d}.jpg")
    H, W = im.shape[:2]
    y, x = np.mgrid[0 : H * q, 0 : W * q]
    x, y = ((x + 0.5) / q - 0.5 - K[0, 2]) / K[0, 0] / f, ((y + 0.5) / q - 0.5 - K[1, 2]) / K[1, 1] / f
    r2 = x * x + y * y
    s = 1 / (1 + P["k1"][j] * np.minimum(r2 / (1 + P["k1"][j] * r2) ** 2, 2.0))
    d = np.stack([x * s, y * s, np.ones_like(x)], -1) @ P["R"][j, i].T
    n = np.cross(h, v)
    far = ((o - P["C"][j, i]) @ n) / (d @ n)
    X = P["C"][j, i] + d * far[..., None] - o
    a, b = X @ h, X @ v
    ux, uy = ((a - lo[0]) / grain - 0.5).astype(np.float32), ((b - lo[1]) / grain - 0.5).astype(np.float32)
    drawn = cv2.remap(pic, ux, uy, cv2.INTER_AREA)
    m = cv2.remap(mask, ux, uy, cv2.INTER_NEAREST, borderValue=0)
    ok = (far > 0) & (m > 200) & ((a < G[0]) | (a > G[2]) | (b < G[1]) | (b > G[3]))
    ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8))
    small = cv2.resize(im, drawn.shape[1::-1], interpolation=cv2.INTER_AREA)
    if ok.mean() < 0.06:
        continue
    A, B, M, cc = (even(cv2.GaussianBlur(cv2.cvtColor(e, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)) for e in (drawn, small)), None, np.eye(2, 3, dtype=np.float32), 0
    A, B = A
    try:
        for blur in (6, 3, 1.2):  # from coarse to fine, or the ornament of the frame locks on to its neighbour
            cc, M = cv2.findTransformECC(cv2.GaussianBlur(A, (0, 0), blur), cv2.GaussianBlur(B, (0, 0), blur), M, cv2.MOTION_EUCLIDEAN, (3, 80, 1e-4), ok, 1)
    except cv2.error:
        cc = 0
    yy, xx = np.nonzero(ok)
    e = np.median(np.linalg.norm(np.c_[xx, yy] @ (M[:, :2] - np.eye(2)).T + M[:, 2], axis=1))
    mm = e / q / (K[0, 0] * f) * float(np.median(np.linalg.norm(X[ok > 0], axis=1) * 0 + far[ok > 0])) * 1000
    if cc > 0.4:
        moved[i] = (M[:, :2] @ [xx.mean(), yy.mean()] + M[:, 2] - [xx.mean(), yy.mean()]) / q / W * 360
    rows.append((T[i], cc, e / q / W * 360, mm, int(num[i]), int(P["seen"][j, i])))
    if len(sys.argv) > 5 and float(sys.argv[3]) <= T[i] <= float(sys.argv[4]):
        t = np.hstack([small, drawn, cv2.addWeighted(small, 0.5, drawn, 0.5, 0)])
        cv2.putText(t, f"{T[i]:.2f} cc {cc:.2f} {mm:.0f} mm", (8, 24), 0, 0.7, (0, 255, 0), 2)
        draw.append(t)
rows = np.array(rows)
if draw:
    draw += [np.zeros_like(draw[0])] * (-len(draw) % 3)
    cv2.imwrite(sys.argv[5], np.vstack([np.hstack(draw[e : e + 3]) for e in range(0, len(draw), 3)]))
    for r in rows[(rows[:, 0] >= float(sys.argv[3])) & (rows[:, 0] <= float(sys.argv[4]))]:
        print("  %.2f s agrees %.2f px of 360 %.1f mm %.0f points on the wall %d in the room %d" % tuple(r))
good = rows[:, 1] > 0.4
for name, k in (("with wall points", rows[:, 4] >= 8), ("without", rows[:, 4] < 8)):
    k = k & good
    if k.any():
        print(f"{w} {c} {name}: {k.sum()} pictures, px of 360 median / p90 / worst", np.percentile(rows[k, 2], [50, 90, 100]).round(1).tolist(), "mm", np.percentile(rows[k, 3], [50, 90, 100]).round(1).tolist(), "worst at", rows[k][np.argsort(-rows[k, 2])[:6], 0].round(1).tolist())
jump = {T[a]: float(np.linalg.norm(moved[a] - moved[a - 1])) for a in moved if a - 1 in moved}
if jump:
    print("  from one picture to the next, px of 360: median / p90 / worst", np.percentile(list(jump.values()), [50, 90, 100]).round(1).tolist(), "worst at", [round(float(a), 1) for a in sorted(jump, key=lambda e: -jump[e])[:5]])
print("  cannot be told:", int((~good).sum()), "at", rows[~good, 0].round(1).tolist()[:30])
