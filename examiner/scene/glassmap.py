"""The mirror's surface and what surrounds it, laid flat from every picture that looks at it, where wallside.py found no wall to go by.
A view whose learned distance is well past the mirror went into the glass; one that stops there shows wall, frame, or what hangs on it.

.venv-scene: glassmap.py FOLDER      after net.py. Writes net/wall.jpg, net/wallmask.png and net/glass.json.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))
import sys, os, json, numpy as np, cv2, torch
from mirror import Mirror
from scene.split import kept_out
w = sys.argv[1]; src, duo, out = w + "/views", w + "/net", w + "/net"
if not len(np.load(w + "/poses.npz")["mirror"]): raise SystemExit(print("no mirror"))
G = Mirror(w); P = G.P; Sd, E, Sc = (np.load(f"{w}/{q}.npz") for q in ("side", "deep", "scale")); V = dict(np.load(src + "/views.npz", allow_pickle=True)); D = dict(zip(E["names"], E["depth"]))
q = torch.load(duo + "/duo.pt", map_location="cpu", weights_only=False); lr, cam = q["lr"].numpy(), q["cam"].numpy(); row = {str(a): i for i, a in enumerate(V["name"])}
line = {(int(a), int(b)): v for (a, b), v in zip(Sc["keys"], Sc["v"]) if v[3]}; g = np.load(w + "/glass.npz"); line |= {(int(a), int(b)): v for (a, b), v in zip(g["keys"], g["v"]) if (int(a), int(b)) not in line}
m, d = G.m, G.d; down = P["down"] - (P["down"] @ m) * m; down /= np.linalg.norm(down); side = np.sign(np.median(P["C"][0] @ m - d)); right = np.cross(down, m * side); right /= np.linalg.norm(right)  # as one facing the mirror has it
ref = P["C"].reshape(-1, 3).mean(0); ref = ref - (ref @ m - d) * m; STEP, HALF = .004, 1.1; n = int(2 * HALF / STEP); glass, wall, col = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n, 3)); own = np.zeros(3)
W0, H0 = G.size[0]; K = 3
for j, c in enumerate(G.cams):
    for i in np.flatnonzero(~Sd[c + "_direct"].astype(bool) & (P["seen"].max(0) >= 12)):
        if (j, int(i)) not in line or kept_out(int(i)): continue
        s = line[j, int(i)]; W, H = G.size[j]; a = f"{c}{i:04d}"; hit = G.touch(j, i, K); far = G.plane(j, i, K); ok = np.isfinite(far) & (far < 2.5); dd = cv2.resize(D[a], (W, H), interpolation=cv2.INTER_LINEAR)[::K, ::K]; z = 1 / np.clip(s[0] / dd + s[1], 1 / 14., None)
        x = (hit - ref) @ right; y = (hit - ref) @ down; u, v = np.where(ok, (x + HALF) / STEP, -1), np.where(ok, (y + HALF) / STEP, -1); u, v = np.nan_to_num(u, nan=-1).astype(int), np.nan_to_num(v, nan=-1).astype(int); ok &= (u >= 0) & (v >= 0) & (u < n) & (v < n)
        near = cv2.morphologyEx((z < 1.35 * far).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0; deep = z > 1.7 * far; wt = 1 / np.maximum(far, .1) ** 2
        np.add.at(glass, (v[ok & deep], u[ok & deep]), 1); k = ok & near; np.add.at(wall, (v[k], u[k]), 1)
        im = cv2.imread(f"{w}/images/{a}.jpg")[::K, ::K, ::-1] / 255.
        if a in row: r = lr[row[a]]; A = cam[j]; im = (((im - r[3:]) / (1 + r[:3]) - A[:, 3]) @ np.linalg.inv(A[:, :3]).T).clip(0, 1)
        np.add.at(col, (v[k], u[k]), im[k])
seen = glass + wall >= 2; is_glass = glass > 1.2 * wall; big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); is_glass = cv2.morphologyEx(cv2.morphologyEx((is_glass & seen).astype(np.uint8), cv2.MORPH_CLOSE, big), cv2.MORPH_OPEN, big) > 0; seen = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, big) > 0
c = (col / np.maximum(wall, 1)[..., None]).astype(np.float32); c = cv2.inpaint((c * 255).round().astype(np.uint8), ((wall < 1) & seen & ~is_glass).astype(np.uint8), 5, cv2.INPAINT_TELEA)
v, u = np.nonzero(seen); a, b, e, f = u.min(), v.min(), u.max() + 1, v.max() + 1; t = lambda x, z: cv2.GaussianBlur(cv2.resize(x[b:f, a:e].astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR), (0, 0), z)
os.makedirs(out, exist_ok=True); mk = np.zeros((2 * (f - b), 2 * (e - a), 3), np.uint8); mk[..., 2] = (t(seen, 2.5) * 255).clip(0, 255); mk[..., 1] = (t(is_glass, 1.5) * 255).clip(0, 255); cv2.imwrite(out + "/wallmask.png", mk); cv2.imwrite(out + "/wall.jpg", cv2.resize(c[b:f, a:e, ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
o = ref + (a * STEP - HALF) * right + (b * STEP - HALF) * down; json.dump(dict(corner=o.tolist(), right=((e - a) * STEP * right).tolist(), down=((f - b) * STEP * down).tolist()), open(out + "/glass.json", "w"))
print("surface m", round((e - a) * STEP, 2), "x", round((f - b) * STEP, 2), "glass share", round(float(is_glass[seen].mean()), 2))
