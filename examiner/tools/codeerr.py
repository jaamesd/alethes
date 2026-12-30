# Where the viewer draws the six finder squares in the glass, against where the front camera filmed them, px at 1280 high: with and without perspective
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
for w, f in zip(sys.argv[1::2], sys.argv[2::2]):
    q = np.load(w + "/codes.npz")["marks"]; j = json.load(open(f)); t = np.load(w + "/times.npz")["t"]; tj = np.array(j["t"]); u = j["unit_m"]; mm = 0.001 / u
    e = j if j["camera"] == "front" else j["eyes"]["front"]; L = next(c["lens"] for c in j["cameras"] if c["name"] == "front"); m, d = np.array(j["mirror"]["normal"]), j["mirror"]["d"]
    rot = Slerp(tj, Ro.from_quat(np.roll(np.array(e["qc"]), -1, 1))); at = lambda s: np.array([np.interp(s, tj, a) for a in np.array(e["cc"]).T]); W, T = 71.6 / 2 * mm * 1.08, 147.6 / 2 * mm * 1.08; A, B = [], []
    fixed = np.array([6.1, 61.0, 0]); own = 1000 * np.load(w + "/poses.npz")["screen"]; screen = fixed * mm  # from the front lens to the middle of the screen, as the viewer has it
    for name, scr in (("fixed offset", fixed), ("as measured", own)):
        screen, A, B = scr * mm, [], []
        for i, ux, uy, a, b in q:
            s = t[int(i)]
            if not tj[0] < s < tj[-1]: continue
            R, C = rot(s).as_matrix(), at(s)
            def see(p):
                x = C + (np.array([p[0], p[1], 0]) + screen * [1, 1, 1]) @ R; x = x - 2 * (x @ m - d) * m; y = R @ (x - C); return np.array([y[0] / y[2] * L[0] + L[2], y[1] / y[2] * L[1] + L[3]])
            p = np.array([-a * mm, -b * mm]); c = np.array([(-W, -T), (W, -T), (-W, T), (W, T)]); S = np.array([see(k) for k in c])
            tri = [0, 1, 2] if (p[0] + W) / (2 * W) + (p[1] + T) / (2 * T) <= 1 else [1, 2, 3]; M = np.r_[c[tri].T, [[1, 1, 1]]]; g = np.linalg.solve(M, [*p, 1]); z = np.array([ux, uy])
            A.append(see(p) - z); B.append(g @ S[tri] - z)
        A, B = np.array(A), np.array(B); n = lambda v: np.percentile(np.linalg.norm(v, axis=1), [50, 90]).round(1).tolist()
        print(f"{w} {name}: {len(A)} squares; perspective {n(A)} (bias {np.median(A, 0).round(1).tolist()}), without {n(B)}")
