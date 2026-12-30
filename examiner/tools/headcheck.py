# Does the head in the exported scene stay on the filmed face, also when the cameras change? headcheck.py WORK SCENE.json ...
# Face marks are placed on the head from the direct views of even instants, then looked for in all others, direct and in the glass. px at 360 px width.
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks.head import check as h
from scipy.spatial.transform import Rotation as Ro, Slerp
w = sys.argv[1]; Z, S, T, P = (np.load(f"{w}/{f}.npz") for f in ("marks", "side", "times", "poses")); t = T["t"]; cams = [str(c) for c in P["cams"]]
other = np.linalg.norm(h.C[:, None] * [-1, 1, 1] - h.C[None], axis=2).argmin(1); USE = np.asarray(h.USE)
for f in sys.argv[2:]:
    j = json.load(open(f)); tj = np.array(j["t"]); f0 = j["unit_m"]
    rot = lambda q: Ro.from_quat(np.roll(np.array(q), -1, 1)); at = lambda v: np.stack([np.interp(t, tj, a) for a in np.array(v).T], 1); turn = lambda q: Slerp(tj, rot(q))(np.clip(t, tj[0], tj[-1])).as_matrix()
    Rh, th = turn(j["qh"]), at(j["th"]); m, d = np.array(j["mirror"]["normal"]), j["mirror"]["d"]; ps = np.interp(t, tj, j["person_seen"])
    eye = {}
    for c in cams:
        nm = dict(f="front", b="back")[c]; e = j if j.get("joint") and nm == j["camera"] else j["eyes"][nm]; eye[c] = (turn(e["qc"]), at(e["cc"]), next(q["lens"] for q in j["cameras"] if q["name"] == nm))
    rows, look = [], []
    for ci, c in enumerate(cams):
        for i in range(len(t)):
            a = Z[c + "_marks"][i]
            if not np.isfinite(a[0, 0]) or S[c + "_apart"][i] or P["seen"][ci, i] < 12 or np.ptp(a[:, 1]) < 0.08 * 1280: continue
            R, C, L = eye[c]; direct = bool(S[c + "_direct"][i]); q = a if direct else a[other]; k1 = P["k1"][ci]
            y = np.stack([(q[:, 0] - L[2]) / L[0], (q[:, 1] - L[3]) / L[1]], 1); y = (y / (1 + k1 * (y**2).sum(1, keepdims=True)))[USE]
            r = np.c_[y, np.ones(len(y))] @ R[i]; o = C[i]
            if not direct: r = r - 2 * (r @ m)[:, None] * m; o = o - 2 * (o @ m - d) * m
            r = r / np.linalg.norm(r, axis=1, keepdims=True); look.append((ci, i, direct, (o - th[i]) @ Rh[i], r @ Rh[i], L[0] * 0.5))
    tr = [q for q in look if q[2] and q[1] % 2 == 0]; X = np.empty((len(USE), 3))
    for k in range(len(USE)):
        Q = np.array([np.eye(3) - np.outer(q[4][k], q[4][k]) for q in tr]); g = np.ones(len(tr))
        for _ in range(8): X[k] = np.linalg.solve(np.einsum("n,nij->ij", g, Q), np.einsum("n,nij,nj->i", g, Q, [q[3] for q in tr])); e = np.array([np.linalg.norm(np.cross(X[k] - q[3], q[4][k])) / np.linalg.norm(X[k] - q[3]) for q in tr]); g = 1 / (1 + (e / np.median(e)) ** 2)
    res = [(ci, i, di, np.median(np.linalg.norm(np.cross(X - o, r), axis=1) / np.linalg.norm(X - o, axis=1)) * fx) for ci, i, di, o, r, fx in look]
    pct = lambda v: f"{np.median(v):.1f} / {np.percentile(v, 90):.1f} ({len(v)})" if len(v) else "none"
    print(f, "\n  face marks off, px of 360, median / p90 (views): direct, kept out", pct([e for _, i, di, e in res if di and i % 2]), " in the glass", pct([e for _, i, di, e in res if not di]))
    di_ = {i for _, i, q, _ in res if q}; only = [(i, e) for _, i, q, e in res if not q and i not in di_]
    print("  moments only the glass shows:", pct([e for _, e in only]), [(round(float(t[i]), 1), round(float(e), 1)) for i, e in only][:24])
    step = np.linalg.norm(np.diff(np.array(j["th"]), axis=0), axis=1) * f0 * 100 / np.diff(tj); ang = np.degrees((rot(j["qh"])[:-1].inv() * rot(j["qh"])[1:]).magnitude()) / np.diff(tj); a, b = int(step.argmax()), int(ang.argmax())
    filmed = np.isin(np.arange(len(t)), [i for _, i, _, _ in res])
    print(f"  fastest move {step[a]:.0f} cm/s at {tj[a]:.1f} s (in one screen frame {step[a] / 60:.1f} cm), fastest turn {ang[b]:.0f} deg/s at {tj[b]:.1f} s; person not drawn {float((np.array(j['person_seen']) < 0.5).mean() * (tj[-1] - tj[0])):.1f} s, of which with a face on film {float(((ps < 0.5) & filmed).sum() * np.median(np.diff(t))):.1f} s")
