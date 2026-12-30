"""Every picture as an ordinary camera looking at the real scene: what the mirror shows is turned over and filmed from behind the glass.

.venv-scene: views.py FOLDER      after reflected.py. Writes views/: the cameras, the pictures without lens distortion, the person's outline,
                                  what of each picture may teach, and its depth in metres at half size.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import cv2
import numpy as np

w = sys.argv[1]
out = w + "/views"
for f in ("rgb", "person", "use", "depth"): os.makedirs(f"{out}/{f}", exist_ok=True)
P, Z, S, T, E, Sc = (np.load(f"{w}/{q}.npz") for q in ("poses", "marks", "side", "times", "deep", "scale"))
cams = [str(c) for c in P["cams"]]; n = P["C"].shape[1]; H, W = 1280, 720; mir = len(P["mirror"]) > 0
from mirror import Mirror, BODY
from frame import filmed, lens_cover, zooms
shrunk = zooms(T, P, S, cams)
G = Mirror(w) if mir else None
m, d = (G.m, G.d) if mir else (np.zeros(3), 0.0)
D = dict(zip(E["names"], E["depth"])); scale = {(int(a), int(b)): v for (a, b), v in zip(Sc["keys"], Sc["v"])}
line, loose, HAIR = {}, 0, 4  # Sapiens 2's number for hair
if os.path.exists(w + "/glass.npz"):
    q = np.load(w + "/glass.npz"); line = {(int(a), int(b)): v for (a, b), v in zip(q["keys"], q["v"])}
M, F = np.eye(3) - 2 * np.outer(m, m), np.diag([-1.0, 1, 1]); rows = []
grow = lambda a, k: cv2.dilate(a.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
seen = P["seen"] + (P["on_wall"] if P["on_wall"].size else 0)
COVER = {c: lens_cover(w, c) for c in cams}
for j, c in enumerate(cams):
    K = Z[c + "_k"].copy(); K2 = K.copy(); K2[0, 0] *= P["focal"][j]; K2[1, 1] *= P["focal"][j]
    v, u = np.mgrid[0:H, 0:W].astype(float); a, b = (u - K2[0, 2]) / K2[0, 0], (v - K2[1, 2]) / K2[1, 1]; r = 1 + P["k1"][j] * (a * a + b * b)
    mp = ((a * r * K2[0, 0] + K2[0, 2]).astype(np.float32), (b * r * K2[1, 1] + K2[1, 2]).astype(np.float32)); outside = (mp[0] < 1) | (mp[0] > W - 2) | (mp[1] < 1) | (mp[1] > H - 2); un = lambda x, f=cv2.INTER_LINEAR: cv2.remap(x, *mp, f, borderMode=cv2.BORDER_REPLICATE)
    for i in range(n):
        direct = bool(S[c + "_direct"][i]); apart = bool(S[c + "_apart"][i]) if c + "_apart" in S.files else False
        if P["seen"][:, i].max() < 12 or (not direct and not mir): continue  # both lenses sit in one phone: either one tells where it is
        name = f"{c}{i:04d}"; im = cv2.imread(f"{w}/images/{name}.jpg"); H0, W0 = im.shape[:2]
        p = cv2.imread(f"{w}/person/{name}.png", 0); part = None; rough = cv2.imread(f"{w}/person/rough_{name}.png", 0); dd = cv2.resize(D[name], (W0, H0), interpolation=cv2.INTER_LINEAR); s = scale.get((j, i)); use = np.ones((H0, W0), bool); z = None
        if direct:
            if s is not None and not s[3]: z = 1 / np.clip(s[0] / dd + s[1], 1 / 12.0, None)
        else:
            me = cv2.imread(f"{w}/glass/{name}.png", 0); s = line.get((j, i)) if s is None or not s[3] else s
            if me is not None: p = np.maximum(p, me)  # the outline prompted by where the geometry says they stand
            if s is not None:
                z = 1 / np.clip(s[0] / dd + s[1], 1 / 14.0, None); far = G.plane(j, i, 1)
                use &= ~grow((z < 1.4 * far) & np.isfinite(far), 15)  # what is nearer than any reflection can be: wall, frame, what hangs there
            else: use[:] = False if me is None else (me > 200)
            ph = G.see(j, i, G.body(i, 0.004))[0]; phone = G.fill(j, ph) > 0
            part = cv2.imread(f"{w}/parts/{name}.png", 0)
            finger = grow(phone, 41) & (cv2.erode(np.isin(part, (6, 15)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) if part is not None else np.zeros_like(use)
            use = (use & ~grow(phone, 9)) | finger  # the phone is drawn as it is known; the fingers round it are the person's
            if c == "b" and len(P["led"]):
                (lx, ly), _ = (q[0] for q in G.see(j, i, (P["C"][j, i] + P["R"][j, i] @ P["led"])[None]))
                if np.isfinite([lx, ly]).all():
                    yy, xx = np.mgrid[0:H0, 0:W0]; use &= np.hypot(xx - lx, yy - ly) > 60
        # where the outlines disagree close to the person is hair, glasses or cloth that one of them missed; further off it says nothing
        if rough is not None: q_ = (rough > 127) & (p < 128); near_ = grow(p > 127, 241); use &= ~(q_ & ~near_); p = np.where(q_ & near_, rough, p)
        p = np.maximum(p, cv2.morphologyEx(p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))))
        if not direct and part is not None:  # the outline holds what the parts of a body do, and never the chair they sit in
            of = (part > 0) & (part < 100); on = (p > 127) & ~phone; tight = (of & on).sum() > .8 * on.sum()  # in the dark whole limbs may have no name
            p = np.where(grow(of, 3) | grow(part == HAIR, 41) if tight else grow(of, 25), p, 0)  # closed gaps and all, the outline spans the fingers; only strands of hair lie outside the parts
            if tight: p = np.maximum(p, cv2.GaussianBlur(of.astype(np.uint8) * 255, (0, 0), 1))
            loose += not tight; p[(part == 100) & ~grow(finger, 5)] = 0; p[finger] = 255
        clear = filmed(shrunk[j, i], Z[c + "_k"][:2, 2], (W0, H0), cover=COVER[c]); use &= clear; p = np.where(clear, p, 0).astype(p.dtype)
        im, p, use = un(im), un(p), (un(use.astype(np.uint8) * 255, cv2.INTER_NEAREST) > 127) & ~outside
        z = None if z is None else un(z.astype(np.float32))
        v_, u_ = np.nonzero(un(clear.astype(np.uint8), cv2.INTER_NEAREST)); film = [u_.min(), v_.min(), u_.max() + 1, v_.max() + 1] if len(u_) else [0, 0, W, H]  # beyond it only its last pixels are repeated
        R, C = P["R"][j, i].T, P["C"][j, i]; Kv = K2.copy()
        if not direct:
            im, p, use = im[:, ::-1], p[:, ::-1], use[:, ::-1]; z = None if z is None else z[:, ::-1]
            R, C = F @ R @ M, C - 2 * (C @ m - d) * m; Kv[0, 2] = W - Kv[0, 2]; film = [W - film[2], film[1], W - film[0], film[3]]
        if not direct and part is not None: use &= ~(un(((part == 100) * 255).astype(np.uint8))[:, ::-1] > 60)  # the chair turns with them, and is neither room nor person
        if use.mean() < 0.05: continue
        cv2.imwrite(f"{out}/rgb/{name}.png", im); cv2.imwrite(f"{out}/person/{name}.png", p); cv2.imwrite(f"{out}/use/{name}.png", use.astype(np.uint8) * 255)
        if z is not None: np.save(f"{out}/depth/{name}.npy", np.where(use & (z < 11.5), z, 0)[::2, ::2].astype(np.float16))
        rows.append(dict(name=name, film=film, cam=j, i=i, mirror=not direct, apart=apart, R=R, C=C, K=Kv, seen=int(P["seen"][:, i].max()), own=int(P["seen"][j, i]), has=bool((p > 127).mean() > 0.004)))
np.savez(f"{out}/views.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]}, t=T["t"], tb=T["tb"], cams=cams, mirror_plane=P["mirror"], down=P["down"], pts=P["pts"])
print(len(rows), "views", {(c, q): sum(r["cam"] == j and r["mirror"] == q for r in rows) for j, c in enumerate(cams) for q in (False, True)}, "use", round(float(np.mean([cv2.imread(f"{out}/use/{r['name']}.png", 0).mean() / 255 for r in rows if r["mirror"]] or [0])), 2))
