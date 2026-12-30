"""checks/skin/check.py on made-up heads: no footage needed. Run in .venv-soft (or any environment with checks/solid/solid.py's needs)."""
import cv2
import numpy as np

from checks.head import check as head3d
from checks.skin import check as sf
from checks.solid import solid

K = np.array([[700.0, 0, 284], [0, 700.0, 504], [0, 0, 1]])
passed = failed = 0


def check(ok, what):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print("ok  " if ok else "FAIL", what)


def scene(seconds=9.0, noise=0.12, lids=0.0, mouth=0.0, turn=6.0, flat=False, gaps=False, slide=0.0, seed=0):
    """A head that turns; `lids` and `mouth` move their points by that many percent of its width; `noise` in pixels."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sf.RATE)
    t = np.arange(n) / sf.RATE
    if gaps:
        t = t + 1.0 * (np.arange(n) >= n // 2)
    shape = np.zeros((478, 3))
    shape[:468] = head3d.C * ([1, 1, 0.02] if flat else [1, 1, 1])
    shape[468:] = head3d.C[33]
    rot = [cv2.Rodrigues(np.radians([0.4 * turn * np.sin(1.3 * a), turn * np.sin(0.9 * a), 3 * np.sin(a)]))[0] for a in t]
    tr = [np.array([0.05 * np.sin(a), 0.03 * np.cos(a), 3.4]) for a in t]
    see = lambda x, i: (lambda c: c[:, :2] / c[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2])(x @ rot[i].T + tr[i])
    img = rng.integers(0, 255, (1008, 568, 3), np.uint8)
    marks = np.array([see(shape, i) + rng.normal(0, 0.4, (478, 2)) for i in range(n)])
    warps = np.array([sf.steady(img, m)[1] for m in marks])

    def tracks(s):
        def of(start, q):
            f = s[start]
            back = cv2.invertAffineTransform(warps[f])
            px = q @ back[:, :2].T + back[:, 2]
            here = see(shape[:468], f)
            near = np.argmin(np.linalg.norm(px[:, None] - here[None], axis=2), 1)
            # the point under the pixel, at its nearest face point's depth
            z = (shape[near] @ rot[f].T + tr[f])[:, 2]
            x = (np.c_[(px - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(px))] * z[:, None] - tr[f]) @ rot[f]
            reg = sf.lay_out(marks[f] @ warps[f][:, :2].T + warps[f][:, 2])[1]
            p = np.zeros((len(s), len(q), 2))
            for a, i in enumerate(s):
                y = x.copy()
                y[reg == 0, 1] += lids / 100 * np.sqrt(2) * np.sin(7 * t[i])
                y[np.isin(reg, (2, 4)), 1] += mouth / 100 * np.sqrt(2) * np.sin(5 * t[i])
                p[a] = (see(y, i) + rng.normal(0, noise, (len(q), 2))) @ warps[i][:, :2].T + warps[i][:, 2]
            return p, np.ones(p.shape[:2], bool)
        return of

    def lid_tracks(s):
        def of(mid, q):
            x0, y0, w, h = sf._EYES
            zoom = np.array([sf._EYES_SEEN[0] / w, sf._EYES_SEEN[1] / h])
            f, reg = s[mid], sf.lay_out_lids(marks[s[mid]] @ warps[s[mid]][:, :2].T + warps[s[mid]][:, 2])[1]
            back = cv2.invertAffineTransform(warps[f])
            px = (q / zoom + [x0, y0]) @ back[:, :2].T + back[:, 2]
            near = np.argmin(np.linalg.norm(px[:, None] - see(shape[:468], f)[None], axis=2), 1)
            z = (shape[near] @ rot[f].T + tr[f])[:, 2]
            x = (np.c_[(px - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(px))] * z[:, None] - tr[f]) @ rot[f]
            p = np.zeros((len(s), len(q), 2))
            for a, i in enumerate(s):
                y = x.copy()
                y[reg % 2 == 0, 1] += lids / 100 * np.sqrt(2) * (np.sin(7 * t[i]) - np.sin(7 * t[f]))
                # a reflection: every point of the eyes slides with the head
                y[:, 0] += slide / 100 * np.degrees(np.arcsin(rot[i][0, 2]))
                p[a] = ((see(y, i) + rng.normal(0, noise, (len(q), 2))) @ warps[i][:, :2].T + warps[i][:, 2] - [x0, y0]) * zoom
            return p, np.ones(p.shape[:2], bool)
        return of

    pictures = np.stack([cv2.resize(img, (sf.BOX, sf.BOX))] * n)
    return {"t": t, "img": pictures, "A": warps, "m": marks, "k": K, "tracks": tracks, "lid_tracks": lid_tracks, "lids": True}


def said(**kw):
    got = sf.pool(*sf.clip(scene(**kw)))
    return got, sf.judge(got)[0]


got, r = said()
check(max(got["size"][n] for n in ("mouth", "cheeks", "chin")) < 0.05, f"a rigid head leaves only noise ({got['size']})")
check(r == "not_enough_evidence", "a rigid mask is not taken for skin, and not accused either")
got, r = said(flat=True, turn=20.0)
check(r != "supports" and max(got["size"][n] for n in ("mouth", "cheeks", "chin")) < 0.05, f"a tilting photo is not taken for skin ({got['size']})")
got, r = said(mouth=0.6)
check(r == "supports", "a talking mouth is")
check(abs(got["size"]["mouth"] - 0.6) < 0.1, f"its motion is measured at its true size (0.6, got {got['size']['mouth']})")
check(got["size"]["cheeks"] < 0.12, f"and does not leak into the cheeks ({got['size']['cheeks']})")
got, r = said(lids=0.6)
check(r != "supports", "living eyes behind a rigid mask are not taken for skin")
got, r = said(turn=24.0)
check(got["size"]["mouth"] < 0.05, f"turning the head does not look like a moving mouth ({got['size']['mouth']})")
got, r = said(gaps=True)
check(r != "supports" and got["size"]["mouth"] < 0.05, "a break in the view does not look like motion")
got, r = said(seconds=1.4, mouth=0.6)
check(r == "not_enough_evidence", "a second of video proves nothing")
got, r = said(noise=0.8)
check(r != "supports", f"a noisy picture is not taken for skin (noise {got['noise']})")
got, r = said(lids=0.4, seconds=6.0)
check(abs(got["lids"]["gap"] - 0.4) < 0.08, f"the unjudged lid measure is true to size (0.4, got {got['lids']['gap']})")
got, r = said(slide=1.2)
check(got["lids"]["gap"] < 0.05, f"and lets a reflection that covers both lids cancel out ({got['lids']['gap']})")
still, moving = {"seconds": 9, "result": "not_enough_evidence", "detail": "a"}, {"seconds": 5, "result": "supports", "detail": "b"}
check(sf.combine({"front": still, "back": moving})[0]["result"] == "supports", "skin seen by one camera is enough")
check(sf.combine({})[0]["result"] == "not_enough_evidence", "no face, no claim")
print(f"{passed}/{passed + failed} passed")
raise SystemExit(failed > 0)
