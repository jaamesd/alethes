"""Both cameras' pictures: the sharpest instant of every fifteenth of a second, with true times.

.venv: film.py BUNDLE FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, json, numpy as np, cv2
import viewer
from shared import picture
from scene.frame import on_lens
from shared import align

d, w = os.path.abspath(sys.argv[1]), sys.argv[2]
os.makedirs(w, exist_ok=True)
manifest, _ = viewer.read_manifest(d, json.load(open(d + "/report.json")))
tmp = w + "/tmp"
os.makedirs(tmp, exist_ok=True)


def back():
    f = picture.part_files(d, manifest, 2)
    if not f:
        return
    if picture.part_files(d, manifest, 4):
        yield from picture.iter_frames(d, manifest, tmp, kind=2, init_kind=4, name="b.mp4")
        return
    for c, p in f:
        yield from picture._decode(p, c["t_start_ms"] - align.BACK_LEAD_MS)


def crisp(g):
    return cv2.Laplacian(cv2.resize(g, (360, 640), interpolation=cv2.INTER_AREA), cv2.CV_32F).std()


def read(it):
    T, F, S = [], [], []
    for t, f in it:
        q = 1280 / max(f.shape[:2])
        f = f if q == 1 else cv2.resize(f, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
        T.append(t)
        F.append(cv2.imencode(".jpg", f, [1, 97])[1])
        S.append(crisp(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    return np.array(T), F, np.array(S)


tf, Ff, Sf = read(picture.iter_frames(d, manifest, tmp, name="a.mp4"))
tb, Fb, Sb = read(back())
t0 = tf[0]
norm = lambda s: s / np.array([np.percentile(s[max(0, i - 20) : i + 21], 90) for i in range(len(s))])
nf = norm(Sf)
nb = norm(Sb) if len(tb) else None
pick = []
step = max(1000 / 15, (tf[-1] - tf[0]) * (2 if len(tb) else 1) / 540)  # at most 540 pictures, which bounds the memory of all that follows
for a in np.arange(tf[0], tf[-1], step):
    I = np.flatnonzero((tf >= a) & (tf < a + step))
    if not len(I):
        continue
    J = [int(np.argmin(abs(tb - tf[i]))) if len(tb) else -1 for i in I]
    s = [nf[i] + (nb[j] if j >= 0 else 0) for i, j in zip(I, J)]
    k = int(np.argmax(s))
    pick.append((I[k], J[k]))
fresh = [q for n, q in enumerate(pick) if q[1] < 0 or n == 0 or q[1] != pick[n - 1][1]]
if len(fresh) < len(pick):
    print("instants without a rear picture of their own, left out", len(pick) - len(fresh))
pick = fresh  # one rear picture at two instants could be learned from at one and kept out at the other
os.makedirs(w + "/images", exist_ok=True)
CAMERAS = {q.get("position"): q for q in json.load(open(d + "/capture.json")).get("cameras") or []}


ZOOMED = {}
SHARED = min([tf[0], *tb[:1]])  # the phone counts its focal lengths from the first picture of either camera


def even(jpg, name, wall):
    """The picture at the focal length capture.json gives for the camera: a lens zooms a little as it focuses, and the phone says by how much."""
    t = (wall - SHARED) / 1000
    q = CAMERAS.get(name) or {}
    k, told = q.get("intrinsics") or {}, q.get("focal") or []
    if not told or not k.get("fx") or not q.get("width"):
        return jpg.tobytes()
    s = k["fx"] / told[max(0, int(np.searchsorted([a[0] for a in told], t + 0.002)) - 1)][1]
    ZOOMED[name, n] = 1 / s
    if abs(s - 1) < 5e-5:
        return jpg.tobytes()
    im = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    x, y = (k[a] * im.shape[1] / q["width"] - 0.5 for a in ("cx", "cy"))
    return cv2.imencode(".jpg", cv2.warpAffine(im, np.array([[s, 0, x * (1 - s)], [0, s, y * (1 - s)]]), im.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), [1, 97])[1].tobytes()


for n, (i, j) in enumerate(pick):
    open(f"{w}/images/f{n:04d}.jpg", "wb").write(even(Ff[i], "front", tf[i]))
    if j >= 0:
        open(f"{w}/images/b{n:04d}.jpg", "wb").write(even(Fb[j], "back", tb[j]))
for c, F in zip("fb", (Ff, Fb)):
    cover = on_lens(cv2.imdecode(F[i], cv2.IMREAD_COLOR) for i in range(0, len(F), max(1, len(F) // 200)))
    if os.path.exists(f"{w}/on_lens_{c}.png"):  # of an earlier try
        os.remove(f"{w}/on_lens_{c}.png")
    if cover is not None:
        cv2.imwrite(f"{w}/on_lens_{c}.png", cover.astype(np.uint8) * 255)
        print(f"something sits on lens {c}, over {cover.mean():.0%} of its picture: left out")
gap = [abs(tb[j] - tf[i]) for i, j in pick if j >= 0]
np.savez(
    w + "/times.npz",
    t=(tf[[i for i, _ in pick]] - t0) / 1000,
    tb=(tb[[j for _, j in pick]] - t0) / 1000 if len(tb) else [],
    wall0=t0,
    zoomed=np.array([[ZOOMED.get((q, i), 1.0) for i in range(len(pick))] for q in ("front", "back")]),
    evened=[bool((CAMERAS.get(q) or {}).get("focal")) for q in ("front", "back")],
    crisp=np.array([(Sf[i], Sb[j] if j >= 0 else 0) for i, j in pick]),
)
print(len(pick), "instants, cameras apart by ms", np.round(np.percentile(gap, [50, 100]), 1) if gap else "one camera")
import shutil

shutil.rmtree(tmp)
