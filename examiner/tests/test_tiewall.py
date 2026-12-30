"""scene/tiewall.py: bringing the pictures of the wall to the focal length of the others. .venv-scene: test_tiewall.py"""

import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
w = os.path.join(HERE, "work", "test_tiewall")
shutil.rmtree(w, ignore_errors=True)
for f in ("images", "person", "parts"):
    os.makedirs(f"{w}/{f}")
sys.argv = ["tiewall.py", w]
sys.path.insert(0, os.path.join(HERE, "scene"))
import tiewall

bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what)


# points at known places, filmed at focal 870 facing the room and 870 x zoom before the wall
K, zoom, n = np.array([[870.0, 0, 363], [0, 870, 637], [0, 0, 1]]), np.array([1.02, 0.99]), 6
direct = {"f": np.arange(n) % 2 == 0, "b": np.arange(n) % 2 == 1}
rays = np.array([[-0.3, -0.5], [0.3, -0.4], [0.05, 0.02], [-0.25, 0.55], [0.32, 0.6]])
true = rays * 870 + K[:2, 2]
seen = {c: np.stack([rays * 870 * (1 if direct[c][i] else zoom[j]) + K[:2, 2] for i in range(n)]) for j, c in enumerate("fb")}
for c in "fb":
    for i in range(n):
        im = np.zeros((1280, 720, 3), np.uint8)
        for u, v in seen[c][i]:
            cv2.circle(im, (int(round(u * 16)), int(round(v * 16))), 5 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
        cv2.imwrite(f"{w}/images/{c}{i:04d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 97])
        cv2.imwrite(f"{w}/person/{c}{i:04d}.png", im[..., 0])
        cv2.imwrite(f"{w}/person/rough_{c}{i:04d}.png", im[..., 0])
        if not direct[c][i]:  # only the mirror's pictures have parts: 15 where the marks are
            cv2.imwrite(f"{w}/parts/{c}{i:04d}.png", np.where(im[..., 0] > 127, 15, 0).astype(np.uint8))
rows = lambda half: np.array([(j, i, k, *(seen[c][i][k] + half)) for j, c in enumerate("fb") for i in range(n) for k in range(5)])
np.savez(w + "/side.npz", f_direct=direct["f"], b_direct=direct["b"])
np.savez(w + "/marks.npz", f_k=K, b_k=K, f_size=[720, 1280], b_size=[720, 1280], f_marks=seen["f"], b_marks=seen["b"])
np.savez(w + "/codes.npz", marks=np.array([(i, *seen["f"][i][k], 1.0, 2.0) for i in range(n) for k in range(5)]), spots=np.array([(i, *seen["b"][i][k], 9.0) for i in range(n) for k in range(5)]))
yy, xx = np.mgrid[0:320, 0:180]
hill = lambda x, y: np.exp(-((xx + 0.5 - x / 4) ** 2 + (yy + 0.5 - y / 4) ** 2) / 50)
names = [f"{c}{i:04d}" for c in "fb" for i in range(n)]
deep_ = np.array([hill(*seen[a[0]][int(a[1:])][4]) for a in names])
np.savez(w + "/deep.npz", names=names, depth=deep_, conf=deep_)
r = rows(0.0)
np.savez(w + "/wallpath.npz", see0=rows(0.5))
np.savez(w + "/poses.npz", cams=["f", "b"], zoom=zoom, vo=np.c_[r[:, :2], r[:, 3:5], r[:, 2]], C=np.zeros((2, n, 3)))


def look():
    off = []
    for c in "fb":
        for i in range(n):
            a = cv2.imread(f"{w}/images/{c}{i:04d}.jpg", 0)
            for u, v in true:
                x, y = np.meshgrid(np.arange(720), np.arange(1280))
                k = (abs(x - u) < 22) & (abs(y - v) < 22)
                off.append(np.hypot((x[k] * a[k].astype(float)).sum() / a[k].sum() - u, (y[k] * a[k].astype(float)).sum() / a[k].sum() - v))
    q, m, p = (np.load(f"{w}/{f}.npz") for f in ("codes", "marks", "poses"))
    s = np.load(w + "/wallpath.npz")["see0"]
    t = np.tile(true, (n, 1))
    return max(off), max(np.abs(x).max() for x in (q["marks"][:, 1:3] - t, q["spots"][:, 1:3] - t, m["f_marks"] - true, m["b_marks"] - true, s[:, 3:5] - 0.5 - np.tile(true, (2 * n, 1)), p["vo"][:, 2:4] - np.tile(true, (2 * n, 1)))), p["zoom"]


tiewall.even()
a, b, z = look()
check(a < 0.12, f"the pictures agree with one focal length: within {a:.2f} px (up to {np.abs(seen['f'][1] - true).max():.1f} px apart before)")
check(b < 1e-6, "and so does all that was marked in them")
check((z == 1).all(), "the solve says so")
q = np.load(w + "/deep.npz")
off = [np.hypot((d * (xx + 0.5)).sum() / d.sum() - true[4][0] / 4, (d * (yy + 0.5)).sum() / d.sum() - true[4][1] / 4) for f in ("depth", "conf") for d in q[f]]
check(max(off) < 0.2, f"and what was learned of its depth goes along: within {max(off):.2f} of a place")
same = [np.abs(cv2.imread(f"{w}/person/rough_{c}{i:04d}.png", 0).astype(int) - cv2.imread(f"{w}/person/{c}{i:04d}.png", 0)).max() for c in "fb" for i in range(n)]
check(max(same) == 0, "both outlines of the person go along")
for f in sorted(os.listdir(w + "/parts")):
    k, pic = cv2.imread(f"{w}/parts/{f}", 0), cv2.imread(f"{w}/images/{f[:-4]}.jpg", 0)
    check(set(np.unique(k)) == {0, 15} and ((k == 15) != (pic > 127)).sum() < 0.25 * (k == 15).sum(), f"so do the parts, whole numbers still: {f}")
tiewall.even()
check(look()[0] == a, "a second time changes nothing")
# stopped while putting them in place
P = dict(np.load(w + "/poses.npz"))
os.makedirs(w + "/evened/images"), os.makedirs(w + "/evened/person")
shutil.copy(w + "/images/f0001.jpg", w + "/evened/images/f0001.jpg")
np.savez(w + "/evened/poses.npz", **P)
open(w + "/evened/ready", "w").close()
tiewall.even()
check(look()[0] == a and not os.path.exists(w + "/evened"), "after a stop it goes on, and shrinks nothing twice")
os.makedirs(w + "/evened/images"), os.makedirs(w + "/evened/person")
open(w + "/evened/ready", "w").close()  # stopped after the last of them, before clearing up
tiewall.even()
check(look()[0] == a and not os.path.exists(w + "/evened"), "nor after a stop at the very end")
shutil.rmtree(w, ignore_errors=True)
print("TIEWALL", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
