"""The Confidence maps on made-up evidence: found, missing and unclear, and what a map belongs to.

.venv-vitals/bin/python -m checks.noise.test_confidence"""
import numpy as np

from checks.noise import check as cn
from checks.noise import confidence, grain

bad = 0


def check(ok, says):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", says)


rng = np.random.default_rng(3)
H, W = 320, 180
MID, FACE = np.array([90.0, 150.0]), np.zeros((468, 2), np.float32)
a = np.linspace(0, 2 * np.pi, len(cn.OVAL), endpoint=False)
FACE[cn.OVAL] = MID + 45 * np.stack([np.cos(a), 1.3 * np.sin(a)], 1)


def film(of_due, n=240, move=0.0, run=lambda i: 0):
    """`of_due`: share of the noise due that is there, per cell of the face's own frame"""
    fine = grain.Fine()
    fine.gain = 1.0
    due, e = np.full((H, W), 0.12, np.float32), np.ones((H, W), np.float32)
    for i in range(n):
        by = np.array([move * i, 0.0])
        share = np.roll(of_due, int(round(by[0])), 1)
        got = (share * due + rng.normal(size=(H, W))).astype(np.float32)
        fine.rows.append((i / 60, got, e, due, (FACE[cn.OVAL] + by).astype(np.float32), run(i), got, e, True))
    return fine


inner = grain.Fine.oval((MID + 0.8 * (FACE[cn.OVAL] - MID)), (H, W)) > 0
face = grain.Fine.oval(FACE[cn.OVAL], (H, W)) > 0
real, pasted = np.ones((H, W), np.float32), np.where(face, 0, 1).astype(np.float32)
f, m = confidence.states(film(real), 2.0)
check(f.mean() > 0.95 and m.mean() < 0.001, f"a real film is found all over, {100 * f.mean():.0f} %")
f, m = confidence.states(film(pasted), 2.0)
check(m[inner].mean() > 0.9 and f[inner].mean() < 0.03 and f[~face].mean() > 0.9, f"a pasted face is missing, {100 * m[inner].mean():.0f} %, and what is beside it found")
f, m = confidence.states(film(0 * real), 2.0)
check(not m[~face].any(), "beside the face nothing is ever called missing: nothing says what lies still there")
f, m = confidence.states(film(np.where(face, 0.4, 1).astype(np.float32)), 2.0)
check(m[inner].mean() < 0.05 and f[inner].mean() < 0.05, f"four tenths of what is due are unclear, {100 * m[inner].mean():.0f} % missing and {100 * f[inner].mean():.0f} % found")
moving = film(pasted, move=0.1)
moving.rows = confidence.thinner(moving.rows)
at = len(moving.rows) // 2
f, m = confidence.states(moving, moving.rows[at][0])
here = grain.Fine.oval(MID + 0.8 * (moving.rows[at][4] - moving.rows[at][4].mean(0)) + moving.rows[at][4].mean(0) - MID, (H, W)) > 0
check(len(moving.rows) in range(39, 42) and m[here].mean() > 0.9, "and so it is on a face that moves, from pictures added up")
parted = film(real, run=lambda i: int(i >= 100))
check(all(q[5] == int(q[0] >= 100 / 60) for q in confidence.thinner(parted.rows)), "pictures before and after an interruption are never added up")
down, bits = confidence.packed(face)
back = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8))[: down * confidence.ACROSS].reshape(down, confidence.ACROSS)
check(down == 160 and abs(back.mean() - face.mean()) < 0.005 and back[75, 45] == 1, "a map comes back as it was packed")
noise = lambda x: {"made_from": {"film": x, "times": "t", "references": ["r"]}, "series": {"t": [0.0]}}
told = {"front": {**grain.wanted({"noise": noise("a")}), "n": []}, "back": None}
check(confidence.fits({"noise": noise("a")}, told) and not confidence.fits({"noise": noise("b")}, told) and not confidence.fits({}, told) and not confidence.fits({"noise": noise("a")}, None), "maps belong to the film and references they were made from")
check(confidence.fits({"noise": noise("a"), "noise_back": noise("c")}, told), "a camera that could not be told of is not asked again")
raise SystemExit(bad > 0)
