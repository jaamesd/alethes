"""checks/head/check.py on points projected from known shapes: a head, a flat sheet with a face on it, and bent sheets."""
import io
import json
import os
import sys
import tempfile

import numpy as np

from checks.head import check as h

K = np.array([[1250.0, 0, 360], [0, 1250.0, 640], [0, 0, 1]])
rng = np.random.default_rng(3)
fails = 0


def views(shape, swing, n=40, noise=0.6, head_prior=0.0):
    """Pixels of the points over a swing; `head_prior` leaks a head's depth in, as a landmark model does on a photo."""
    out = []
    lifted = shape + np.c_[np.zeros((len(shape), 2)), head_prior * h.C[h.USE, 2]]
    for a in np.linspace(-1, 1, n):
        y, x = np.radians(swing / 2 * a), np.radians(8 * np.sin(5 * a))
        r = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        p = lifted @ r.T + [0.1 * a, 0, 3.0]
        out.append((a, None, p[:, :2] / p[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2] + rng.normal(0, noise, (len(p), 2))))
    return out


def expect(name, shape, swing, want, **kw):
    global fails
    m, _ = h.measure(views(shape, swing, **kw), K)
    got = h.judge(m)
    ok = got in want
    fails += not ok
    print("ok  " if ok else "FAIL", f"{name}: {got}, {m['degrees']:.0f} deg, relief {m['relief']:.2f}, match {m['match']:.2f}")


head = h.C[h.USE].copy()
sheet = head * [1, 1, 0]
bent = lambda b: np.c_[head[:, :2], b * head[:, 0] ** 2]
for s in (35, 60, 90):
    expect(f"head over {s} deg", head, s, ("head",))
expect("head over 12 deg", head, 12, ("cannot_tell",))
expect("noisy head", head, 60, ("head",), noise=2.0)
for s in (50, 80):
    expect(f"flat photo over {s} deg", sheet, s, ("flat",))
    for b in (0.5, 1.2, -0.8):
        # bent inwards it seems to turn less than it does, and may stay below the 40 degrees a verdict of flat needs
        expect(f"photo bent by {b} over {s} deg", bent(b), s, ("flat", "cannot_tell") if b < 0 else ("flat",))
expect("flat photo, a fifth of a head leaking in", sheet, 60, ("flat", "cannot_tell"), head_prior=0.2)
expect("bent photo, 0.45 of a head leaking in", bent(1.0), 60, ("cannot_tell",), head_prior=0.45)
few, _ = h.measure(views(head, 60, n=9), K)
print("ok  " if h.judge(few) == "cannot_tell" else "FAIL", "nine views are too few")
fails += h.judge(few) != "cannot_tell"
r = h.similarity(head, head @ np.diag([1, 1, 1]) * 2 + [1, 2, 3])
fails += not (abs(r[0] - 2) < 1e-9 and np.allclose(r[2], [1, 2, 3]))
# the fit's numbers just short of a limit, which the report rounds onto it
kept = h.descents, h.deepened, h.relief, h.widest
h.descents = lambda p, k: [(None, None, None, np.full(p.shape[:2], 0.001))] * 2
h.deepened = lambda p, k, a: (None, None, None, np.full(p.shape[:2], 0.002))
for (share, match, turn), want in (((0.2504, 0.9, 39.96), "cannot_tell"), ((0.5996, 0.8496, 29.96), "cannot_tell"), ((0.25, 0.9, 40.0), "flat"), ((0.6, 0.85, 30.0), "head")):
    h.relief, h.widest = lambda shape: (share, match), lambda rot, tr: turn
    m, _ = h.measure(views(head, 60, n=10), K)
    shown = h.told(m)
    ok = h.judge(m) == want and (shown["relief"], shown["match"], shown["degrees"]) == (round(share, 3), round(match, 3), round(turn, 1))
    fails += not ok
    print("ok  " if ok else "FAIL", f"relief {share}, match {match}, {turn} deg: {h.judge(m)}")
h.descents, h.deepened, h.relief, h.widest = kept


def shots(shape, poses, noise, seed):
    """Pixels of the points for (yaw, roll, place) of each view, by another lens."""
    k, r, out = np.array([[900.0, 0, 284], [0, 900.0, 504], [0, 0, 1]]), np.random.default_rng(seed), []
    for yaw, roll, at in poses:
        c, s, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
        x = shape @ (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])).T + at
        q = x[:, :2] / x[:, 2:] * 900 + k[:2, 2]
        out.append((0, None, q + r.normal(0, noise, q.shape)))
    m = h.measure(out, k)[0]
    return h.judge(m), m


def says(name, got, want):
    global fails
    fails += got[0] not in want
    m = got[1]
    print("ok  " if got[0] in want else "FAIL", f"{name}: {got[0]}, {m['degrees']:.0f} deg, relief {m['relief']:.2f}")


a, b = np.linspace(-1, 1, 24), np.linspace(-1, 1, 18)
rolled = [(0, np.radians(22.5) * v, [0, 0, 3.0]) for v in a]
gone = lambda deg, z: [(np.radians(deg) * np.sin(4 * v), np.radians(15) * v, [0.1 * np.sin(5 * v), 0, z]) for v in b]
level = lambda deg, z: [(y, 0, at) for y, _, at in gone(deg, z)]
for seed in range(1, 7):
    got = shots(head, rolled, 0.6, seed)
    says(f"a head before a phone that only rolls, {seed}", got, ("cannot_tell",))
    fails += got[1]["degrees"] > 5
says("the same with a small step to the side", shots(head, [(np.radians(2) * v, r, [0.02 * v, 0, 3.0]) for v, (_, r, _) in zip(a, rolled)], 0.6, 1), ("cannot_tell",))
for seed in range(1, 7):
    got = shots(head, level(24, 9.0), 2.0, seed)
    says(f"a far head that fits inside out as well, {seed}", got, ("cannot_tell", "head"))
    fails += abs(got[1]["other"]["apart"]) < h.MIN_APART and got[0] != "cannot_tell"
for name, shape in (("flat", sheet), ("bent", bent(0.5))):
    says(f"a {name} photo as far away and as noisy, turned further", shots(shape, gone(50, 9.0), 2.0, 1), ("flat",))
    says(f"a {name} photo nearer", shots(shape, gone(35, 3.0), 2.0, 1), ("flat",))
r = np.random.default_rng(5)
base, step = np.full((60, 50), 1.0), 0.3 * r.normal(0, 1, (60, 1))
drift = np.repeat(0.3 * r.normal(0, 1, (6, 1)), 10, axis=0)
alone, together = (h.apart((None, None, None, base), (None, None, None, base + 0.15 + v - v.mean())) for v in (step, drift))
fails += not alone > 2 * together > 0
print("ok  " if alone > 2 * together > 0 else "FAIL", f"views that err alike count as fewer ({alone:.1f} against {together:.1f})")
said = lambda relief, match=0.95, turn=60.0, **kw: h.judge({"views": 24, "degrees": turn, "relief": relief, "match": match, **kw})
deep = lambda turn, by, worse: {"degrees": turn, "apart": by, "worse": worse}
like = lambda relief, match, by: {"degrees": 60.0, "relief": relief, "match": match, "apart": by}
for name, got, want in (
    ("a head that fits inside out as well", said(1.0, other=like(-0.4, -0.92, 1.0)), "cannot_tell"),
    ("a head that fits inside out clearly worse", said(1.0, other=like(-0.4, -0.92, 5.0)), "head"),
    ("a head twice", said(1.0, other=like(0.98, 0.95, 0.0)), "head"),
    ("a sheet where a head fits as well", said(0.1, other=like(0.9, 0.95, 2.0)), "cannot_tell"),
    ("a sheet that would fit as well with a head's depth", said(0.1, other=like(0.1, 0.9, 0.0), deepened=deep(25.0, 2.0, 1.1)), "cannot_tell"),
    ("a sheet that would fit clearly worse", said(0.1, other=like(0.1, 0.9, 0.0), deepened=deep(25.0, 6.0, 1.15)), "flat"),
    ("a sheet that would fit steadily but hardly worse", said(0.1, other=like(0.1, 0.9, 0.0), deepened=deep(25.0, 6.0, 1.149)), "cannot_tell"),
    ("the same if it turned by 35 degrees even as a head", said(0.1, other=like(0.1, 0.9, 0.0), deepened=deep(35.0, 6.0, 1.1)), "flat"),
    ("one that turned by 65 degrees, and 35 as a head", said(0.1, turn=65.0, other=like(0.1, 0.9, 0.0), deepened=deep(35.0, 1.0, 1.0)), "flat"),
    ("by 64.96", said(0.1, turn=64.96, other=like(0.1, 0.9, 0.0), deepened=deep(35.0, 1.0, 1.0)), "cannot_tell"),
    ("by 80, but 34.96 as a head", said(0.1, turn=80.0, other=like(0.1, 0.9, 0.0), deepened=deep(34.96, 1.0, 1.0)), "cannot_tell"),
    ("depth the wrong way round", said(-0.38, -0.92, other=like(1.0, 0.95, 9.0)), "cannot_tell"),
):
    fails += got != want
    print("ok  " if got == want else "FAIL", f"{name}: {got}")
# one camera's lens or film is broken: the other's result stands
kept = h.look, h.measure
twelve = [(a, np.zeros((1008, 568, 3), np.uint8), x) for a, _, x in views(head, 60, n=12)]
flat = {"views": 12, "degrees": 55.0, "relief": 0.10, "match": 0.9, "error": 0.001}
whole = {"fx": 700, "fy": 700, "cx": 284, "cy": 504}


def asked(rear, broken=()):
    h.look = lambda path: twelve if os.path.basename(path) not in broken else 1 / 0
    h.measure = lambda v, k: (flat, None)
    with open(os.path.join(d, "capture.json"), "w") as f:
        json.dump({"intrinsics": whole, "frame": {"width": 568, "height": 1008}, "cameras": rear}, f)
    keep, sys.stdin = sys.stdin, io.StringIO(json.dumps({"dir": d, "films": films}))
    keep_err, sys.stderr = sys.stderr, io.StringIO()
    try:
        got = h.main()
    finally:
        sys.stdin, sys.stderr = keep, keep_err
    return got["status"], {c: q["status"] for c, q in got["cameras"].items()}


os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work"), exist_ok=True)
with tempfile.TemporaryDirectory(dir=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work")) as d:
    films = {"front": os.path.join(d, "a.mp4"), "back": os.path.join(d, "b.mp4")}
    for path in films.values():
        open(path, "w").close()
    lens = lambda k, at="back": [{"position": at, "width": 600, "height": 1008, "intrinsics": k}]
    for name, got, want in (
        ("a partial rear lens", asked(lens({"fx": 500})), ("flat", {"front": "flat", "back": "cannot_tell"})),
        ("a rear lens that is no matrix", asked(lens([1, 2])), ("flat", {"front": "flat", "back": "cannot_tell"})),
        ("no rear lens", asked([]), ("flat", {"front": "flat", "back": "cannot_tell"})),
        ("a partial front one beside the recording's own", asked(lens({"fx": 500}, "front")), ("flat", {"front": "flat", "back": "cannot_tell"})),
        ("both whole", asked(lens(whole)), ("flat", {"front": "flat", "back": "flat"})),
        ("a rear film that cannot be measured", asked(lens(whole), ("b.mp4",)), ("flat", {"front": "flat", "back": "error"})),
        ("a front film that cannot", asked(lens(whole), ("a.mp4",)), ("flat", {"front": "error", "back": "flat"})),
        ("neither film", asked(lens(whole), ("a.mp4", "b.mp4")), ("error", {"front": "error", "back": "error"})),
    ):
        fails += got != want
        print("ok  " if got == want else "FAIL", f"{name}: {got}")
h.look, h.measure = kept
print("FAILED" if fails else "HEAD3D OK")
sys.exit(bool(fails))
