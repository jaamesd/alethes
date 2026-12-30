"""The camera's own noise: found on a face this sensor filmed, not on one put into the picture, and never claimed without a reference.

.venv-vitals/bin/python test_camnoise.py"""
import os
import tempfile

import cv2
import numpy as np

os.environ["ALETHES_FINGERPRINTS"] = tempfile.mkdtemp(dir=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work"))
from checks.noise import check as C

results, SHAPE = [], (960, 540)


def check(name, ok, said=""):
    results.append(ok)
    print("ok  " if ok else "FAIL", name, said)


def scene(rng):
    x = cv2.GaussianBlur(rng.normal(0, 1, SHAPE).astype(np.float32), (0, 0), 40)
    return 120 + 35 * x / np.abs(x).max()


def frames(rng, sensor, n, pasted=None):
    """grey pictures by one sensor of a moving scene; `pasted` puts a clean face over the oval, with noise of its own"""
    big = scene(rng)
    for i in range(n):
        g = np.roll(big, (3 * i, 2 * i), (0, 1)) * (1 + 0.012 * sensor) + rng.normal(0, 1.6, SHAPE)
        if pasted is not None:
            g = np.where(pasted > 0, np.roll(big, (-5 * i, 4 * i), (0, 1)) + rng.normal(0, 1.9, SHAPE), g)
        yield np.clip(np.round(g), 0, 255).astype(np.float32)


def learnt(pictures):
    num, den = np.zeros(SHAPE, np.float32), np.zeros(SHAPE, np.float32)
    for g in pictures:
        num += C.residual(g) * g
        den += g * g
    return num, den


def on(pictures, k, area):
    k = C.spike(k)
    k /= k.std()
    nulls, a, rows = [np.roll(k, s, (0, 1)) for s in C.FAR], area > 0, []
    for g in pictures:
        w = C.residual(g) * g
        rows.append([float((w * k)[a].sum()), float((w[a] ** 2).sum()), float(a.sum()), *(float((w * n)[a].sum()) for n in nulls)])
    return C.strength(rows)


rng = np.random.default_rng(2)
one, two = (rng.normal(0, 1, SHAPE).astype(np.float32) for _ in range(2))
face = cv2.ellipse(np.zeros(SHAPE, np.uint8), (270, 480), (120, 170), 0, 0, 360, 1, -1)
first, second, foreign = (learnt(frames(np.random.default_rng(s), q, 24)) for s, q in ((10, one), (11, one), (12, two)))
z = C.alike(C.pattern(*first), C.pattern(*second))
check("two films by one camera share a pattern", z > C.SAME_CAMERA, f"{z:.0f} spreads")
z = C.alike(C.pattern(*first), C.pattern(*foreign))
check("films by two cameras do not", z < 8, f"{z:.1f} spreads")
moved = learnt(np.roll(g, (23, 37), (0, 1)) for g in frames(np.random.default_rng(11), one, 24))
check("nor does the same film moved by some pixels", C.alike(C.pattern(*first), C.pattern(*moved)) < 8)
real, C.pattern, C.alike = (C.pattern, C.alike), lambda num, den: float(num[0]), lambda a, b: 99.0 if (a, b) in ((0.0, 1.0), (1.0, 2.0)) else 3.0
found = C.same_camera(0.0, [(np.float64([v]), np.float64([1])) for v in (2, 5, 1)])[0]
C.pattern, C.alike = real
check("a film too weak alone counts once a clear one vouches for it, a stranger never does", found == [99.0, 99.0], f"{len(found)} of 3")
ref = C.pattern(first[0] + second[0], first[1] + second[1])
own, rest = (on(frames(np.random.default_rng(20), one, 30), ref, a) for a in (face, 1 - face))
check("a face this camera filmed carries it", C.judge(own, rest, 2)[0] == "supports", f"face {own[0]:.0f}, beside it {rest[0]:.0f}, chance {own[2]:.1f}")
own, rest = (on(frames(np.random.default_rng(20), one, 30, face), ref, a) for a in (face, 1 - cv2.dilate(face, np.ones((9, 9), np.uint8))))
result, said, speaks = C.judge(own, rest, 2, (own[0], 40.0))
check("a face put into its picture does not", result != "supports" and speaks and "not on the face" in said, f"face {own[0]:.1f}, beside it {rest[0]:.0f}")
check("nothing is claimed without another recording", C.judge(own, rest, 0)[0] == "not_enough_evidence" and "no other recording" in C.judge(own, rest, 0)[1])
check("nor without a face", C.judge(None, rest, 2)[0] == "not_enough_evidence")
real, beside = (40.0, 3.7, 1.2, 100.0), (242.0, 7.0, 3.5, 1200.0)
check("nor a face with a part put in", C.judge(real, beside, 5, (30.0, 42.0), 0.2)[0] != "supports" and "part of the face" in C.judge(real, beside, 5, (30.0, 42.0), 0.2)[1])
swapped = C.judge(real, beside, 5, (2.1, 28.0), 0.98, back=True)
check("a face swapped in live is held against the film", swapped[0] == "contradicts" and swapped[2] and C.judge(real, beside, 5, (30.0, 42.0), 0.3)[0] == "contradicts")
weak = C.judge((13.0, 2.0, 1.4, 38.0), beside, 5, (13.0, 36.0), 0.01, back=True)
check("one that lets some of the noise through is not confirmed, and that is said", weak[0] == "not_enough_evidence" and weak[2] and "weaker" in weak[1])
check("in front, where real faces vary more, weaker alone says nothing", C.judge(real, beside, 5, (24.0, 48.0), 0.0)[0] == "supports")
check("real faces at the back are confirmed", all(C.judge((25.0, 3.0, 1.0, 74.0), beside, 5, (share * 40, 40.0), gone, back=True)[0] == "supports" for share, gone in ((0.648, 0.026), (0.68, 0.031), (0.87, 0.0))))
check("a few wrong patches do not cost a real face its mark", C.judge(real, beside, 5, (61.0, 48.0), 0.016)[0] == "supports")
check("where it cannot tell it stays silent", not any(C.judge(*q)[2] for q in ((own, rest, 0), (None, rest, 2), (own, (20.0, 1.0, 1.0, 400.0), 2), ((3.0, 0.6, 1.5, 25.0), (120.0, 3.0, 2.0, 1500.0), 2, (3.0, 8.0)))))
C.keep("", "a" * 64, "Phone-1", first)
C.keep("", "b" * 64, "Phone-1", second)
check("a recording nobody accepted vouches for none", not list(C.earlier("a" * 64, "Phone-1", SHAPE)))
C.accept("b" * 64)
got = list(C.earlier("a" * 64, "Phone-1", SHAPE))
mine = C.pattern(*first)
check("a copy of the same film proves nothing", C.same_camera(mine, [first])[0] == [])
g_ = np.random.default_rng(5)
base, film, again = (g_.normal(0, 1, (400, 300)) for _ in range(3))
check("two films of one camera are no copies, the same one made anew is", not C.copied(0.3 * base + film, 0.3 * base + again) and C.copied(0.3 * base + film, 0.3 * base + film + 1.2 * again))
check("a recording is never compared with itself", len(got) == 1 and C.alike(C.pattern(*got[0]), C.pattern(*second)) > 200)
noisy = lambda q, seed: (q[0] + (q[1] + 1) * np.random.default_rng(seed).normal(0, 5 * (q[0] / (q[1] + 1)).std(), q[0].shape).astype(np.float32), q[1])  # nearly as unlike as two real films of one phone are
films = noisy(first, 1), noisy(second, 2), noisy(second, 3)
counts = [len(C.same_camera(C.pattern(*films[0]), q)[0]) for q in ([films[1]], [films[1], films[1]], [films[1], films[2]])]
check(f"a film sent twice counts once, and two films twice {counts}", counts == [1, 1, 2])
C.keep("", "b" * 64, "Phone-1", second)
check("a recording examined again vouches only once accepted again", not list(C.earlier("a" * 64, "Phone-1", SHAPE)))
C.keep("", "b" * 64, "Phone-1-back", first)
now_ = __import__("time").time()
os.utime(os.path.join(C.STORE, "Phone-1-back", "b" * 64 + ".npz"), (now_ - 900, now_ - 900))
C.accept("b" * 64, now_ - 600)
check("a pattern left from an earlier examination is not accepted with the new one", len(list(C.earlier("a" * 64, "Phone-1", SHAPE))) == 1 and not list(C.earlier("a" * 64, "Phone-1-back", SHAPE)))
C.revoke("b" * 64)
check("and no longer when that is withdrawn", not list(C.earlier("a" * 64, "Phone-1", SHAPE)))
C.accept("b" * 64)
other = learnt(frames(np.random.default_rng(11), one, 12))
C.keep("", "b" * 64, "Phone-1", other, True)
check("learnt from before the loop filters it vouches only once accepted as well", not list(C.earlier("a" * 64, "Phone-1", SHAPE)))
C.accept("b" * 64)
got = list(C.earlier("a" * 64, "Phone-1", SHAPE))
check("then in place of the one learnt from the pictures as decoded", len(got) == 1 and got[0].who["id"] == "b" * 64 and got[0].who["undone"] and not list(C.earlier("b" * 64, "Phone-1", SHAPE)))
old = C.stored(os.path.join(C.STORE, "Phone-1", "b" * 64 + ".npz"), SHAPE)
check("which stays for the reports that name it", "undone" not in old.who and old.who["sha256"] != got[0].who["sha256"] and all(np.allclose(C.together_from([q.who], "Phone-1", SHAPE)[0], q[0] / q[1].mean()) for q in (old, got[0])))
C.revoke("b" * 64)
check("and both are withdrawn together", not list(C.earlier("a" * 64, "Phone-1", SHAPE)))
C.accept("b" * 64)
check("nor with another model's", not list(C.earlier("a" * 64, "Phone-2", SHAPE)))


def sums(due, got, grid=(4, 4)):
    """one entry of (match, energy, due, cells) a unit, energy one, for every pooling alike"""
    n = C.ACROSS * C.DOWN + grid[0] * grid[1]
    p = np.stack([np.broadcast_to(np.asarray(v, float), n) for v in (got, 1.0, due, 1.0)], -1)
    return [p] * len(C.POOLS), grid


N = C.ACROSS * C.DOWN
check("as much as is due is found", (C.states(*sums(12, 11)) == 1).all())
check("nothing where much is due is missing, on the face only", (C.states(*sums(12, 0.5))[:N] == -1).all() and (C.states(*sums(12, 0.5))[N:] == 0).all())
got = np.full(N + 16, 11.0)
got[[13, 14]] = 0
st = C.states(*sums(12, got))
check("a small part that lacks it does not hide in a face that has it", (st[[13, 14]] == -1).all() and (np.delete(st, [13, 14]) == 1).all())
check("half of what is due is neither", (C.states(*sums(12, 4)) == 0).all())
check("patches too weak alone decide together", (C.states(*sums(5, 0))[:N] == -1).all() and (C.states(*sums(3.5, 3)) != -1).all())
upper = np.r_[np.arange(N) < 8, np.zeros(16)]
check("but the whole face together never says found, or a part put in would pass", (C.states(*sums(1.5, 1.5 * upper))[:N] != 1).all())
weak = np.full(N + 16, 6.0)
weak[[0, 5, 10, 15]] = 0.3
check("the weakest patches of a real face are not called missing for being left over", (C.states(*sums(6, weak))[:N] != -1).all())
due = np.zeros(N + 16)
check("where nothing is due nothing is said", (C.states(*sums(due, 0)) == 0).all())
flat, grain = np.full(SHAPE, 150, np.float32), np.clip(150 + np.random.default_rng(3).normal(0, 40, SHAPE), 7, 244).astype(np.float32)
calm, busy, burnt = (C.expected(C.looks(g, None)[0]).mean() for g in (flat + np.random.default_rng(4).normal(0, 1.5, SHAPE).astype(np.float32), grain, np.full(SHAPE, 255, np.float32)))
check("less is due in texture, and nothing where the picture is burnt out", calm > 1.5 * busy and burnt == 0, f"{calm:.3f}, {busy:.3f}, {burnt:.3f}")
m = np.zeros((478, 2))
turn = np.linspace(0, 2 * np.pi, len(C.OVAL), endpoint=False)
m[C.OVAL] = np.c_[270 + 120 * np.sin(turn), 480 - 170 * np.cos(turn)]
m[33], m[263] = (210, 440), (330, 440)
unit, head = C.patches(m, 64, 36, 15)
moved, _ = C.patches(m + [45, 30], 64, 36, 15)
inside = lambda u: np.where(u < N, u, -1)
check("the face's patches move with it", (inside(unit)[:-2, :-3] == inside(moved)[2:, 3:]).all() and set(range(N)) - {0, 3, 16, 19} <= set(unit.ravel()))
check("and its frame lies where the face is", np.allclose(head, [150 / 540, 310 / 960, 240 / 540, 0, 0, 340 / 960], atol=0.02))
rows = [{"t": i / 10, "outline": [[0, 0]], "head": head} for i in range(60)]
one = np.concatenate([p[None] for p in sums(1, 1)[0][:1]] * 60)
late = one.copy()
late[30:, :N, 2] = late[30:, :N, 0] = 0
q = C.series(rows, late, (4, 4))
check("the line stops where too little is due to tell", q["face"][2] is not None and q["face"][-1] is None and q["rest"][-1] is not None)

# what the codec did to a film
h, w = 70, 124  # as stored: neither side a whole number of blocks
q, taken = (np.arange(9 * 16).reshape(9, 16) % 60).astype(np.uint8), np.random.default_rng(6).integers(-9, 9, (h, w), np.int8)
light = np.random.default_rng(7).uniform(50, 60, (h, w)).astype(np.float32)
ways = ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE))
turn_ = lambda x, r: x if r is None else cv2.rotate(x, r)
shown = {t: (C.undone(turn_(light, r), (q, taken, 8, 2.0), t), C.worth((q, taken, 8, 2.0), t)) for t, r in ways}
check("a finer quantiser counts for more, and none for nothing", (np.diff(C.WORTH[:30]) < 0.01).all() and C.WORTH.min() > 0 and shown[0][1].min() > 0)
check("a block's worth lies where the block is", all(shown[0][1][8 * y + 3, 8 * x + 2] == C.WORTH[min(max(q[y, x], 1), 50) - 1] for y, x in ((0, 0), (3, 9), (8, 15))))
check("what the loop filters took is given back", np.array_equal(shown[0][0], light + 2 * taken.astype(np.float32)))
check("also in a film that is shown turned", all(np.array_equal(shown[t][n], turn_(shown[0][n], r)) for t, r in ways for n in (0, 1)))


def unread(f):
    try:
        f()
    except C.Unread:
        return True
    return False


check("another picture's size is not taken for it", unread(lambda: C.undone(light.T, (q, taken, 8, 2.0), 0)))
home = os.environ["ALETHES_FINGERPRINTS"]
tool, film = os.path.join(home, "tool"), os.path.join(home, "film.mp4")
out = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*"mp4v"), 30, SHAPE[::-1])
sensor = np.random.default_rng(2).normal(0, 1, SHAPE).astype(np.float32)  # the first camera's
for g in frames(np.random.default_rng(30), sensor, 6):
    out.write(np.repeat(g.astype(np.uint8)[..., None], 3, 2))
out.release()
told = [(np.random.default_rng(n).integers(10, 40, (120, 68), np.uint8), np.random.default_rng(50 + n).integers(-2, 3, SHAPE, np.int8)) for n in range(6)]


def says(pictures, code=0, cut=None):
    with open(tool + ".raw", "wb") as f:
        f.write((np.int32([68, 120, 8, SHAPE[1], SHAPE[0], 0]).tobytes() + b"".join(q.tobytes() + x.tobytes() for q, x in pictures))[:cut])
    with open(tool, "w") as f:
        f.write(f"#!/bin/sh\ncat '{tool}.raw'\nexit {code}\n")
    os.chmod(tool, 0o755)


C.BLOCKS = os.path.join(home, "none")
check("without the tool nothing is told", unread(lambda: list(C.codec(film))))
C.BLOCKS = tool
says(told)
check("what it tells is taken as told", all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == 8 and abs(a[3] - 255 / 219) < 1e-9 for a, b in zip(C.codec(film), told)) and len(list(C.codec(film))) == 6)
broken = []
for how in ({"code": 5}, {"cut": 0}, {"cut": 2000000}):
    says(told, **how)
    broken.append(unread(lambda: list(C.codec(film))))
says(told[:4])
check("not from one that failed, was silent, stopped in a picture or before the film did", all(broken) and unread(lambda: list(C.weighed(film, 1, read=True))), str(broken))
says(told)
plain, read_ = list(C.noises(film, 1)), list(C.weighed(film, 1, read=True))
check("each picture is given back what was taken from it, and comes with the worth of its own blocks", len(plain) == len(read_) == 6 and all(np.allclose(b[2], a[2] + x * np.float32(255 / 219)) and np.array_equal(b[4], C.worth((q, x, 8, 1.0), 0)) and np.array_equal(b[3], C.residual(b[2]) * b[2]) for a, b, (q, x) in zip(plain, read_, told)))
check("and with nothing when it is not asked for", all(q[4] is None for q in C.weighed(film, 1)))
real = cv2.VideoCapture


class Tall:
    """the same film, said to be large enough for pictures to be left out"""
    def __init__(self, path):
        self.cap = real(path)

    def get(self, what):
        return 2160.0 if what == cv2.CAP_PROP_FRAME_HEIGHT else self.cap.get(what)

    def __getattr__(self, name):
        return getattr(self.cap, name)


cv2.VideoCapture = Tall
few = list(C.weighed(film, 3, read=True))
cv2.VideoCapture = real
check("also where pictures are left out", len(few) == 2 and np.array_equal(few[1][2], read_[3][2]) and np.array_equal(few[1][4], read_[3][4]))


def coarse(rng, sensor, n, spoilt):
    """pictures of which the codec left little in every other block, and what it says of them"""
    for g in frames(rng, sensor, n):
        bad = np.kron(rng.integers(0, 2, (120, 68)), np.ones((8, 8)))[:, :SHAPE[1]] > 0
        yield np.clip(np.where(bad, cv2.GaussianBlur(g, (0, 0), 1.2) + rng.normal(0, spoilt, SHAPE), g), 0, 255).astype(np.float32), np.where(bad[::8, ::8], 36, 16)


k = C.spike(ref)
k /= k.std()
sums_ = np.zeros((3, 2, 2))
shifted = np.roll(k, C.FAR[0], (0, 1))
for g, blocks in coarse(np.random.default_rng(40), sensor, 16, 3.0):
    w = C.residual(g) * g
    for n, x in enumerate((w, w * C.worth((blocks, np.zeros(SHAPE, np.int8), 8, 1.0), 0))):
        sums_[:, n, 0] += (x * k).sum(), (x * x).sum(), (x * shifted).sum()
z = sums_[0, :, 0] / np.sqrt(sums_[1, :, 0])
c = sums_[2, :, 0] / np.sqrt(sums_[1, :, 0])
check("weighed, more of the pattern shows where the codec spared it, and chance stays chance", z[1] > 1.15 * z[0] and np.abs(c).max() < 5, f"{z[0]:.0f} to {z[1]:.0f} spreads, chance {c[0]:.1f} and {c[1]:.1f}")


class Still:
    """a face finder that sees the face above in every picture"""
    def __call__(self, im):
        return np.c_[m, np.zeros(len(m))]


m[m.sum(1) == 0] = (270, 480)
finder, C.solid.FaceFinder = C.solid.FaceFinder, Still
says([(np.full((120, 68), 45 if n % 3 else 14, np.uint8), np.zeros(SHAPE, np.int8)) for n in range(6)])
(rows_, a, _), (rows_c, c, _), (_, b, _) = C.measure(film, ref), C.measure(film, ref, True), C.measure(film, ref, back=True)
check("the quantisers alone change nothing but the match they weigh", rows_ == rows_c and np.array_equal(a, c[..., :4]) and a.shape[-1] == 4 and c.shape[-1] == 6 and not np.allclose(c[..., 4] / np.sqrt(c[..., 5]), c[..., 0] / np.sqrt(c[..., 1])))
check("what is due goes by the camera", np.array_equal(a[..., [0, 1, 3]], b[..., [0, 1, 3]]) and not np.allclose(a[..., 2], b[..., 2]))
says([(np.full((120, 68), 16, np.uint8), np.zeros(SHAPE, np.int8))] * 6)
b = C.measure(film, ref, True)[1]
check("and blocks that all count one weigh nothing", np.allclose(b[..., [4, 5]], b[..., [0, 1]]))
C.solid.FaceFinder = finder


def by_blocks(due, got, weighed):
    """as sums() above, and what the match is as the blocks weigh it"""
    p, g = sums(due, got)
    return [np.concatenate([q, np.stack([np.broadcast_to(np.asarray(weighed, float), len(q)), np.ones(len(q))], -1)], -1) for q in p], g


check("what shows once weighed is found", (C.states(*sums(12, 3)) == 0).all() and (C.states(*by_blocks(12, 3, 7)) == 1).all())
check("but what is missing stays so, whatever the quantisers say", (C.states(*by_blocks(12, 0.5, 2.5))[:N] == -1).all() and (C.states(*by_blocks(12, 3, 0.1)) == 0).all())
# what the back camera confirms
import io
import sys


def finding(got, back):
    """what the job says of a face whose patches match by `got` where 12 are due"""
    kept_ = {n: getattr(C, n) for n in ("learn", "same_camera", "keep", "measure")}, sys.stdin
    row = {"t": 0.0, "run": 0, "outline": [[0, 0]], "head": head, "face": [30.0, 1.0, 1e5] + [0.5] * 6, "rest": [90.0, 1.0, 9e5] + [0.5] * 6}
    p, g = sums(12, np.r_[got, np.full(16, 11.0)])
    C.learn, C.same_camera, C.keep, C.measure = lambda *a, **k: first, lambda *a, **k: ([50.0], *first), lambda *a: None, lambda *a: ([row], p[0][None], g)
    sys.stdin = io.StringIO(json.dumps({"dir": home, "film": film, **({"camera": "back"} if back else {})}))
    try:
        return [q["result"] for q in C.main()["signals"]]
    finally:
        sys.stdin = kept_[1]
        for n, f in kept_[0].items():
            setattr(C, n, f)


import json
whole_, part = np.full(N, 9.0), np.r_[np.full(N // 2, 11.0), np.full(N // 2, 2.0)]
check("both cameras confirm a face that has what is due", finding(whole_, False) == finding(whole_, True) == ["supports"])
said_ = [finding(q, back) for q in (part, np.zeros(N)) for back in (True, False)]
check(f"both object to a face without it, and the back one does not confirm half of it {said_}", said_[2:] == [["contradicts"]] * 2 and said_[0] and "supports" not in said_[0])
# an old recording learnt anew
from shared import made
d = os.path.join(home, "r" * 64)
os.makedirs(os.path.join(d, "work"))
os.rename(film, os.path.join(d, "work", "film.mp4"))
film = os.path.join(d, "work", "film.mp4")
for name, what in (("capture.json", {"device_model": "Phone-9"}), ("report.json", {"noise": {"made_from": {"film": made.of(film)}}})):
    with open(os.path.join(d, name), "w") as f:
        json.dump(what, f)
C.keep("", "r" * 64, "Phone-9", first)
C.keep("", "r" * 64, "Phone-9-back", first)
says(told)
which = lambda: [q.who.get("undone", False) for m_ in ("Phone-9", "Phone-9-back") for q in C.earlier("a" * 64, m_, SHAPE)]
C.relearn(d)
check("a recording that never was accepted is not learnt anew", which() == [])
C.accept("r" * 64)
C.relearn(d)
check("an accepted one is, and still vouches; its other camera, whose film is not told of, stays as it was", which() == [True, False])
with open(film, "ab") as f:
    f.write(b"0")
os.remove(os.path.join(C.STORE, "Phone-9", "r" * 64 + ".undone.ok"))
C.relearn(d)
check("not from another film than the report's", which() == [False, False])
import shutil
shutil.rmtree(os.environ["ALETHES_FINGERPRINTS"])
print(f"{sum(results)}/{len(results)} passed")
raise SystemExit(not all(results))
