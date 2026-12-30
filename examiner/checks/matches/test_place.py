"""The phone's place from its codes, on a made-up phone, mirror and person.

.venv/bin/python -m checks.matches.test_place"""
import numpy as np

from checks.matches import place

bad = 0


def check(ok, says):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", says)


rng = np.random.default_rng(3)
SCREEN, LENS = place.PHONES["iPhone17,3"]
K = np.array([[700.0, 0, 365], [0, 700, 630], [0, 0, 1]])
OVER = K.copy()
OVER[0, 2] = 719 - K[0, 2]
CODES = np.array([[x, y] for y in (0.051, 0.014, -0.014, -0.051) for x in (-0.02, 0.02)])
ASKEW = place.turned(np.radians([1.2, 2.1, 0.0]))


def glass(a, b, far):
    n = np.array([a, b, 1.0])
    return n / np.linalg.norm(n), far


def seen(x, k):
    p = x @ k.T
    return p[:, :2] / p[:, 2:]


def codes(n, far, noise=0.2):
    p = np.c_[CODES, np.zeros(len(CODES))] @ np.diag([-1.0, -1, 1]) + SCREEN
    return seen(p - 2 * np.outer(p @ n - far, n), K) + rng.normal(size=CODES.shape) * noise


def both(x, n, far, moved=(0, 0, 0)):
    """The person at x, behind the phone in the front camera's axes: in the turned-over mirror picture, and `moved` in the back camera's"""
    a = (x - 2 * np.outer(x @ n - far, n)) * [-1, 1, 1]
    b = ((x + moved - LENS) * [-1, 1, -1]) @ ASKEW.T
    return seen(a, OVER) + rng.normal(size=(len(x), 2)) * 0.3, seen(b, K) + rng.normal(size=(len(x), 2)) * 0.3


where = [glass(a, b, far) for a, b, far in zip(rng.uniform(-0.3, 0.3, 12), rng.uniform(-0.2, 0.2, 12), rng.uniform(0.25, 0.5, 12))]
found = [place.mirror(CODES, codes(*g), K, SCREEN) for g in where]
check(max(np.degrees(np.arccos(min(1, f[0] @ g[0]))) for f, g in zip(found, where)) < 0.3 and max(abs(f[1] / g[1] - 1) for f, g in zip(found, where)) < 0.01, "the codes tell the mirror to 0.3 degrees and a hundredth of its distance")
check(place.mirror(CODES, codes(*where[0]) + rng.normal(size=CODES.shape) * 12, K, SCREEN)[2] > 2 * place.MISFIT[0], "marks that are not a phone's are noticed")
person = rng.normal(size=(12, 90, 3)) * [0.15, 0.25, 0.08] + [0, 0.1, -0.6]
some = [(*both(x, *g), OVER, K, *f[:2]) for x, g, f in zip(person, where, found)]
turn = place.askew(some, LENS)
check(np.degrees(np.linalg.norm(turn - ASKEW)) < 0.3, "one turn of the back lens for all instants is found")
off = lambda s, t: 700 * np.abs(place.off(*s[:4], *place.pair(*s[4:], LENS, t)))
check(np.median([np.median(off(s, turn)) for s in some]) < 2, f"then matches of one instant fit: {np.median([np.median(off(s, turn)) for s in some]):.1f} pixels")
for how, by, least in (("sideways", (0.06, 0, 0), 10), ("up", (0, -0.06, 0), 10)):
    moved = [(*both(x, *g, by), OVER, K, *f[:2]) for x, g, f in zip(person[6:], where[6:], found[6:])]
    e = np.median([np.median(off(s, turn)) for s in moved])
    check(e > least, f"a person 6 cm {how} in one of the two does not: {e:.0f} pixels")
check(place.askew([(a, b + [120, 60], *r) for a, b, *r in some], LENS) is None, "a turn larger than a phone's can be is not taken for one")
check(place.askew([], LENS) is None and place.askew(some[:2], LENS) is None, "too few instants tell no turn")
t = np.arange(100) / 60
places = {10: where[0], 20: where[1], 90: where[2]}
check(place.between(places, t, 10) is where[0] and 0 < place.between(places, t, 15)[1] and place.between(places, t, 50) is None and place.between(places, t, 5) is None, "between two places near in time it is in between, else unknown")
raise SystemExit(bad > 0)
