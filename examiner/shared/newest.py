"""The newest pattern in each mirror frame, half drawn or not.

A code has to be whole to be read, but every code is known once the recording is
in: a frame's light over the code's squares is a mixture of the codes on screen
while it was exposed. A code shown long after the frame cannot be in it, so the
same fit on such codes says how large a coincidence gets.

The screen lights from the top down, and an app may write a new code into the
lines still to come: the newest code is then in a few lines of squares only,
under the one before it. So those are also looked at by themselves.
"""
import numpy as np

from shared import rigid

try:
    import segno
except ImportError:
    segno = None

MODULES = 21
MASKS = 8
MIN_Z = 6.0
MIN_Z_PART = 8.0        # in a few lines of a code
MIN_SHARE = 0.05
MARGIN_Z = 1.5          # over the strongest impossible code
OLDEST_MS = 160.0       # nothing on screen is older
LIGHT_MS = 12.0         # a frame gathers light for this long after it starts, and a code may come on meanwhile
MIN_FRAMES = 20
SAMPLED = (np.arange(MODULES) + 0.5) / MODULES - 0.5
_y, _x = np.mgrid[:MODULES, :MODULES] / MODULES - 0.5
FLAT = np.c_[np.ones(MODULES ** 2), _x.ravel(), _y.ravel()]
# finders, format and timing are alike in every code, so they say nothing about which one this is
DATA = np.ones((MODULES, MODULES), bool)
DATA[:9, :9] = DATA[:9, -8:] = DATA[-8:, :9] = DATA[6] = DATA[:, 6] = False
DATA = DATA.ravel()
_line = np.repeat(np.arange(MODULES), MODULES)
# all of a code, and six lines of it at a time where most squares tell codes apart
PARTS = [DATA] + [DATA & (_line >= a) & (_line < a + 6) for a in (9, 11, 13, 15)]


def points(layout):
    """Where the squares of the upper and the lower code are, in layout units."""
    return [np.array([[cx + x * s, cy - y * s] for y in SAMPLED for x in SAMPLED]) for (cx, cy), s in zip(layout.centres, layout.sides)]


def sample(frame, h, where):
    """Linear light at every square of both codes; NaN outside the picture."""
    import cv2
    out = []
    for p in where:
        q = rigid.apply_h(h, p).astype(np.float32)
        x0, y0 = np.floor(np.maximum(q.min(axis=0) - 3, 0)).astype(int)
        x1, y1 = np.ceil(q.max(axis=0) + 4).astype(int)
        part = frame[y0:y1, x0:x1]
        if part.size == 0:
            out.append(np.full(len(p), np.nan))
            continue
        light = cv2.GaussianBlur((part.astype(np.float32) / 255) ** 2.2, (3, 3), 0).max(axis=2)
        out.append(cv2.remap(light, q[:, 0] - np.float32(x0), q[:, 1] - np.float32(y0), cv2.INTER_LINEAR, borderValue=np.nan).ravel())
    return np.array(out)


def codes(text):
    """The light squares of a code under each of the eight masks; which one the
    phone's generator picked is not in the text."""
    make = lambda k: segno.make_qr(text, error="l", version=1, mask=k, boost_error=False).matrix
    return np.array([[1.0 - v for row in make(k) for v in row] for k in range(MASKS)])


def fit(y, lit, use):
    """Each code's part of the light, and how many standard errors it is from none."""
    a = np.c_[lit[:, use].T, FLAT[use]]
    inv = np.linalg.pinv(a.T @ a)
    c = inv @ (a.T @ y[use])
    r = y[use] - a @ c
    s2 = (r @ r) / max(1, use.sum() - a.shape[1])
    n = len(lit)
    return c[:n], c[:n] / np.sqrt(np.maximum(1e-12, np.diag(inv)[:n] * s2))


def added(y, lit, use, more):
    """How many standard errors each of `more` is from none when it alone joins `lit` in the fit."""
    q, _ = np.linalg.qr(np.c_[lit[:, use].T, FLAT[use]])
    r, m = y[use] - q @ (q.T @ y[use]), more[:, use].T
    m = m - q @ (q.T @ m)
    size = np.maximum((m * m).sum(axis=0), 1e-12)
    along = m.T @ r
    s2 = np.maximum(r @ r - along ** 2 / size, 1e-12) / max(1, use.sum() - q.shape[1] - 1)
    return along / np.sqrt(size * s2)


def find(frame_ms, lights, slots):
    """For each frame the position of the newest slot whose code is in it, or
    None; `lights` holds sample() or None per frame."""
    out = [None] * len(frame_ms)
    seen = [i for i, v in enumerate(lights) if v is not None]
    if segno is None or len(seen) < MIN_FRAMES or not slots or "symbol" not in slots[0]:
        return out, {"status": "skipped"}
    start = np.array([s["t_ms"] for s in slots], float)
    symbol = np.array([s["symbol"] for s in slots])
    of = [np.flatnonzero(symbol == w) for w in (0, 1)]
    # where the lower code stays, the upper always has the newest
    stays = any(s.get("qr2") for s in slots)
    places, ahead = ((0,), LIGHT_MS) if stays else ((0, 1), 0.0)
    made = {}

    def shown(k):
        if k not in made:
            made[k] = codes(slots[k]["qr"])
        return made[k]

    def near(i, w, late=0.0):
        t = start[of[w]]
        return of[w][(t > frame_ms[i] - OLDEST_MS + late) & (t <= frame_ms[i] + ahead + late)]

    # which mask each code wears: the one that explains the most, over the frames that could show it
    score = {}
    for i in seen:
        for w in places:
            y = lights[i][w]
            use = np.isfinite(y) & DATA
            if use.sum() < 0.8 * DATA.sum():
                continue
            flat, *_ = np.linalg.lstsq(FLAT[use], y[use], rcond=None)
            r = y[use] - FLAT[use] @ flat
            for k in near(i, w):
                m = shown(k)[:, use]
                m = m - m.mean(axis=1, keepdims=True)
                score[k] = score.get(k, 0) + np.maximum(0, m @ r / (np.linalg.norm(m, axis=1) * max(np.linalg.norm(r), 1e-9))) ** 2
    mask = {k: int(np.argmax(v)) for k, v in score.items()}
    found, chance = [], [[] for _ in PARTS]
    for i in seen:
        for w in places:
            y, mine, later = lights[i][w], near(i, w), near(i, w, 600.0)
            if len(mine) < 3:
                continue
            lit = np.array([shown(k)[mask.get(k, 0)] for k in mine])
            # as many as the real ones, and given the same choice among masks
            other = np.concatenate([shown(k) for k in later]) if len(later) else ()
            for p, part in enumerate(PARTS):
                use = np.isfinite(y) & part
                if use.sum() < 0.8 * part.sum():
                    continue
                c, z = fit(y, lit, use)
                whole = max(c[c > 0].sum(), 1e-9)
                found += [(i, k, v / whole, s, p) for k, v, s in zip(mine, c, z)]
                old = lit[c > MIN_SHARE * whole]
                if len(old) and len(other):
                    chance[p].append(added(y, old, use, other).max())
    if len(chance[0]) < MIN_FRAMES:
        return out, {"status": "skipped", "why": "too few frames"}
    # one bar for all: more parts give chance more tries, and the few squares of one are easier to match by it
    top = float(max(max(v) for v in chance if v))
    need = [max(MIN_Z if p == 0 else MIN_Z_PART, top + MARGIN_Z) for p in range(len(PARTS))]
    for i, k, share, z, p in found:
        if z >= need[p] and share >= MIN_SHARE and (out[i] is None or start[k] > start[out[i]]):
            out[i] = int(k)
    ages = np.array([frame_ms[i] - start[k] for i, k in enumerate(out) if k is not None])
    return out, {"status": "ok", "frames": len(seen), "found": int(len(ages)), "z_needed": round(need[0], 1), "z_by_chance_max": round(top, 1),
                 "appears_after_ms": round(float(np.percentile(ages, 2)), 1) if len(ages) >= MIN_FRAMES else None,
                 "age_ms": [int(v) for v in np.percentile(ages, [0, 50, 100])] if len(ages) else None}
