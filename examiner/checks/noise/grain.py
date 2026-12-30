"""What the camera's noise looks like, for the page: the grain of a picture every quarter second, and for every patch of
checks/noise/check.py how well it matches this camera's pattern as it stands and slid aside. Nothing is judged from it.

checks/noise/grain.py RECORDING-FOLDER      after checks/noise/check.py. Runs in .venv-vitals. Writes work/grain.json and work/grain/<n>.jpg."""
import json
import os
import shutil
import sys

import cv2
import numpy as np

from checks.noise import check as cn
from shared import made

SLID = [-12, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12]  # pixels aside
WIDE = 1080                                              # of the grain's pictures
CELL, SCALES = 180, (1 / 90, 1 / 54, 1 / 34, 1 / 22, 1 / 15)  # cells across the picture; windows tried, smallest first, by the picture's width
SURE, GONE, LEAST, SPAN = 5.0, -4.0, 60, 4.3             # evidence that ends the search, that means missing; cells of the smallest gap; seconds together


def small(x, wide=CELL):
    """Sums over cells"""
    c = x.shape[1] // wide
    h = x.shape[0] // c
    return x[:h * c, :wide * c].reshape(h, c, wide, c).sum((1, 3), dtype=np.float64)


class Fine:
    """How sure it is, everywhere, that this camera's pattern is there (above 0) or gone (below): the evidence of several sizes of window, the
    smallest that can tell deciding (after Korus and Huang 2017). What lies on the face is carried along with it, so that seconds add up."""

    def __init__(s, back=False):
        s.rows, s.past, s.back = [], [], back

    def add(s, t, g, w, k, m, run=0, each=None):
        if s.rows and s.rows[-1][5] != run:
            s.past = []
        old = [q for q in s.past if q[0] <= t - cn.LAG_S]
        seen, look = cn.looks(g, old[-1][1] if old else None)
        s.past = s.past[-30:] + [(t, look)]
        e = small(w * w)
        c = g.shape[1] // CELL
        per = min(g.shape) // cn.SHORT / c
        due = cv2.resize(cn.expected(seen, s.back).astype(np.float32), e.shape[::-1], interpolation=cv2.INTER_LINEAR) / per * np.sqrt(np.maximum(e, 1e-3))
        c_, v = small(w * k), None if each is None else w * each
        s.rows.append((t, c_, e, due, None if m is None else m[cn.OVAL, :2].astype(np.float32) / c, run, *((c_, e) if v is None else (small(v * k), small(v * v))), m is not None and cn.enough(cv2.countNonZero(cn.outline(m, 0.9, g.shape)), g.shape)))

    @staticmethod
    def oval(m, shape, more=0):
        a = np.zeros(shape, np.uint8)
        if m is not None:
            cv2.fillPoly(a, [np.round(m).astype(np.int32)], 1)
        return cv2.dilate(a, np.ones((more, more), np.uint8)) if more else a

    def done(s):
        """One factor for the recording, learnt beside the face in the pictures the examiner learns his from"""
        rows = [q for q, near in zip(s.rows, cn.with_face([{"t": q[0], "run": q[5], "face": q[8] or None} for q in s.rows])) if near] or s.rows
        q = [(c * u / np.maximum(e, 1e-3))[s.oval(m, c.shape, 9) == 0].sum() for _, c, e, u, m, *_ in rows]
        r = [(u * u / np.maximum(e, 1e-3))[s.oval(m, c.shape, 9) == 0].sum() for _, c, e, u, m, *_ in rows]
        s.gain = max(sum(q) / max(sum(r), 1e-9), 0)

    @staticmethod
    def decided(says):
        """The evidence summed over the smallest window in which it is enough"""
        out, open_ = np.zeros(says.shape, np.float32), np.ones(says.shape, bool)
        for size in SCALES:
            k = size * says.shape[1]
            z = cv2.GaussianBlur(says, (0, 0), k) * 4 * np.pi * k * k
            now = open_ & (np.abs(z) > SURE)
            out[now], open_ = z[now], open_ & ~now
        out[open_] = z[open_]
        return out

    def around(s, t):
        """(sums over SPAN of match, energy, match due, and match and energy as weighed; where the face is)"""
        near = sorted(s.rows, key=lambda q: abs(q[0] - t))
        ref, shape = near[0][4], near[0][1].shape
        sums = np.zeros((5, *shape))
        face = s.oval(ref, shape) > 0
        for q in s.rows:
            if abs(q[0] - t) > SPAN / 2 or q[5] != near[0][5]:
                continue
            m = q[4]
            inn = s.oval(m, shape, 5).astype(np.float32)
            A = None if ref is None or m is None else cv2.estimateAffinePartial2D(m, ref)[0]
            if A is not None and not 0.6 < np.hypot(A[0, 0], A[0, 1]) < 1.6:  # now before the phone, now in the glass
                A = None
            for n, x in enumerate((*q[1:4], *q[6:8])):
                sums[n] += np.where(inn > 0, 0, x) * ~face
                if A is not None:
                    sums[n] += cv2.warpAffine((x * inn).astype(np.float32), A, shape[::-1]) * face
        return sums, face

    def at(s, t):
        sums, face = s.around(t)
        got, weighed = (sums[n] / np.sqrt(np.maximum(sums[n + 1], 1e-3)) for n in (0, 3))
        due = sums[2] * s.gain / np.sqrt(np.maximum(sums[1], 1e-3))
        # as the examiner does: found by the noise as the codec's quantisers weigh it, missing by the noise as it is
        out, bare = (s.decided((z * due - due * due / 2).astype(np.float32)) for z in (weighed, got))
        gone = (bare < GONE) & (out <= SURE) & face
        n, lab, st, _ = cv2.connectedComponentsWithStats(gone.astype(np.uint8))
        gone = np.isin(lab, [q for q in range(1, n) if st[q, 4] >= LEAST])
        out = np.where(gone, np.minimum(bare, GONE), np.maximum(out, 0))
        return cv2.GaussianBlur(np.clip(out, -12, 12).astype(np.float32), (0, 0), 1.2)


def wanted(report):
    """What the pictures have to be made from, as the examination told it: film, capture times, reference recordings and the moments asked for. None where it did not"""
    noise = (report or {}).get("noise") or {}
    told, source = noise.get("series"), noise.get("made_from")
    return {"made_from": source, "clock": told.get("clock"), "t": told["t"]} if told and source and source.get("references") else None


def fits(report, told):
    """Whether what a grain.json holds (`told`) belongs to this report. Reads no file, so it can be asked every time the page is"""
    want = wanted(report)
    return want is not None and all((told or {}).get(k) == v for k, v in want.items())


def there(d, want):
    """The film the report speaks of, if it and its times are still the same; or None"""
    path = os.path.join(d, "work", want["made_from"]["film"]["name"])
    return path if os.path.exists(path) and made.of(path) == want["made_from"]["film"] and made.timeline(path) == want["made_from"]["times"] else None


def current(d):
    """Whether work/grain.json fits the report, and that the film that is there; where none can be made, whether there is none"""
    report, file = made.told(os.path.join(d, "report.json")), os.path.join(d, "work", "grain.json")
    want = wanted(report)
    return fits(report, made.told(file)) if want and there(d, want) else not os.path.exists(file)


def main(d):
    report = made.told(os.path.join(d, "report.json"))
    want = wanted(report)
    path = want and there(d, want)
    made.drop(os.path.join(d, "work", "grain.json"))  # its pictures are about to go
    if not path:
        raise SystemExit("the report names no noise series, or another film than the one here")
    told = report["noise"]["series"]
    # by the clock the series was made with: a report may be older than the times kept beside the film
    capture = told.get("clock") == "capture"
    starts, times = cn.interruptions(path, capture), [v - cn.clock(path, capture)[1] for v in told["t"]]
    parts = cn.together_from(want["made_from"]["references"], cn.model_of(d), next(cn.film(path, 1))[1].shape[:2])
    if parts is None:
        raise SystemExit("a recording that the report was compared with is no longer kept as it was")
    k = cn.spike(cn.pattern(*parts))
    k /= k.std()
    slid = [np.roll(k, s, 1) for s in SLID]
    out = os.path.join(d, "work", "grain")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    fine, wait = Fine(), []
    n, (rows, cols) = cn.ACROSS * cn.DOWN, told["grid"]
    units, sums, ts, runs, kept, last = n + rows * cols, [], [], [], 0, None
    def picture(q):
        """The film's picture and beside it its noise"""
        _, f, w, g = q
        r = cv2.resize(w / np.maximum(g, 1), (WIDE, round(WIDE * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
        r = r / max(float(np.median(np.abs(r[r != 0])) * 1.48) if (r != 0).any() else 1.0, 0.05)
        both = np.hstack([cv2.resize(f, r.shape[::-1], interpolation=cv2.INTER_AREA), np.repeat(np.clip(128 + 38 * r, 0, 255).astype(np.uint8)[..., None], 3, 2)])
        return cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]

    find = cn.solid.FaceFinder()
    # measured as the report was: its noise from before the loop filters, or as decoded
    for t, f, g, w, each in cn.weighed(path, cn.EVERY, capture, bool(want["made_from"].get("undone"))):
        s = min(1.0, 1280 / max(g.shape))
        m = find(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f)
        runs.append(int(np.searchsorted(starts, t, side="right")))
        fine.add(t, g, w, k, None if m is None else m[:, :2] / s, runs[-1], each)
        size = min(g.shape) // cn.SHORT
        h, wide = g.shape[0] // size, g.shape[1] // size
        unit, _ = cn.patches(None if m is None else m[:, :2] / s, h, wide, size)
        add = lambda x: np.bincount(unit[unit >= 0], x[:h * size, :wide * size].reshape(h, size, wide, size).sum((1, 3), dtype=np.float64)[unit >= 0], minlength=units)
        v = w if each is None else w * each
        sums.append(np.stack([add(v * v), *(add(v * q) for q in slid)], -1))
        ts.append(t)
        # the examiner takes the picture nearest each quarter second
        now = (t, f, w, g)
        while kept < len(times) and times[kept] <= t + 1e-6:
            wait.append((kept, picture(min((q for q in (last, now) if q), key=lambda q: abs(q[0] - times[kept])))))  # until it is known what the seconds after say
            kept += 1
        last = now
    while last and kept < len(times):  # the last quarter second may begin after the last picture
        wait.append((kept, picture(last)))
        kept += 1
    fine.done()
    share = []
    for i, jpg in wait:
        both = cv2.imdecode(jpg, 1)
        z = fine.at(times[i])
        z = cv2.resize(z, (both.shape[1] // 2, both.shape[0]), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(os.path.join(out, f"{i}.jpg"), np.hstack([both, np.repeat(np.clip(128 + 10 * z, 0, 255).astype(np.uint8)[..., None], 3, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        share.append((float((z > 3).mean()), float((z < -3).mean())))
    ts, runs, sums, match = np.array(ts), np.array(runs), np.array(sums), []
    face, beside = np.arange(n), np.arange(rows * cols)
    group = np.r_[(face // cn.ACROSS + 1) // 2 * 2 + face % cn.ACROSS // 2, 100 + beside // cols // 2 * cols + beside % cols // 2]
    for at in times:
        # two seconds together, and four where two were too few to decide, as the examiner does
        here = cn.together(ts, runs, at)[1]
        p, wide_ = (sums[here & (np.abs(ts - at) <= w_ / 2)].sum(0) for w_ in (2.0, 4.0))
        spread = lambda q: q[:, 1:] / np.sqrt(np.maximum(q[:, :1], 1e-3))
        found = lambda q: q[:, [SLID.index(0)]] >= cn.FOUND
        z, z4 = spread(p), spread(wide_)
        z = np.where(found(z), z, z4)
        # what neither decides is taken together with its undecided neighbours
        left = ~found(z)[:, 0]
        near = np.stack([np.bincount(group[left], wide_[left, q], minlength=group.max() + 1) for q in range(wide_.shape[1])], 1)
        z = np.where(left[:, None] & found(spread(near))[group], spread(near)[group], z)
        match.append([None if p[u, 0] < 1 else [round(float(v), 1) for v in z[u]] for u in range(units)])
    with open(os.path.join(d, "work", "grain.json.part"), "w") as f:
        json.dump({**want, "fine": True, "slid": SLID, "pictures": kept, "match": match}, f, separators=(",", ":"))
    os.replace(os.path.join(d, "work", "grain.json.part"), os.path.join(d, "work", "grain.json"))
    print("found / missing, % of the picture", (100 * np.array(share)).mean(0).round(1), "most missing", round(100 * max(q[1] for q in share), 1))
    some = np.array([v for q in match for v in q if v])
    print(kept, "pictures; match as it stands", np.percentile(some[:, SLID.index(0)], [10, 50, 90]).round(1), "slid", np.percentile(np.delete(some, SLID.index(0), 1), [10, 50, 90]).round(1))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except cn.Unread:
        raise SystemExit("the report was measured from before the loop filters, which cannot be read here")
