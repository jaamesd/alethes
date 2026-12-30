"""Pictures of the wall in which nothing was followed, matched to those that are firmly placed.

Each is laid flat on the wall from where the solve has it, then moved until it fits what others saw there. Only where several of them agree
does it count: what the frame repeats looks right in more than one place.
"""

import os

import cv2
import numpy as np

REACH, COARSE, FINE = 0.044, 0.002, 0.001  # metres: how far off a picture may be, and the two grains of the search
WIDE = 0.7  # metres to every side
FEW = 8  # points on the wall that hold a picture by themselves


class Wall:
    def __init__(s, w):
        s.w, s.P, s.Z, s.S = w, *(dict(np.load(f"{w}/{f}.npz")) for f in ("poses", "marks", "side"))
        s.cams = [str(c) for c in s.P["cams"]]
        s.X, s.see = s.P["wallpts"], s.P["wallsee"]
        q = s.X
        for _ in range(8):  # the plane most of them lie in
            o = np.median(q, 0)
            n = np.linalg.svd(q - q.mean(0))[2][2]
            r = abs((s.X - q.mean(0)) @ n)
            s.o, s.n, q = q.mean(0), n, s.X[r < max(0.004, 2.5 * np.median(r))]
        down = s.P["down"]
        s.v = down - (down @ s.n) * s.n
        s.v /= np.linalg.norm(s.v)
        s.h = np.cross(s.v, s.n)
        s.at = np.c_[(s.X - s.o) @ s.h, (s.X - s.o) @ s.v]
        s.high = (s.X - s.o) @ s.n
        mid = np.median(s.at, 0)  # what the phone can film from before a mirror; a point or two may lie metres off
        s.lo, s.hi = np.maximum(np.percentile(s.at, 1, 0) - 0.09, mid - WIDE), np.minimum(np.percentile(s.at, 99, 0) + 0.09, mid + WIDE)
        s.there = ((s.at > s.lo) & (s.at < s.hi)).all(1) & (abs(s.high) < 0.08)
        s.near = [~s.S[c + "_direct"].astype(bool) & ~(s.S[c + "_apart"].astype(bool) if c + "_apart" in s.S else False) for c in s.cams]
        s.num = np.zeros(s.P["C"].shape[:2], int)
        np.add.at(s.num, (s.see[:, 0].astype(int), s.see[:, 1].astype(int)), 1)
        s.kept = {}

    def pixels(s, j, i, X, C=None):
        y = (X - (s.P["C"][j, i] if C is None else C)) @ s.P["R"][j, i]
        z = np.where(y[..., 2] < 0.03, np.nan, y[..., 2])
        a, b = y[..., 0] / z, y[..., 1] / z
        K, f = s.Z[s.cams[j] + "_k"], s.P["focal"][j] * (s.P["zoom"][j] if s.near[j][i] else 1.0)
        q = f * (1 + s.P["k1"][j] * np.minimum(a * a + b * b, 2.0))
        return np.stack([a * q * K[0, 0] + K[0, 2], b * q * K[1, 1] + K[1, 2]], -1)

    def grid(s, grain):
        nx, ny = np.ceil((s.hi - s.lo) / grain).astype(int)
        x, y = np.meshgrid(s.lo[0] + grain * (np.arange(nx) + 0.5), s.lo[1] + grain * (np.arange(ny) + 0.5))
        about = np.zeros((ny, nx), np.uint8)  # near what was followed there: elsewhere it may be glass, whose picture moves
        u = ((s.at[s.there] - s.lo) / grain).astype(int)
        about[u[:, 1].clip(0, ny - 1), u[:, 0].clip(0, nx - 1)] = 1
        k = 2 * int(0.025 / grain) + 1
        return s.o + x[..., None] * s.h + y[..., None] * s.v, cv2.dilate(about, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

    def flat(s, j, i, grain, C=None):
        """The picture laid on the wall, evened out, and where it says something about the wall"""
        key = (j, i, grain)
        if C is None and key in s.kept:
            return s.kept[key]
        c = s.cams[j]
        im = cv2.imread(f"{s.w}/images/{c}{i:04d}.jpg", 0)
        G, about = s.grid(grain)
        uv = np.nan_to_num(s.pixels(j, i, G, C), nan=-99).astype(np.float32)
        fine = im.shape[1] / 1.2 * grain / 0.25  # about how many of its pixels make one of ours
        g = cv2.remap(cv2.GaussianBlur(im, (0, 0), max(0.45 * fine, 0.3)), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        free = np.zeros(im.shape, np.uint8)
        free[8:-8, 8:-8] = 255
        for f in (f"person/{c}{i:04d}.png", f"person/rough_{c}{i:04d}.png"):
            q = cv2.imread(f"{s.w}/{f}", 0)
            if q is not None:
                free[cv2.dilate(q, np.ones((15, 15), np.uint8)) > 90] = 0
        ok = (cv2.remap(free, uv[..., 0], uv[..., 1], cv2.INTER_NEAREST) > 0).astype(np.float32)
        wide = 0.012 / grain
        full = cv2.GaussianBlur(ok, (0, 0), wide) + 1e-3
        g = g - cv2.GaussianBlur(g * ok, (0, 0), wide) / full
        g = (g / (np.sqrt(cv2.GaussianBlur(g * g * ok, (0, 0), wide) / full) + 3)).clip(-3, 3) * ok
        r = (g, ok > 0, about)
        if C is None:
            if len(s.kept) > 160:
                s.kept.pop(next(iter(s.kept)))
            s.kept[key] = r
        return r

    def search(s, a, b, reach):
        """Where b has to be moved to for lying like a: metres, how alike they are then, and how alike anywhere else"""
        (ga, oa, about), (gb, ob, _) = a, b
        ma, mb = (oa & about).astype(np.float32), ob.astype(np.float32)
        N = [cv2.getOptimalDFTSize(e + 60) for e in ga.shape]
        F = lambda e: np.fft.rfft2(e, N)
        co = lambda p, q: np.fft.irfft2(np.conj(F(p)) * F(q), N)
        r = int(reach / COARSE)
        cut = lambda e: np.roll(e, (r, r), (0, 1))[: 2 * r + 1, : 2 * r + 1]
        num, area = cut(co(ga * ma, gb * mb)), cut(co(ma, mb))
        den = np.sqrt(cut(co(ga * ga * ma, mb)).clip(1e-6) * cut(co(ma, gb * gb * mb)).clip(1e-6))
        score = np.where(area > max(0.6 * area.max(), 700), num / den, -1)
        y, x = np.unravel_index(score.argmax(), score.shape)
        yy, xx = np.mgrid[: 2 * r + 1, : 2 * r + 1]
        far = np.hypot(yy - y, xx - x) * COARSE > 0.009
        edge = min(x, y, 2 * r - x, 2 * r - y) == 0
        return (np.array([x - r, y - r]) * COARSE, float(score[y, x]), float(score[far].max())) if not edge else None

    def match(s, j, i, C=None, never=(), reach=REACH):
        """Pixels at which points of the wall show in a picture, or nothing"""
        here = s.P["C"][j, i] if C is None else C
        b, b_ = s.flat(j, i, COARSE, C), s.flat(j, i, FINE, C)
        best = []
        for q in range(len(s.cams)):
            for k in np.flatnonzero(s.near[q] & (s.num[q] >= FEW)):
                if (q, k) in never or q == j and abs(k - i) < 1:
                    continue
                best.append((np.linalg.norm(s.P["C"][q, k] - here) + 0.1 * np.degrees(np.arccos(np.clip((np.trace(s.P["R"][q, k].T @ s.P["R"][j, i]) - 1) / 2, -1, 1))) / 30, q, k))
        best.sort()
        got, tried = [], []
        for _, q, k in best:
            if len(tried) >= 7 or any(q == e and abs(k - f) < 3 for e, f in tried):
                if len(tried) >= 7:
                    break
                continue
            a = s.flat(q, k, COARSE)
            if (a[1] & a[2] & b[1]).sum() < 900:
                continue
            tried.append((q, k))
            e = s.search(a, b, reach)
            if e is None or e[1] < 0.22 or e[1] < (1.12 if reach > 0.02 else 1.04) * e[2]:
                continue
            M = np.eye(2, 3, dtype=np.float32)
            M[:, 2] = e[0] / FINE
            a_ = s.flat(q, k, FINE)
            size = a_[0].shape[::-1]
            both = (b_[1] & (cv2.warpAffine((a_[1] & a_[2]).astype(np.uint8), M, size, flags=cv2.INTER_NEAREST) > 0)).astype(np.uint8)  # where the picture that is moved counts
            if both.sum() < 3000:
                continue
            try:
                cc, M = cv2.findTransformECC(a_[0], b_[0], M, cv2.MOTION_AFFINE, (3, 60, 1e-4), both, 5)
            except cv2.error:
                continue
            u = (s.at - s.lo) / FINE - 0.5
            to = u @ M[:, :2].T + M[:, 2]
            if cc < 0.3 or abs(np.linalg.det(M[:, :2]) - 1) > 0.2 or np.linalg.norm(M[:, :2] - np.eye(2)) > 0.25 or np.median(np.linalg.norm(to - u - e[0] / FINE, axis=1)) > 12:
                continue
            ui = np.round(to).astype(int)
            inside = both[ui[:, 1].clip(0, both.shape[0] - 1), ui[:, 0].clip(0, both.shape[1] - 1)] > 0
            t = s.lo + (to + 0.5) * FINE
            uv = s.pixels(j, i, s.o + t[:, :1] * s.h + t[:, 1:] * s.v + s.high[:, None] * s.n, C)
            got.append(np.where((inside & s.there)[:, None], uv, np.nan))
        if len(got) < 2:
            return None
        got = np.array(got)
        with np.errstate(all="ignore"):
            import warnings

            warnings.simplefilter("ignore")
            mid = np.nanmedian(got, 0)
            like = np.linalg.norm(got - mid, axis=2) < 5
            shared = np.isfinite(got[..., 0]).sum(0) >= 2  # a picture that alone shows a point agrees with itself
            alike = [np.nanmedian(np.linalg.norm(e - mid, axis=1)[shared]) < 5 if np.isfinite(e[shared]).any() else False for e in got]
        if sum(alike) < max(2, 0.5 * len(tried)):  # what the frame repeats may fool one or two, seldom most
            return None
        n_, seen_ = like.sum(0), np.isfinite(got[..., 0]).sum(0)
        k = np.flatnonzero((n_ >= 2) & (n_ >= 0.6 * seen_))
        if len(k) < 6:
            return None
        uv = np.array([np.nanmean(np.where(like[:, e, None], got[:, e], np.nan), 0) for e in k])
        return k, uv


    def settle(s, j, i, k, uv):
        """Moves the camera to where what was matched shows as it does; its turn stays, which the motion sensor knows. Whether it fits then"""
        C, X = s.P["C"][j, i].copy(), s.X[k]
        for _ in range(6):
            r = s.pixels(j, i, X, C) - uv
            J = np.stack([(s.pixels(j, i, X, C + 1e-3 * a) - uv - r) / 1e-3 for a in np.eye(3)], -1)
            wt = 1 / (1 + (np.linalg.norm(r, axis=1) / 4) ** 2)
            C = C - np.linalg.solve(np.einsum("n,nca,ncb->ab", wt, J, J) + np.eye(3) * 1e3, np.einsum("n,nca,nc->a", wt, J, r) + 1e3 * (C - s.P["C"][j, i]))
        off = C - s.P["C"][j, i]
        if np.median(np.linalg.norm(s.pixels(j, i, X, C) - uv, axis=1)) > 9 or np.linalg.norm(off) > 0.035:
            return None
        return off

    def fill(s):
        """All that can be matched by pictures that are held by themselves. None matched so holds another: a wrong one would prove itself"""
        s.C0, s.off, got = s.P["C"].copy(), {}, {}
        todo = [(j, int(i)) for j in range(len(s.cams)) for i in np.flatnonzero(s.near[j] & (s.num[j] < FEW))]
        for j, i in todo:
            m = s.match(j, i)
            o = None if m is None else s.settle(j, i, *m)
            if o is not None:
                s.off[j, i], got[j, i] = o, m
        for j, i in list(got):  # the solve errs smoothly: one that is off by quite another way than those beside it is wrong
            by = [s.off[j, k] for q, k in got if q == j and k != i and abs(k - i) <= 3] + [np.zeros(3) for k in range(i - 1, i + 2) if 0 <= k < s.num.shape[1] and s.near[j][k] and s.num[j, k] >= FEW]
            if by and np.linalg.norm(np.median(by, 0) - s.off[j, i]) > 0.012:
                got[j, i] = None
        got = {k: v for k, v in got.items() if v is not None}
        s.off = {k: v for k, v in s.off.items() if k in got}
        for j in range(len(s.cams)):  # the others lie between: moved along with those beside them, so that neighbours can be followed into each other
            at = sorted([(i, s.off[q, i]) for q, i in got if q == j] + [(int(i), np.zeros(3)) for i in np.flatnonzero(s.near[j] & (s.num[j] >= FEW))], key=lambda e: e[0])
            if len(at) > 1:
                x, v = np.array([e[0] for e in at]), np.array([e[1] for e in at])
                s.P["C"][j] = s.C0[j] + np.stack([np.interp(np.arange(s.C0.shape[1]), x, v[:, a]) for a in range(3)], 1)
        s.kept = {}
        s.none = [e for e in todo if e not in got]
        return got


    @staticmethod
    def on_it(p, q, good, went):
        """Which of what was followed from p to q is on the wall. Both it and the room in its mirror move if the camera's place is off,
        but the room always goes further along with the camera, by most of what that went."""
        left, best = np.flatnonzero(good), None
        for _ in range(3):
            if len(left) < 10:
                break
            M, inl = cv2.estimateAffine2D(p[left].astype(np.float32), q[left].astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if M is None or inl.sum() < 10:
                break
            these = left[inl[:, 0] > 0]
            left = left[inl[:, 0] == 0]
            if np.linalg.norm(M[:, :2] - np.eye(2)) > 0.12:
                continue
            far = np.linalg.norm(went)
            along = np.median(q[these] - p[these], 0) @ went / max(far, 1e-6)
            if best is None or along < best[0] - 1:
                best = along, these
        r = np.zeros(len(good), bool)
        if best is not None and (np.linalg.norm(went) < 4 or best[0] < 0.65 * np.linalg.norm(went) + 1):
            r[best[1]] = True
        return r

    def follow(s):
        """Points followed on the wall through stretches nobody else filmed, from one held picture to the next: new ones, each with where it shows.
        Things in the glass slide over the wall as the phone moves, and things on the wall do not."""
        new, see = [], []
        LK = dict(winSize=(31, 31), maxLevel=2, criteria=(3, 40, 0.01))
        for j in range(len(s.cams)):
            i, n = 0, len(s.num[j])
            while i < n:
                if not s.near[j][i] or s.num[j, i] >= FEW:
                    i += 1
                    continue
                a = i  # matched ones too: they are what is followed from and to
                while i < n and s.near[j][i] and s.num[j, i] < FEW:
                    i += 1
                run = [k for k in range(a - 3, i + 3) if 0 <= k < n and s.near[j][k]]
                if len(run) < 4:
                    continue
                live, done = [], []  # each: its places on the wall, and in which picture
                last, before = None, None
                for k in run:
                    g, ok, _ = s.flat(j, k, FINE)
                    g8 = (g * 36 + 128).clip(0, 255).astype(np.uint8)
                    if last is not None and live:
                        p0 = np.array([t[-1][1] for t in live], np.float32)[:, None]
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(last, g8, p0, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
                        p2, st2, _ = cv2.calcOpticalFlowPyrLK(g8, last, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
                        d = (p1 - p0)[:, 0]
                        good = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm((p2 - p0)[:, 0], axis=1) < 0.7) & (np.linalg.norm(d, axis=1) * FINE < 0.014)
                        q = np.round(p1[:, 0]).astype(int)
                        good &= ok[q[:, 1].clip(0, ok.shape[0] - 1), q[:, 0].clip(0, ok.shape[1] - 1)]
                        good = s.on_it(p0[:, 0], p1[:, 0], good, np.array([(s.P["C"][j, k] - s.P["C"][j, before]) @ e for e in (s.h, s.v)]) / FINE)
                        done += [t for t, e in zip(live, good) if not e]
                        live = [t + [(k, p1[e, 0])] for e, t in enumerate(live) if good[e]]
                    room = cv2.erode(ok.astype(np.uint8), np.ones((25, 25), np.uint8)) * 255
                    for t in live:
                        cv2.circle(room, tuple(int(e) for e in t[-1][1]), 7, 0, -1)
                    if len(live) < 160:
                        c = cv2.goodFeaturesToTrack(g8, 160 - len(live), 0.015, 6, mask=room)
                        live += [[(k, e[0])] for e in c] if c is not None else []
                    last, before = g8, k
                done = sorted([t for t in done + live if len(t) >= 4], key=len, reverse=True)
                num = np.zeros(n, int)
                for t in done:  # enough for each picture, long ones first
                    if min(num[k] for k, _ in t) >= 25:
                        continue
                    at = np.array([s.lo + (e + 0.5) * FINE for _, e in t])
                    X = s.o + at[:, :1] * s.h + at[:, 1:] * s.v
                    see += [(j, k, *s.pixels(j, k, x), len(new)) for (k, _), x in zip(t, X)]
                    new.append(np.median(X, 0))
                    for k, _ in t:
                        num[k] += 1
        return np.array(new).reshape(-1, 3), np.array(see, float).reshape(-1, 5)


def more(w):
    """Writes wallmore.npz: what else shows where on the wall. Says how many pictures were left without anything."""
    s = Wall(w)
    t = np.load(w + "/times.npz")["t"]
    rows, got = [], s.fill()
    for (j, i), (k, uv) in got.items():
        rows += [(j, i, *uv[e], k[e]) for e in np.random.RandomState(0).permutation(len(k))[:12]]  # one laying of one picture, not so many sightings
    print("matched to the wall besides: pictures", len(got), "moved mm", np.round(1000 * np.percentile([np.linalg.norm(o) for o in s.off.values()] or [0], [50, 90, 100])).tolist(), "without", {c: [round(float(t[i]), 1) for j, i in s.none if s.cams[j] == c][:40] for c in s.cams}, flush=True)
    X, see = s.follow()
    held = {(int(a), int(b)) for a, b in see[:, :2]}
    print("followed along it besides: points", len(X), "in pictures", len(held), {c: [round(float(t[i]), 1) for q, i in sorted(held) if s.cams[q] == c and s.num[q, i] < FEW] for c in s.cams}, flush=True)
    np.savez(w + "/wallmore.npz", see=np.array(rows, float).reshape(-1, 5), X=X, new=see)
    return len(got) + len(X)


def blind(w, gaps=8, half=5, off=0.025):
    """Stretches whose place on the wall is known, taken away and bent aside by a few centimetres: are they brought back?"""
    s, r = Wall(w), np.random.RandomState(1)
    e, lost, all_ = [], 0, 0
    see = {}
    for j, i, u, v, k in s.see:
        see.setdefault((int(j), int(i)), {})[int(k)] = np.array([u, v])
    C, num = s.P["C"].copy(), s.num.copy()
    held = s.near & (num >= FEW) if isinstance(s.near, np.ndarray) else np.array(s.near) & (num >= FEW)
    mid = [(j, i) for j in range(len(s.cams)) for i in range(half + 1, C.shape[1] - half - 1) if held[j, i - half - 1 : i + half + 2].all()]
    r.shuffle(mid)
    took = []
    for j, i in mid:
        if len(took) < gaps and all(q != j or abs(i - k) > 2 * half + 8 for q, k in took):
            took.append((j, i))
    s.near = [n_ & False for n_ in s.near]
    for c in range(len(s.cams)):
        s.near[c] = held[c].copy()
    for j, i in took:
        a, q = r.rand() * 2 * np.pi, np.arange(i - half, i + half + 1)
        s.P["C"][j, q] += off * np.cos((q - i) / (half + 1) * np.pi / 2)[:, None] ** 2 * (np.cos(a) * s.h + np.sin(a) * s.v)
        s.num[j, q] = 0
    bent = s.P["C"].copy()
    got = s.fill()
    for j, i in took:
        for q in range(i - half, i + half + 1):
            all_ += 1
            if (j, q) not in got:
                lost += 1
                continue
            k, uv = got[j, q]
            d = [np.linalg.norm(b - see[j, q][int(a)]) for a, b in zip(k, uv) if int(a) in see[j, q]]
            e.append((np.median(d) if d else np.nan, 1000 * np.linalg.norm(s.P["C"][j, q] - C[j, q]), 1000 * np.linalg.norm(bent[j, q] - C[j, q])))
    e = np.array(e).reshape(-1, 3)
    p = lambda v: np.nanpercentile(v, [50, 90, 100]).round(1).tolist() if len(v) else []
    if not len(e):
        return print(w, "blind: nothing to test on") or e
    print(f"{w} blind: {len(took)} gaps, {all_} pictures, {len(e)} brought back, {lost} given up; px off {p(e[:, 0])}; place mm off {p(e[:, 1])}, was {p(e[:, 2])}; made worse by over 5 mm: {int((e[:, 1] > e[:, 2] + 5).sum())}")
    return e


if __name__ == "__main__":
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", "3")
    blind(sys.argv[1]) if "blind" in sys.argv else more(sys.argv[1])
