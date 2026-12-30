"""Reads the screen's colours off a face without being told them, then compares them with the issued ones.

stdin: {"dir", "slots", "segments", "stretches"}; stdout: one JSON object. Method, numbers and limits: FACELIGHT.md.

Each change of one half's colour is a fresh draw from eight. The face just before and just after it tells how likely
each of the eight is. Nothing about the issued colours is used before the comparison, so for a film made without
knowing them the chance of scoring S bits or more is at most 2^-S: the score is a likelihood ratio whose mean over
random colours is one."""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

from shared import picture
from shared import fast
from shared import films
from checks.solid import solid

# how skin answers this phone's screen: film blue, green, red (rows) to screen red, green, blue. From two recordings
SKIN = np.array([[-0.07, -0.085, 0.635], [-0.125, 0.59, -0.03], [0.46, 0.045, -0.015]])
TRUST = 30.0  # how closely a recording must keep to SKIN, up to one brightness
GIVE = 0.3  # how much more or less than that a single change may show
LAGS = range(30, 151, 15)  # ms from the draw to the film
LAGS_STEADY = range(0, 121, 15)  # and for a phone that writes just ahead of the light: checks.steady()
SPOILT = 0.02  # share of changes that something else spoils: a hand, a blur, a turn of the head
ENOUGH, WRONG = 10.0, -4.0  # bits in all to support; bits of one change that make it look like another colour
LONG_S, FACES, LEAST = 3.0, 60, 30  # a stretch worth judging: how long, with how many faces, and over how many places where film before and after can be compared
LIN = ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4
LIN[:11] = np.arange(11) / 255 / 12.92
LIN = LIN.astype(np.float32)


def faces(frames):
    """time, mean linear colour of the skin, and pose, for each frame that shows a whole face"""
    find, out = solid.FaceFinder(), []
    for wall, im in frames:
        k = 720 / min(im.shape[:2])
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        lm = find(im)
        if lm is None:
            continue
        lm = lm[:468].astype(np.float32)
        h, w = im.shape[:2]
        size, wide, c = np.ptp(lm[:, 1]), np.ptp(lm[:, 0]), lm.mean(0)
        unit = min(h, w) / 720  # a small film is not enlarged, and its faces are no smaller for that
        r, q = max(2, int(size / 60)), lm.round().astype(int)
        inside = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
        if inside.mean() < 0.6:
            continue
        soft = cv2.blur(LIN[im], (2 * r + 1, 2 * r + 1))
        out.append((wall, np.log(np.clip(soft[q[inside, 1], q[inside, 0]], 1e-4, None)).mean(0),
                    [*(c / (720 * unit)), np.log(size / unit), np.log(wide / size), *((lm[1] - c) / size), (lm[454, 1] - lm[234, 1]) / size]))
    return (np.array([v[0] for v in out], float), *(np.array([v[k] for v in out], float) for k in (1, 2)))


def changes(slots):
    """(time, half, colour) of every fresh draw, and whether the halves have colours of their own"""
    two, out = "color2_index" in slots[0], []
    for i, s in enumerate(slots):
        for half, colour, epoch in ((0, "color_index", "epoch"), (1, "color2_index", "epoch2"))[:1 + two]:
            if i == 0 or s.get(epoch, i) != slots[i - 1].get(epoch, i - 1):
                out.append((s["t_ms"], half, s[colour]))
    return sorted(out), two


def total_of(x, axis):
    return np.logaddexp.reduce(x, axis)


class Reading:
    def __init__(self, slots, t, skin, pose, since=-np.inf, step=None):
        """`since`: draws up to then were judged with an earlier stretch. `step`: ms between the camera's pictures; those with a face alone
        do not tell it"""
        self.lags = LAGS_STEADY if picture.steady(slots) else LAGS
        self.step = np.median(np.diff(t)) if step is None else step
        self.t, self.y, self.side, self.pal = t, skin, pose, LIN[np.array(picture.palette_of(slots))].astype(float)
        self.ev, two = changes(slots)
        self.C, self.H = len(self.pal), 2 if two else 1
        self.S_ = self.C ** self.H
        # those the film can show, and one before them
        all_, self.ev = self.ev, [v for v in self.ev if max(t[0] - 1500, since) < v[0] < t[-1]]
        for h in range(self.H):
            if not any(v[1] == h and v[0] <= t[0] - self.lags[-1] for v in self.ev):
                self.ev += [v for v in all_ if v[1] == h and since < v[0] <= t[0] - 1500][-1:]  # its colour has stood for longer
        self.ev.sort()
        apart = np.diff(np.unique([v[0] for v in self.ev]))
        self.n = int(np.clip(round(np.median(apart) / self.step) - 1, 2, 7)) if len(apart) else 2
        # before a half's first draw nobody knows what it showed
        self.from_ = max((min((v[0] for v in self.ev if v[1] == h), default=np.inf) for h in range(self.H)))
        self.G, self.pairs = self.groups(), {}
        self.st = np.stack(np.unravel_index(np.arange(self.S_), (self.C,) * self.H), 1)
        for es in self.G:
            hs = tuple(self.ev[q][1] for q in es)
            if hs not in self.pairs:
                same = np.ones((self.S_, self.S_), bool)
                for h in range(self.H):
                    if h not in hs:
                        same &= self.st[:, h][:, None] == self.st[:, h][None]
                p, q = np.where(same)
                free = np.full((self.S_, self.S_), -np.inf)
                free[p, q] = 0
                self.pairs[hs] = (p, q, free)

    def differ(self, x, at):
        """mean of the n frames from each index in `at` minus that of the n before, skipping the frame that straddles"""
        c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)]); n = self.n
        return (c[at + n] - c[at]) / n - (c[at - 1] - c[at - 1 - n]) / n

    def screen(self, lag, code):
        """what each half gave each frame"""
        out = []
        for h in range(self.H):
            e = [k for k, v in enumerate(self.ev) if v[1] == h]
            at = np.array([self.ev[k][0] for k in e])
            out.append(self.pal[code[e]][np.clip(np.searchsorted(at, self.t - lag, side="right") - 1, 0, None)])
        return np.stack(out, 1)

    def prepare(self, lag):
        """where each change shows in the film; the same for every colour history"""
        n = self.n; T = self.t; ok = np.arange(n + 1, len(T) - n); ok = ok[(T[ok + n - 1] - T[ok - n - 1]) < (2 * n + 1.6) * self.step]
        i = np.array([np.searchsorted(T, v[0] + lag) for v in self.ev]); good = np.isin(i, ok)
        return ok, i, good

    def told(self, ok):
        """those places in the film where every picture compared was lit by a known draw, at every delay: learnt from others, delays could not be compared"""
        return ok[self.t[ok - self.n - 1] - self.lags[-1] >= self.from_]

    def design(self, dX):
        """rows (k, 3 film colours, parameters): each half's change of colour through one 3 x 3 response"""
        out = np.zeros((len(dX), 3, 9 * self.H))
        for h in range(self.H):
            for c in range(3):
                out[:, c, 9 * h + 3 * c:9 * h + 3 * c + 3] = dX[:, h]
        return out

    def groups(self):
        """changes that happen together are judged together"""
        out = []
        for e, v in enumerate(self.ev):
            if out and v[0] - self.ev[out[-1][0]][0] < 5: out[-1].append(e)
            else: out.append([e])
        return out

    def fit(self, train, lag, code):
        """brightness and noise, taking these colours for true"""
        X = self.screen(lag, code)
        A = self.design(self.differ(X.reshape(len(X), -1), train).reshape(len(train), self.H, 3))
        dy, dn, known = self.differ(self.y, train), self.differ(self.side, train), np.tile((SKIN / np.linalg.norm(SKIN)).ravel(), self.H)
        S, N, m, D = np.cov(dy.T) + 1e-10 * np.eye(3), None, A.shape[2], 3
        for _ in range(3):
            P = np.linalg.inv(S)
            a, r = np.einsum("kdp,de,keq->pq", A, P, A, optimize=True), dy if N is None else dy - dn @ N
            b = np.einsum("kdp,de,ke->p", A, P, r, optimize=True)
            size, w = max(0.0, known @ b / max(1e-9, known @ a @ known)), TRUST * np.mean(np.diag(a)) * np.eye(m) + 1e-9 * np.eye(m)
            th = np.linalg.solve(a + w, b + w @ (size * known))
            left, g = dy - A @ th, dn.T @ dn
            N = np.linalg.solve(g + 0.02 * np.diag(np.diag(g)) + 1e-12 * np.eye(len(g)), dn.T @ left)
            left = left - dn @ N
            S, lam = left.T @ left / len(left), min(0.9, 3 * D * self.n / len(left))
            S = (1 - lam) * S + lam * np.diag(np.diag(S)) + 1e-10 * np.eye(D)
        far = np.einsum("kd,de,ke->k", left, np.linalg.inv(S), left) / D
        return th, N, S, float(np.clip(4 + 6 / max(0.05, np.var(far) * D / 2 - 1), 4, 60)), None, size

    def table(self, lag, th, N, S, nu):
        ok, i, good = self.prepare(lag); P = np.linalg.inv(S); D = len(P); C, H = self.C, self.H; out = []; self.seen = []
        d = (self.pal[None] - self.pal[:, None]).reshape(-1, 3); m = []
        for h in range(H):
            dX = np.zeros((C * C, H, 3)); dX[:, h] = d; m.append(self.design(dX) @ th)
        base = -0.5 * np.linalg.slogdet(S)[1]
        for g, es in enumerate(self.G):
            e = es[0]; hs = tuple(self.ev[q][1] for q in es); p, q, free = self.pairs[hs]
            if not self.common[g]: out.append(free); continue
            y = self.differ(self.y, i[e:e + 1])[0] - self.differ(self.side, i[e:e + 1])[0] @ N; mu = sum(m[h][self.st[p, h] * C + self.st[q, h]] for h in hs); r = y - mu; Pm = mu @ P; a, b = (r * Pm).sum(1), (mu * Pm).sum(1)
            loose = 1 + (GIVE / 2) ** 2 * (mu ** 2).sum(1) / D / np.mean(np.diag(S)); miss = np.clip(((r @ P) * r).sum(1) - GIVE ** 2 * a ** 2 / (1 + GIVE ** 2 * b), 0, None) / loose
            fine = base - 0.5 * (nu + D) * np.log1p(miss / nu) - 0.5 * np.log1p(GIVE ** 2 * b) - 0.5 * D * np.log(loose); flat = np.logaddexp.reduce(fine) - np.log(len(p)); t = np.full((self.S_, self.S_), -np.inf); t[p, q] = np.logaddexp(fine + np.log(1 - SPOILT), flat + np.log(SPOILT)); out.append(t); self.seen.append(g)
        return out

    def passes(self, like):
        """log-chance of the film over all colour histories, and each change's chance per colour; `far` holds that chance up to each change"""
        f = np.full(self.S_, -np.log(self.S_)); fw = [f]
        for g, es in enumerate(self.G): f = total_of(f[:, None] + like[g], 0) - len(es) * np.log(self.C); fw.append(f)
        self.far = np.array([np.logaddexp.reduce(q) for q in fw[1:]]); whole = self.far[-1]; bw = np.zeros(self.S_); post = np.full((len(self.ev), self.C), np.nan)
        for g in range(len(self.G) - 1, -1, -1):
            v = fw[g + 1] + bw; w = np.exp(v - v.max()); w /= w.sum()
            for e in self.G[g]: post[e] = np.bincount(self.st[:, self.ev[e][1]], w, self.C)
            bw = total_of(like[g] + bw[None], 1) - len(self.G[g]) * np.log(self.C)
        return whole, post

    def read(self, lags=None, sizes=(0.25, 0.4, 0.6, 0.9, 1.3, 1.8)):
        """The film under every plausible delay and brightness. What is noise is what the film's own changes show beyond
        what colours drawn at random would cause at that brightness."""
        lags = lags or self.lags
        known = np.tile((SKIN / np.linalg.norm(SKIN)).ravel(), self.H); prep = {l: self.prepare(l) for l in lags}; g_ = np.random.default_rng(7)
        # only changes that every delay can judge, or delays could not be compared
        self.common = [all(prep[l][2][es[0]] for l in lags) for es in self.G]; self.views = []
        for lag in lags:
            ok = self.told(prep[lag][0]); dy, dn = self.differ(self.y, ok), self.differ(self.side, ok); g = dn.T @ dn; N = np.linalg.solve(g + 0.02 * np.diag(np.diag(g)) + 1e-12 * np.eye(len(g)), dn.T @ dy); S0 = np.cov((dy - dn @ N).T) + 1e-10 * np.eye(dy.shape[1]); mean = 0
            for _ in range(12):
                X = self.screen(lag, g_.integers(0, self.C, len(self.ev))); dX = self.differ(X.reshape(len(X), -1), ok).reshape(len(ok), self.H, 3); p = self.design(dX) @ known; mean = mean + p.T @ p / len(p) / 12
            w, v = np.linalg.eigh(S0); half = v * np.sqrt(w); inv = v / np.sqrt(w)
            # no light from the screen at all: every colour is as good as another
            like = self.table(lag, 0 * known, N, S0, 8.0); whole = self.passes(like)[0]; self.views.append(dict(lag=lag, size=0.0, like=like, whole=whole, far=self.far, post=np.full((len(self.ev), self.C), 1 / self.C)))
            for size in sizes:
                a, b = np.linalg.eigh(np.eye(len(S0)) - size ** 2 * inv.T @ mean @ inv); S = half @ (b * np.clip(a, 0.06, None)) @ b.T @ half.T
                th, M, nu, s = size * known, N, 8.0, size
                # then again with the noise left over once the colours it read are taken out; still blind to the issued ones
                for turn in range(4):
                    like = self.table(lag, th, M, S, nu); whole, post = self.passes(like)
                    if turn in (0, 3): self.views.append(dict(lag=lag, size=s, like=like, whole=whole, far=self.far, post=post))
                    if turn < 3: th, M, S, nu, _, s = self.fit(ok, lag, post.argmax(1))
        # no light is as likely beforehand as every other view together, or a dark face would count against itself
        dark = np.array([q['size'] == 0 and q['post'].std() == 0 for q in self.views]); self.prior = np.log(np.where(dark, 0.5 / dark.sum(), 0.5 / max(1, (~dark).sum())))
        w = np.array([q['whole'] for q in self.views]) + self.prior; w = np.exp(w - w.max()); w /= w.sum(); self.post = sum(a * q['post'] for a, q in zip(w, self.views)); return self

    def score(self, code):
        """bits by which the issued colours explain the film better than colours drawn at random, and each change alone; `so_far` holds the bits up to each change"""
        each, local, far = [], [], []
        for q in self.views:
            self.like, self.whole = q['like'], 0.0; a, b = self.one(code, len(each)); each.append(a); local.append(b); far.append(self.near)
        each = np.array(each) + self.prior / np.log(2); w = np.exp((each - each.max()) * np.log(2)); w /= w.sum(); best = self.views[int(w.argmax())]; self.lag, self.size = best['lag'], best['size']
        base = np.logaddexp.reduce(np.array([q['whole'] for q in self.views]) + self.prior) / np.log(2)
        self.so_far = (np.logaddexp.reduce(np.array(far) + self.prior[:, None], 0) - np.logaddexp.reduce(np.array([q['far'] for q in self.views]) + self.prior[:, None], 0)) / np.log(2)
        return np.logaddexp.reduce(each * np.log(2)) / np.log(2) - base, sum(a * b for a, b in zip(w, local))

    def one(self, code, _):
        """bits by which the issued colours explain the film better than colours drawn at random; and each change alone"""
        H, C = self.H, self.C; cur = [0] * H; path = []; state = lambda c: int(np.ravel_multi_index(tuple(c), (C,) * H)); known = [False] * H
        for es in self.G:
            old = tuple(cur)
            for e in es: cur[self.ev[e][1]] = code[e]
            path.append((state(old), state(cur)))
        # the colours before the first change are unknown: averaged over
        v = np.full(self.S_, -np.log(self.S_)); self.near = np.zeros(len(self.G))
        for g, es in enumerate(self.G):
            keep = np.ones(self.S_, bool)
            for e in es: keep &= self.st[:, self.ev[e][1]] == code[e]
            v = total_of(v[:, None] + self.like[g], 0); v = np.where(keep, v, -np.inf); self.near[g] = np.logaddexp.reduce(v)
        total = (np.logaddexp.reduce(v) - self.whole) / np.log(2); at = {e: g for g, es in enumerate(self.G) for e in es}; local = np.full((len(self.ev), C), np.nan)
        for e in range(len(self.ev)):
            g, h = at[e], self.ev[e][1]
            if g not in self.seen or g == 0: continue
            after = next((q for q in range(e + 1, len(self.ev)) if self.ev[q][1] == h), None); last = at[after] if after is not None else len(self.G) - 1; w = np.zeros(C)
            for c in range(C):
                put = lambda s: state([c if q == h else u for q, u in enumerate(np.unravel_index(s, (C,) * H))]); w[c] = self.like[g][path[g][0], put(path[g][1])]
                for q in range(g + 1, last + 1): w[c] += self.like[q][put(path[q][0]), path[q][1] if after is not None and q == last else put(path[q][1])]
            w = np.exp(w - w.max()); local[e] = w / w.sum()
        return total, local


def judge(slots, t, skin, pose, since=-np.inf, step=None):
    """The odds of one stretch, or None where it shows too little"""
    pose = (pose - pose.mean(0)) / (pose.std(0) + 1e-9)
    r = Reading(slots, t, skin, pose, since, step)
    if len(r.G) < 3 or len(r.told(r.prepare(r.lags[0])[0])) < LEAST:
        return None
    r.read()
    code = np.array([c for _, _, c in r.ev])
    bits, local = r.score(code)
    seen = [e for g in r.seen if g for e in r.G[g]]
    if not seen or not np.isfinite(bits):
        return None
    each = np.log2(8 * np.clip(local[np.arange(len(code)), code], 1e-9, 1))
    far = {e: float(r.so_far[g]) for g, es in enumerate(r.G) for e in es}
    return {"bits": float(bits), "delay_ms": int(r.lag), "brightness": float(r.size), "reads": [
        {"t_ms": r.ev[e][0], "half": r.ev[e][1], "issued": int(code[e]), "read": int(local[e].argmax()), "blind": int(r.post[e].argmax()), "sure": round(float(local[e].max()), 3), "bits": float(each[e]), "so_far_bits": far[e]} for e in seen]}


def combine(parts, slots):
    # stretches share no colours, so their odds multiply
    before = np.cumsum([0.0] + [p["bits"] for p in parts])
    reads = [dict(q, so_far_bits=b + q["so_far_bits"]) for b, p in zip(before, parts) for q in p["reads"]]
    if not reads:
        return {"status": "not_seen"}
    worst = min(reads, key=lambda q: q["bits"])
    return {"status": "ok", "bits": float(before[-1]), "changes": len(reads), "right": sum(q["read"] == q["issued"] for q in reads),
            "blind_right": sum(q["blind"] == q["issued"] for q in reads), "lit": any(p["brightness"] > 0 for p in parts), "worst": worst,
            "palette": [list(c) for c in picture.palette_of(slots)], "parts": [{k: p[k] for k in ("bits", "delay_ms", "brightness")} for p in parts], "reads": reads}


def pieces(stretches, walls):
    """(from, to) in ms of all direct footage without a break in the film that is long enough. `walls`: when every picture was made, face or not"""
    walls, out = np.asarray(walls, float), []
    usual = films.interval(walls / 1000)
    for s in stretches:
        if s["situation"] != "direct":
            continue
        a, b = (s["from"], s["to"]) if "from" in s else (1000 * s["from_s"], 1000 * s["to_s"])
        own = walls[(walls >= walls[0] + a - 0.1) & (walls <= walls[0] + b + 0.1)]
        out += [(v[0], v[-1]) for v in np.split(own, films.breaks(own / 1000, usual)) if len(v) and v[-1] - v[0] >= 1000 * LONG_S - 1e-3]  # finer than wall clocks can tell
    return out


def judge_all(slots, stretches, walls, t, skin, pose):
    """Every stretch by itself: one that cannot be judged costs the others nothing"""
    parts, unread, since, step = [], [], -np.inf, 1000 * films.interval(np.asarray(walls, float) / 1000)
    for a, b in pieces(stretches, walls):
        k = (t >= a) & (t <= b)
        try:
            p = judge(slots, t[k], skin[k], pose[k], since, step) if k.sum() >= FACES else None
        except np.linalg.LinAlgError:
            p = None
        if p:
            parts.append(p)
            since = t[k][-1]
        else:
            unread.append({"from_ms": float(a - walls[0]), "to_ms": float(b - walls[0])})
    return combine(parts, slots) | ({"unread": unread} if unread else {})


def main():
    job = json.load(sys.stdin)
    d, slots = job["dir"], sorted(job["slots"], key=lambda s: s["index"])
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    if fast.is_fast(manifest):
        manifest = fast.common(manifest, {"segments": job["segments"]})
    with tempfile.TemporaryDirectory(dir=os.path.join(d, "work")) as tmp:
        walls = []

        def film():
            # the front camera is the one on the screen's side
            for wall, im in picture.iter_frames(d, manifest, tmp):
                walls.append(wall)
                yield wall, im
        t, skin, pose = faces(film())
    if len(t) < FACES:
        return {"status": "not_seen"}
    return judge_all(slots, job["stretches"], walls, t, skin, pose)


if __name__ == "__main__":
    np.seterr(all="ignore")
    json.dump(main(), sys.stdout)
