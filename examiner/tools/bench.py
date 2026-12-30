"""Reads what bench_models.py measured and prints, per detector: how well it ranks fakes above genuine clips, per kind of
fake and per condition, and how often it accuses a genuine clip.

    .venv-detect/bin/python bench.py            # markdown tables
    .venv-detect/bin/python bench.py --choose   # which detectors add something to each other, on held-out sources

Clips of one person or source stay together everywhere: in the bootstrap, in the folds, in the threshold."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"  # the machine is shared

import json
import sys

import numpy as np

import bench_clips as clips

FAMILIES = {"swap": ("swap",), "lipsync": ("lipsync",), "still": ("reenact", "generated"), "t2v": ("t2v",)}
ALARM = 0.05  # share of genuine clips a threshold may accuse where it is set


def auc(real, fake):
    """Chance that a fake scores above a genuine clip; ties count half"""
    real, fake = np.asarray(real, float), np.asarray(fake, float)
    real, fake = real[np.isfinite(real)], fake[np.isfinite(fake)]
    if not len(real) or not len(fake):
        return float("nan")
    return float(((fake[:, None] > real[None]).mean() + 0.5 * (fake[:, None] == real[None]).mean()))


def boot(real, fake, real_who, fake_who, n=1000, seed=3):
    """95% interval of the AUC when whole sources are drawn again"""
    g = np.random.default_rng(seed)

    def groups(who):
        who = np.asarray(who)
        return [np.flatnonzero(who == w) for w in np.unique(who)]
    gr, gf = groups(real_who), groups(fake_who)
    real, fake = np.asarray(real, float), np.asarray(fake, float)
    out = [auc(real[np.concatenate([gr[i] for i in g.integers(0, len(gr), len(gr))])], fake[np.concatenate([gf[i] for i in g.integers(0, len(gf), len(gf))])]) for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    m, w = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (m - w) / d, (m + w) / d


def fold_of(cluster, folds=5):
    return clips.seed_of("fold" + cluster.split("__")[0]) % folds


def of_clip(row, what="raw"):
    """A clip's score: the mean over its frames, NaN when no face was found"""
    v = row.get(what)
    return float(np.mean(v)) if v else float("nan")


class Table:
    """One detector's scores beside the clips they belong to"""

    def __init__(self, name, info):
        self.name = name
        rows = json.loads((clips.LAB / "scores" / f"{name}.json").read_text())
        self.info = [c for c in info if c["id"] in rows]
        self.rows = [rows[c["id"]] for c in self.info]
        for key in ("label", "group", "variant", "cluster", "phone", "in_dist", "file"):
            setattr(self, key, np.array([c[key] for c in self.info]))
        self.fold = np.array([fold_of(c) for c in self.cluster])
        self.score = {w: np.array([of_clip(r, w) for r in self.rows], float) for w in ("raw", "issued", "blind")}

    def pick(self, label, variant, group=None, phone=None):
        k = (self.label == label) & (self.variant == variant) & ~self.in_dist & np.isfinite(self.score["raw"])
        if group:
            k &= np.isin(self.group, group)
        return k & (self.phone == phone) if phone is not None else k

    def auc(self, variant="base", group=None, what="raw", ci=False):
        r, f = self.pick("real", variant), self.pick("fake", variant, group)
        s = self.score[what]
        a = auc(s[r], s[f])
        if not ci or not np.isfinite(a):
            return (a, a, a) if ci else a
        k, j = np.isfinite(s[r]), np.isfinite(s[f])
        return a, *boot(s[r][k], s[f][j], self.cluster[r][k], self.cluster[f][j])

    def pairs(self, variant="base", what="raw"):
        """(how many fakes outscore the genuine clip they were made from, of how many): free of any difference between datasets"""
        by = {(f, v): s for f, v, s in zip(self.file, self.variant, self.score[what])}
        both = [(self.score[what][i], by.get((self.info[i]["pair"], variant))) for i in np.flatnonzero(self.pick("fake", variant)) if self.info[i].get("pair")]
        both = [(a, b) for a, b in both if b is not None and np.isfinite(a) and np.isfinite(b)]
        return sum(a > b for a, b in both), len(both)

    def limits(self):
        """For each fold, the score that ALARM of the genuine clips of the other folds pass"""
        r = self.pick("real", "base")
        return {k: np.quantile(self.score["raw"][r & (self.fold != k)], 1 - ALARM) for k in range(5)}

    def share_above(self, keep, what="raw"):
        """(how many, of how many) pass the limit set without their own source"""
        lim, s = self.limits(), self.score[what]
        idx = np.flatnonzero(keep & np.isfinite(s))
        return sum(s[i] > lim[self.fold[i]] for i in idx), len(idx)


def share(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / max(1, n):.0f}%, {100 * lo:.0f}-{100 * hi:.0f})"


def tables(names=()):
    info = clips.everything()
    names = names or sorted(p.stem for p in (clips.LAB / "scores").glob("*.json"))
    ts = [Table(n, info) for n in names]
    ts.sort(key=lambda t: -t.auc())
    f = lambda x: "–" if not np.isfinite(x) else f"{x:.2f}"
    t = ts[0]
    print("genuine", int(t.pick("real", "base").sum()), "of", len(set(t.cluster[t.pick("real", "base")])), "sources; phone or webcam", int(t.pick("real", "base", phone=True).sum()))
    print({k: (int(t.pick("fake", "base", g).sum()), len(set(t.cluster[t.pick("fake", "base", g)]))) for k, g in FAMILIES.items()}, {v: int(t.pick("real", v).sum()) for v in clips.VARIANTS}, {v: int(t.pick("fake", v).sum()) for v in clips.VARIANTS})
    print("\n### Unaltered public clips\n\n| detector | AUC all [95%] | swap | lip-sync | still brought to life | generated video | false alarms, all genuine | false alarms, phone and webcam | fakes caught | fake above its own source |\n|---|---|---|---|---|---|---|---|---|---|")
    for t in ts:
        a, lo, hi = t.auc(ci=True)
        print(f"| {t.name} | {a:.2f} [{lo:.2f}, {hi:.2f}] | " + " | ".join(f(t.auc(group=g)) for g in FAMILIES.values())
              + f" | {share(*t.share_above(t.pick('real', 'base')))} | {share(*t.share_above(t.pick('real', 'base', phone=True)))} | {share(*t.share_above(t.pick('fake', 'base')))} | {share(*t.pairs())} |")
    print("\n### Conditions: AUC, and genuine clips above the limit set on unaltered ones\n\n| detector | " + " | ".join(f"{v} AUC [95%] | {v} false alarms" for v in clips.VARIANTS) + " |\n|---|" + "---|" * (2 * len(clips.VARIANTS)))
    for t in ts:
        cells = []
        for v in clips.VARIANTS:
            a, lo, hi = t.auc(v, ci=True)
            cells.append(f"{a:.2f} [{lo:.2f}, {hi:.2f}] | {share(*t.share_above(t.pick('real', v)))}")
        print(f"| {t.name} | " + " | ".join(cells) + " |")
    print("\n### Coloured light, as filmed / issued colour divided out / measured tint divided out\n\n| detector | light: AUC | light: false alarms | light: mean shift of genuine clips | app: AUC | app: false alarms |\n|---|---|---|---|---|---|")
    for t in ts:
        base = {f_: s for f_, s, k in zip(t.file, t.score["raw"], t.pick("real", "base")) if k}
        spread = np.std(list(base.values()))
        cells = []
        for v in ("light", "app"):
            r = t.pick("real", v)
            cells += [" / ".join(f(t.auc(v, what=w)) for w in t.score), " / ".join("{}/{}".format(*t.share_above(r, w)) for w in t.score)]
            if v == "light":
                cells.append(" / ".join(f"{np.nanmean([(t.score[w][i] - base[t.file[i]]) / spread for i in np.flatnonzero(r) if t.file[i] in base]):+.2f}" for w in t.score))
        print(f"| {t.name} | " + " | ".join(cells) + " |")
    kinds = ("blend", "mouth", "soft", "decoder")
    print("\n### This app's own recordings\n\n| detector | genuine above the limit: as filmed / issued colour out / tint out | highest place among public genuine clips | " + " | ".join(f"{k} above its control" for k in kinds) + " |\n|---|---|---|" + "---|" * len(kinds))
    for t in ts:
        own = (t.group == "own")
        pub = t.score["raw"][t.pick("real", "base")]
        by = {f_: s for f_, s in zip(t.file, t.score["raw"])}
        cells = []
        for k in kinds:
            pairs = [(by[f_], by[f_.split("__")[0] + "__control"]) for f_ in by if f_.endswith("__" + k) and f_.split("__")[0] + "__control" in by]
            cells.append(f"{sum(a > b for a, b in pairs)}/{len(pairs)}")
        top = np.nanmax(t.score["raw"][own]) if own.any() else np.nan
        print(f"| {t.name} | " + " / ".join("{}/{}".format(*t.share_above(own, w)) for w in t.score) + f" | {100 * np.mean(pub < top):.0f}% | " + " | ".join(cells) + " |")


def fit(x, y, w, c=1.0):
    """Logistic regression with an L2 penalty and weights at or above zero: a detector may add doubt, never take it away"""
    from scipy.optimize import minimize
    mean, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mean) / sd

    def loss(p):
        m = z @ p[1:] + p[0]
        q = 1 / (1 + np.exp(-m))
        return (w * (np.logaddexp(0, m) - y * m)).sum() + p[1:] @ p[1:] / (2 * c), np.r_[(w * (q - y)).sum(), z.T @ (w * (q - y)) + p[1:] / c]
    p = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, bounds=[(None, None)] + [(0, None)] * x.shape[1]).x
    return np.r_[p[0] - (p[1:] * mean / sd).sum(), p[1:] / sd]


def held_out(x, y, fold, w):
    """Every clip scored by weights fitted without its source"""
    out = np.zeros(len(y))
    for k in np.unique(fold):
        p = fit(x[fold != k], y[fold != k], w[fold != k])
        out[fold == k] = p[0] + x[fold == k] @ p[1:]
    return out


if __name__ == "__main__":
    if "--choose" in sys.argv:
        import bench_choose
        bench_choose.main()
    else:
        tables(sys.argv[1:])
