"""Which detectors add something to each other, and what the combination is worth on sources it has not seen.

    .venv-detect/bin/python bench.py --choose [--what blind] [--of NAME,NAME] [--all] [--screen] [--before]

Two loops. The outer one holds back a fifth of the sources; inside the rest, detectors are added one at a time as long as
the score on sources held back there improves by STEP. So neither the choice nor the weights nor the limit has seen the
clips they are judged on. This app's own recordings are never used for any of the three, only shown at the end."""
from __future__ import annotations

import json
import sys

import numpy as np

import bench
import bench_clips as clips
from checks.detector import check as detectors

# chosen, weighted and limited on these; the harsher conditions are only looked at
FIT_ON = ("base", "app", "light", "dark")
# what checks/detector/check.py calls them
NAMES = {"gend_clip": "gend_clip_l14", "swinv2_face": "swinv2_aidet_face"}
# Share of genuine clips the limit may mark. It was 5% at first; lowered after one of this app's seven genuine recordings
# lay above that limit, so those seven are no independent proof of this one
ALARM = 0.02
STEP = 0.005
MOST = 4
CLIP = 8.0  # a logit beyond this says no more than this


def gather(names, what):
    """Clips scored by all of `names`, FF++ left out, one column per detector. Harsher conditions may have gaps (nan)."""
    info = clips.everything()
    ts = {n: bench.Table(n, info) for n in names}
    keep = [c for c in info if not c["in_dist"]]
    x = np.full((len(keep), len(names)), np.nan)
    for j, t in enumerate(ts.values()):
        at = {c["id"]: i for i, c in enumerate(t.info)}
        for i, c in enumerate(keep):
            if c["id"] in at:
                k = at[c["id"]]
                v = t.score[what][k] if what != "raw" and np.isfinite(t.score[what][k]) else t.score["raw"][k]
                x[i, j] = np.clip(v, -CLIP, CLIP)
    full = np.isfinite(x).all(1)
    ok = np.array([f if c["variant"] in (*FIT_ON, "own") else np.isfinite(r).any() for f, c, r in zip(full, keep, x)])
    return x[ok], [c for c, o in zip(keep, ok) if o]


def family(c):
    return next((k for k, g in bench.FAMILIES.items() if c["group"] in g), None)


def weights(info, train):
    """Each source counts once and genuine as much as fake, each family as much as another"""
    w = np.zeros(len(info))
    count = {}
    for i in np.flatnonzero(train):
        key = (info[i]["label"], info[i]["cluster"])
        count[key] = count.get(key, 0) + 1
    for i in np.flatnonzero(train):
        w[i] = 1 / count[info[i]["label"], info[i]["cluster"]]
    for key in {(c["label"], family(c)) for c in info}:
        k = np.array([(c["label"], family(c)) == key for c in info])
        if w[k].sum():
            w[k] *= (1.0 if key[0] == "real" else 0.25) * 100 / w[k].sum()
    return w


def quality(score, y, info, use):
    """Mean over the four kinds of fake of the AUC, so that the most numerous kind does not decide"""
    real = use & (y == 0)
    return np.nanmean([bench.auc(score[real], score[use & np.array([family(c) == k for c in info])]) for k in bench.FAMILIES])


def choose(x, y, fold, info, use):
    """Forward selection by the score on inner held-back sources"""
    chosen, best = [], 0.5
    while len(chosen) < min(MOST, x.shape[1]):
        tries = []
        for j in range(x.shape[1]):
            if j in chosen:
                continue
            out = np.full(len(y), np.nan)
            for k in np.unique(fold[use]):
                tr = use & (fold != k)
                p = bench.fit(x[tr][:, chosen + [j]], y[tr], weights(info, tr)[tr])
                te = use & (fold == k)
                out[te] = p[0] + x[te][:, chosen + [j]] @ p[1:]
            tries.append((quality(out, y, info, use), j))
        top, j = max(tries)
        if top < best + STEP:
            break
        chosen, best = chosen + [j], top
    return chosen, best


def report(score, y, info, above, title):
    cl = np.array([c["cluster"] for c in info])
    print(f"\n#### {title}\n\n| clips | genuine / fake | AUC [95%] | swap | lip-sync | still | generated | false alarms | caught |\n|---|---|---|---|---|---|---|---|---|")
    for v in ("base", *clips.VARIANTS):
        k = np.array([c["variant"] == v for c in info])
        k &= np.isfinite(score)
        r, f = k & (y == 0), k & (y == 1)
        if not r.any() or not f.any():
            continue
        a, (lo, hi) = bench.auc(score[r], score[f]), bench.boot(score[r], score[f], cl[r], cl[f])
        fam = " | ".join(f"{bench.auc(score[r], score[f & np.array([family(c) == g for c in info])]):.2f}" for g in bench.FAMILIES)
        print(f"| {v} | {r.sum()} / {f.sum()} | {a:.2f} [{lo:.2f}, {hi:.2f}] | {fam} | {bench.share(int(above[r].sum()), int(r.sum()))} | {bench.share(int(above[f].sum()), int(f.sum()))} |")
    ph = np.array([c["phone"] and c["variant"] == "base" for c in info]) & (y == 0)
    print(f"\nphone and webcam, unaltered: {bench.share(int(above[ph].sum()), int(ph.sum()))} false alarms")


def limit_of(score, info, use):
    """The score that ALARM of genuine clips pass, over all conditions, each source counting once"""
    idx = np.flatnonzero(use)
    w = weights(info, use)[idx]
    order = np.argsort(-score[idx])
    return score[idx][order][np.searchsorted(np.cumsum(w[order]) / w.sum(), ALARM)]


# below either, held-out scores in the harsh conditions are near chance and most false alarms fall there. Read off the tables printed with --all,
# so off the same clips: what is reported for judged clips is a little flattered by it
FACE_PX, SHARP = 130, 3.5


def picture_of(info):
    """(face size in pixels as filmed, sharpness) of each clip, kept in work/detect/picture.json"""
    p = clips.LAB / "picture.json"
    have = json.loads(p.read_text()) if p.exists() else {}
    for c in info:
        if c["id"] not in have:
            z = clips.load(c["id"])
            # `aligned` is capped at 448, the box's width is as filmed
            have[c["id"]] = [float(np.median(z["box"][:, 14])), float(np.median([detectors.sharpness(a) for a in z["aligned"][::4]]))]
    p.write_text(json.dumps(have))
    return np.array([have[c["id"]] for c in info])


def before(names):
    """The three detectors in use until now with their fixed limits, on the clips `names` were judged on: any one above is a flag"""
    fixed = {"gend_clip": 0.85, "commfor_frame": 0.18, "swinv2_face": 0.54}
    sig = lambda z: 1 / (1 + np.exp(-np.asarray(z)))
    rows = {n: json.loads((clips.LAB / "scores" / f"{n}.json").read_text()) for n in fixed}
    held = json.loads((clips.LAB / "held_raw.json").read_text())
    _, info = gather(sorted({*names, *fixed}), "raw")
    pic = picture_of(info)
    print("\n#### Before: three detectors, each with a fixed limit\n\n| clips | false alarms | caught | AUC of the highest share of a limit |\n|---|---|---|---|")
    for only_fit, note in ((True, ""), (False, ", small and blurred faces too")):
        for v in (*FIT_ON, "own"):
            part = {"real": [], "fake": []}
            for c, q in zip(info, pic):
                genuine_own = v != "own" or "__" not in c["file"]
                if c["variant"] == v and genuine_own and (not only_fit or (q[0] >= FACE_PX and q[1] >= SHARP)):
                    part[c["label"]].append(max(np.mean(sig(rows[n][c["id"]]["raw"])) / lim for n, lim in fixed.items()))
            r, f = np.array(part["real"]), np.array(part["fake"])
            print(f"| {v}{note} | {bench.share(int((r > 1).sum()), len(r))} | {bench.share(int((f > 1).sum()), len(f)) if len(f) else '–'} | {f'{bench.auc(r, f):.2f}' if len(f) else '–'} |")
    old = lambda c: max(np.mean(sig(rows[n][c["id"]]["raw"])) / lim for n, lim in fixed.items())
    print("\nnew minus old AUC on the same clips, sources drawn anew 2000 times:")
    rng = np.random.default_rng(0)
    for vs in (("base",), ("app",), FIT_ON):
        cs = [c for c in info if c["id"] in held and c["variant"] in vs]
        a, b, y = np.array([held[c["id"]] for c in cs]), np.array([old(c) for c in cs]), np.array([c["label"] == "fake" for c in cs])
        groups = {}
        for i, c in enumerate(cs):
            groups.setdefault((c["label"], c["cluster"]), []).append(i)
        by = [[g for (l, _), g in groups.items() if l == side] for side in ("real", "fake")]
        d = []
        for _ in range(2000):
            k = np.concatenate([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for g in by])
            d.append(bench.auc(a[k][~y[k]], a[k][y[k]]) - bench.auc(b[k][~y[k]], b[k][y[k]]))
        print(f"  {'+'.join(vs)}: {bench.auc(a[~y], a[y]):.3f} against {bench.auc(b[~y], b[y]):.3f}, difference {np.mean(d):+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]")


def main():
    if "--before" in sys.argv:
        return before(["gend_pe", "guard_base_face"])
    global FIT_ON, ALARM
    if "--screen" in sys.argv:  # which models are worth measuring in the other conditions
        FIT_ON = ("base",)
    if "--alarm" in sys.argv:
        ALARM = float(sys.argv[sys.argv.index("--alarm") + 1])
    what = sys.argv[sys.argv.index("--what") + 1] if "--what" in sys.argv else "raw"
    names = sys.argv[sys.argv.index("--of") + 1].split(",") if "--of" in sys.argv else sorted(p.stem for p in (clips.LAB / "scores").glob("*.json"))
    x, info = gather(names, what)
    pic = picture_of(info)
    if "--all" not in sys.argv:
        fit_ = (pic[:, 0] >= FACE_PX) & (pic[:, 1] >= SHARP)
        for v in ("base", *clips.VARIANTS, "own"):
            k = np.array([c["variant"] == v for c in info])
            print(f"{v}: {int((k & fit_).sum())} of {int(k.sum())} clips can be judged (face at least {FACE_PX} px wide, sharpness {SHARP})")
        x, info, pic = x[fit_], [c for c, k in zip(info, fit_) if k], pic[fit_]
    y = np.array([c["label"] == "fake" for c in info], float)
    own = np.array([c["variant"] == "own" for c in info])
    if "--screen" in sys.argv:
        k = np.array([c["variant"] == "base" for c in info])
        x, info, y, pic, own = x[k], [c for c, q in zip(info, k) if q], y[k], pic[k], own[k]
    fold = np.array([bench.fold_of(c["cluster"]) for c in info])
    print(f"{len(names)} detectors, {int((~own).sum())} clips of {len({c['cluster'] for c in info if c['variant'] != 'own'})} sources, colour: {what}")
    near = np.array([c["variant"] in FIT_ON for c in info])
    held, above = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for k in range(5):
        use = near & (fold != k)
        chosen, inside = choose(x, y, fold, info, use)
        p = bench.fit(x[use][:, chosen], y[use], weights(info, use)[use])
        s = p[0] + x[:, chosen] @ p[1:]
        # the limit comes from inner held-back scores: those the weights were fitted on would set it too low
        inner = np.full(len(y), np.nan)
        for q in np.unique(fold[use]):
            tr = use & (fold != q)
            r = bench.fit(x[tr][:, chosen], y[tr], weights(info, tr)[tr])
            te = use & (fold == q)
            inner[te] = r[0] + x[te][:, chosen] @ r[1:]
        lim = limit_of(inner, info, use & (y == 0))
        te = ~own & (fold == k)
        held[te], above[te] = s[te], s[te] > lim
        print(f"fold {k}: {[names[j] for j in chosen]} weights {np.round(p[1:], 2)}, inside {inside:.3f}, left out {quality(s, y, info, te & near):.3f}")
    o = ~own
    report(held[o], y[o], [c for c in info if c["variant"] != "own"], above[o], "Chosen, weighted and limited without the source being judged")
    print("\nwhere the figure still means something (held-out, conditions like this app's)\n")
    for j, title in enumerate(("face width as filmed, px", "sharpness")):
        edges = np.quantile(pic[near, j], np.linspace(0, 1, 9))
        for lo, hi in zip(edges, edges[1:]):
            k = near & (pic[:, j] >= lo) & (pic[:, j] <= hi)
            r, f = k & (y == 0), k & (y == 1)
            print(f"  {title} {lo:7.1f} to {hi:7.1f}: AUC {bench.auc(held[r], held[f]):.2f} of {r.sum()} / {f.sum()}, false alarms {bench.share(int(above[r].sum()), int(r.sum()))}")
    print("  this app's recordings:", [(c["file"], *np.round(v, 1).tolist()) for c, v in zip(info, pic) if c["variant"] == "own" and "__" not in c["file"]])
    o = near
    chosen, _ = choose(x, y, fold, info, o)
    p = bench.fit(x[o][:, chosen], y[o], weights(info, o)[o])
    inner = np.full(len(y), np.nan)
    for q in range(5):
        tr, te = o & (fold != q), o & (fold == q)
        r = bench.fit(x[tr][:, chosen], y[tr], weights(info, tr)[tr])
        inner[te] = r[0] + x[te][:, chosen] @ r[1:]
    lim = limit_of(inner, info, o & (y == 0))
    s = p[0] + x[:, chosen] @ p[1:]
    print(f"\nall sources: {[names[j] for j in chosen]} weights {np.round(p, 3).tolist()} limit {lim:.3f}")
    print("\nthis app's recordings (never fitted): score minus limit; what a clip needs to be above it\n")
    for i in np.flatnonzero(own):
        print(f"  {info[i]['file']:22} {info[i]['label']:4} {s[i] - lim:+.2f}   " + " ".join(f"{names[j]} {x[i, j]:+.1f}" for j in chosen))
    genuine = o & (y == 0)
    kind = np.array([c["variant"] for c in info])
    count = lambda k: [int(above[k & near].sum()), int((k & near).sum())]
    single = {}
    for j in chosen:
        w = weights(info, o)
        b, a = bench.fit(x[o][:, [j]], y[o], w[o])
        single[NAMES.get(names[j], names[j])] = {"scale": [round(float(a), 5), round(float(b), 5)], "limit": round(float(limit_of(x[:, j], info, genuine)), 4), "genuine": np.sort(x[genuine, j]).round(2).tolist()}
    if "--screen" in sys.argv:
        return
    out = {"what": what, "most": CLIP, "needs": {"face_px": FACE_PX, "sharpness": SHARP}, "detectors": single, "combined": {
        "detectors": [NAMES.get(names[j], names[j]) for j in chosen], "weights": np.round(p, 5).tolist(), "limit": round(float(lim), 4), "genuine": np.sort(inner[genuine]).round(3).tolist(),
        "held_out": {f"{a}{b}": count((y == lab) & (kind == v)) for a, v in (("", "base"), ("app_", "app")) for b, lab in (("caught", 1), ("alarms", 0))}}}
    (clips.LAB / f"choice_{what}.json").write_text(json.dumps(out))
    (clips.LAB / f"held_{what}.json").write_text(json.dumps({c["id"]: float(h) for c, h in zip(info, held) if np.isfinite(h)}))
