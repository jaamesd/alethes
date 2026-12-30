from kit import *
import json, math, os, random
HERE = os.path.dirname(os.path.abspath(__file__)) + "/../data/"; READS = json.load(open(HERE + "signals.json"))["reads"]; WAITS = json.load(open(HERE + "waits.json"))
LABEL = "Five videos, what four checks say about each, and the score. A real recording passes everything and is credible. One that was tampered with offline, after it was signed, has hashes that don't match. One displaced in time or space, such as old footage shown as new, doesn't show the right pattern, and the location doesn't fit. Neither is credible. When frames are tampered with online, before they are signed, by editing them or with a live face swap, the attacker has a choice, which the animation shows: rushed, the frames are signed quickly but other checks fail, above all the camera's noise is missing, and with more care those checks pass but every frame is signed late. In between it is a little of both and doubtful. At either end it isn't credible."
CASES = dict(real=("real recording", ""), edit=("tampered offline", "edited after signing"), old=("displaced", "in time or space"), slow=("tampered online", "edited frames"), swap=("tampered online", "live face swap"))
CHECKS = ("noise", "shape", "actions", "location", "detectors")
FIXED = dict(real=(), edit=(), old=("actions", "location"))    # the other checks that fail
FAILS = dict(slow=("detectors", "noise", "shape"), swap=("detectors", "noise"))  # those that fail in a rushed fake; the first ones hold out longest
START = dict(real=40, edit=300, slow=500, old=700, swap=850)  # each video has its own stretch of the recorded times
DELAY = dict(slow=(45, 700, .3), swap=(25, 520, .4))        # made up: what a rushed and a careful attack add to a frame, in ms, and their spread
N, T, HOLD = 20, 14, .12                                    # steps from rushed to careful, seconds for a round trip, the part of it spent at each end
TIMES = [0] + [HOLD + (.5 - HOLD) * i / N for i in range(1, N + 1)] + [.5 + HOLD + (.5 - HOLD) * i / N for i in range(1, N + 1)]
STEPS = [*range(N + 1), *range(N - 1, -1, -1)]
def way(k): return STEPS if k == "swap" else [N - s for s in STEPS]   # one gets more careful while the other gets more rushed
def show(values, draw):
    """draw(v) for each value, visible while it holds; without animation the first one stays"""
    o = ""
    for v in sorted(set(values), key=values.index):
        seen = ["visible" if q == v else "hidden" for q in values]; keep = [0] + [i for i in range(1, len(seen)) if seen[i] != seen[i-1]]
        a = f'<animate attributeName="visibility" dur="{T}s" repeatCount="indefinite" calcMode="discrete" keyTimes="{";".join(f"{TIMES[i]:.4f}".rstrip("0").rstrip(".") for i in keep)}" values="{";".join(seen[i] for i in keep)}"/>' if len(keep) > 1 else ""
        o += f'<g visibility="{seen[0]}">{a}{draw(v)}</g>'
    return o
def waits(k, n, s):
    """how long each of n frames in a row took to be signed; an attack adds a different delay to every one"""
    v = WAITS[START[k] + (0 if n > 20 else 10):][:n]
    if k not in DELAY: return v
    r = random.Random(k); a, b, d = DELAY[k]; m = a * (b / a) ** (s / N); return [q + m * math.exp(r.gauss(0, d)) for q in v]
def took(k, s): return sorted(waits(k, 32, s))[16] / 1000
def pace(ms):
    """0 to 8, from green over yellow to red, as the time goes from 0.15 to 0.9 seconds: a scale, since there is no limit"""
    return max(0, min(8, round(8 * math.log(ms / 150) / math.log(6))))
def times(x, y, w, n, h, k, s):
    """one bar per frame, colored by its own time"""
    d = w / n; bars = {}
    for i, a in enumerate(waits(k, n, s)): bars.setdefault(pace(a), []).append(f"M{f(x+(i+.5)*d)} {f(y)}v{f(-min(a, 1000)*h/1000)}")
    return "".join(f'<path class="x-frames x-t{c}" stroke-width="{f(d*5/6)}" d="{"".join(b)}"/>' for c, b in bars.items())
def reads(x, y, w, n, key):
    """the colors shown above, those filmed below; a red mark under each that differs"""
    r = random.Random(key); a = [q[1] for q in READS[:n]] if key == "real" else [r.randrange(8) for _ in range(n)]
    seen = [q[2] for q in READS[:n]] if key == "real" else [r.randrange(8) for _ in a] if key == "old" else a; k = w / n
    s = lambda v, y: "".join(f'<rect x="{f(x+i*k)}" y="{f(y)}" width="{f(k)}" height="14" fill="var(--a-{TINTS[c]})"/>' for i, c in enumerate(v))
    return f'<g class="x-real">{s(a, y) + s(seen, y + 20)}</g>' + "".join(f'<rect class="a-late" x="{f(x+i*k+1)}" y="{f(y+37)}" width="{f(k-2)}" height="4"/>' for i, (p, q) in enumerate(zip(a, seen)) if p != q)
def hashes(x, y, w, n, edited):
    """the video's hashes above, the signed ones below; after the edited frame every hash takes the change in, so none of them match either"""
    return stream(x, y, w, n, wrong=round(n * .45) if edited else None) + stream(x, y + 25, w, n, "signed")
def failing(k, s): return FIXED[k] if k in FIXED else FAILS[k][:3 if s < N * .3 else 2 if s < N * .5 else 1 if s < N * .75 else 0]
def by_time(t): return "yes" if t < .2 else "doubt" if t < .45 else "no"
def by_others(l): return "no" if "noise" in l or len(l) > 2 else "doubt" if l else "yes"
def score(k, s):
    """the worst of the four cells"""
    v = [by_time(took(k, s)), by_others(failing(k, s)), "no" if k in ("edit", "old") else "yes"]; return next(q for q in ("no", "doubt", "yes") if q in v)
assert all((score(k, s) == "yes") == (k == "real") for k in CASES for s in range(N + 1))
TINT, INK = dict(yes="passes", doubt="doubt", no="fails"), dict(yes="good", doubt="unsure", no="bad")
SCORE = dict(yes="credible", doubt="doubtful", no="not credible")
def tint(x, y, w, h, v): return f'<rect class="a-{TINT[v]}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{R}"/>'
def cell(x, y, w, h, v, body): return tint(x, y, w, h, v) + body
def states(k, what, draw): return show([what(s) for s in way(k)], draw) if k in FAILS else draw(what(0))
def row(k, xs, y, w, h, n, p, step, last):
    """one video against the four checks; p: padding of a cell, last: width of the last one"""
    i = w - 2 * p; m = lambda x: x + w / 2
    bad = lambda v, a, b: tint(a, y, w, h, "no" if v else "yes") + text(a + w / 2, y + h - 12, "no match" if v else "match", "bad" if v else "good", "middle") + b
    o = bad(k == "edit", xs[0], hashes(xs[0] + p, y + 14, i, n[0], k == "edit")) + bad(k == "old", xs[2], reads(xs[2] + p, y + 18, i, n[2], k))
    o += states(k, lambda s: s, lambda s: cell(xs[1], y, w, h, by_time(took(k, s)), times(xs[1] + p, y + 68, i, n[1], 60, k, s) + text(m(xs[1]), y + h - 12, f"{took(k, s):.2f} s", INK[by_time(took(k, s))], "middle"))) + line([(xs[1] + p - 3, y + 69), (xs[1] + w - p + 3, y + 69)])
    def others(l): return tint(xs[3], y, last, h, by_others(l)) + "".join((at(xs[3] + p + 6, y + h / 2 + step * (j - 2), cross(0, 0, 7) if c in l else yes(0, 0), .62) + text(xs[3] + p + 17, y + h / 2 + 5 + step * (j - 2), c, "bad" if c in l else "")) for j, c in enumerate(CHECKS))
    return o + states(k, lambda s: failing(k, s), others)
def slider(x0, x1, y, k):
    """where between rushed and careful the attack is"""
    a, b = (x0, x1) if k == "swap" else (x1, x0); t = f'0;{HOLD};.5;{.5+HOLD};1'
    return line([(x0, y), (x1, y)], cls="soft") + f'<circle class="x-spot" cx="{f(a)}" cy="{f(y)}" r="7"><animate attributeName="cx" dur="{T}s" repeatCount="indefinite" keyTimes="{t}" values="{f(a)};{f(a)};{f(b)};{f(b)};{f(a)}"/></circle>'
def wide():
    X, w, H = [192 + 155 * i for i in range(5)], 148, 104; o = "".join(text(x + w / 2, 18, t, "name", "middle") for x, t in zip(X, ("Hashes", "Time to sign", "Pattern", "Other checks", "Score")))
    for j, (k, name) in enumerate(CASES.items()):
        y = 38 + j * (H + 8); o += line([(0, y - 4), (W, y - 4)], cls="dim") + row(k, X, y, w, H, (11, 24, 14), 10, 19.5, w) + text(0, y + (22 if k in FAILS else 48 if name[1] else 58), name[0], "name") + (text(0, y + (43 if k in FAILS else 69), name[1], "soft") if name[1] else "")
        if k in FAILS: o += slider(8, 160, y + 66, k) + text(0, y + 92, "rushed", "soft") + text(168, y + 92, "careful", "soft", "end")
        o += states(k, lambda s: score(k, s), lambda v: cell(X[4], y, w, H, v, text(X[4] + w / 2, y + H / 2 + 6, SCORE[v], INK[v], "middle")))
    return 38 + 5 * (H + 8) - 8, o
def phone():
    X, w, H = [87 * i for i in range(4)], 83, 98; y = 74; o = "".join(text(x + (w if x < X[3] else 99) / 2, 33 - 17 * (len(t) - 1 - i), v, "name", "middle") for x, t in zip(X, (("Hashes",), ("Time", "to sign"), ("Pattern",), ("Other", "checks"))) for i, v in enumerate(t))
    for k, name in CASES.items():
        o += line([(0, y - 31), (P, y - 31)], cls="dim") + text(0, y - 9, name[0] + (f' <tspan class="a-soft" font-weight="400">{name[1]}</tspan>' if name[1] else ""), "name") + states(k, lambda s: score(k, s), lambda v: text(P, y - 9, SCORE[v], INK[v], "end")); more = 0
        o += row(k, X, y, w, H, (7, 14, 9), 6, 18.5, 99)
        if k in FAILS: o += text(0, y + H + 22, "rushed", "soft") + text(P, y + H + 22, "careful", "soft", "end") + slider(64, 292, y + H + 17, k); more = 30
        y += H + 40 + more
    return y - 40, o
