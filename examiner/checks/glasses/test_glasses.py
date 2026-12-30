"""Codes in the glasses: found when they are there, worth nothing when another recording's codes, late ones or none are.

.venv-vitals/bin/python test_glasses.py"""
import base64

import cv2
import numpy as np

from checks.glasses import check as G

results = []


def check(name, ok, said=""):
    results.append(ok)
    print("ok  " if ok else "FAIL", name, said)


def slots(rng, n=24, hold=500):
    head = rng.bytes(4)
    text = lambda i: base64.b32encode(head + int(i).to_bytes(4, "big") + rng.bytes(7)).decode()
    return [{"index": i, "t_ms": i * hold, "qr": text(i), "qr2": text(i)} for i in range(n)]


def mask_of(text):
    return sum(map(ord, text)) % 8


def glass(rng, text, module=4.4, noise=6.0, blur=1.1):
    """what a glass shows of the screen: a slanted, dim, blurred code before skin; None is an empty bright screen"""
    n = G.Q + 2 * G.PAD
    t = np.ones((n, n), np.float32)
    if text:
        t[G.PAD:-G.PAD, G.PAD:-G.PAD] = 1 - G.draw(text, mask_of(text))
    t = cv2.resize(t, None, fx=G.P, fy=G.P, interpolation=cv2.INTER_NEAREST)
    a = np.array([[0.8, 0.05], [0.06, 1.0]]) * module / G.P
    out = cv2.warpAffine(t, np.c_[a, [120 + rng.uniform(-8, 8), 60 + rng.uniform(-8, 8)]], (330, 312), flags=cv2.INTER_AREA, borderValue=0)
    skin = cv2.GaussianBlur(rng.normal(0, 1, out.shape).astype(np.float32), (0, 0), 6)
    return cv2.GaussianBlur(70 + 60 * out + 12 * skin / skin.std(), (0, 0), blur) + rng.normal(0, noise, out.shape).astype(np.float32)


def even(g):
    low = cv2.GaussianBlur(g, (0, 0), 11.5)
    return np.clip((g - low) / (np.sqrt(cv2.GaussianBlur((g - low) ** 2, (0, 0), 11.5)) + G.EVEN), -3, 3).astype(np.float32)


def see(rng, codes, shown, every=100):
    """looks at a film of `shown`, [(time, text or None)], as looks() gives them; and how often a code was accepted"""
    out = []
    for t, text in shown:
        g = even(glass(rng, text))
        _, h = G.search(g, codes.picture, 4.4)
        v, h = max((G.fit(g, codes.picture, h, cv2.MOTION_AFFINE), G.fit(g, codes.picture, h)), key=lambda q: q[0])
        if h is None or v < G.KEEP:
            continue
        seen = G.flatten(g, h)
        if codes.corners(seen) >= G.CORNERS:
            out.append((t, 0, 0, v, codes.against(seen, 0)))
    return out


rng = np.random.default_rng(5)
mine, other = slots(rng), slots(rng)
codes = G.Codes(mine)
times = np.arange(300, 6000, 250.0)
at = lambda s, t: s[max(0, int((t - 40) // 500))]["qr"]
right = G.summary(see(rng, codes, [(t, at(mine, t)) for t in times]), len(times), codes)
check("issued codes in the glass give strong odds", right["bits"] > 40 and right["right"] >= 0.8 * right["codes"], f"{right['bits']} bits, {right['right']} of {right['codes']}")
check("and are reported", [s["name"] for s in G.signal(right)] == ["codes_in_glasses"])
looks_ = see(rng, codes, [(t, at(mine, t)) for t in times])
whole, half = G.read(looks_, codes), G.read([q for q in looks_ if q[0] < 3000], codes)
then = [v for t, v in whole[3] if t < 3000][-1]
check("the odds told along the way are those of the film up to there", abs(whole[3][-1][1] - whole[0]) < 0.001 and abs(then - half[0]) < 0.001, f"{then} and {half[0]:.1f}, in the end {whole[0]:.1f}")
r120 = np.random.default_rng(120)
fast = [{"index": k, "t_ms": 1000 * k / 60, "symbol": k % 2, "qr": code_ if (code_ := mine[k % len(mine)]["qr"]) else None} for k in range(80)]
quick = G.Codes(fast)
seen_ = []
for n, k in enumerate(range(4, 24, 2)):
    z = r120.normal(size=40 + G.DECOYS)
    z = (z - z[-G.DECOYS:].mean()) / z[-G.DECOYS:].std()
    z[k] += 1.8
    seen_.append((1000 * 2 * k / 60 + 65 + (17 if n == 9 else 0), 0, 0, 0.5, z))
total, _, _, along = G.read(seen_, quick)
check("the last point of the odds is the whole, whichever delay is best", abs(along[-1][1] - total) < 0.001 and along == sorted(along), f"{along[-1][1]} and {total:.3f}")
two = G.Codes([{"index": k, "t_ms": 400.0 * k, "symbol": k % 2, "qr": mine[k]["qr"]} for k in range(12)])
r1, again_ = np.random.default_rng(1), []
for t, s in [(q, 0) for q in (100, 900, 1700, 2500, 3300, 4100)] + [(4500, 1), (4700, 0)]:
    z = r1.normal(size=len(two.at[s]) + G.DECOYS)
    z = (z - z[-G.DECOYS:].mean()) / z[-G.DECOYS:].std()
    z[two.shown(s, t - 40)] += 3
    again_.append((t, 0, s, 0.5, z))
curve = G.read(again_, two)[3]
for t in (4100, 4500, 4700):
    upto = G.read([q for q in again_ if q[0] <= t], two)[0]
    check(f"a code seen again changes nothing before that: at {t} ms", abs(dict(map(tuple, curve))[t] - upto) < 0.001, f"{dict(map(tuple, curve))[t]} and {upto:.3f}")
wrong = G.summary(see(rng, codes, [(t, at(other, t)) for t in times]), len(times), codes)
check("another recording's codes say nothing", wrong["bits"] < 4 and not G.signal(wrong), f"{wrong['bits']} bits, {wrong['right']} of {wrong['codes']}")
late = G.summary(see(rng, codes, [(t, at(mine, t - 1500)) for t in times if t > 1800]), len(times), codes)
check("the right codes 1.5 s late say nothing", late["bits"] < 4 and not G.signal(late), f"{late['bits']} bits")
empty = see(rng, codes, [(t, None) for t in times])
check("a bright screen without a code is not taken for one", len(empty) <= 2, f"{len(empty)} of {len(times)} looks")
check("no glasses, no word", G.signal(G.summary([], 50, codes)) == [])
# the odds must be one on average whatever the film shows, or they are not odds
noise = [(float(t), 0, 0, 0.5, np.random.default_rng(k).normal(0, 1, len(mine) + G.DECOYS) + 0.0) for k, t in enumerate(times)]
mean = []
for k in range(300):
    r = np.random.default_rng(1000 + k)
    mean.append(2.0 ** G.read([(t, a, b, c, np.r_[r.permutation(z)]) for t, a, b, c, z in noise], codes)[0])
check("chance gives odds of about one", 0.3 < np.mean(mean) < 2.0 and np.mean(np.array(mean) >= 2 ** 4) <= 2 ** -4, f"mean {np.mean(mean):.2f}, over 4 bits in {np.mean(np.array(mean) >= 16):.1%}")
r9 = np.random.default_rng(9)
ups, downs = slots(r9, 120), slots(r9, 120)
steady = [{"index": k, "t_ms": 1000 * k / 60, "symbol": 0, "qr": ups[k]["qr"], **({"qr2": downs[k]["qr"]} if k == 0 or k % 12 == 6 else {})} for k in range(120)]
stay = G.Codes(steady)
check("where the lower code stays each place has its own codes", [len(a) for a in stay.at] == [120, 11] and stay.shown(1, 150) == 1 and stay.shown(1, 299) == 1 and stay.shown(1, 301) == 2 and stay.shown(0, 151) == 9)
def looked(late, of=lambda k, n: k):
    out = []
    for t in range(150, 1950, 50):
        for s in (0, 1):
            z, k = r9.normal(size=len(stay.at[s]) + G.DECOYS), stay.shown(s, t - late)
            z = (z - z[-G.DECOYS:].mean()) / z[-G.DECOYS:].std()
            if k is not None:
                z[of(k, len(stay.at[s]))] += 6
            out.append((float(t), 0, s, 0.5, z))
    return G.read(out, stay)
got, odd = looked(5), looked(5, lambda k, n: (k + 4) % n)
check("and both are read, at a delay shorter than other phones have", got[0] > 40 and abs(got[1] - 5) <= 5, f"{got[0]:.0f} bits at {got[1]} ms")
check("other codes in those places say nothing", odd[0] < 4, f"{odd[0]:.1f} bits")
d = G.decoy(mine[3]["qr"], rng)
check("a decoy keeps the session and the count", base64.b32decode(d)[:8] == base64.b32decode(mine[3]["qr"])[:8] and d != mine[3]["qr"] and len(d) == 24)
print(f"{sum(results)}/{len(results)} passed")
raise SystemExit(not all(results))
