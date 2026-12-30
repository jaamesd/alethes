"""The odds a face's light gives: exact against guessing, high for the issued colours, blind to a dark face, alert to one wrong colour.

.venv-vitals/bin/python test_facelight.py"""
import numpy as np

from shared import picture
from checks.light import check as facelight

LIN, results = facelight.LIN.astype(float), []


def film(rng, brightness, two=True, hold=6, slots=150, wrong=(), late=60, steady=False):
    """a face lit by the screen, over drifting exposure and noise; `wrong` changes are filmed in another colour"""
    n, half = slots // hold, hold // 2
    up, down = rng.integers(0, 8, n + 1), rng.integers(0, 8, n + 2)
    out = [{"index": i, "t_ms": i * 1000 / 30, "epoch": i // hold, "color_index": int(up[i // hold]), "rgb": picture.PALETTE_2[up[i // hold]],
            **({"epoch2": (i + half) // hold, "color2_index": int(down[(i + half) // hold])} if two else {})} for i in range(slots)]
    shown = np.array([[s["color_index"], s.get("color2_index", s["color_index"])] for s in out])
    for e in wrong:
        shown[shown.shape[0] // n * e:shown.shape[0] // n * (e + 1), 0] = (shown[shown.shape[0] // n * e, 0] + 3) % 8
    pal, t = LIN[np.array(picture.PALETTE_2)], np.arange(slots) * 1000 / 30 + late
    if steady:
        for s in out:
            s.update(symbol=0, qr=f"up {s['index']}", **({"qr2": f"down {s['index']}"} if s["index"] % hold == half else {}))
    skin = facelight.SKIN / np.linalg.norm(facelight.SKIN)
    light = (pal[shown[:, 0]] + (pal[shown[:, 1]] if two else 0)) @ skin.T * brightness
    drift = np.cumsum(rng.normal(0, 0.012, (slots, 1)), 0) + np.cumsum(rng.normal(0, 0.004, (slots, 3)), 0)
    return out, t, light + drift + rng.normal(0, 0.012, (slots, 3)), np.cumsum(rng.normal(0, 0.02, (slots, 8)), 0)


def check(name, ok, said=""):
    results.append(ok)
    print("ok  " if ok else "FAIL", name, said)


np.seterr(all="ignore")
rng = np.random.default_rng(3)
lit = facelight.judge(*film(rng, 0.9))
check("a lit face gives strong odds", lit["bits"] > 40, f"{lit['bits']:.0f} bits for {len(lit['reads'])} changes")
dark = [facelight.judge(*film(rng, 0.0))["bits"] for _ in range(4)]
check("an unlit face says nothing", max(map(abs, dark)) < 3, f"{min(dark):.1f} to {max(dark):.1f} bits")
wrong = facelight.judge(*film(rng, 0.9, wrong=(9,)))
low = min(wrong["reads"], key=lambda q: q["bits"])
check("one wrong colour stands out", low["bits"] < facelight.WRONG and wrong["bits"] < lit["bits"], f"worst {low['bits']} bits")
slots, t, skin, pose = film(rng, 0.9)
r = facelight.Reading(slots, t, skin, (pose - pose.mean(0)) / pose.std(0)).read()
luck = np.array([r.score(rng.integers(0, 8, len(r.ev)))[0] for _ in range(60)])
check("random colours stay within the odds", all((luck >= b).mean() <= 2.0 ** -b + 2 / len(luck) for b in (1, 2, 3, 5)) and luck.max() < 8, f"best of {len(luck)}: {luck.max():.1f} bits")
one = facelight.judge(*film(rng, 0.9, two=False, hold=10))
check("one colour for the whole screen works too", one["bits"] > 20, f"{one['bits']:.0f} bits for {len(one['reads'])} changes")
r20 = np.random.default_rng(20)
soon = facelight.judge(*film(r20, 0.9, late=8, steady=True))
check("so does a phone that writes just ahead of the light", soon["bits"] > 40 and soon["delay_ms"] == 0, f"{soon['bits']:.0f} bits, {soon['delay_ms']} ms")
print(f"{sum(results)}/{len(results)} passed")
raise SystemExit(not all(results))
