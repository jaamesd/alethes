"""checks/led/check.py on made-up faces: the right levels are found, wrong ones are not, and the odds are honest."""
import sys

import numpy as np

from checks.led import check as L

PAL = [0, 0.1, 0.2, 0.4]


def film(rng, strength, n=40, every=231.0, noise=0.03):
    level = rng.integers(4, size=n)
    plan = [(1000 + k * every, PAL[v]) for k, v in enumerate(level)]
    t = np.arange(1000, 1000 + n * every, 1000 / 30)
    now = np.array(PAL)[level[np.clip(((t - 1000 - 8) // every).astype(int), 0, n - 1)]] / 0.4
    drift = np.cumsum(rng.normal(0, 0.012, len(t)))
    return t, np.log1p(strength * now) + drift + rng.normal(0, noise, len(t)), plan


def other(rng, plan):
    return [(a, PAL[rng.integers(4)]) for a, _ in plan]


def main():
    rng, ok = np.random.default_rng(3), []

    def check(name, good, said=""):
        ok.append(good)
        print("ok  " if good else "FAIL", name, said)

    right = [L.score(*film(rng, 1.0), PAL) for _ in range(6)]
    check("a lit face follows its levels", min(r[0] for r in right) > 20, [round(r[0], 1) for r in right])
    check("its steps go the right way", all((q[2] - q[1]) * q[3] > 0 for r in right for q in r[2] if abs(q[2] - q[1]) > 0.15))
    unlit = [L.score(*film(rng, 0.0), PAL)[0] for _ in range(12)]
    check("a face the LED never reached gives no support", max(unlit) < 4, round(max(unlit), 1))
    wrong = []
    for _ in range(6):
        t, y, plan = film(rng, 1.0)
        wrong += [L.score(t, y, other(rng, plan), PAL)[0] for _ in range(10)]
    check("other levels than the film's never pass", max(wrong) < 4, round(max(wrong), 1))
    check("the odds are no better than they claim", np.mean(np.exp2(wrong + unlit)) < 1.6, round(float(np.mean(np.exp2(wrong + unlit))), 2))
    late = film(rng, 1.0)
    check("half a second late is not on time", L.score(late[0] + 500, late[1], late[2], PAL)[0] < 4)
    check("too short a film says nothing", (lambda r: r is None or len(r[2]) < 4 or r[0] < 10)(L.score(*film(rng, 1.0, n=3), PAL)))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
