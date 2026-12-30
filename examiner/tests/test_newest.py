import numpy as np
import pytest

from shared import fast
from shared import newest

pytest.importorskip("segno")


def film(frames=60, lateness=50.0, exposure=8.0, noise=0.02, seed=1):
    rng = np.random.default_rng(seed)
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
    slots = [{"index": k, "t_ms": 1000 + k * 16.7, "symbol": k % 2, "qr": "".join(rng.choice(alphabet, 24))} for k in range(200)]
    start = np.array([s["t_ms"] for s in slots])
    at = 1400 + np.arange(frames) * 16.7 + 5
    lights, newest_true = [], []
    for t in at:
        now = np.linspace(t - lateness, t - lateness + exposure, 21)
        both = []
        for w in (0, 1):
            mine = [k for k in range(200) if k % 2 == w]
            mix = np.zeros(newest.MODULES ** 2)
            for u in now:
                k = max(k for k in mine if start[k] <= u)
                mix += newest.codes(slots[k]["qr"])[(k * 5) % 8] / len(now)
            both.append(0.1 + 0.6 * mix + 0.05 * newest.FLAT[:, 1] + rng.normal(0, noise, len(mix)))
        lights.append(np.array(both))
        newest_true.append(max(k for k in range(200) if start[k] <= now[-3]))
    return slots, at, lights, newest_true


def test_finds_the_newest_code_even_half_drawn():
    slots, at, lights, true = film()
    got, info = newest.find(at, lights, slots)
    assert info["status"] == "ok" and info["found"] == len(at)
    # one that lit only the last moment may be missed, never a later one named
    assert all(g <= t + 1 and g >= t - 1 for g, t in zip(got, true))
    assert np.mean([g == t for g, t in zip(got, true)]) > 0.8
    assert all(slots[g]["t_ms"] <= t - 50 + 8 for g, t in zip(got, at))


def test_a_code_new_at_every_refresh():
    rng = np.random.default_rng(4)
    text = lambda: "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"), 24))
    slots = [{"index": k, "t_ms": 1000 + k * 16.7, "symbol": 0, "qr": text(), **({"qr2": text()} if k % 12 == 6 else {})} for k in range(200)]
    start = np.array([s["t_ms"] for s in slots])
    held = [k for k in range(200) if k % 12 == 6]
    drawn = {(k, w): newest.codes(slots[k][w])[(k * 5) % 8] for w, mine in (("qr", range(200)), ("qr2", held)) for k in mine}
    # the light of a new code comes on 3 ms into the frame that starts 4 ms after it was chosen, or before
    for early in (4.0, -3.0):
        at, lights, true = 1400 + np.arange(80) * 16.7 + early, [], []
        for t in at:
            now, both = np.linspace(t - 7, t + 1.3, 21), []
            for mine, which in ((range(200), "qr"), (held, "qr2")):
                mix = np.zeros(newest.MODULES ** 2)
                for u in now:
                    k = max(k for k in mine if start[k] <= u)
                    mix += drawn[k, which] / len(now)
                both.append(0.1 + 0.6 * mix + rng.normal(0, 0.02, len(mix)))
            lights.append(np.array(both))
            true.append(max(k for k in range(200) if start[k] <= now[-3]))
        got, info = newest.find(at, lights, slots)
        assert info["found"] == len(at) and all(g in (t, t - 1) for g, t in zip(got, true)) and np.mean([g == t for g, t in zip(got, true)]) > 0.8


def test_a_code_new_in_its_lower_lines_only():
    """A screen that lights from the top down in one refresh, and an app that writes each new code from a line further down on."""
    rng = np.random.default_rng(6)
    text = lambda: "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"), 24))
    refresh, line, first, dark = 16.667, 0.287, 15, 8.3
    began = 1000 + np.arange(200) * refresh            # each refresh's scan reaches the code's first line
    slots = [{"index": k, "t_ms": began[k] + first * line - 2.7, "symbol": 0, "qr": text(), **({"qr2": text()} if k % 12 == 6 else {})} for k in range(200)]
    drawn = [newest.codes(s["qr"])[k % 8].reshape(21, 21) for k, s in enumerate(slots)]
    at, lights = began[24:104] + 5.9, []
    for k in range(24, 104):
        mix = np.zeros((21, 21))
        for u in np.linspace(at[k - 24] - dark + 2.3, at[k - 24] + 2.3, 41):
            for m in range(21):
                on = int((u - began[0] - m * line) // refresh)
                mix[m] += drawn[on if m >= first else on - 1][m] / 41
        lights.append(np.array([0.1 + 0.6 * mix.ravel() + rng.normal(0, 0.06, 441), rng.normal(0.4, 0.02, 441)]))
    got, info = newest.find(at, lights, slots)
    right = range(24, 104)
    assert np.mean([g == k for g, k in zip(got, right)]) > 0.9 and all(g in (k, k - 1) for g, k in zip(got, right))
    assert info["age_ms"][1] < 6


def test_other_codes_are_not_found():
    slots, at, lights, _ = film()
    others = [dict(s, qr=s["qr"][::-1]) for s in slots]
    got, _ = newest.find(at, lights, others)
    assert all(g is None for g in got)


def test_noise_alone_names_nothing():
    slots, at, lights, _ = film()
    rng = np.random.default_rng(3)
    got, _ = newest.find(at, [rng.normal(0.4, 0.1, v.shape) for v in lights], slots)
    assert all(g is None for g in got)


def test_no_screen_in_view():
    slots, at, _, _ = film(frames=30)
    got, info = newest.find(at, [None] * 30, slots)
    assert got == [None] * 30 and info["status"] == "skipped"


# texts and the masks Apple's generator gave them
APPLES = {
    0: ("ADAFMVVNS7DHVGEYS3EQCBS4", "QQENQIFWBQT32ZMMCMWBNNVB", "SC4X6HXL5SWK255GK6F77JYT"),
    1: ("4MODHOSESQZJBFEIREAPA3LZ", "XJWV4XHVRBNLQIMVHHCTCGKZ", "ZJMX5GGXUQF6TMVU7QCA6YET"),
    2: ("IWPUIOPO7ORRWWPPLVIVP4LZ", "V7AUXFZOHFMRDFEEOFASNYR4", "RRBSS4HRLPMQNNNPPX27LLB2"),
    3: ("MSO22PF3RPZP7TJ5KHQ3AOAX", "KQH6X2LT6YXDCWBJWQTBTILT", "EA3A74RYY2KGU5ZH4CI3WR5A"),
    4: ("F5ZFCB4V22FWB4OT7ZKWX3H4", "5F3AEBFF27A6PMITZUGALA4N", "OOXDIDXF7OCJ3QZOIKBJAWGL"),
    5: ("7XAABU3UHQN55FZC5JAYMS4A", "4O4NAQF73ETBMBRQH4OSUCXG"),
    6: ("4EBTGSRAOMQS2PNU4OALOCRC", "E27NEQTLYYYJ7YLYNZFDGBHC", "GPBS6XHXKNQ7CLCHOJTRCGU2"),
    7: ("54BE5CLO6SBD3DLLK5RKP7Z5", "PDBCKQQVMRPY3HOTLBAYWEF6", "T44MX5P445U7FCS2OSMGDJA2"),
}


def test_the_generators_mask_is_known_beforehand():
    texts = [(t, m) for m, ts in APPLES.items() for t in ts]
    got = newest.usual_mask([newest.codes(t) for t, _ in texts])
    assert np.mean([g == m for g, (_, m) in zip(got, texts)]) > 0.9


def test_a_faint_code_in_a_few_lines():
    """The lower six lines hold 30 % of the newest code and 70 % of the one before, the rest the one before and the one
    before that; every text starts alike, as the texts of one recording do."""
    rng = np.random.default_rng(8)
    text = lambda: "TESTTEST" + "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"), 16))
    slots = [{"index": k, "t_ms": 1000 + k * 16.667, "symbol": 0, "qr": text(), **({"qr2": text()} if k % 12 == 6 else {})} for k in range(200)]
    all_masks = [newest.codes(s["qr"]) for s in slots]
    drawn = [c[m].reshape(21, 21) for c, m in zip(all_masks, newest.usual_mask(all_masks))]
    at, lights = [], []
    for k in range(24, 124):
        mix = 0.5 * drawn[k - 1] + 0.5 * drawn[k - 2]
        mix[15:] = 0.3 * drawn[k][15:] + 0.7 * drawn[k - 1][15:]
        at.append(slots[k]["t_ms"] + 2.8)
        lights.append(np.array([0.1 + 0.6 * mix.ravel() + rng.normal(0, 0.06, 441), rng.normal(0.4, 0.02, 441)]))
    got, info = newest.find(at, lights, slots)
    assert np.mean([g == k for g, k in zip(got, range(24, 124))]) > 0.8 and all(g is None or g <= k for g, k in zip(got, range(24, 124)))
    shifted = [dict(s, qr=slots[(k + 97) % 200]["qr"]) for k, s in enumerate(slots)]
    assert all(g is None for g in newest.find(at, lights, shifted)[0])
