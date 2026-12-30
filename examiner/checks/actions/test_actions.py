"""python test_actions.py [BUNDLE]: the rules on made-up faces; with a recording, how often actions are seen that nobody was asked for"""
import json
import sys

import numpy as np

from checks.actions import check as A


def face(yaw=0.0, pitch=0.0):
    """A mesh with the points that are used, 100 pixels from ear to ear, filmed directly: the person's left is on the right"""
    m = np.zeros((478, 3))
    put = {454: (50, 0), 323: (50, 6), 234: (-50, 0), 93: (-50, 6), 10: (0, -65), 152: (0, 70), 199: (0, 62), 151: (0, -45), 9: (0, -28), 1: (yaw * 100, 15 + pitch * 100),
           280: (28, 18), 330: (24, 24), 425: (26, 30), 50: (-28, 18), 101: (-24, 24), 205: (-26, 30), 263: (32, -10), 362: (12, -10), 386: (22, -14), 374: (22, -6), 33: (-32, -10), 133: (-12, -10), 159: (-22, -14), 145: (-22, -6)}
    for k, v in put.items():
        m[k, :2] = np.array(v) + 300
    return m


def finger(x, y):
    """A hand below, pointing at a place"""
    h = np.array([[x + 300 + 6 * (i % 5 - 2), y + 300 + 90 + 4 * i] for i in range(21)], float)
    h[8] = (x + 300, y + 300)
    return h


def palm(x, y):
    a = np.linspace(0, 2 * np.pi, 21)
    return np.c_[x + 300 + 15 * np.cos(a), y + 300 + 25 * np.sin(a)]


def test_each_touch_is_told_from_the_others():
    for k, at in {2: (0, 15), 3: (28, 20), 4: (-28, 20), 5: (0, 68), 6: (0, -40), 7: (51, 2), 8: (-51, 2)}.items():
        s, _, _ = A.looks(face(), (0, 0), 0, [finger(*at)])
        assert np.flatnonzero(s >= A.SEEN).tolist() == [k], (A.NAMES[k], s)
    for k, at in {9: (24, -10), 10: (-24, -10)}.items():
        assert A.looks(face(), (0, 0), 0, [palm(*at)])[0][k] >= A.SEEN
    assert not (A.looks(face(), (0.1, 0.1), 0.05, [finger(0, 200)])[0] >= A.SEEN).any()


def test_winks_mouth_and_mirror():
    assert np.argmax(A.looks(face(), (0.8, 0.1), 0, [])[0]) == 0 and np.argmax(A.looks(face(), (0.1, 0.8), 0, [])[0]) == 1
    assert (A.looks(face(), (0.9, 0.9), 0, [])[0] < A.SEEN).all(), "a blink is no wink"
    assert A.looks(face(), (0, 0), 0.8, [])[0][15] == 1
    assert [A.NAMES[k] for k in A.SWAP] == [n.replace("left", "?").replace("right", "left").replace("?", "right") for n in A.NAMES]


def test_turns():
    t = np.arange(0, 12000, 33.0)
    on = (t > 5000) & (t < 6000)
    for k, (y, p) in {11: (0.3, 0), 12: (-0.3, 0), 13: (0, -0.2), 14: (0, 0.2)}.items():
        seen = [A.looks(face(y * o, p * o), (0, 0), 0, []) for o in on]
        s = A.turns(t, np.array([q[1] for q in seen]), np.array([q[2] for q in seen]))
        assert s[on][:, k].min() == 1 and s[~on].max() == 0


def played(rng, asked, did, noise=0.01):
    t = np.arange(0, asked[-1]["t_ms"] + 3200, 33.0)
    s = (rng.random((len(t), 16)) < noise).astype(float)
    for a, k in zip(asked, did):
        if k is not None:
            s[(t > a["t_ms"] + 900) & (t < a["t_ms"] + 1900), k] = 1
    return t, s


def test_following_shows_and_luck_does_not():
    rng = np.random.default_rng(1)
    ask = lambda n: [{"slot": 188 * i, "t_ms": 3133.0 * i, "index": int(k), "name": A.NAMES[k]} for i, k in enumerate(rng.integers(0, 16, n))]
    asked = ask(6)
    r = A.judge(asked, *played(rng, asked, [a["index"] for a in asked]), 1e9)
    assert r["signals"][0]["result"] == "supports" and [a["done"] for a in r["asked"]] == [True] * 6, r
    # somebody who does something else each time, and somebody who does nothing
    for _ in range(300):
        asked = ask(6)
        r = A.judge(asked, *played(rng, asked, list(rng.integers(0, 16, 6))), 1e9)
        assert r["bits"] < A.ENOUGH
    assert A.judge(asked, *played(rng, asked, [None] * 6), 1e9)["bits"] < 0


def test_luck_is_worth_no_more_than_it_says():
    # the mean of the odds over random requests is one, whatever is seen
    for found in (0, 1, 2, 5):
        v = np.zeros(16)
        v[:found] = 1
        mean = np.mean([2 ** A.odds([{"index": k}], [v])[0] for k in range(16)])
        assert mean <= 1.02, (found, mean)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    if len(sys.argv) > 1:
        import tempfile

        d = sys.argv[1]
        r = json.load(open(d + "/report.json"))
        with tempfile.TemporaryDirectory(dir="work") as tmp:
            t, s, y, p = A.watch(A.front(d, r["structural"]["segments"], tmp), A.in_mirror(r["content"].get("stretches")))
        s = np.maximum(s, A.turns(t, y, p))
        np.savez("work/actions/seen.npz", t=t, s=s, y=y, p=p)
        print("frames with a face", len(t), "over", round((t[-1] - t[0]) / 1000, 1), "s")
        print("share of frames in which each is seen:", {A.NAMES[k]: round(float((s[:, k] >= A.SEEN).mean()), 3) for k in range(16) if (s[:, k] >= A.SEEN).any()})
        rng, bits = np.random.default_rng(0), []
        for _ in range(2000):
            asked = [{"slot": i, "t_ms": q, "index": int(k), "name": A.NAMES[k]} for i, (q, k) in enumerate(zip(np.arange(t[0] + rng.uniform(0, 3000), t[-1] - 3200, 3133), rng.integers(0, 16, 40)))]
            bits.append(A.judge(asked, t, s, t[-1])["bits"])
        print("bits of random requests nobody followed: median", np.median(bits), "highest of 2000", max(bits))
