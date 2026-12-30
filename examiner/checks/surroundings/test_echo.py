"""The issued sound off a mirror that moves as the cameras say, and off one that does not. A simulation, not a phone."""
import hashlib

import numpy as np
from checks.surroundings.echo import *

fails, rng = 0, np.random.default_rng(5)
K = 50
VECTOR = [0.0, 0.014397, -0.018953, 0.116128, 0.376108, -1.1e-05]  # worked out cosine by cosine, not by the program under test
T = np.arange(0, K * SLOT + 0.3, 0.02)
G = 0.25 + 0.09 * np.sin(1.1 * T) + 0.04 * np.sin(2.7 * T + 1)


def expect(what, ok, more=""):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", what, more)


def seed(word, k):
    return hashlib.sha256(word + bytes([k])).digest()


def heard(told, played, gain=0.01, snr=10):
    """Ten seconds: the direct sound that drifts a little, the phone's own body, a wall, and a mirror `gain` as strong that moves as G does"""
    n = int(SLOT * FS)
    line = np.concatenate([sound(seed(played, k)) for k in range(K)] + [np.zeros(n)])
    at, up = np.arange(len(line)) / FS, np.interp
    fine = np.fft.irfft(np.r_[np.fft.rfft(line) * 8, np.zeros(7 * len(line) // 2)], 8 * len(line))
    after = lambda s: up(np.clip(at - s, 0, None) * 8 * FS, np.arange(len(fine)), fine)
    drift = 2e-5 * np.sin(0.7 * at)
    y = after(0.004 + drift) + 0.13 * after(0.0046 + drift) + 0.05 * after(0.0082) + gain * after(0.004 + 2 * up(at, T, G) / AIR)
    y += rng.normal(0, np.sqrt((line**2).mean() / 10 ** (snr / 10)), len(y))
    return off_mirror(y, 0.0, [(k, 1000 * k * SLOT + 4) for k in range(K)], {k: seed(b"issued", k) for k in range(K)}, 1000 * T, 2 * told)


v = heard(G, b"issued")
expect("an echo 40 dB under the direct sound, off the mirror where the cameras saw it", v["fits"] == 0 and v["score"] > 3 * v["chance"], str(v))
v = heard(G * 1.02 + 0.004, b"issued")
expect("also where their distance is two hundredths and 4 mm off", v["fits"] == 0, str(v))
v = heard(np.roll(G, 200), b"issued", 0.1)
expect("a mirror that moves otherwise does not fit", v["fits"] > 0, str(v))
v = heard(G, b"another", 0.1)
expect("nor does sound from other randomness", v["fits"] > 0, str(v))
v = heard(G, b"issued", 0.0)
expect("nor silence of the mirror", v["fits"] > 0, str(v))
scene = {"t": [0, 1], "unit_m": 0.5, "mirror": {"normal": [0, 0, -1], "d": -0.6}, "eyes": {"front": {"qc": [[1, 0, 0, 0]] * 2, "cc": [[0, 0, 0], [0, 0, 0.2]]}}}
w = way(scene, "Receiver", "Front")[1]
expect("the way to the mirror and back", np.allclose(w, [0.6, 0.4]) and way(scene, "Speaker", "Front")[1][0] > w[0] and way(scene, "Headphones", "Front") is None, str(w.round(4).tolist()))
p = sound(bytes(range(32)))
expect("the sound is the one written down in the protocol", np.allclose(p[[0, 100, 1000, 4800, 9000, 9599]], VECTOR, atol=2e-6), str(p[[0, 100, 1000, 4800, 9000, 9599]].round(6).tolist()))
print("ECHO", "OK" if not fails else f"{fails} FAILED")
