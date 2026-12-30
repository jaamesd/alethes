"""Mains hum in a recording against a log of the grid's own swing.

The log gives the phase of the mains over time. Hum follows it at every harmonic, each at an offset nobody knows, so a
harmonic is turned back by the log's phase and what then stands still is summed.
"""

import numpy as np

RATE = 10  # samples a second after the turning back


def baseband(x, fs, f, rate=RATE):
    """What lies within rate/2 of f, turned to stand still, at `rate` samples a second"""
    n = int(fs // rate)
    m = len(x) // n * n
    t = np.arange(m) / fs
    y = (x[:m] * np.exp(-2j * np.pi * f * t)).reshape(-1, n)
    w = np.hanning(n + 2)[1:-1]
    return (y * w).sum(1) / w.sum()


def harmonics(x, fs, mains, most=1000):
    return np.stack([baseband(x, fs, h * mains) for h in range(1, int(most // mains) + 1)])


def fit(b, phase, drift=0.0):
    """How much of each harmonic goes with this phase, 0 to 1, less what chance gives. b: (harmonics, n); phase: (..., n)"""
    n, h = b.shape[1], np.arange(1, len(b) + 1)
    t = np.arange(n) / RATE
    p = phase + 2 * np.pi * drift * t
    e = (np.abs(b) ** 2).sum(1) + 1e-30
    out = 0
    for k in range(len(b)):
        c = np.abs((b[k] * np.exp(-1j * h[k] * p)).sum(-1)) ** 2 / (n * e[k])
        out = out - n * np.log1p(-np.minimum(c, 1 - 1e-9))  # each harmonic's odds against plain noise
    return out


def log_phase(f_hz, start_s, seconds):
    """The mains' phase, RATE times a second, from a log of its frequency once a second (each the mean of its second), less the nominal"""
    turns = np.concatenate([[0], np.cumsum(f_hz)])
    t = np.asarray(start_s)[..., None] + np.arange(int(seconds * RATE)) / RATE
    return 2 * np.pi * np.interp(t, np.arange(len(turns)), turns)


def odds(x, fs, log, start_s, mains=60.0, drift=0.0, tries=4000, seed=0):
    """Share of the log's other moments that fit this sound at least as well as the proven one.

    log: frequency once a second, less the nominal, in hertz. drift: the recorder's clock error at the mains' frequency."""
    x = np.asarray(x, float)
    b = harmonics(x - x.mean(), fs, mains)
    T = b.shape[1] / RATE
    rng = np.random.default_rng(seed)
    at = rng.uniform(0, len(log) - T - 1, tries)
    at = at[np.abs(at - start_s) > T]
    p = log_phase(log, at, T)
    p = p[np.isfinite(p).all(1)]
    own = fit(b, log_phase(log, start_s, T), drift)
    if not np.isfinite(own) or not len(p):
        return None
    return float((np.concatenate([fit(b, q, drift) for q in np.array_split(p, max(1, len(p) // 500))]) >= own).mean())
