"""When each picture of a film put together for the examiner was captured.

A film knows its pictures' number and a rate, and nothing of pictures that were dropped, a camera that started late or one that stopped. Whoever puts a film
together keeps the wall clock of every decoded picture beside it (`keep`), and whoever measures on the film asks for it (`seconds`), in place of i / fps.
"""

import collections
import os

import numpy as np


def _beside(path):
    return path + ".times.npy"


def keep(path, walls_ms):
    """The recorder's wall clock, in ms, of every picture that decoding `path` gives, in order"""
    new = _beside(path) + ".new.npy"
    np.save(new, np.asarray(walls_ms, np.float64))
    os.replace(new, _beside(path))


def forget(path):
    """Before a film is made anew: times of an older one must not stay beside it"""
    for p in (path, _beside(path)):
        if os.path.exists(p):
            os.remove(p)


def walls(path):
    """ms by the recorder's clock, or None where the film is gone, or they were not kept or are older than it"""
    p = _beside(path)
    if not os.path.exists(p) or not os.path.exists(path) or os.path.getmtime(p) < os.path.getmtime(path) - 1:
        return None
    return np.load(p)


def seconds(path, front="video.mp4"):
    """Seconds from the front camera's first picture to each picture of `path`, or None where that is not known. The rear film counts from the front's first picture too."""
    own = walls(path)
    if own is None or not len(own):
        return None
    for name in (front, "joined.mp4"):
        first = walls(os.path.join(os.path.dirname(path), name))
        if first is not None and len(first):
            return (own - first[0]) / 1000.0
    return (own - own[0]) / 1000.0


def breaks(t, usual=None):
    """Where a series of increasing times is interrupted: indices i with nothing measured between i - 1 and i for much longer than usual"""
    t = np.asarray(t, float)
    steps = np.diff(t)
    if not len(steps):
        return np.zeros(0, int)
    ordinary = usual if usual is not None else float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.0
    return np.flatnonzero(steps > max(4 * ordinary, 0.1)) + 1


def pieces(t):
    """Which unbroken piece, counted from 0, each of these times belongs to"""
    return np.isin(np.arange(len(t)), breaks(t)).cumsum()


def interval(t, otherwise=1 / 30):
    """The usual step of a series of times: repeated, reversed and unknown ones say nothing of it. `otherwise` where no step is left"""
    steps = np.diff(np.asarray(t, float))
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(np.median(steps)) if len(steps) else otherwise


def sample(t, at, values):
    """`values` (one row for each of the times `at`, two or more, in seconds) read at the times t; NaN before the first, after the last and strictly inside an interruption"""
    t, at, values = np.asarray(t, float), np.asarray(at, float), np.asarray(values, float)
    out = np.stack([np.interp(t, at, c) for c in values.T], axis=1)
    k = np.clip(np.searchsorted(at, t), 1, len(at) - 1)
    out[(t < at[0]) | (t > at[-1]) | np.isin(k, breaks(at)) & (t > at[k - 1]) & (t < at[k])] = np.nan
    return out


class Pace:
    """breaks() for a film whose times are still coming in"""

    def __init__(self):
        self.last, self.steps = None, collections.deque(maxlen=31)

    def broke(self, t):
        """Was there an interruption just before this picture, at t seconds?"""
        step, self.last = None if self.last is None else t - self.last, t
        if step is None or not step > 0:
            return False
        usual = sorted(self.steps)[(len(self.steps) - 1) // 2] if self.steps else 0.0
        self.steps.append(step)
        return step > max(4 * usual, 0.1)
