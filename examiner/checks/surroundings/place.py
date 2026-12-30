"""Whether a claimed place agrees with everything else the recording and its notaries saw.

Each check says supports, contradicts or not enough, with the numbers it went by. GPS alone proves nothing, a phone can be
told any place; what counts is that the others would all have to be made to fit it. References (weather, grid logs) are
always fetched whole, for everywhere, so that no lookup tells anyone where a recording was made.
"""

import numpy as np

C = 299.792  # km a millisecond
SLACK_HPA = 2.0  # 99 of 100 US stations are foretold by their neighbours to 1.94 (pressure.py, 27 December 2026)
SENSOR_HPA = 1.0  # the phone's own barometer
HUM_ODDS = 0.01  # share of other moments of the same log that may fit as well
HUM_ACCUSES = 0.001, 0.1  # another grid must fit this well, and the claimed one no better than this, before the hum speaks against a place


def km(a, b):
    la, lo, lb, lp = (np.radians(v) for v in (*a, *b))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((lp - lo) / 2) ** 2))


def say(name, result, text, **numbers):
    return dict(name=name, result=result, detail=text, **numbers)


def network(fix, notaries):
    """No answer comes back faster than light goes there and back"""
    out = []
    for n in notaries:
        far, most = km(fix["at"], n["at"]), n["round_trip_ms"] * C / 2
        out.append((far - fix["error_m"] / 1000 - most, far, most, n["name"]))
    if not out:
        return say("network", "not enough", "no notary has a known place")
    over, far, most, name = max(out)
    if over > 0:
        return say("network", "contradicts", f"{name} is {far:.0f} km from there, but answered as from {most:.0f} km at most", over_km=round(over))
    near = min(m for _, _, m, _ in out)
    return say("network", "supports" if near < 1000 else "not enough", f"within {near:.0f} km of a notary, by how fast it answered", within_km=round(near))


def clock(fix, first_ms, last_ms, slack_ms=2000):
    """The satellites' time against the notaries', fix by fix: one before and one after do not make one during"""
    t = np.array(fix["times_ms"], float)
    if not len(t):
        return say("satellite time", "not enough", "there is no fix")
    off = np.maximum(np.maximum(first_ms - t, t - last_ms), 0)
    n = int((off <= slack_ms).sum())
    return say("satellite time", "supports" if n else "contradicts", f"{n} of {len(t)} fixes lie inside the proven time" if n else f"the nearest fix lies {off.min() / 1000:.1f} s outside the proven time", inside=n, off_ms=int(off.min()))


def reads(sea_hpa, height_m):
    return sea_hpa * (1 - 2.25577e-5 * height_m) ** 5.25588


def pressure(fix, hpa, stations):
    """The phone's barometer against the weather stations around the claimed place. stations: (lat, lon, sea level hPa)"""
    if hpa is None or fix.get("height_m") is None:
        return say("air pressure", "not enough", "no barometer or no height")
    s = np.asarray(stations, float).reshape(-1, 3)
    d = km(fix["at"], (s[:, 0], s[:, 1])) if len(s) else np.array([])
    k = np.argsort(d)[:6]
    if not len(k) or d[k[0]] > 60:
        return say("air pressure", "not enough", "no weather station within 60 km")
    w = 1 / (d[k] + 5) ** 2
    due = reads(float((w * s[k, 2]).sum() / w.sum()), fix["height_m"])
    off, allowed = abs(hpa - due), SLACK_HPA + SENSOR_HPA + 0.12 * fix.get("height_error_m", 30)
    if allowed > 8:
        return say("air pressure", "not enough", "the height is not known well enough")
    return say("air pressure", "contradicts" if off > allowed else "supports", f"{hpa:.1f} hPa, and {due:.1f} is due there", off_hpa=round(off, 1), allowed_hpa=round(allowed, 1))


# the interconnections of North America, roughly; within a few degrees of an edge the grid is not told
def grid_at(at):
    la, lo = at
    if not (24 < la < 60 and -130 < lo < -52):
        return None
    if 26 < la < 34 and -103 < lo < -94.5:
        return "Texas" if 27 < la < 32.5 and -101 < lo < -96 else None
    if lo < -106.5:
        return "West"
    return "East" if lo > -100 and not (la < 37 and lo < -93) else None


def hum(fix, odds):
    """odds: for each grid with a log, the share of its other moments that fit the hum as well as the proven one"""
    g = grid_at(fix["at"])
    fits = [k for k, v in odds.items() if v <= HUM_ODDS]
    if not fits:
        return say("mains hum", "not enough", "too little hum, or none that stands out")
    if g is None:
        return say("mains hum", "not enough", "the place is near the edge of a grid, or its grid is not known")
    if g in fits:
        return say("mains hum", "supports", f"the hum follows the {g} grid at the proven time", odds=odds[g])
    if g not in odds:
        return say("mains hum", "not enough", f"there is no log of the {g} grid")
    if min(odds[k] for k in fits) > HUM_ACCUSES[0] or odds[g] < HUM_ACCUSES[1]:
        return say("mains hum", "not enough", "no grid stands out clearly")
    fits.sort(key=odds.get)
    return say("mains hum", "contradicts", f"the hum follows the {fits[0]} grid, and the place is on the {g} one", odds=odds[g])


def motion(fix, walked_m):
    """How far the fixes wander against how far the phone's own sensors and cameras say it went"""
    p = np.array(fix.get("track", []))
    if len(p) < 3 or walked_m is None:
        return say("movement", "not enough", "too few fixes")
    went = 1000 * max(km(p[0], q) for q in p)
    allowed = walked_m + 3 * fix["error_m"]
    return say("movement", "contradicts" if went > allowed else "supports", f"the fixes move {went:.0f} m and the phone {walked_m:.0f} m", went_m=round(went))


def place(fix, first_ms, last_ms, notaries=(), hpa=None, stations=(), hum_odds=None, walked_m=None):
    if not fix or fix["error_m"] > 5000:
        return [say("place", "not enough", "no place, or one known to no better than 5 km")]
    out = [say("source", "contradicts", "iOS says the place was made by software")] if fix.get("simulated") else []
    return out + [clock(fix, first_ms, last_ms), network(fix, notaries), pressure(fix, hpa, stations), hum(fix, hum_odds or {}), motion(fix, walked_m)]
