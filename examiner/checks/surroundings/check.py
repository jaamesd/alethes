"""What the room and the place say: the mains in the sound, and whether the claimed place agrees with everything else.

Reads the recording's `info` blocks: SND1 sound, SNP1 which sound was played when, PLC1 place and air pressure (docs/PROTOCOL.md, "Sound and place"). None
of it counts yet: it has never been tried on a phone. stdin {"dir", "files", "first_ms", "last_ms", "slots", "notaries", "walked_m"},
stdout one JSON object. Runs in .venv-vitals."""
import csv
import gzip
import io
import json
import os
import struct
import sys
import time
import urllib.request
from datetime import datetime

import numpy as np

from shared import ROOT
from checks.surroundings import echo
from checks.surroundings import hum
from checks.surroundings import place

REFS = os.environ.get("ALETHES_REFS") or os.path.join(ROOT, "work", "refs")
WEATHER = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"  # every station there is, so that asking tells nothing
FRESH_MS = 75 * 60000
OFF_MS = 2000  # the phone's clock and the ends of its files against the proven time
SOUND = struct.Struct("<4sB3xId")  # magic, part (0 hum, 1 echo), samples a second, first sample's time in ms


def read(files):
    """(sounds by part, places in order of time, what was played as (slot, ms))"""
    sounds, places, played = {}, [], []
    for path in files:
        with open(path, "rb") as f:
            b = f.read()
        if b[:4] == b"SND1" and len(b) > SOUND.size:
            _, part, rate, t = SOUND.unpack_from(b)
            if 1000 <= rate <= 96000 and np.isfinite(t):
                sounds.setdefault((part, rate), []).append((t, np.frombuffer(b, "<i2", (len(b) - SOUND.size) // 2, SOUND.size)))
        elif b[:4] == b"PLC1":
            places.append(json.loads(b[4:]))
        elif b[:4] == b"SNP1":
            q = json.loads(b[4:])
            played.append((int(q["slot"]), float(q["time_ms"])))
    return sounds, sorted(places, key=lambda p: p["time_ms"]), sorted(played)


def whole(blocks, rate):
    """Blocks as one sound: samples, the first one's time, and how much faster than told the recorder's clock ran.
    What is missing is silence."""
    blocks = sorted(blocks, key=lambda b: b[0])
    t0 = blocks[0][0]
    at = [int(round((t - t0) * rate / 1000)) for t, _ in blocks]
    n = max(a + len(x) for a, (_, x) in zip(at, blocks))
    if n > 600 * rate:
        raise ValueError("the sound's times do not make one recording")
    out, end, ends = np.zeros(n + rate), 0, []
    for a, (t, x) in zip(at, blocks):
        a = end if abs(a - end) < 0.02 * rate else a  # blocks that follow one another do so to the sample
        if a + len(x) <= end:
            continue
        ends.append((a, t))
        a, x = max(a, end), x[max(0, end - a) :]  # the same moment twice: the first told stands
        out[a : a + len(x)] = x
        end = a + len(x)
    s, t = np.array(ends, float).T
    fast = 0.0
    if len(s) > 8 and t[-1] - t[0] > 5000:
        fast = float(np.polyfit(t - t[0], s, 1)[0] * 1000 / rate - 1)
    return out[:end], t0, fast if abs(fast) < 3e-4 else 0.0


def within(blocks, rate, first_ms, last_ms):
    """The blocks recorded in the proven time, by the phone's own clock"""
    return [(t, x) for t, x in blocks if first_ms - OFF_MS <= t and t + 1000 * len(x) / rate <= last_ms + OFF_MS]


def grids(first_ms, last_ms):
    """Each grid's log that covers the recording: {name: (frequency less the nominal once a second, start, nominal)}"""
    out, d = {}, os.path.join(REFS, "grid")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        with open(os.path.join(d, f)) as h:
            g = json.load(h)
        if g["start_ms"] <= first_ms and g["start_ms"] + 1000 * len(g["hz"]) >= last_ms and len(g["hz"]) >= 1800:
            out[g["grid"]] = np.array(g["hz"], float) - g["nominal"], g["start_ms"], g["nominal"]
    return out


def follows(sounds, first_ms, last_ms):
    """For each grid, the share of its log's other moments that fit the hum as well as the proven one"""
    low = [(rate, b) for (part, rate), b in sounds.items() if part == 0]
    if not low:
        return {}
    rate, blocks = low[0]
    blocks = within(blocks, rate, first_ms, last_ms)
    if not blocks:
        return {}
    x, t0, fast = whole(blocks, rate)
    out = {}
    for name, (log, start, nominal) in grids(t0, t0 + 1000 * len(x) / rate).items():
        v = hum.odds(x, rate, log, (t0 - start) / 1000, nominal, -nominal * fast)
        if v is not None:
            out[name] = v
    return {k: min(1.0, v * len(out)) for k, v in out.items()}  # the best of several grids had several chances


LATE_MS = 250  # a sound comes from a pattern this new at most
EVERY_MS = 200  # there is a new one this often
SAME_MS = 15  # speaker and microphone delay every sound alike


def heard(sounds, played, slots, first_ms, last_ms):
    """How many of the issued sounds the microphone heard, each when it was played, or None without any. `told`: those said to have been
    played in the proven time; `played`: those of them with sound to look in; `due`: how many there should have been; `outside`: those told of just before or after"""
    high = [b for (part, rate), b in sounds.items() if part == 1 and rate == echo.FS]
    issued, first = {q["index"]: q for q in slots or []}, {}
    outside = {s for s, t in played if s in issued and (first_ms - OFF_MS <= t < first_ms or last_ms < t <= last_ms + OFF_MS)}
    for s, t in sorted(played, key=lambda p: p[1]):  # a sound counts once, however often it is said to have been played
        if s in issued and first_ms <= t <= last_ms and 0 <= t - issued[s]["t_ms"] <= LATE_MS and all(t - u >= 0.5 * EVERY_MS for u in first.values()):
            first.setdefault(s, t)
    fresh = sorted(first.items(), key=lambda p: p[1])
    high = within(high[0], echo.FS, first_ms, last_ms) if high else []
    if not high or not fresh:
        return None
    x, t0, _ = whole(high, echo.FS)
    got = echo.listen(x, t0, fresh, {k: bytes.fromhex(issued[k]["seed"]) for k, _ in fresh})
    if len(got) < 10:
        return None
    late = float(np.median([d for _, ok, d in got if ok] or [0]))
    # as many as the notaries' times leave room for: a sound that is not told of, or whose stretch of film came without sound, is one not heard
    due = max(1, int((last_ms - first_ms) / EVERY_MS) - 2)
    # one for each fifth of a second, or many at one time would make up for silence at another
    at = {int((t - first_ms) // EVERY_MS) for t, ok, d in ((first[s], ok, d) for s, ok, d in got) if ok and abs(d - late) <= SAME_MS}
    return {"told": len(fresh), "outside": len(outside), "played": len(got), "due": due, "heard": min(due, len(at)), "delay_ms": round(late, 1)}


def stations(ms):
    """Every weather station's report from within the hour, from those kept or, for a fresh recording, from the web"""
    d = os.path.join(REFS, "weather")
    kept = [int(f[:-4]) for f in os.listdir(d) if f.endswith(".npy")] if os.path.isdir(d) else []
    near = min(kept, key=lambda k: abs(k - ms), default=None)
    if near is not None and abs(near - ms) < FRESH_MS / 2:
        return timely(np.load(os.path.join(d, f"{near}.npy")), ms)
    now = int(time.time() * 1000)
    if abs(now - ms) < FRESH_MS:
        with urllib.request.urlopen(urllib.request.Request(WEATHER, headers={"User-Agent": "weather-client/1.0"}), timeout=20) as r:
            s = parse(gzip.decompress(r.read()).decode("utf-8", "replace"))
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"{now}.npy"), s)
        return timely(s, ms)
    return timely(np.load(os.path.join(d, f"{near}.npy")), ms) if near is not None and abs(near - ms) < FRESH_MS else np.zeros((0, 3))


def timely(s, ms):
    """The place and air pressure of the stations that measured within the hour of this moment, however fresh the file is"""
    return s[np.abs(s[:, 3] - ms) <= FRESH_MS][:, :3] if s.ndim == 2 and s.shape[1] == 4 else np.zeros((0, 3))


def parse(text):
    """Every station's place, air pressure and when it measured"""
    lines, out = text.splitlines(), []
    head = next((i for i, x in enumerate(lines) if x.startswith("raw_text")), None)
    for r in csv.DictReader(io.StringIO("\n".join(lines[head:]))) if head is not None else []:
        try:
            q = float(r["latitude"]), float(r["longitude"]), float(r["altim_in_hg"]) * 33.8639, datetime.fromisoformat(r["observation_time"].replace("Z", "+00:00")).timestamp() * 1000
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if 930 < q[2] < 1070:
            out.append(q)
    return np.array(out).reshape(-1, 4)


def fix_of(places, first_ms=-np.inf, last_ms=np.inf):
    """The places told during the recording as one: the surest of them, and their path"""
    p = [q for q in places if q.get("at")]
    if not p:
        return None, None
    # fixes from another time only say so, by their times; what they say of the place is not this recording's
    then = [q for q in p if first_ms - OFF_MS <= q["time_ms"] <= last_ms + OFF_MS] or p
    best = min(then, key=lambda q: q["error_m"])
    hpa = [q["hpa"] for q in places if q.get("hpa") and first_ms - OFF_MS <= q["time_ms"] <= last_ms + OFF_MS]
    return dict(best, times_ms=[q["time_ms"] for q in p], track=[q["at"] for q in then], simulated=any(q.get("simulated") for q in then)), float(np.median(hpa)) if hpa else None


WORDS = {"network": "a notary's answers", "air pressure": "the air pressure", "mains hum": "the power grid"}


def signals(checks, odds, sound=None):
    out = []
    if sound:
        share = sound["heard"] / sound["due"]
        out.append(dict(name="issued_sound", result="supports" if share >= 0.6 else "not_enough_evidence", strength=None, counted=False,
                        detail=f"The microphone heard {sound['heard']} issued sounds on time. The phone says it played {sound['told']}, and about {sound['due']} were due." if share >= 0.6 else "Too few of the issued sounds could be heard."))
    if odds:
        g = min(odds, key=odds.get)
        fits = odds[g] <= place.HUM_ODDS
        out.append(dict(name="mains_hum", result="supports" if fits else "not_enough_evidence", strength=None, counted=False,
                        detail=f"The mains hum in the sound is this moment's on the {g} grid, which {'fewer than 1 in 1000' if odds[g] < 1e-3 else f'about 1 in {round(1 / odds[g])}'} other moments would match."
                        if fits else "The mains hum in the sound is too faint to say when it was."))
    if len(checks) > 1:
        bad = [c for c in checks if c["result"] == "contradicts"]
        good = [WORDS[c["name"]] for c in checks if c["result"] == "supports" and c["name"] in WORDS]
        out.append(dict(name="place", strength=None, counted=False, result="contradicts" if bad else "supports" if good else "not_enough_evidence",
                        detail=f"The GPS location does not fit: {bad[0]['detail']}." if bad else f"The GPS location fits {' and '.join(good)}." if good else "Nothing here can confirm the GPS location."))
    return out


def main(job):
    sounds, places, played = read(job["files"])
    if not sounds and not places:
        return {"status": "none", "signals": []}
    first, last = job["first_ms"], job["last_ms"]
    odds, sound = follows(sounds, first, last), heard(sounds, played, job.get("slots"), first, last)
    fix, hpa = fix_of(places, first, last)
    checks = []
    if fix:
        try:
            near = stations(first) if hpa else []
        except (OSError, ValueError) as e:
            print("no weather reports:", e, file=sys.stderr)
            near = []
        checks = place.place(fix, first, last, job.get("notaries") or (), hpa, near, odds, job.get("walked_m"))
    outside = sum(len(b) - len(within(b, rate, first, last)) for (_, rate), b in sounds.items())
    # the place itself stays out of the report: it is the person's to tell
    return {"status": "ok", "sound_outside": outside, "hum": {k: round(v, 4) for k, v in odds.items()}, "place": [{k: c[k] for k in ("name", "result", "detail")} for c in checks], "sound": sound, "signals": signals(checks, odds, sound)}


if __name__ == "__main__":
    print(json.dumps(main(json.load(sys.stdin))))
