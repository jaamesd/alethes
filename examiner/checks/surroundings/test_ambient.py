"""Sound and place as a recording would carry them, true and false. References: two made-up grids and every weather station's report of 27 December 2026."""
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
from checks.surroundings import check as ambient
from checks.surroundings import hum
from checks.surroundings import place

fails = 0


def expect(what, ok, more=""):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", what, more)


R = os.path.join(HERE, "tests", "data")
G, T0 = np.load(R + "/grids.npz"), 1_798_300_000_000
text = gzip.open(R + "/metars.csv.gz", "rt").read()
ST = ambient.parse(text)
ST[:, 3] = T0 + 12_000_000  # as if measured when the recordings below were made
rng = np.random.default_rng(3)


def sound(log, at, T=17, rate=2400, snr=-10, clock=0.0):
    """Hum as that log had it, under noise, from a recorder whose clock runs fast by `clock`"""
    t = np.arange(int(T * rate)) / rate / (1 + clock)
    ph = np.interp(t, np.arange(T * hum.RATE) / hum.RATE, hum.log_phase(log.astype(float), at, T))
    x = sum(a * np.cos(h * (2 * np.pi * 60 * t + ph) + rng.uniform(0, 6)) for h, a in ((1, 0.3), (2, 1), (3, 0.2), (4, 0.5), (6, 0.3)))
    x = x + rng.normal(0, np.sqrt((x**2).mean() / 10 ** (snr / 10)), len(x))
    return (x / np.abs(x).max() * 20000).astype("<i2")


def recording(d, x=None, told=None, at=12000, clock=0.0, rate=2400, shuffle=False):
    files, n = [], rate // 5
    for i in range(0, len(x) if x is not None else 0, n):
        files.append(ambient.SOUND.pack(b"SND1", 0, rate, T0 + 1000 * at + 1000 * i / rate / (1 + clock)) + x[i : i + n].tobytes())
    for k in range(5 if told else 0):
        files.append(b"PLC1" + json.dumps(dict(told, salt="00" * 16, time_ms=T0 + 1000 * at + 3000 * k)).encode())
    if shuffle:
        files = [files[i] for i in rng.permutation(len(files))]
    names = []
    for i, b in enumerate(files):
        names.append(f"{d}/{i}.bin")
        open(names[-1], "wb").write(b)
    job = {"dir": d, "files": names, "first_ms": T0 + 1000 * at, "last_ms": T0 + 1000 * at + 17000, "walked_m": 1.0}
    p = subprocess.run([sys.executable, "-m", "checks.surroundings.check"], input=json.dumps(job), capture_output=True, text=True, env=os.environ | {"ALETHES_REFS": d + "/refs"})
    if p.returncode:
        print(p.stderr[-800:])
    return json.loads(p.stdout or "{}")


def refs(d):
    os.makedirs(d + "/refs/grid")
    os.makedirs(d + "/refs/weather")
    for name, k in (("West", "west"), ("Texas", "texas")):
        json.dump({"grid": name, "nominal": 60, "start_ms": T0, "hz": (60 + G[k].astype(float)).round(6).tolist()}, open(f"{d}/refs/grid/{name}.json", "w"))
    np.save(f"{d}/refs/weather/{T0 + 12_000_000}.npy", ST)


said = lambda r: {s["name"]: s["result"] for s in r["signals"]}
near = lambda la, lo: ST[np.argmin((ST[:, 0] - la) ** 2 + (ST[:, 1] - lo) ** 2)]
slc = near(40.78, -111.97)
bos = near(42.36, -71.01)
here = dict(at=[float(slc[0]), float(slc[1])], error_m=20, height_m=1288, height_error_m=10, simulated=False, hpa=place.reads(slc[2], 1288))
with tempfile.TemporaryDirectory() as d:
    refs(d)
    hums = lambda r: r["hum"]
    r = recording(d, sound(G["west"], 12000), here)
    expect("true sound and place are both confirmed", said(r) == {"mains_hum": "supports", "place": "supports"}, r["signals"][1]["detail"])
    expect("neither counts, and the place is not in the report", not any(s["counted"] for s in r["signals"]) and str(here["at"][0]) not in json.dumps(r))
    r = recording(d, sound(G["west"], 12000), here, shuffle=True)
    expect("in whatever order the blocks come", said(r) == {"mains_hum": "supports", "place": "supports"})
    r = recording(d, sound(G["west"], 12000, clock=5e-5, snr=0), None, clock=5e-5)
    expect("a recorder's clock 50 millionths off is allowed for", said(r) == {"mains_hum": "supports"}, str(hums(r)))
    r = recording(d, sound(G["west"], 12000, rate=3000), None, rate=3000)
    expect("so is the phone's own 3000 samples a second", said(r) == {"mains_hum": "supports"}, str(hums(r)))
    r = recording(d, sound(G["west"], 20000), None)
    expect("sound from another moment is not confirmed", said(r) == {"mains_hum": "not_enough_evidence"}, str(hums(r)))
    r = recording(d, rng.normal(0, 3000, 17 * 2400).astype("<i2"), None)
    expect("nor is sound without hum", said(r) == {"mains_hum": "not_enough_evidence"}, str(hums(r)))
    r = recording(d, None, here | dict(at=[float(bos[0]), float(bos[1])], height_m=6))
    expect("Salt Lake City's air is not Boston's", said(r) == {"place": "contradicts"}, r["signals"][0]["detail"])
    r = recording(d, None, here | dict(simulated=True))
    expect("a place made by software is told", said(r) == {"place": "contradicts"})
    r = recording(d, None, here | dict(hpa=None))
    expect("a place alone confirms nothing", said(r) == {"place": "not_enough_evidence"})
    r = recording(d, None, dict(hpa=here["hpa"]))
    expect("air pressure without a place says nothing, and breaks nothing", r["status"] == "ok" and said(r) == {})
    r = recording(d)
    expect("without either there is nothing to say", r == {"status": "none", "signals": []})
SLOTS = [{"index": i, "t_ms": T0 + 12_000_000 + i * 17, "seed": rng.bytes(32).hex()} for i in range(600)]


def spoken(d, heard_as=None, late=23.0, snr=0, said_late=30, only=None, repeat=1, keep=None, every=12, span=0):
    """Ten seconds with a sound every fifth of a second, from the speaker to the microphone in a room"""
    from checks.surroundings import echo

    x, files, start = np.zeros(10 * echo.FS), [], T0 + 12_000_000
    for q in SLOTS[12::every]:
        t = q["t_ms"] + said_late
        a = int((t + late - start) * echo.FS / 1000)
        p = echo.sound(bytes.fromhex((heard_as or q)["seed"]))
        if only is not None and q["index"] not in only:
            continue
        if a + len(p) < len(x):
            x[a : a + len(p)] += p
        files += [b"SNP1" + json.dumps({"slot": q["index"], "time_ms": t}).encode()] * repeat
    ring = rng.normal(0, 1, 2400) * np.exp(-np.arange(2400) / 500) * 0.15
    ring[0] = 1
    x = np.fft.irfft(np.fft.rfft(x, 2 * len(x)) * np.fft.rfft(ring, 2 * len(x)))[: len(x)]
    x += rng.normal(0, x.std() / 10 ** (snr / 20), len(x))
    x = (x / np.abs(x).max() * 9000).astype("<i2")
    for i in range(0, len(x), 9600):
        if keep and not keep[0] <= i / echo.FS < keep[1]:
            continue
        files.append(ambient.SOUND.pack(b"SND1", 1, echo.FS, start + 1000 * i / echo.FS) + x[i : i + 9600].tobytes())
    names = []
    for i, b in enumerate(files):
        names.append(f"{d}/p{i}.bin")
        open(names[-1], "wb").write(b)
    p = subprocess.run([sys.executable, "-m", "checks.surroundings.check"], input=json.dumps({"dir": d, "files": names, "first_ms": start + span, "last_ms": start + span + 10000, "slots": SLOTS}), capture_output=True, text=True, env=os.environ | {"ALETHES_REFS": d + "/refs"})
    if p.returncode:
        print(p.stderr[-800:])
    return json.loads(p.stdout or "{}")


old = ST.copy()
old[:, 3] -= 2 * ambient.FRESH_MS
expect("a weather report measured long before the recording is none, however new the file", len(ambient.timely(old, T0 + 12_000_000)) == 0 and len(ambient.timely(ST, T0 + 12_000_000)) == len(ST) and len(ambient.timely(ST[:, :3], T0)) == 0)
fixes = [dict(at=[1.0, 2.0], error_m=5, time_ms=T0 + 1000 * k, hpa=h) for k, h in ((-60, 900.0), (-50, 900.0), (3, 1000.0), (90, 900.0))]
expect("nor does air pressure from outside the recording count", ambient.fix_of(fixes, T0, T0 + 10000)[1] == 1000.0)
with tempfile.TemporaryDirectory() as d:
    r = spoken(d)
    expect("the issued sounds are heard, as late as they were", said(r) == {"issued_sound": "supports"} and abs(r["sound"]["delay_ms"] - 23) < 1, str(r["sound"]))
    r = spoken(d, snr=-15)
    expect("far under the noise too", said(r) == {"issued_sound": "supports"}, str(r["sound"]))
    r = spoken(d, heard_as={"seed": "11" * 32})
    expect("another sound does not do", said(r) == {"issued_sound": "not_enough_evidence"}, str(r["sound"]))
    r = spoken(d, only=[120], repeat=30)
    expect("one sound told of thirty times is one sound", "issued_sound" not in said(r), str(r["sound"]))
    r = spoken(d, only=list(range(12, 200, 12)))
    expect("sounds that nobody tells of are missed ones", said(r) == {"issued_sound": "not_enough_evidence"}, str(r["sound"]))
    r = spoken(d, said_late=900)
    expect("nor one played long after its pattern", said(r) == {})
    from checks.surroundings import echo

    seeds = {k: rng.bytes(32) for k in range(60)}
    told = [(k, float(t)) for k, t in enumerate([*range(100, 6000, 200), *range(6100, 9000, 100)])]
    x = np.zeros(10 * echo.FS)
    for k, t in told[30:]:
        a, q = int((t + 23) * echo.FS / 1000), echo.sound(seeds[k])
        x[a : a + len(q)] += q
    x += rng.normal(0, x.std() * 0.3, len(x))
    x = (x / np.abs(x).max() * 9000).astype("<i2")
    late_ = {(1, echo.FS): [(6000.0, x[6 * echo.FS : int(9.4 * echo.FS)])]}, {(1, echo.FS): [(0.0, x)]}
    made = [dict(index=k, t_ms=t - 10, seed=seeds[k].hex()) for k, t in told]
    got_ = [ambient.heard(q, told, made, 0, 10000)["heard"] for q in late_]
    expect("sounds are counted where they were heard, with or without the silence before them", got_[0] == got_[1] <= 16, str(got_))
    r = spoken(d, span=3_600_000)
    expect("nor is sound from an hour away", said(r) != {"issued_sound": "supports"}, str(r.get("sound")))
    r = spoken(d, every=6, keep=(0, 3.4))
    expect("twice as many in a third of the time do not make up for silence", said(r) != {"issued_sound": "supports"}, str(r.get("sound")))
    for keep in ((0, 3), (7, 10)):
        r = spoken(d, keep=keep)
        expect(f"sound for {keep} of ten seconds is not all of it", said(r) == {"issued_sound": "not_enough_evidence"} or said(r) == {}, str(r.get("sound")))
print("AMBIENT", "OK" if not fails else f"{fails} FAILED")
raise SystemExit(bool(fails))
