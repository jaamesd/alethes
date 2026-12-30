"""Sound made from the notaries' randomness, and the way it comes back off the mirror.

Each moment's sound is noise drawn from the seed of the pattern then on screen, so it cannot be known before. The microphone hears it
straight from the speaker and again off whatever is near. Where the cameras know the mirror's way, the echo has to follow it.
"""

import hashlib
import json
import os
import sys

import numpy as np

FS, SLOT, AIR = 48000, 0.2, 343.0
BAND = (15000, 19500)  # few adults hear it, and the phone can still play it
MIDDLE, THIN = 17250, 8  # Hz the band lies around; one sample in so many is kept
LEAD, REACH = 8, 60  # thinned samples before and after the direct sound: what stays put there during one sound, 10 ms, is not the mirror of a phone in a hand
# metres from the front camera's lens, x right and y down as it films
PLACE = {"Receiver": (-0.006, -0.004, 0.0), "Speaker": (0.0, 0.141, 0.0), "Front": (-0.006, -0.004, 0.0), "Bottom": (0.0, 0.141, 0.0)}


def sound(seed, fs=FS):
    """The sound of a pattern slot, from its 32-byte seed, the same on every machine (docs/PROTOCOL.md): one cosine every
    5 Hz inside the band, each with a phase of two hashed bytes, faded over 5 ms at both ends so that it does not click"""
    n, first, last = int(SLOT * fs), int(BAND[0] * SLOT) + 1, int(BAND[1] * SLOT) - 1
    m = last - first + 1
    raw = b"".join(hashlib.sha256(b"boreal/2/sound" + seed + i.to_bytes(4, "big")).digest() for i in range(-(-2 * m // 32)))
    s = np.zeros(n // 2 + 1, complex)
    s[first : last + 1] = np.exp(2j * np.pi * np.frombuffer(raw, ">u2", m) / 65536)
    x = np.fft.irfft(s, n)
    k = int(0.005 * fs)
    x[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    x[-k:] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k, 0, -1) / k)
    return x / np.abs(x).max()


def listen(x, t0, played, seeds, decoys=20, seed=0):
    """Which of the issued sounds were heard, and how long after they were played, in ms.

    x: 48 kHz from t0 (ms); played: [(slot, ms)]; seeds: slot -> 32 bytes. A sound counts as heard when it is found more
    clearly than any of `decoys` sounds of other randomness."""
    rng, n = np.random.default_rng(seed), int(SLOT * FS)
    others = [np.conj(np.fft.rfft(sound(rng.bytes(32)), 2 * n)) for _ in range(decoys)]
    out = []
    for slot, t in played:
        a = int(round((t - t0) * FS / 1000)) - int(0.02 * FS)
        if slot not in seeds or a < 0 or a + n + int(0.15 * FS) > len(x):
            continue
        X = np.fft.rfft(x[a : a + n + int(0.15 * FS)][: 2 * n], 2 * n)
        peak = lambda S: np.abs(np.fft.irfft(X * S, 2 * n))[: int(0.15 * FS)]
        own = peak(np.conj(np.fft.rfft(sound(seeds[slot]), 2 * n)))
        out.append((slot, bool(own.max() > 1.1 * max(peak(o).max() for o in others)), 1000 * int(own.argmax()) / FS - 20))
    return out


def base(x):
    """The band moved down to around nothing, so that it is slow enough to keep every eighth sample of"""
    f = np.fft.fftfreq(len(x), 1 / FS)
    keep = np.clip((2450 - np.abs(f - MIDDLE)) / 200, 0, 1)
    return np.fft.ifft(np.fft.fft(x) * keep) * 2 * np.exp(-2j * np.pi * MIDDLE * np.arange(len(x)) / FS)


def way(scene, output, microphone):
    """How far the sound goes from where it is played to the mirror and back to the microphone, in metres, by the mirror and the front camera's
    path in scene.json: (seconds of the film, metres), or None where they are not known"""
    eye, m = (scene.get("eyes") or {}).get("front"), scene.get("mirror")
    if not eye or not m or output not in PLACE or microphone not in PLACE:
        return None
    q = np.array(eye["qc"], float)
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    to = np.array(m["normal"], float)
    d = (np.array(eye["cc"], float) @ to - m["d"]) * scene["unit_m"]
    n = np.einsum("ijt,j->ti", turn, to) * -np.sign(d)[:, None]
    a, b = np.array(PLACE[output]), np.array(PLACE[microphone])
    return np.array(scene["t"], float), np.sqrt((2 * np.abs(d) - n @ a - n @ b) ** 2 + ((a - b) ** 2).sum())


def off_mirror(x, t0, played, seeds, t, metres):
    """Whether the issued sound came back off the mirror the cameras saw, moving as they saw it.

    x: 48 kHz from t0 (ms); played: [(slot, ms of its direct sound in x)]; t (ms), metres: the way there and back. What reaches the microphone
    without the mirror is taken out sound by sound, and what is left is added up in phase along the way. The same way at other times
    of the film says what chance gives. {"sounds", "score", "chance": the best of the others, "fits": share of the others as good,
    "longer_cm": by how much the echo's way is longer than told: far from 0 it is of something that moves with the mirror, but not its glass}"""
    x = np.asarray(x, float)
    x, n, line, out = x[: len(x) // THIN * THIN], int(SLOT * FS), np.zeros(len(x)), []
    at = [(int(round((ms - t0) * FS / 1000)), seeds[k]) for k, ms in played if k in seeds]
    for a, s in at:
        lo, hi = max(a, 0), min(a + n, len(line))
        if hi > lo:
            line[lo:hi] += sound(s)[lo - a : hi - a]
    y, p, lines = base(x)[::THIN], base(line), []
    for a, _ in at:
        j = np.arange(max(a // THIN, REACH), min((a + n) // THIN, len(y) - LEAD))
        ms = t0 + 1000 * j * THIN / FS
        if len(j) < 0.75 * n / THIN or np.abs(t[np.clip(np.searchsorted(t, ms[[0, len(j) // 2, -1]]), 0, len(t) - 1)] - ms[[0, len(j) // 2, -1]]).max() > 80:
            continue
        near = np.linalg.qr(p[(j[:, None] - np.arange(-LEAD, REACH - LEAD)) * THIN])[0]
        rest = y[j] - near @ (near.conj().T @ y[j])
        lines.append((j, ms, near, rest / np.sqrt(np.mean(np.abs(rest) ** 2))))
    if len(lines) < 8:
        return None
    off, span, ago = np.arange(-0.1, 0.1001, 0.004), t[-1] - t[0], [0.0, *np.linspace(0.1, 0.9, 25)]
    for part in ago:
        best = 0.0, 0.0
        for size in (0.96, 0.98, 1.0, 1.02):  # the scene's own scale is known to a few hundredths
            c, e2 = np.zeros((len(lines), len(off)), complex), np.zeros((len(lines), len(off)))
            for i, (j, ms, near, rest) in enumerate(lines):
                when = t[0] + (ms - t[0] + part * span) % span
                late = (size * np.interp(when, t, metres)[:, None] + off) / AIR
                q = j[:, None] * THIN - late * FS
                k = np.clip(np.floor(q).astype(int), 0, len(p) - 2)
                e = (p[k] * (1 - q + k) + p[k + 1] * (q - k)) * np.exp(-2j * np.pi * MIDDLE * late)
                e -= near @ (near.conj().T @ e)
                c[i], e2[i] = (e.conj() * rest[:, None]).sum(0), (np.abs(e) ** 2).sum(0)
            score = np.abs(c.sum(0)) ** 2 / e2.sum(0)
            best = max(best, (float(score.max()), float(off[score.argmax()] + (size - 1) * metres.mean())))
        out.append(best)
    others = np.array([v for v, _ in out[1:]])
    return {"sounds": len(lines), "score": round(out[0][0], 1), "chance": round(float(others.max()), 1), "fits": round(float((others >= out[0][0]).mean()), 3), "longer_cm": round(100 * out[0][1], 1)}


def main(d):
    """The check on an examined recording: checks/surroundings/echo.py BUNDLE. Not part of the examination until recordings show what it is worth"""
    from checks.surroundings import check as ambient
    from shared import picture
    from shared import fast

    def load(name):
        with open(os.path.join(d, name)) as f:
            return json.load(f)

    # only what the recording committed to, not whatever lies in the folder
    manifest = load("manifest.json")
    manifest = fast.common(manifest, load("report.json")["structural"])
    kept = [path for _, path in picture.part_files(d, manifest, fast.PART_KIND["info"])]
    sounds, _, played = ambient.read(kept)
    high = sounds.get((1, FS))
    capture, slots = load("capture.json"), load("report.json")["structural"]["slots"]
    told = (capture.get("extra") or {}).get("sound") or {}
    route = told.get("output", "Speaker"), told.get("microphone", "Bottom")
    if not high or not played or not os.path.exists(os.path.join(d, "work", "scene.json")):
        return {"status": "none", "why": "no issued sound" if not high or not played else "no 3D scene yet"}
    seeds = {q["index"]: bytes.fromhex(q["seed"]) for q in slots}
    x, t0, _ = ambient.whole(high, FS)
    got = [q for q in listen(x, t0, played, seeds) if q[1]]
    if len(got) < 8:
        return {"status": "none", "why": f"{len(got)} issued sounds heard", "route": told}
    late, go = float(np.median([q[2] for q in got])), way(load("work/scene.json"), *route)
    if go is None:
        return {"status": "none", "why": "where it was played or heard, or the mirror, is not known", "route": told}
    start = (capture.get("extra") or {}).get("first_video_wall_ms")
    start = start if start is not None else capture["first_video_wall_ms"]
    return {"status": "ok", "route": told, "delay_ms": round(late, 2), **(off_mirror(x, t0, [(k, ms + late) for k, ms in played], seeds, float(start) + 1000 * go[0], go[1]) or {})}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1])))
