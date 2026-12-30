"""Tests of the pattern evidence on made-up decode lists and colour samples
(no video): QR timing by one display latency, coverage at fast slots, the
revision 2 slot format, colour runs, and what counts as a contradiction.

run: .venv/bin/python test_qr.py
"""
import base64
import sys

import numpy as np

from shared import picture

SESSION = "5a17c0de" + "00" * 28
T0 = 1_800_000_000_000
FRAME_MS = 1000.0 / 30.0


def text(rng, session=SESSION):
    return base64.b32encode(bytes.fromhex(session)[:4] + bytes(rng.integers(0, 256, 11, dtype=np.uint8))).decode()


def make_slots(rng, slot_ms, seconds=10, rev2=False, colour_ms=400):
    hold = max(1, int(np.ceil(colour_ms / slot_ms)))
    slots = []
    for k in range(int(round(1000 * seconds / slot_ms))):
        if k % hold == 0:
            rgb = picture.PALETTE[int(rng.integers(0, 8))]
        if k % hold == hold // 2 or k == 0:
            rgb2 = picture.PALETTE[int(rng.integers(0, 8))]
        s = {"index": k, "t_ms": T0 + k * slot_ms, "rgb": list(rgb), "qr": text(rng)}
        if rev2:
            s.update({"symbol": k % 2, "rgb2": list(rgb2)})
        else:
            s["qr2"] = text(rng)
        slots.append(s)
    return slots


def on_screen(slots, t):
    """Texts the screen shows at time t."""
    now = [s for s in slots if s["t_ms"] <= t]
    if not now:
        return []
    if picture.steady(slots):
        return [now[-1]["qr"], [s["qr2"] for s in now if s.get("qr2")][-1]]
    if "symbol" in now[-1]:
        return [s["qr"] for s in now[-2:]]
    return [now[-1]["qr"], now[-1]["qr2"]]


def make_steady(rng, slot_ms=1000 / 60, seconds=10):
    slots = make_slots(rng, slot_ms, seconds, rev2=True, colour_ms=200)
    for s in slots:
        s["symbol"] = 0
        if s["index"] == 0 or s["index"] % 12 == 6:
            s["qr2"] = text(rng)
    return slots


def film(slots, rng, latency=0.0, shift=0.0, p=0.9, seconds=10):
    """Decodes of a 30 fps camera whose picture runs `latency` behind the
    screen; `shift` delays the whole footage against the schedule (a replay)."""
    out = []
    for wall in np.arange(T0 + rng.uniform(0, FRAME_MS), T0 + 1000 * seconds, FRAME_MS):
        for t in on_screen(slots, wall - latency - shift):
            if rng.random() < p:
                out.append((wall, t))
    return out


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    return bool(ok)


def brief(ev):
    return f"coverage {ev['coverage']} of {ev['coverage_required']} required, mistimed {ev['mistimed']}/{ev['decodes']}, latency {ev['latency_ms']} ms"


def qr_tests():
    results = []
    rng = np.random.default_rng(1)
    for slot_ms, rev2 in ((500, False), (100, False), (50, False), (50, True), (25, True)):
        name = f"{slot_ms} ms slots{' (revision 2)' if rev2 else ''}"
        slots = make_slots(rng, slot_ms, rev2=rev2)
        for latency in (0.0, 40.0, 120.0):
            ev = picture.qr_evidence(film(slots, rng, latency), slots, SESSION, FRAME_MS)
            ok = ev["timing_ok"] and ev["coverage_ok"] and ev["wrong"] == 0 and ev["mistimed"] == 0 and abs(ev["latency_ms"] - latency) <= FRAME_MS
            results.append(check(f"{name}, picture {latency:.0f} ms late: read in time", ok, brief(ev)))
        for shift in (300.0, 500.0, 1000.0, -300.0):
            ev = picture.qr_evidence(film(slots, rng, 20.0, shift), slots, SESSION, FRAME_MS)
            results.append(check(f"{name}, footage shifted {shift:+.0f} ms: timing fails", not ev["timing_ok"] and not ev["latency_plausible"], brief(ev)))
    slots = make_steady(rng)
    upper = {s["qr"] for s in slots}
    # most pictures hold the fast code half drawn: an ordinary reader gets few of them
    seen = lambda *a: [(w, t) for w, t in film(slots, rng, *a) if t not in upper or rng.random() < 0.2]
    for latency in (-6.0, 5.0, 40.0):
        ev = picture.qr_evidence(seen(latency), slots, SESSION, FRAME_MS)
        ok = ev["timing_ok"] and ev["coverage_ok"] and ev["coverage"] > 0.9 and ev["mistimed"] == 0 and abs(ev["latency_ms"] - latency) <= FRAME_MS and abs(ev["coverage_required"] - picture.QR_MIN_COVERAGE) < 0.01 and abs(ev["shown_ms"] - 200) < 1
        results.append(check(f"lower code stays, picture {latency:.0f} ms late: read in time, and only what stays is owed", ok, brief(ev)))
    for shift in (300.0, 500.0, -300.0):
        ev = picture.qr_evidence(seen(5.0, shift), slots, SESSION, FRAME_MS)
        results.append(check(f"lower code stays, footage shifted {shift:+.0f} ms: timing fails", not ev["timing_ok"], brief(ev)))
    ev = picture.qr_evidence([(w, t) for w, t in seen(5.0) if t in upper], slots, SESSION, FRAME_MS)
    results.append(check("lower code never read: not covered", not ev["coverage_ok"] and ev["coverage"] == 0, brief(ev)))
    slots = make_slots(rng, 100)
    honest = film(slots, rng, 20.0)
    stray = [(w, slots[(picture.symbol_index(slots)[t][0] + 8) % len(slots)]["qr"]) if rng.random() < 0.2 else (w, t) for w, t in honest]
    ev = picture.qr_evidence(stray, slots, SESSION, FRAME_MS)
    results.append(check("a fifth of the decodes are real slots' texts 0.8 s from their time: mistimed, timing fails", not ev["timing_ok"] and ev["mistimed"] > 0.1 * ev["decodes"], brief(ev)))
    ev = picture.qr_evidence(honest + [(honest[5][0], text(rng))], slots, SESSION, FRAME_MS)
    results.append(check("a text of this session that belongs to no slot is wrong", ev["wrong"] == 1 and ev["timing_ok"]))
    ev = picture.qr_evidence(honest + [(honest[5][0], text(rng, "00" * 32))], slots, SESSION, FRAME_MS)
    results.append(check("another session's QR in the picture is ignored", ev["wrong"] == 0 and ev["decodes"] == len(honest)))
    slots5 = make_slots(rng, 500)
    few = film(slots5, rng, 20.0)[::60]
    ev = picture.qr_evidence(few, slots5, SESSION, FRAME_MS)
    results.append(check("a handful of decodes does not make the latency implausible", ev["latency_plausible"] and ev["mistimed"] == 0, brief(ev) + f", {len(few)} decodes"))
    for slot_ms, want in ((500, picture.QR_MIN_COVERAGE), (133, picture.QR_MIN_COVERAGE), (100, picture.QR_MIN_COVERAGE_FAST), (50, picture.QR_MIN_COVERAGE_FAST)):
        s = make_slots(rng, slot_ms)
        ev = picture.qr_evidence(film(s, rng, 20.0, p=0.35), s, SESSION, FRAME_MS)
        results.append(check(f"{slot_ms} ms slots ({ev['frames_per_code']} frames each) require coverage {want}", ev["coverage_required"] == want, brief(ev)))
    slots = make_slots(rng, 500)
    half = [d for d in film(slots, rng, 20.0) if d[0] < T0 + 4000]
    ev_all = picture.qr_evidence(half, slots, SESSION, FRAME_MS)
    ev_win = picture.qr_evidence(half, slots, SESSION, FRAME_MS, [(half[0][0], half[-1][0])])
    results.append(check("slots are owed only while the screen was in view", not ev_all["coverage_ok"] and ev_win["coverage_ok"] and ev_win["slots_owed"] < ev_all["slots_owed"],
                         f"whole recording {ev_all['coverage']} of {ev_all['slots_owed']} slots, in view {ev_win['coverage']} of {ev_win['slots_owed']}"))
    return results


brief_ = lambda ev: str({k: ev.get(k) for k in ("status", "accuracy", "p_value", "runs_used")})


def colour_tests():
    results = []
    rng = np.random.default_rng(2)
    slots = make_slots(rng, 100, colour_ms=400)
    runs = picture.colour_runs(slots)
    results.append(check("slots sharing a colour are one run", len(runs) < len(slots) / 3 and sum(r["slots"] for r in runs) == len(slots), f"{len(slots)} slots, {len(runs)} runs"))
    times = np.arange(T0, T0 + 10000, FRAME_MS)

    def tint(schedule, strength, drift):
        out = []
        for t in times:
            s = [x for x in schedule if x["t_ms"] <= t - 30][-1:] or schedule[:1]
            base = np.array([120.0, 100.0, 90.0]) + drift * np.sin((t - T0) / 1700.0) * np.array([25.0, 20.0, 18.0])
            out.append((t, base + strength * 60.0 * picture.lin(s[0]["rgb"]) + rng.normal(0, 0.6, 3)))
        return out

    ev = picture.colour_evidence(tint(slots, 1.0, 0.3), slots, np.random.default_rng(0))
    results.append(check("tint on the committed schedule: follows it", picture.colour_verdict(ev) is True, f"accuracy {ev['accuracy']} r2 {ev['r2']} p {ev['p_value']} jumps at {ev['changes_with_jump']}/{ev['changes_seen']} changes"))
    other = [dict(s, rgb=list(rng.integers(100, 255, 3))) for s in picture.colour_runs(slots)]
    ev = picture.colour_evidence(tint(other, 1.0, 0.3), slots, np.random.default_rng(0))
    results.append(check("tint in step with the slots but other colours: contradiction", picture.colour_verdict(ev) is False, f"accuracy {ev['accuracy']} r2 {ev['r2']} p {ev['p_value']} jumps at {ev['changes_with_jump']}/{ev['changes_seen']} changes"))
    ev = picture.colour_evidence(tint(slots, 0.0, 1.0), slots, np.random.default_rng(0))
    results.append(check("no tint, only drifting light: not checked, not a contradiction", picture.colour_verdict(ev) is None, f"accuracy {ev['accuracy']} r2 {ev['r2']} p {ev['p_value']} jumps at {ev['changes_with_jump']}/{ev['changes_seen']} changes"))
    few = [dict(make_slots(np.random.default_rng(3), 400)[0], index=k, t_ms=T0 + 400 * k, rgb=list(c), rgb2=list(c)) for k, c in enumerate(list(picture.PALETTE_2.values() if isinstance(picture.PALETTE_2, dict) else picture.PALETTE_2)[:6])]
    seen_ = [(s["t_ms"] + d, 40.0 + 100.0 * picture.lin(s["rgb"])) for s in few for d in (200, 260)]
    ev = picture.colour_evidence(seen_, few, np.random.default_rng(358))
    results.append(check("six colours read without error are not lost to an early stop in counting chances", ev["accuracy"] == 1 and ev["p_value"] < 0.01, brief_(ev)))
    nine = picture.colour_evidence(seen_, few, np.random.default_rng(423))
    results.append(check("nine chances in a thousand are under one in a hundred, not rounded up to it", nine["p_value"] < 0.01, brief_(nine)))
    two = make_slots(rng, 50, rev2=True)
    pairs = picture.colour_runs(two, ("rgb", "rgb2"))
    results.append(check("two half-screen colours changing alternately: runs of the pair", all(r["slots"] <= 8 for r in pairs) and len(pairs) > len(picture.colour_runs(two)), f"{len(picture.colour_runs(two))} upper runs, {len(pairs)} pair runs"))
    return results


def stretch_tests():
    def frame(t, qr, full=True):
        return {"wall": T0 + t, "ours": int(qr), "full_view": qr and full, "loc": {"located": True} if qr else None}

    frames = [frame(t, 3000 <= t < 6000 and not 4000 <= t < 4300, t < 5000) for t in np.arange(0, 10000, FRAME_MS)]
    labels, windows = picture.split_stretches(frames)
    spans = [(s["situation"], s["from_s"], s["to_s"]) for s in picture.stretch_list(frames, labels)]
    ok = [s[0] for s in spans] == ["direct", "undecided", "reflected", "undecided", "direct"] and abs(spans[2][1] - 3.0) < 0.05 and abs(spans[2][2] - 6.0) < 0.05
    out = [check("mirror from 3 to 6 s with a 0.3 s gap in reading: one reflected stretch, turning time undecided", ok, str(spans))]
    out.append(check("coverage is owed only while the whole screen was in the picture", len(windows) == 1 and abs(windows[0][1] - (T0 + 5000)) < 40, str([(round(a - T0), round(b - T0)) for a, b in windows])))
    labels, windows = picture.split_stretches([frame(t, t in (0, 1)) for t in range(300)])
    out.append(check("a QR in a couple of frames does not make a reflected stretch", set(labels) == {"direct"} and not windows))
    rng = np.random.default_rng(3); slots = make_slots(rng, 100)
    foreign = text(rng)
    plain = lambda k: {"wall": T0 + 33 * k, "ours": False, "full_view": False, "loc": None, "texts": [], "screen": None, "spill": None, "lower": None, "face": False, "tint": (80.0 + k % 3, 80.0, 80.0), "shape": None, "codes": [], "squares": None, "located": False}
    def judged(reads):
        frames = [plain(k) for k in range(90)]
        for k, text in reads.items():
            frames[k].update(ours=True, texts=[text])
        return picture.evaluate({"frames": frames, "flow": []}, [], {"slots": slots, "session": SESSION, "mode": "screen_to_mirror"})
    right = {k: slots[int(33 * k // 100)]["qr"] for k in (10, 20, 30)}
    said = lambda got: [q["result"] for q in got.get("signals", []) if q["name"] == "qr"]
    one, none = judged(right | {40: foreign}), judged(right)
    out.append(check("one code nobody issued contradicts, however few were read", said(one) == ["contradicts"] and picture.is_alethes_qr(foreign, SESSION), str(said(one))))
    late = judged({k: right[k] for k in (10, 20)} | {62: slots[16]["qr"], 63: slots[16]["qr2"]})
    out.append(check("late codes contradict, however few were read", said(late) == ["contradicts"], str(said(late))))
    out.append(check("light measured without a mirror is not called the screen in it", not [q for q in one["signals"] if q["name"] == "screen_colour"]))
    out.append(check("a few right codes and no more say nothing", "contradicts" not in said(none) and "supports" not in said(none), str(said(none))))
    return out


def verdict_tests():
    """Every combination of what the signals can say."""
    import itertools
    import server
    says = ("supports", "contradicts", "not_enough_evidence")
    out = []
    for qr, light, led, motion, own, face in itertools.product(says, repeat=6):
        named = dict(qr=qr, light_on_face=light, led=led, motion=motion, own_reflection=own, solid_face=face)
        content = {"status": "ok", "signals": [{"name": n, "result": r, "strength": None, "detail": n, "on": "face"} for n, r in named.items()]}
        want = ("rejected" if qr == "contradicts" or (light == "contradicts" and qr != "supports")
                else "suspect" if "contradicts" in (motion, own, face)
                else "live" if "supports" in (qr, light) and light != "contradicts" and (face == "supports" or own == light == "supports") else "not_enough_evidence")
        got, reasons, _ = server.judge(True, [], content)
        out.append(got == want and (got == "live") == (not reasons))
    results = [check("verdict over all 729 outcomes: a wrong code or colour sequence rejects, a contradicted motion or a flat face is suspect, live needs the code or the colours (the LED alone is not enough) and a solid face, or this phone's reflection and its light on the face, else not enough evidence", all(out), f"{sum(out)}/729")]
    got, reasons, _ = server.judge(False, ["parts"], {"status": "skipped"})
    results.append(check("a structural failure rejects", got == "rejected" and reasons == ["structural check failed: parts"]))
    got, _, _ = server.judge(True, [], {"status": "skipped"})
    results.append(check("unexamined content with sound structure is timing_only", got == "timing_only"))
    return results


def main():
    results = qr_tests() + colour_tests() + stretch_tests() + verdict_tests()
    print(f"{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
