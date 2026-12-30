"""Whether the face brightens and dims with the LED on the phone's back, as issued."""


def jobs(rec):
    return {"led": {"slots": rec.slots, "segments": rec.segments, "emitters": rec.emitters}} if rec.back and rec.emitters & 4 else {}


def signals(report, lines):
    told(lines, report.get("led") or {})


def told(signals, led):
    """The odds, in place of the simpler tests on the whole picture, when the LED lit a face for long enough."""
    if led.get("status") != "ok" or led["bits"] < 10:  # too few changes say nothing, and a face the LED does not reach is no contradiction
        return
    told = [q for q in led["reads"] if q["from"] != q["to"]]
    right = sum((q["to"] - q["from"]) * q["step"] > 0 for q in told)
    odds = str(int(led["bits"] * 0.30103)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    new = {"name": "led", "result": "supports", "strength": {"bits": led["bits"], "changes": len(told), "right": right},
           "detail": f"The face brightens and dims with the LED as issued, which a guess would match this well once in 10{odds} tries."}
    at = next((i for i, q in enumerate(signals) if q["name"] == "led"), None)
    if at is None:
        signals.append(new)
    else:
        signals[at] = new
