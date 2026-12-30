"""Whether the codes on the screen are reflected in the person's glasses. notes/GLASSES.md"""


def jobs(rec):
    return {"glasses": {"slots": rec.slots, "segments": rec.segments, "emitters": rec.emitters}} if rec.emitters & 2 else {}


def signals(report, lines):
    lines += (report.get("glasses") or {}).get("signals") or []
