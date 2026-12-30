"""Whether the person did what they were asked to, when they were asked."""


def jobs(rec):
    return {"actions": {"slots": rec.slots, "segments": rec.segments, "actions": rec.actions, "stretches": rec.stretches}} if rec.actions else {}


def signals(report, lines):
    lines += (report.get("actions") or {}).get("signals") or []
