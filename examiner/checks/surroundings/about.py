"""Whether the hum of the mains, the sounds the phone was told to make, its place and the weather there fit the time. notes/AMBIENT.md"""


def jobs(rec):
    if not rec.info or not rec.span:
        return {}
    slots = [{k: q[k] for k in ("index", "t_ms", "seed")} for q in rec.slots]
    return {"around": {"files": rec.info, "slots": slots, "first_ms": rec.span[0], "last_ms": rec.span[1]}}


def signals(report, lines):
    lines += (report.get("around") or {}).get("signals") or []
