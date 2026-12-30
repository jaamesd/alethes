"""How much of a recording the examiner could confirm. See docs/DESIGN.md."""
import math


def finite(v):
    """JSON has no NaN; what could not be measured becomes a gap."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    return [finite(x) for x in v] if isinstance(v, (list, tuple)) else v


def score(report):
    """Checks that confirmed the recording, of those that applied to it. Not a probability.
    `against`: something contradicts it, which no count of other checks makes up for."""
    # a check that has not been tried on enough people is shown and not counted
    signals = [s for s in (report.get("content") or {}).get("signals") or [] if s.get("counted", True)]
    chain = bool((report.get("structural") or {}).get("ok")) and report.get("time_confirmed", True)
    confirmed = int(chain) + sum(s["result"] == "supports" for s in signals)
    applicable = 1 + len(signals)
    against = report.get("verdict") in ("suspect", "rejected")
    percent = round(100 * confirmed / applicable)
    if report.get("verdict") != "live":
        percent = min(percent, 99)  # something still stands open, whatever the count
    return {"failed": report.get("verdict") == "error", "confirmed": confirmed, "applicable": applicable, "against": against, "why": (report.get("reasons") or [None])[0] if against else None,
            "percent": None if against or not signals or report.get("verdict") in (None, "error") else percent,
            # what keeps it from being called live, when nothing speaks against it
            "open": (report.get("reasons") or [None])[0] if report.get("verdict") == "not_enough_evidence" else None}
