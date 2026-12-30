"""Whether the face shows the colours the screen was issued. notes/FACELIGHT.md"""
import math

WRONG_COLOUR = -4.0  # bits of a single colour, of ten, below which it looks like another one


def jobs(rec):
    return {"light": {"slots": rec.slots, "segments": rec.segments, "emitters": rec.emitters, "stretches": rec.stretches}} if rec.emitters & 1 else {}


def signals(report, lines):
    told(lines, report.get("light") or {})


def told(signals, light):
    """The odds, in place of the simpler test on the whole picture, when a lit face was in view long enough."""
    if light.get("status") != "ok":
        return
    bits, worst, at = light["bits"], light["worst"], [q["name"] for q in signals].index("light_on_face") if any(q["name"] == "light_on_face" for q in signals) else None
    # the worst of many changes is worse than the one of ten: right colours reach -4.5 once in two hundred
    limit = WRONG_COLOUR - math.log2(max(1, light["changes"] / 10))
    if at is None:
        return
    # A television or flickering daylight can outweigh the screen, and then an honest face shows other colours too: what is read off it supports, or says nothing.
    if signals[at]["result"] != "contradicts" and (not light["lit"] or abs(bits) < 4) and worst["bits"] > limit:
        return
    clear = bits >= 10
    if not light["lit"]:
        result, detail = "not_enough_evidence", "The screen's light on the face is too weak to compare."
    elif bits <= -4:
        result, detail = "not_enough_evidence", "The light on the face does not follow the issued colours."
    elif worst["bits"] <= limit:
        result, detail = "not_enough_evidence", "One colour on the face looks like another than the issued one."
    else:
        result = "supports" if clear else "not_enough_evidence"
        detail = f"The face shows the issued colours, which a guess would match this well once in 10{str(int(bits * 0.30103)).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))} tries." if clear else "The light on the face follows the issued colours only weakly."
    signals[at] = {"name": "light_on_face", "on": "face", "result": result, "strength": {"bits": bits, "changes": light["changes"], "right": light["right"]}, "detail": detail}
