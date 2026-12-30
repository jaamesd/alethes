"""Whether the face has a head's shape in 3D, over all views of both cameras. notes/HEAD3D.md"""


def jobs(rec):
    return {"head": {"films": rec.films}}


def signals(report, lines):
    lines.append(told(report["face"], report["head"]))


def told(face, head):
    """The word of solid/ on the way the face answers this phone, and of this check on its shape over all views."""
    found = (face.get("solid") or {}).get("status") if face.get("status") == "ok" else None
    shape, cameras = head.get("status"), head.get("cameras") or {}
    if shape in ("head", "flat") and not (shape == "head" and found in ("flat", "inconsistent")):
        turn = round(max(c.get("degrees", 0) for c in cameras.values() if c.get("status") == shape))
        detail = f"The face has a head's shape in 3D, seen from {turn}\u00b0 around, so it is not a photo." if shape == "head" else f"The face stays flat, seen from {turn}\u00b0 around."
        # a played-back video of a turning head has that shape too; only solid/ has a reason to exclude one
        return {"name": "solid_face", "result": "supports" if shape == "head" else "contradicts", "strength": None, "detail": detail,
                "photo_only": shape == "head" and found != "solid"}
    result = {"solid": "supports", "flat": "contradicts", "inconsistent": "contradicts"}.get(found, "not_enough_evidence")
    detail = {
        "solid": "The face has a real head's depth as the phone moves.",
        "flat": "The face is flat, like a photo or a screen.",
        "inconsistent": "The face does not behave like a head in front of this phone.",
    }.get(found, "The face's shape in 3D is unclear." if any(c.get("views", 0) >= 10 for c in cameras.values()) else "The whole face was in view too briefly to measure its shape.")
    if result == "not_enough_evidence" and "error" in (face.get("status"), shape):
        detail = "The face's shape could not be checked."
    return {"name": "solid_face", "result": result, "strength": None, "detail": detail}
