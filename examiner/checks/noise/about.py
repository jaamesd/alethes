"""Whether the camera's own noise, known from the phone's other recordings, is on the face too. notes/CAMNOISE.md"""


def jobs(rec):
    return {"noise": {"film": rec.front}, **({"noise_back": {"camera": "back", "film": rec.back}} if rec.back else {})}


def signals(report, lines):
    lines += [q for key in ("noise", "noise_back") for q in (report.get(key) or {}).get("signals") or []]
