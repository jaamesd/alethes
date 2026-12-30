"""Whether the skin moves softly over the skull, as only a living face's does."""
ENV = ".venv-soft"


def jobs(rec):
    return {"soft": {"films": rec.films}}


def signals(report, lines):
    # a face that holds still is not a check that failed, so it counts only when it says something
    lines += [q for q in report["soft"].get("signals") or [] if q["result"] == "supports"]
