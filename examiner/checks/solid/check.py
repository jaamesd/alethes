"""Runs checks/solid/solid.py for the examiner, in the environment that has its landmark model.

stdin: {"dir", "slots", "segments", "stretches", "emitters", "films"}; stdout: one JSON object. See SOLID.md.
"segments", from the verifier, is needed for a revision-2 recording: it says which sensor parts were signed.
"films": {"front": path or null}; without the key the front camera's film is work/video.mp4."""
import json
import os
import sys

from checks.solid import solid

MIN_STRETCH_S = 3.0


def main(job):
    path = job["films"].get("front") if "films" in job else os.path.join(job["dir"], "work", "video.mp4")
    # one unbroken stretch: a recording that mixes views gives false alarms when judged whole
    view = solid.longest_view(job["stretches"], "direct", path) if path else None
    if view is None or view[1] - view[0] < MIN_STRETCH_S:
        return {"status": "not_seen"}
    path, kw = solid.load_bundle(job["dir"], report=job, path=path)
    kw["ranges"] = [view]
    out = solid.analyze(path, situation="direct", **kw)
    return {"status": "ok", "range_s": [round(v, 2) for v in view], **out}


if __name__ == "__main__":
    json.dump(main(json.load(sys.stdin)), sys.stdout, default=float)
