"""Adds the findings of checks/noise and checks/glasses to reports made before the examiner ran them; nothing else is examined again.

  .venv/bin/python backfill_signals.py [--data DIR] [--only noise|glasses] SID...      (the start of a session id is enough)

The report as it was is kept beside it as report.before-signals.json."""
import argparse
import glob
import json
import os
import shutil
import subprocess

from shared.score import score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = ("noise", "glasses")


def run(name, job):
    r = subprocess.run([os.path.join(HERE, ".venv-vitals", "bin", "python"), "-m", f"checks.{name}.check"], cwd=HERE, input=json.dumps(job), capture_output=True, text=True, timeout=600)
    return json.loads(r.stdout) if r.returncode == 0 else {"status": "error", "reason": f"exit {r.returncode}: {r.stderr[-200:]}"}


def merge(report, found):
    """The report with these findings in it, replacing what an earlier run of the same checks said"""
    names = {{"noise": "camera_noise", "glasses": "codes_in_glasses"}[key] for key in found}
    signals = [q for q in report["content"]["signals"] if q["name"] not in names]
    for key, got in found.items():
        report[key] = got
        signals += got.get("signals") or []
    report["content"]["signals"] = signals
    report["score"] = score(report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "work", "bundles"))
    ap.add_argument("--only", choices=JOBS)
    ap.add_argument("sid", nargs="+")
    a = ap.parse_args()
    for sid in a.sid:
        d, = glob.glob(os.path.join(a.data, sid + "*"))
        path = os.path.join(d, "report.json")
        with open(path) as f:
            s = json.load(f)["structural"]
        found = {k: run(k, {"dir": d, "slots": s["slots"], "segments": s.get("segments")}) for k in JOBS if a.only in (None, k)}
        # read again: the examiner may have written a newer one meanwhile
        with open(path) as f:
            report = json.load(f)
        if not os.path.exists(os.path.join(d, "report.before-signals.json")):
            shutil.copy2(path, os.path.join(d, "report.before-signals.json"))
        with open(path + ".part", "w") as f:
            json.dump(merge(report, found), f, indent=1)
        os.replace(path + ".part", path)
        print(sid[:8], report["score"], [(q["name"], q["result"]) for q in report["content"]["signals"]], {k: v.get("status") for k, v in found.items()}, flush=True)
