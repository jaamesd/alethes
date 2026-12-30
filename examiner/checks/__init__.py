"""The checks of a phone's recording. Each is a folder in here:

  about.py    read by the server, so it imports nothing heavy: jobs(rec), signals(report, lines), and ENV
  check.py    the check, a program of its own: a job as JSON on stdin, its result as JSON on stdout
  test_*.py   tests that need no recordings

A new check is a folder, and its name in ORDER. README.md says what about.py holds."""
import importlib
import json
import os
import subprocess

from shared import ROOT

# whose lines come first: light and led replace a simpler finding on the whole picture, head has the last word on solid's
ORDER = ("light", "led", "noise", "glasses", "actions", "surroundings", "solid", "head", "skin")
PATIENCE_S = 900


def about(name):
    return importlib.import_module(f"checks.{name}.about")


def start_job(d, name, job, key=None):
    """Starts a check on the recording in `d`, in its own environment; None if that is not installed"""
    python = os.path.join(ROOT, getattr(about(name), "ENV", ".venv-vitals"), "bin", "python")
    if not os.path.exists(python):
        return None
    path = os.pathsep.join(q for q in (ROOT, os.environ.get("PYTHONPATH")) if q)
    with open(os.path.join(d, "work", f"{key or name}.log"), "w") as err:  # a full pipe would stall it while the others run
        p = subprocess.Popen([python, "-m", f"checks.{name}.check"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=os.environ | {"PYTHONPATH": path})
    p.stdin.write(json.dumps({"dir": d, **job}))
    p.stdin.close()
    p.stdin = None
    return p


def finish_job(p, patience=PATIENCE_S):
    if p is None:
        return {"status": "error", "reason": "its environment is not installed"}
    try:
        out, _ = p.communicate(timeout=patience)
        return json.loads(out) if p.returncode == 0 else {"status": "error", "reason": f"exit {p.returncode}, see its log"}
    except (subprocess.TimeoutExpired, ValueError) as e:
        p.kill()
        return {"status": "error", "reason": str(e)[:300]}


def start(d, rec):
    """Every check that `rec` has something for, by its place in the report"""
    return {key: start_job(d, name, job, key) for name in ORDER for key, job in about(name).jobs(rec).items()}


def finish(running, report, lines):
    """Puts the results into the report, and what they say into `lines`"""
    report.update({key: finish_job(p) for key, p in running.items()})
    for name in ORDER:
        about(name).signals(report, lines)
