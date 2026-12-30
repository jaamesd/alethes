"""Summarises `alethes verify --json` read from stdin: the result, failed checks and gaps."""
import json
import sys

r = json.load(sys.stdin)
failed = [f"{c['name']}: {c['detail'][:200]}" for c in r["checks"] if not c["ok"]]
print("VERIFIED" if r["ok"] else "REJECTED " + "; ".join(failed), "| gaps", r["gaps"])
