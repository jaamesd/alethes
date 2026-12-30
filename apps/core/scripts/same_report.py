"""Exits 0 when two verifier reports in JSON are equal, listing the keys that differ otherwise."""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
print("identical reports" if not diff else f"reports differ in {diff}", "| ok:", a["ok"], b["ok"], "| failed:", [c["name"] for c in a["checks"] if not c["ok"]])
sys.exit(bool(diff))
