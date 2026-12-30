"""The memory limit stops a child that grows past it, leaves a modest one alone, and never touches a stranger."""
import subprocess
import sys
import time

from shared import budget

GROW = "import time\nb=[]\nfor _ in range({n}): b.append(bytearray(b'x'*(200<<20))); time.sleep(0.15)\ntime.sleep(1)"
run = lambda limit, n: subprocess.run([sys.executable, "-m", "shared.budget", str(limit), "--", sys.executable, "-c", GROW.format(n=n)], capture_output=True, text=True, timeout=60)
stranger = subprocess.Popen([sys.executable, "-c", GROW.format(n=12) + "\ntime.sleep(20)"], start_new_session=True)
small, big = run(3, 4), run(1, 20)
time.sleep(0.5)
checks = {
    "a job under the limit finishes": small.returncode == 0 and "stopped" not in small.stderr,
    "its peak is reported": "peak" in small.stderr,
    "a job over the limit is stopped": big.returncode != 0 and "over the limit" in big.stderr,
    "a process that is not ours is left alone": stranger.poll() is None,
    "free memory is read": 0 < budget.free_percent() <= 100,
}
stranger.kill()
for name, ok in checks.items():
    print("ok  " if ok else "FAIL", name)
print(big.stderr.strip()[:160])
raise SystemExit(not all(checks.values()))
