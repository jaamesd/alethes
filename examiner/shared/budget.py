"""Keeps the examiner and everything it starts inside a fixed share of the machine's memory.

One limit covers this process and all its children together. Work waits while the machine is short of
memory, whoever is using it; if the limit is passed anyway, the largest child is stopped, never anything
that this process did not start. Other jobs of ours run under the same limit with
`python shared/budget.py GB -- command ...`."""
import os
import signal
import subprocess
import sys
import threading
import time

LIMIT_GB = float(os.environ.get("ALETHES_MEMORY_GB", 40))
# percent of the machine's memory that has to be free before heavy work starts
ENOUGH_FREE = 30
stopped = []


LINUX = sys.platform.startswith("linux")


def free_percent():
    if LINUX:
        with open("/proc/meminfo") as f:
            kb = {k: int(v.split()[0]) for k, v in (line.split(":") for line in f)}
        return int(100 * kb["MemAvailable"] / kb["MemTotal"])
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, timeout=5).stdout)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return 100


def wait_for_room(patience_s=1800):
    """Returns once there is room; False when there was none in all that time."""
    until = time.time() + patience_s
    while free_percent() < ENOUGH_FREE:
        if time.time() > until:
            return False
        time.sleep(3)
    return True


def children(root):
    kids = {}
    for line in subprocess.run(["ps", "-Ao", "pid,ppid"], capture_output=True, text=True, timeout=10).stdout.splitlines()[1:]:
        pid, parent = map(int, line.split())
        kids.setdefault(parent, []).append(pid)
    out = list(kids.get(root, []))
    for pid in out:
        out += kids.get(pid, [])
    return out


def footprint_gb(pid):
    """What the system charges to a process: on a Mac with memory held on the GPU, which ps leaves out; on Linux with its share of what it shares."""
    if LINUX:
        try:
            with open(f"/proc/{pid}/smaps_rollup") as f:
                return sum(int(line.split()[1]) for line in f if line.startswith(("Pss:", "SwapPss:"))) / 2 ** 20
        except (OSError, ValueError):  # gone, or not ours
            return 0.0
    try:
        text = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0.0
    for line in text.splitlines():
        if "phys_footprint:" in line:
            return int("".join(c for c in line.split(":")[1] if c.isdigit()) or 0) / 2 ** 30
    return 0.0


def look(root, limit=LIMIT_GB):
    """Total in GB; stops the largest child when it is over the limit."""
    sizes = {pid: footprint_gb(pid) for pid in children(root)}
    total = footprint_gb(root) + sum(sizes.values())
    if total > limit and sizes:
        worst = max(sizes, key=sizes.get)
        try:
            os.kill(worst, signal.SIGKILL)
            stopped.append((worst, round(sizes[worst], 1), round(total, 1)))
            print(f"memory: {total:.1f} GB is over the limit of {limit:.0f}, stopped {worst} ({sizes[worst]:.1f} GB)", file=sys.stderr, flush=True)
        except ProcessLookupError:
            pass
    return total


def guard(limit=LIMIT_GB, every_s=1.0):
    def run():
        while True:
            try:
                look(os.getpid(), limit)
            except Exception as e:  # a missed look must not end the watch
                print("memory guard:", e, file=sys.stderr, flush=True)
            time.sleep(every_s)
    threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":
    cut = sys.argv.index("--")
    limit = float(sys.argv[1]) if cut > 1 else LIMIT_GB
    if not wait_for_room():
        sys.exit("no room in memory")
    p, peak = subprocess.Popen(sys.argv[cut + 1:]), 0.0
    while p.poll() is None:
        peak = max(peak, look(os.getpid(), limit))
        time.sleep(0.5)
    print(f"memory: peak {peak:.1f} GB of {limit:.0f}", file=sys.stderr)
    sys.exit(p.returncode if p.returncode >= 0 else 1)
