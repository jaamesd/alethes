"""A job that stands still is started again, one that works is left alone"""
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import projected

with tempfile.TemporaryDirectory() as d, open(d + "/log", "w+") as log:
    run = lambda code, **k: projected.watched([sys.executable, "-c", code], log, **k)
    assert run("raise SystemExit(3)") == 3
    busy = "import time\nt = time.time()\nwhile time.time() - t < 6: sum(range(10**5))"
    assert run(busy, still=3) == 0
    t = time.time()
    once = f"import os, time\nif not os.path.exists({d + '/been'!r}):\n    open({d + '/been'!r}, 'w')\n    time.sleep(100)"
    assert run(once, still=3) == 0 and time.time() - t < 20
    assert run("import time; time.sleep(100)", still=2) == -9
    kill = f"import os, signal\nif not os.path.exists({d + '/shot'!r}):\n    open({d + '/shot'!r}, 'w')\n    os.kill(os.getpid(), signal.SIGKILL)"
    assert run(kill) == 0
    # work done by a child counts, and a child goes with its parent
    assert run(f"import subprocess, sys; subprocess.run([sys.executable, '-c', {busy!r}])", still=3) == 0
    mark = d.replace("/", "_")
    assert run(f"import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(100)', {mark!r}])", still=2, tries=1) == -9
    time.sleep(0.5)
    assert mark not in subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout
    log.seek(0)
    assert log.read().count("started again") == 3
print("WATCHED OK")
