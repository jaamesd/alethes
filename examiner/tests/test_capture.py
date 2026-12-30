"""What the phone told of its cameras: a recording that came without capture.json gets the signed copy back, and only that."""
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server

told = json.dumps({"device_model": "a phone"}).encode()


def recording(d, content, id_=None, name="i-9.bin", also=None):
    os.makedirs(os.path.join(d, "parts"))
    with open(os.path.join(d, "parts", "i-9.bin"), "wb") as f:
        f.write(content)
    if also is not None:
        with open(os.path.join(d, "capture.json"), "wb") as f:
            f.write(also)
    server.restore_capture(d, {"files": {id_ or hashlib.sha256(content).hexdigest(): name}})
    path = os.path.join(d, "capture.json")
    return open(path, "rb").read() if os.path.exists(path) else None


for what, args, want in (
    ("the signed copy is put back", (b"CAP1" + told,), told),
    ("a part that is not the signed one is not", (b"CAP1" + told, "0" * 64), None),
    ("nor one that holds something else", (b"SND1" + told,), None),
    ("nor one outside the recording's parts", (b"CAP1" + told, None, "../parts/i-9.bin"), None),
    ("one that came along is left for the verifier to compare", (b"CAP1" + told, None, "i-9.bin", b"{}"), b"{}"),
):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as d:
        assert recording(d, *args) == want, what
        print("ok  ", what)
print("CAPTURE OK")
