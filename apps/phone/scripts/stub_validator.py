#!/usr/bin/env python3
"""Stand-in for the validation server, for exercising the app's upload client.

Speaks the same routes as examiner/server.py and stores what it is sent, but
validates nothing: the report only says which files arrived and their hashes.

  stub_validator.py PORT DATA_DIR [--stall NAME] [--listing] [--no-tar] [--refuse CODE]

--stall NAME   the first PUT of parts/NAME (or of bundle.tar) stops being read half way, as a proxy that hangs
--listing      also serve GET /v1/bundle/{sid}/files, which the real server does not have
--no-tar       answer 404 to PUT bundle.tar, as a server from before it existed
--refuse CODE  answer CODE to POST validate
"""
import hashlib
import json
import os
import re
import sys
import tarfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DATA = sys.argv[2]
ROUTE = re.compile(r"^/v1/bundle/([0-9a-f]{64})/(manifest\.json|capture\.json|bundle\.tar|parts/[A-Za-z0-9._-]+|validate|report|files)$")
MEMBER = re.compile(r"^(manifest\.json|capture\.json|parts/[A-Za-z0-9._-]+)$")
NO_TAR = "--no-tar" in sys.argv
REFUSE = int(sys.argv[sys.argv.index("--refuse") + 1]) if "--refuse" in sys.argv else None
STALL = sys.argv[sys.argv.index("--stall") + 1] if "--stall" in sys.argv else None
LISTING = "--listing" in sys.argv
polls = {}
stalled = set()
puts = {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def route(self):
        m = ROUTE.match(self.path)
        if not m:
            self.reply(404, {"detail": "no such route"})
            return None
        return m.group(1), m.group(2)

    def do_PUT(self):
        r = self.route()
        if not r or r[1] in ("validate", "report", "files"):
            return
        path = os.path.join(DATA, r[0], r[1])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        size = int(self.headers.get("Content-Length", "0"))
        puts[r[1]] = puts.get(r[1], 0) + 1
        if r[1] == "bundle.tar" and NO_TAR:
            return self.reply(404, {"detail": "Not Found"})
        if STALL and r[1] in ("parts/" + STALL, STALL) and r[1] not in stalled:
            stalled.add(r[1])
            # a tar is big enough for the rest of it to sit in socket buffers unless most is left unread
            self.rfile.read(size // (16 if r[1] == "bundle.tar" else 2))
            time.sleep(60)
            return
        if r[1] == "bundle.tar":
            left = size
            with open(path + ".part", "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        return
                    f.write(chunk)
                    left -= len(chunk)
            n = 0
            with tarfile.open(path + ".part") as t:
                for member in t:
                    if not member.isfile() or not MEMBER.match(member.name):
                        os.remove(path + ".part")
                        return self.reply(400, {"detail": "unexpected member " + member.name})
                    out = os.path.join(DATA, r[0], member.name)
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with open(out + ".part", "wb") as f:
                        f.write(t.extractfile(member).read())
                    os.replace(out + ".part", out)
                    n += 1
            os.remove(path + ".part")
            return self.reply(200, {"files": n})
        body = self.rfile.read(size)
        # like the real server: a partial file never appears under its final name
        with open(path + ".part", "wb") as f:
            f.write(body)
        os.replace(path + ".part", path)
        self.reply(200, {"stored": os.path.basename(path), "bytes": len(body)})

    def do_POST(self):
        r = self.route()
        if not r or r[1] != "validate":
            return
        if REFUSE:
            return self.reply(REFUSE, {"detail": "refused by the stub"})
        if not os.path.exists(os.path.join(DATA, r[0], "manifest.json")):
            return self.reply(404, {"detail": "upload manifest.json first"})
        polls[r[0]] = 0
        self.reply(200, {"status": "queued", "report": None})

    def do_GET(self):
        r = self.route()
        if r and r[1] == "files":
            if not LISTING:
                return self.reply(404, {"detail": "Not Found"})
            root = os.path.join(DATA, r[0])
            return self.reply(200, {"files": {os.path.relpath(os.path.join(d, n), root): os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(root) for n in names if not n.endswith(".part")}})
        if not r or r[1] != "report":
            return
        polls[r[0]] = polls.get(r[0], 0) + 1
        if polls[r[0]] < 2:
            return self.reply(200, {"status": "running", "report": None})
        root = os.path.join(DATA, r[0])
        files = {}
        for d, _, names in os.walk(root):
            for n in sorted(names):
                p = os.path.join(d, n)
                files[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        manifest = json.load(open(os.path.join(root, "manifest.json")))
        self.reply(200, {"status": "done", "report": {
            "verdict": "stub", "ok": True, "session": r[0], "commits": len(manifest["commits"]) if "commits" in manifest else sum(1 for b in manifest.get("blocks", []) if isinstance(b, dict)),
            "files": files, "puts": dict(puts), "stages": [{"name": "received", "ok": True, "count": len(files)}], "score": 0.5, "note": None,
        }})

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
