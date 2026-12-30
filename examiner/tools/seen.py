"""The scene as the viewer draws it, against the pictures no step learned from.

.venv: seen.py FOLDER name=SCENEFOLDER ...      serves http://127.0.0.1:8799/ ; open /?only=name for each scene (seen.sh does, without a
window): the browser draws every kept-out instant through both lenses and sends the pictures back. When all are in, prints the scores and writes seen.json and seen.jpg to each SCENEFOLDER.

Nothing is fitted to a kept-out picture but one gain per colour: neither a place nor a pose.
"""

import http.server
import json
import os
import re
import sys
import threading

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scene.split import kept_out

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("SEEN_PORT", 8799))
PAGE = """<!doctype html><meta charset="utf-8"><title>drawing</title><script type="importmap">{"imports":{"scene":"/viewer/scene.js"}}</script>
<style>body{margin:0;background:#000}canvas{width:360px;height:640px;display:block}</style><canvas id="c"></canvas><script type="module">
import { openScene } from "scene";
const list = await (await fetch("/list")).json(), pause = (ms) => new Promise((r) => setTimeout(r, ms)), frame = () => new Promise((r) => requestAnimationFrame(r));
const only = new URLSearchParams(location.search).get("only");
for (const name of list.names.filter((n) => !only || n === only)) {
  const old = document.getElementById("c"), c = old.cloneNode(); old.replaceWith(c);
  const g = await openScene(c, "/scene/" + name), flat = document.createElement("canvas"); let mode = "";
  for (const v of list.views) {
    if (mode !== v.mode) g.from(mode = v.mode);
    // sorting is done beside the drawing: it is given time to settle
    for (let i = 0; i < 6; i++) { g.draw(v.t + i * 1e-6, v.colours, v.late, v.pattern); await frame(); await pause(35); }
    g.draw(v.t, v.colours, v.late, v.pattern); await frame();
    flat.width = c.width; flat.height = c.height; flat.getContext("2d").drawImage(c, 0, 0);
    const blob = await new Promise((r) => flat.toBlob(r, "image/png")); await fetch(`/shot/${name}/${v.name}`, { method: "POST", body: blob });
    document.title = `${name} ${v.name}`;
  }
  g.close?.();
  await fetch("/done/" + name, { method: "POST" });
}
document.title = "done";
</script>"""


def patterns(views, w, report):
    """Gives each picture what the page gives the drawing: the colours of the pattern in it, how late that shows, and when the pattern was put up, as the examiner has it for that very frame"""
    s, b, t0 = sorted(report["structural"]["slots"], key=lambda q: q["index"]), report["frame_bounds"], float(np.load(w + "/times.npz")["wall0"])
    late, at, frames = b.get("display_latency_ms", 40), np.array([q["t_ms"] for q in s], float), b["frames"]
    when, by = np.array([f["t_ms"] for f in frames], float), {q["index"]: q for q in s}
    for v in views:
        f = frames[int(np.abs(when - t0 - 1000 * v["t"]).argmin())]
        q = by.get(f["slot"])
        due = q or s[max(0, int(np.searchsorted(at, t0 + 1000 * v["t"] - late, "right")) - 1)]
        v.update(late=late / 1000, pattern=(q["t_ms"] - t0) / 1000 if q else None, colours=[[x / 255 for x in due[k]] for k in ("rgb", "rgb2" if due.get("rgb2") else "rgb")])


def load(src):
    """The kept-out pictures as the lens saw them: (name, camera, mirror, time), picture, person, use, hand"""
    V = np.load(src + "/views.npz", allow_pickle=True)
    H = np.load(src + "/hands.npz") if os.path.exists(src + "/hands.npz") else None
    out = []
    for q in np.flatnonzero(kept_out(V["i"])):
        a, c = str(V["name"][q]), str(V["cams"][V["cam"][q]])
        im, who, use = cv2.imread(f"{src}/rgb/{a}.png"), cv2.imread(f"{src}/person/{a}.png", 0) > 127, cv2.imread(f"{src}/use/{a}.png", 0) > 127
        hand = np.zeros(use.shape, np.uint8)
        if H is not None and q in H["q"]:
            k = int(np.flatnonzero(H["q"] == q)[0])
            for s in (91, 112):
                p, ok = H["kp"][k, s : s + 21], H["s"][k, s : s + 21] > 2.5
                if ok.sum() >= 12:
                    cv2.fillConvexPoly(hand, cv2.convexHull(p[ok].astype(np.int32)), 1)
        hand = cv2.dilate(hand, np.ones((25, 25), np.uint8)) > 0
        im, who, use, hand = (x[:, ::-1] if V["mirror"][q] else x for x in (im, who, use, hand))
        out.append((dict(name=a, mode={"f": "front", "b": "back"}[c], mirror=bool(V["mirror"][q]), t=float((V["t"] if c == "f" else V["tb"])[V["i"][q]])), im, who, use, hand & who))
    return out


def ssim(a, b):
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, ab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return ((2 * ma * mb + 1e-4) * (2 * ab + 9e-4) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))).mean(2)


def compare(got, im, who, use, hand):
    """Both brightened as much as the real picture needs, or a dark picture would look right when nothing is drawn.
    For each part: dB and likeness with one gain for the whole picture, and dB as drawn, with none."""
    h, w = got.shape[:2]
    small = lambda x: cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    y, r = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, got.astype(np.float32) / 255
    who, use, hand = small(who), small(use), small(hand)
    lift = min(0.6 / max(float(np.percentile(y[use], 80)), 0.02), 8) if use.any() else 1
    out, m = {}, use & (r.max(2) > 0.004)
    # how long each picture was exposed is not the viewer's to know; that one part is too dark beside another is
    gain = np.clip((y[m] * r[m]).sum(0) / np.maximum((r[m] ** 2).sum(0), 1e-6), 0.004, 8) if m.sum() > 1000 else np.ones(3, np.float32)
    a, b, c = (np.clip(x * lift, 0, 1) for x in (y, r * gain, r))
    db = lambda x, m: -10 * np.log10(max(float(((a - x)[m] ** 2).mean()), 1e-6))
    for part, m in (("person", use & who), ("room", use & ~who), ("hand", use & hand)):
        if m.sum() < (250 if part == "hand" else 1000):
            continue
        out[part] = db(b, m), float(ssim(a, b)[m].mean()), db(c, m)
    return out, np.hstack([a, b])


if __name__ == "__main__":
    w = os.path.abspath(sys.argv[1])
    scenes = dict(x.split("=", 1) for x in sys.argv[2:])
    views, shots, left, done = load(w + "/views"), {}, set(scenes), threading.Event()
    report = os.environ.get("SEEN_REPORT") or next((p for p in (os.path.join(w, *[".."] * k, "report.json") for k in range(5)) if os.path.exists(p)), None)
    if report:
        with open(report) as f:
            patterns([v[0] for v in views], w, json.load(f))
    print("patterns as read" if report else "no report: patterns by the schedule", flush=True)

    class Serve(http.server.BaseHTTPRequestHandler):
        def give(self, data, kind="application/octet-stream", code=200):
            self.send_response(code)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.give(PAGE.encode(), "text/html")
            if path == "/list":
                return self.give(json.dumps(dict(names=list(scenes), views=sorted((v[0] for v in views), key=lambda v: (v["mode"], v["t"])))).encode(), "application/json")
            at = re.fullmatch(r"/scene/([\w.-]+)/(scene\.json|scene\.bin|wall\.jpg|wallmask\.png|graph\.json)", path)
            f = os.path.join(scenes[at[1]], at[2]) if at and at[1] in scenes else os.path.join(HERE, "viewer", os.path.basename(path)) if re.fullmatch(r"/viewer/[\w-]+\.js", path) else None
            if not f or not os.path.exists(f):
                return self.give(b"", code=404)
            with open(f, "rb") as g:
                data = g.read()
                if at and at[2] == "scene.json":  # film.py took the lens's zoom out of the pictures it is held against
                    data = json.dumps({k: v for k, v in json.loads(data).items() if k != "zoom"}).encode()
                self.give(data, "text/javascript" if f.endswith(".js") else "application/json" if f.endswith(".json") else "application/octet-stream")

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get("content-length") or 0))
            at = re.fullmatch(r"/shot/([\w.-]+)/(\w+)", self.path)
            if at:
                shots[at[1], at[2]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            self.give(b"")
            if self.path.startswith("/done/"):
                left.discard(self.path[6:])
                left or done.set()

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Serve)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(len(views), "pictures kept out, waiting for a browser", flush=True)
    done.wait(float(os.environ.get("SEEN_WAIT", 900)))
    for name, d in scenes.items():
        rows, sheet = {}, []
        for v, *truth in views:
            if (name, v["name"]) in shots:
                got, both = compare(shots[name, v["name"]], *truth)
                kind = f"{v['mode']} {'mirror' if v['mirror'] else 'direct'}"
                sheet.append((kind, v["t"], cv2.resize((both * 255).astype(np.uint8), (360, 320), interpolation=cv2.INTER_AREA)))
                for part, x in got.items():
                    rows.setdefault(f"{part} {kind}", []).append(x)
        res = {k: [round(float(a), 3) for a in np.mean(v, 0)] + [round(float(np.min(v, 0)[0]), 2), len(v)] for k, v in sorted(rows.items())}
        with open(os.path.join(d, "seen.json"), "w") as f:
            json.dump(res, f)
        print(name, " | ".join(f"{k} {v[0]:.2f} {v[1]:.3f}, as drawn {v[2]:.2f}, worst {v[3]:.1f} ({v[4]})" for k, v in res.items()), flush=True)
        if sheet:
            sheet.sort(key=lambda s: s[:2])
            k = 6
            tiles = [s[2] for s in sheet] + [np.zeros_like(sheet[0][2])] * (-len(sheet) % k)
            cv2.imwrite(os.path.join(d, "seen.jpg"), np.vstack([np.hstack(tiles[i : i + k]) for i in range(0, len(tiles), k)]))
