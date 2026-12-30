"""The detectors' figures on made-up scores and pictures: no footage and no weights needed. Run in .venv."""
import json
import os
import re
import tempfile

import cv2
import numpy as np

from checks.detector import check as d
from shared import score
import server

checks = {}
cal = json.load(open(d.CALIBRATION))
names = cal["combined"]["detectors"]
prob = lambda z: float(1 / (1 + np.exp(-z)))
big, sharp = cal["needs"]["face_px"] + 100, cal["needs"]["sharpness"] + 1
flat = lambda z, n=6: {k: [prob(z)] * n for k in names}

# the calibration belongs to these detectors and holds together
checks["every calibrated detector exists"] = set(names) == set(cal["detectors"]) and set(names) <= set(d._CANDIDATES) and d.list_detectors() == names
checks["genuine scores are sorted"] = all(np.all(np.diff(c["genuine"]) >= 0) for c in [*cal["detectors"].values(), cal["combined"]])
checks["a limit leaves about one genuine clip in fifty"] = all(0.94 <= np.searchsorted(c["genuine"], c["limit"]) / len(c["genuine"]) <= 1 for c in [*cal["detectors"].values(), cal["combined"]])
checks["no detector counts against doubt"] = all(w >= 0 for w in cal["combined"]["weights"][1:]) and all(c["scale"][0] > 0 for c in cal["detectors"].values())
told = cal["combined"]["held_out"]
checks["it was judged on sources it had not seen"] = told["alarms"][1] >= 80 and told["caught"][1] >= 80 and told["app_alarms"][1] >= 30
checks["what it says of itself fits the counts"] = told["caught"][0] < told["caught"][1] / 2 and told["app_caught"][0] < told["app_caught"][1] / 2 and "more than half" in d.WORTH

low, high = d.calibrated(flat(-7), cal, big, sharp), d.calibrated(flat(7), cal, big, sharp)
checks["low scores stay in range"] = not low[1]["above_limit"] and low[1]["fake_prob"] < low[1]["limit"] and "range" in low[1]["says"]
checks["high scores are unusual"] = high[1]["above_limit"] and high[1]["fake_prob"] > high[1]["limit"] and "unusual" in high[1]["says"]
checks["no wording claims proof"] = not re.search(r"\b(is|are) (a )?(fake|deepfake|genuine|real)\b", high[1]["says"] + low[1]["says"]) and "never proof" in high[1]["worth"]
checks["a small face is not judged"] = (lambda c: not c["judged"] and not c["above_limit"] and "too small" in c["says"])(d.calibrated(flat(7), cal, 60, sharp)[1])
checks["a blurred face is not judged"] = (lambda c: not c["judged"] and not c["above_limit"] and "too blurred" in c["says"])(d.calibrated(flat(7), cal, big, 0.5)[1])
checks["one detector missing: no combined figure"] = d.calibrated({names[0]: [0.9] * 4}, cal, big, sharp)[1] is None
one = {**flat(-7), names[0]: [prob(8)] * 6}
checks["more doubt from one never lowers the figure"] = d.calibrated(one, cal, big, sharp)[1]["fake_prob"] >= low[1]["fake_prob"]
checks["what the viewer reads is there"] = all(len(e["per_frame"]) == 6 and 0 <= e["fake_prob"] <= 1 and 0 < e["limit"] < 1 for e in [*high[0].values(), high[1]])
checks["extreme and broken values stay numbers"] = all(np.isfinite(d.calibrated({k: v for k in names}, cal, big, sharp)[1]["fake_prob"]) for v in ([0.0] * 3, [1.0] * 3))

# crops
im = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)
checks["blur lowers sharpness"] = d.sharpness(im[:448, :448]) > d.sharpness(cv2.GaussianBlur(im[:448, :448], (0, 0), 4)) + 1

# a film without a face, and a detector that fails
with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) as tmp:
    film = os.path.join(tmp, "x.mp4")
    w = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(40):
        w.write(np.full((240, 320, 3), i * 3, np.uint8))
    w.release()
    r = d.score_video(film, 8)
    checks["no face: errors, no figure, no crash"] = r["combined"] is None and r["faces_found"] == 0 and all("no face" in e["error"] for e in r["detectors"].values())
    json.dumps(r)

    # stands in for real models, so that the failure of one can be tried without weights
    class Stub(d._Detector):
        input = "face"

        def __init__(self, name, broken):
            super().__init__()
            self.name, self.label, self.repo, self.revision, self.broken = name, name, "stub", "0", broken

        def _load(self, device):
            pass

        def predict(self, images, device):
            if self.broken:
                raise RuntimeError("broken")
            return [0.5] * len(images)

    row = np.r_[120, 60, 80, 100, 145, 95, 175, 95, 160, 115, 148, 135, 172, 135, 0.9].astype(np.float32)
    real, d._CANDIDATES = d._CANDIDATES, {n: Stub(n, n == names[1]) for n in names}
    seen, d._CROPPER.detect = d._CROPPER.detect, lambda im: row
    r = d.score_video(film, 8)
    d._CANDIDATES, d._CROPPER.detect = real, seen
    good = [r["detectors"][n] for n in names if n != names[1]]
    checks["one failing detector: error, others kept, no combined figure"] = "broken" in r["detectors"][names[1]]["error"] and r["combined"] is None and all(len(e["per_frame"]) == len(e["at"]) == 8 for e in good)
    json.dumps(r)
source = open(d.__file__).read()
checks["weights are never unpickled freely"] = "weights_only=False" not in source and "trust_remote_code" not in source and all("weights_only=True" in q for q in re.findall(r"torch\.load\([^\n]*", source))

# a detector alone decides nothing
signals = [{"name": n, "result": "supports", "strength": None, "detail": n} for n in ("light_on_face", "solid_face")]
content = {"status": "ok", "signals": signals}
reports = [{"verdict": server.judge(True, [], content)[0], "content": content, "structural": {"ok": True}, "reasons": [], "detectors": {"status": "ok", "combined": c}} for c in (None, low[1], high[1])]
checks["the verdict does not read them"] = "detectors" not in server.judge.__code__.co_names and "detectors" not in server.judge.__code__.co_consts and {r["verdict"] for r in reports} == {"live"}
checks["the score does not read them"] = len({json.dumps(score.score(r)) for r in reports}) == 1

for name, ok in checks.items():
    print("ok  " if ok else "FAIL", name)
raise SystemExit(not all(checks.values()))
