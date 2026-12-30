"""Another detector drops in, its maps land where they belong, and neither the verdict nor the score reads them."""
import json
import os
import tempfile

import cv2
import numpy as np

from checks.detector import tamper


class Bright:
    name, licence = "bright", "none"

    def map(self, picture):
        return (cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)[::4, ::4] > 128).astype(np.float32)


with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) as d:
    film = cv2.VideoWriter(d + "/v.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (360, 640))
    for i in range(61):
        x = np.zeros((640, 360, 3), np.uint8)
        x[40:200, 20:160] = 255 if i >= 30 else 0
        film.write(x)
    film.release()
    told = tamper.run(d + "/v.mp4", d, Bright())
    assert told == json.load(open(d + "/tamper.json")) and told["counted"] is False
    assert told["t"][:5] == [0.0, 0.2667, 0.5, 0.7667, 1.0] and len(os.listdir(d + "/tamper")) == len(told["t"]) == 9, told
    before, after = cv2.imread(d + "/tamper/3.png", 0), cv2.imread(d + "/tamper/4.png", 0)
    assert before.shape == (480, 270) and before.max() == 0 and after[90, 65] > 250 and after[300, 200] == 0
    tamper.run(d + "/v.mp4", d, Bright())
    assert sorted(os.listdir(d)) == ["tamper", "tamper.json", "v.mp4"]

here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for f in ("shared/score.py", "shared/picture.py", "checks/detector/check.py", "signals.py"):
    assert "tamper" not in open(os.path.join(here, f)).read(), f
print("TAMPER OK")
