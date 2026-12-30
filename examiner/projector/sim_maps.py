"""Maps for `AlethesProjector --simulate`: for every pixel of either camera where on the projector's picture its light comes from, and how much.

sim_maps.py FOLDER [KIND [WIDTH HEIGHT [FRAMES]]]
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

out, kind = sys.argv[1], (sys.argv[2:] or ["person"])[0]
W, H = (int(a) for a in (sys.argv[3:5] or (960, 540)))
n = int((sys.argv[5:] or [40])[0])
os.makedirs(out, exist_ok=True)
G, scene, period, gain = sim.rig(W, H), sim.Scene(kind), 1 / 15, 1.15
for side in ("left", "right"):
    eye = sim.Eye(G, side)
    with open(f"{out}/{side}.bin", "wb") as f:
        for i in range(n):
            e = eye.look(scene, i * period)
            uv = e["uv"].clamp(-1, 60000)
            a = sim.torch.cat([uv, e["paint"] * e["lit"][..., None] * gain, e["paint"] * 0.06 * e["ambient"][..., None] * gain + e["own"] * gain], -1)
            f.write(a.cpu().numpy().astype("<f2").tobytes())
json.dump(dict(width=W, height=H, frames=n, period=period, exposure=0.008, lag=0.063, readout=0.014, kind=kind), open(out + "/maps.json", "w"))
json.dump(G, open(out + "/rig.json", "w"))
