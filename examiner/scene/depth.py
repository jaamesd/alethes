"""Learned depth (Depth Anything 3) of every frame, some at a time.

.venv: depth.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, shutil, subprocess, glob, numpy as np

w = os.path.abspath(sys.argv[1])
F = sorted(glob.glob(w + "/images/*.jpg"))
R = -(-len(F) // 36)
out = {}
d = w + "/deep"
for r in range(R):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    P = F[r::R]
    for f in P:
        os.symlink(f, d + "/" + os.path.basename(f).replace(".jpg", ".png"))
    subprocess.run(
        [os.path.join(sys.path[0], ".venv-sfm", "bin", "python"), os.path.join(sys.path[0], "depth_job.py"), d],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=dict(os.environ, HF_HUB_OFFLINE="1"),
    )
    z = np.load(d + "/depth.npz")
    for f, a, c in zip(sorted(P), z["depth"], z["conf"]):
        out[os.path.basename(f)[:-4]] = (a.astype(np.float32), c.astype(np.float32))
shutil.rmtree(d)
k = sorted(out)
np.savez(w + "/deep.npz", names=k, depth=[out[q][0] for q in k], conf=[out[q][1] for q in k])
print(len(k), out[k[0]][0].shape)
