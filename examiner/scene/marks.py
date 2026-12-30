"""Face marks in both cameras, and rotation and gravity from the motion sensor.

.venv-vitals: marks.py BUNDLE FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, glob, json, numpy as np, cv2
from checks.head import check as h
from checks.solid import solid

d, w = sys.argv[1:3]
z = np.load(w + "/times.npz")
cap = json.load(open(d + "/capture.json"))
n = len(z["t"])
out = {}
_, kw = solid.load_bundle(d)
imu = kw["imu"]
G = solid.Gyro(imu)
off = 0.0
for c, name, axes, t in (("f", "front", solid.FRONT, z["t"]), ("b", "back", solid.BACK, z["tb"])):
    if not len(t):
        continue
    fs = [f"{w}/images/{c}{i:04d}.jpg" for i in range(n)]
    H, W = cv2.imread(fs[0]).shape[:2]
    k = h.lens(cap, name, W, H)
    F = solid.FaceFinder()
    M = np.full((n, 468, 2), np.nan)
    down = np.array([np.interp(t, imu[:, 0], imu[:, 7 + j]) for j in range(3)]).T @ axes
    upright = 0
    for i, f in enumerate(fs):
        im = cv2.imread(f)
        for pad in (0, 240, 480):
            m = F(cv2.resize(cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE), None, fx=1.4, fy=1.4))
            if m is not None:
                M[i] = m[:468] / 1.4 - pad
                break
        lean = np.degrees(np.arctan2(down[i, 0], down[i, 1]))
        if np.isfinite(M[i, 0, 0]) or np.hypot(*down[i, :2]) < 0.3 * np.linalg.norm(down[i]):
            continue
        for more in (0, -25, 25) if abs(lean) > 20 else (-30, 30):  # the finder knows upright faces only, and the phone knows which way is down
            side = int(np.hypot(W, H) * 1.25)
            A = cv2.getRotationMatrix2D((W / 2, H / 2), -(lean + more), 1.0)
            A[:, 2] += side / 2 - np.array([W / 2, H / 2])
            m = F(cv2.warpAffine(im, A, (side, side), borderMode=cv2.BORDER_REPLICATE))
            if m is not None:
                M[i] = (m[:468] - A[:, 2]) @ np.linalg.inv(A[:, :2]).T
                upright += 1
                break
    g = solid.Gyro(imu, axes)
    R = g.at(t)
    q = np.array([np.interp(t, imu[:, 0], imu[:, 7 + j]) for j in range(3)]).T
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    out.update({c + "_k": k, c + "_marks": M, c + "_gyro": R, c + "_down": q @ axes, c + "_size": np.array([W, H])})
    s = np.ptp(M[:, :, 1], axis=1) / H
    print(name, "faces", np.isfinite(s).sum(), "of them found once upright", upright, "big", (s > 0.22).sum(), "at s", np.round(t[s > 0.22][[0, -1]], 1) if (s > 0.22).any() else "")
    dw = np.einsum("nij,nj->ni", R, q @ axes)
    print(
        " gravity steady in the gyro frame within deg",
        np.round(np.degrees(np.arccos(np.clip(dw @ (dw.mean(0) / np.linalg.norm(dw.mean(0))), -1, 1))).max(), 2),
        "imu covers",
        imu[0, 0].round(2),
        imu[-1, 0].round(2),
    )
np.savez(w + "/marks.npz", imu=imu, imu_R=solid.Gyro(imu, np.eye(3)).r, **out)
