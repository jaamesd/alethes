"""Where things stand in the mirror: the phone, the head and the glass, in pixels of the picture as it was taken."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial.transform import Slerp

BODY = (0.0358, 0.0738, 0.0078)  # half width, half height and thickness of the phone, metres
# crown, temples, ears, forehead and cheeks, in face widths about the middle of the face
HEAD_AT = np.array([(0, -0.72, 0.25), (-0.42, -0.5, 0.2), (0.42, -0.5, 0.2), (-0.52, 0.0, 0.5), (0.52, 0.0, 0.5), (0, -0.4, -0.15), (-0.3, 0.1, -0.1), (0.3, 0.1, -0.1)])


class Mirror:
    def __init__(s, w):
        s.P = P = np.load(w + "/poses.npz")
        Z = np.load(w + "/marks.npz")
        s.cams = [str(c) for c in P["cams"]]
        s.n = P["C"].shape[1]
        s.m, s.d = P["mirror"][:3], float(P["mirror"][3])
        s.K = [Z[c + "_k"] for c in s.cams]
        s.size = [Z[c + "_size"].astype(int) for c in s.cams]
        s.screen = P["screen"]
        H = np.load(w + "/headpose.npz")
        s.face = float(H["width"])
        t = np.load(w + "/times.npz")["t"]
        s.at = np.array([np.interp(t, t[H["I"]], H["C"][:, q]) for q in range(3)]).T
        s.turn = Slerp(t[H["I"]], Ro.from_matrix(H["R"]))(np.clip(t, t[H["I"][0]], t[H["I"][-1]])).as_matrix()
        s.known = np.abs(t[:, None] - t[H["I"]][None]).min(1) < 0.3  # the head was filmed directly about then

    def flip(s, X):
        return X - 2 * ((X @ s.m) - s.d)[:, None] * s.m

    def see(s, j, i, X, glass=True):
        """Pixels and distances of room points, as reflections unless told otherwise."""
        y = ((s.flip(X) if glass else X) - s.P["C"][j, i]) @ s.P["R"][j, i]
        z = np.where(y[:, 2] < 0.02, np.nan, y[:, 2])
        a, b = y[:, 0] / z, y[:, 1] / z
        q = s.P["focal"][j] * (1 + s.P["k1"][j] * np.minimum(a * a + b * b, 2.0))
        return np.stack([a * q * s.K[j][0, 0] + s.K[j][0, 2], b * q * s.K[j][1, 1] + s.K[j][1, 2]], 1), y[:, 2]

    def phone(s, i, x):
        """Room points from metres about the middle of the screen: right and down as the front camera sees, and out of the glass."""
        return s.P["C"][0, i] + (np.atleast_2d(x) + s.screen) @ s.P["R"][0, i].T

    def body(s, i, grow=0.0):
        a, b, c = BODY
        return s.phone(i, [(x * (a + grow), y * (b + grow), z) for x in (-1, 1) for y in (-1, 1) for z in (0.0, -c)])

    def head(s, i, x):
        """Room points from face widths about the head: right, down and back as someone facing it sees."""
        return s.at[i] + s.face * np.atleast_2d(x) @ s.turn[i].T

    def plane(s, j, i, step=4):
        """How far the mirror's plane is along the view through every step-th pixel."""
        W, H = s.size[j]
        v, u = np.mgrid[0:H:step, 0:W:step].astype(float)
        a = (u - s.K[j][0, 2]) / s.K[j][0, 0] / s.P["focal"][j]
        b = (v - s.K[j][1, 2]) / s.K[j][1, 1] / s.P["focal"][j]
        r = np.stack([a, b, np.ones_like(a)], -1) @ (s.m @ s.P["R"][j, i])
        t = (s.d - s.P["C"][j, i] @ s.m) / np.where(abs(r) < 1e-6, 1e-6, r)
        return np.where(t > 0, t, np.nan)

    def touch(s, j, i, step=4):
        """Where on the mirror's plane the view through every step-th pixel lands, in the room."""
        W, H = s.size[j]
        v, u = np.mgrid[0:H:step, 0:W:step].astype(float)
        a = (u - s.K[j][0, 2]) / s.K[j][0, 0] / s.P["focal"][j]
        b = (v - s.K[j][1, 2]) / s.K[j][1, 1] / s.P["focal"][j]
        return s.P["C"][j, i] + np.stack([a, b, np.ones_like(a)], -1) @ s.P["R"][j, i].T * s.plane(j, i, step)[..., None]

    def fill(s, j, uv):
        m = np.zeros((s.size[j][1], s.size[j][0]), np.uint8)
        if np.isfinite(uv).all():
            cv2.fillConvexPoly(m, cv2.convexHull(uv.clip(-4000, 5000).astype(np.int32)), 255)
        return m
