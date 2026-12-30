"""The learned person's face as a picture, for facemarks.py to find its marks in.

.venv-scene: drawface.py FOLDER      after person.py. Writes views/face.png and how far off each pixel of it is.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import cv2
import numpy as np
from dress import FACE, draw, face_camera, read

src = os.path.join(os.path.abspath(sys.argv[1]), "views")
P, _, bones, _ = read(src)
im, z = draw(*(P[k] for k in "xqsac"), *face_camera(bones), FACE, FACE)
cv2.imwrite(src + "/face.png", (im.clip(0, 1)[:, :, ::-1] * 255).astype(np.uint8))
np.save(src + "/face_z.npy", z.astype(np.float32))
