"""The marks of the face that dress.py drew.

.venv-vitals: facemarks.py FOLDER      Writes views/face_marks.npy, 468 places in views/face.png; nothing where no face is found.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from checks.solid import solid

src = os.path.join(os.path.abspath(sys.argv[1]), "views")
if os.path.exists(src + "/face_marks.npy"):
    os.remove(src + "/face_marks.npy")
m = solid.FaceFinder()(cv2.imread(src + "/face.png"))
if m is None:
    print("no face found")
else:
    np.save(src + "/face_marks.npy", m[:468])
