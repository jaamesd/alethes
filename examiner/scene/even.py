"""Brings the pictures of the wall, and all that was marked in them, to the focal length of the others: see even() in tiewall.py.
A step of its own because parts.py reads those pictures while the solves before this run.

.venv-scene: even.py FOLDER      after tiewall.py and parts.py
"""

import tiewall

if __name__ == "__main__":
    tiewall.even()
