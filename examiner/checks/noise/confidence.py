"""Where in each picture this camera's own noise is found, where it is missing and where neither can be told: the page's Confidence view,
for the front and the back camera. Only to look at; the verdict has its own, stricter look (check.py). Numbers and limits: notes/CAMNOISE.md.

checks/noise/confidence.py RECORDING-FOLDER      after checks/noise/check.py. Runs in .venv-vitals. Writes work/confidence.json."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from checks.noise import check as cn
from checks.noise import grain
from shared import made

STEP = 0.1                  # seconds between maps
SHARE = 0.45                # of the noise due, from which it is found
WEAK, GONE = 0.6, -4.0      # it is missing only where so weak a share of it would have shown, and by so much evidence
ACROSS = 90                 # places across a map
CAMERAS = {"front": "noise", "back": "noise_back"}


def states(fine, t):
    """(found, missing) for every cell at one moment"""
    sums, face = fine.around(t)
    root = np.sqrt(np.maximum(sums[1], 1e-3))
    got, weighed, due = sums[0] / root, sums[3] / np.sqrt(np.maximum(sums[4], 1e-3)), sums[2] * fine.gain / root
    wide = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), due.shape[1] / 22)
    says = lambda z, d: fine.decided((z * d - d * d / 2).astype(np.float32))
    found = (says(weighed, due) > 3) & (wide(weighed * due) >= SHARE * wide(due * due))
    gone = (says(got, WEAK * due) < GONE) & ~found & face
    n, lab, st, _ = cv2.connectedComponentsWithStats(gone.astype(np.uint8))
    return found, np.isin(lab, [q for q in range(1, n) if st[q, 4] >= grain.LEAST])


def thinner(rows, step=STEP):
    """Neighbouring pictures added up, laid on the middle one's face: the same evidence in fewer rows"""
    out, i = [], 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and rows[j][5] == rows[i][5] and rows[j][0] < rows[i][0] + step - 1e-6 and (rows[j][4] is None) == (rows[i][4] is None):
            j += 1
        some, q = rows[i:j], rows[(i + j) // 2]
        add = [np.zeros_like(q[1]) for _ in range(5)]
        for r in some:
            A = None if q[4] is None else cv2.estimateAffinePartial2D(r[4], q[4])[0]
            inn = grain.Fine.oval(r[4], q[1].shape, 5).astype(np.float32)
            for k, x in enumerate((*r[1:4], *r[6:8])):
                add[k] += x if A is None else x * (1 - inn) + cv2.warpAffine((x * inn).astype(np.float32), A, x.shape[::-1])
        out.append((q[0], *add[:3], q[4], q[5], *add[3:], q[8]))
        i = j
    return out


def packed(m):
    """A map in hex, four places a digit, ACROSS places wide; a place counts when most of it does"""
    small = cv2.resize(m.astype(np.float32), (ACROSS, round(ACROSS * m.shape[0] / m.shape[1])), interpolation=cv2.INTER_AREA) >= 0.5
    return small.shape[0], np.packbits(small).tobytes().hex()


def look(d, camera):
    """Every map of one camera, or None where the examination could not compare its noise"""
    want = grain.wanted({"noise": ((made.told(os.path.join(d, "report.json")) or {}).get(CAMERAS[camera]))})
    path = want and grain.there(d, want)
    if not path:
        return None
    cv2.setNumThreads(2)
    source = want["made_from"]
    parts = cn.together_from(source["references"], cn.model_of(d) + "-back" * (camera == "back"), next(cn.film(path, 1))[1].shape[:2])
    if parts is None:
        return None
    k = cn.spike(cn.pattern(*parts))
    k /= k.std()
    starts, find, fine, at = cn.interruptions(path), cn.solid.FaceFinder(), grain.Fine(camera == "back"), {t: n for n, t, _ in cn.numbered(path, cn.EVERY)}
    for t, f, g, w, each in cn.weighed(path, cn.EVERY, read=bool(source.get("undone"))):
        s = min(1.0, 1280 / max(g.shape))
        m = find(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f)
        fine.add(t, g, w, k, None if m is None else m[:, :2] / s, int(np.searchsorted(starts, t, side="right")), each)
    fine.done()
    if fine.gain <= 0:
        return None
    fine.rows = thinner(fine.rows)
    n, found, missing, share = [], [], [], []
    for q in fine.rows:
        here, gone = states(fine, q[0])
        down, a = packed(here)
        found.append(a)
        missing.append(packed(gone)[1] if gone.any() else "")
        n.append(at[q[0]])
        share.append((here.mean(), gone.mean()))
    print(camera, len(n), "maps; found %.0f %%, missing %.1f %% of the picture" % tuple(100 * np.mean(share, 0)))
    return {**want, "n": n, "across": ACROSS, "down": down, "found": found, "missing": missing}


def fits(report, told):
    """Whether what a confidence.json holds (`told`) belongs to this report. Reads no film"""
    want = {c: grain.wanted({"noise": (report or {}).get(key)}) for c, key in CAMERAS.items()}
    return any(want.values()) and told is not None and all(w is None or c in told and (told[c] is None or all(told[c].get(k) == v for k, v in w.items())) for c, w in want.items())


def current(d):
    """Whether work/confidence.json fits the report; where none can be made, whether there is none"""
    report, file = made.told(os.path.join(d, "report.json")), os.path.join(d, "work", "confidence.json")
    can = [w for key in CAMERAS.values() if (w := grain.wanted({"noise": (report or {}).get(key)})) and grain.there(d, w)]
    return fits(report, made.told(file)) if can else not os.path.exists(file)


def main(d):
    file = os.path.join(d, "work", "confidence.json")
    made.drop(file)
    with ProcessPoolExecutor(2) as pool:
        told = dict(zip(CAMERAS, pool.map(look, [d] * 2, CAMERAS)))
    if not any(told.values()):
        raise SystemExit("the camera's noise was not compared in this recording")
    with open(file + ".part", "w") as f:
        json.dump(told, f, separators=(",", ":"))
    os.replace(file + ".part", file)


if __name__ == "__main__":
    main(sys.argv[1])
