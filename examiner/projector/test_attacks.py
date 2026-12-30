"""Every simulated scene and every way of tampering, examined with the calibration the measuring pictures gave: test_attacks.py WORK_FOLDER"""

import copy
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import examine
import projected
import sim

W = sys.argv[1]
G0 = json.load(open(W + "/measure/rig.json"))


def scaled(G, w):
    G = copy.deepcopy(G)
    for c in examine.SIDES:
        k = w / G[c]["size"][0]
        G[c]["K"] = [[G[c]["K"][0][0] * k, 0, (G[c]["K"][0][2] + 0.5) * k - 0.5], [0, G[c]["K"][1][1] * k, (G[c]["K"][1][2] + 0.5) * k - 0.5], [0, 0, 1]]
        G[c]["size"] = [w, round(G[c]["size"][1] * k)]
    return G


def smooth_face(frames, at):
    out = []
    for im in frames:
        h, w = im.shape[:2]
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (int(w * at), int(h * 0.43)), (int(w * 0.065), int(h * 0.18)), 0, 0, 360, 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), 4)[..., None]
        out.append((im * (1 - m) + cv2.GaussianBlur(im, (0, 0), 9) * m).astype(np.uint8))
    return out


def bundle(kind):
    b = f"{W}/rec_{kind}"
    S = json.load(open(b + "/verify.json"))["slots"]
    fr, ti, zero = examine.load(b, S)
    return fr, ti, [((s["t_ms"] - zero) / 1000, bytes.fromhex(s["seed"])) for s in S]


def faces(ti, w, frames):
    """Where the simulated head is: a drawing of a face is no face to a detector"""
    G, scene, out = sim.rig(w, w * 9 // 16), sim.Scene(), {}
    for c in examine.SIDES:
        g, boxes = G[c], []
        for t in ti[c]:
            k = int(max(t, 0) * 15) % (2 * frames - 2)
            at, _ = scene.pose(min(k, 2 * frames - 2 - k) / 15)
            p = cv2.projectPoints(np.stack([at, at + [0.0685, 0, 0], at + [0, 0.0905, 0]]), cv2.Rodrigues(np.array(g["R"]))[0], np.array(g["t"]), np.array(g["K"]), np.array(g["dist"], float))[0][:, 0]
            boxes.append((*p[0], np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[0])))
        out[c] = (np.asarray(ti[c]), np.array(boxes))
    return out


bad, length = 0, 20
def turned(G, deg, mm):
    G = copy.deepcopy(G)
    R = cv2.Rodrigues(np.radians(np.array(deg, float)))[0]
    G["right"]["t"] = (R @ np.array(G["right"]["t"]) + np.array(mm) / 1000).tolist()
    G["right"]["R"] = (R @ np.array(G["right"]["R"])).tolist()
    return G


if os.environ.get("RIG_KNOCK"):
    G0 = turned(G0, (0.6, -0.4, 0.3), (2, -1, 1))


# the distance between the lenses is not known: any other must give the same answers
SCALE = float(os.environ.get("RIG_SCALE", 1))
for c in examine.SIDES:
    G0[c]["t"] = [v * SCALE for v in G0[c]["t"]]
near, far, step = examine.shape.Rig.__init__.__defaults__
examine.shape.Rig.__init__.__defaults__ = (near * SCALE, far * SCALE, step)
small = 1.0
# RIG_ONLINE=1: nothing was measured, every recording has to say for itself where the rig stands
ONLINE = os.environ.get("RIG_ONLINE") == "1"
# RIG_LENSES=1: but the lenses are known from recordings before it
LENSES = os.environ.get("RIG_LENSES") == "1"


def go(name, want, fr, ti, sl):
    global bad
    t = time.time()
    where = {c: (T, B * [1, 1, small, small]) for c, (T, B) in faces(ti, fr["left"][0].shape[1], length).items()}
    film = examine.Film(fr, ti, sl, 50)
    G = scaled(G0, fr["left"][0].shape[1])
    if ONLINE:
        G = examine.rig_from(film, note=lambda *_: None, lenses=[[G[c]["K"][0][0], G[c]["K"][0][2], G[c]["K"][1][2], *G[c]["dist"][:2]] for c in examine.SIDES] if LENSES else None)
    if G is None:  # what examine.run() says of it
        ok = want.get("projected_pattern") == no or not any(v == yes for v in want.values())
        bad += not ok
        return print("ok  " if ok else "BAD ", f"{name:28}", "no rig fits the recording: refused", f"{time.time() - t:.0f} s", flush=True)
    e, look, rig = examine.examine(G, film, where)
    examine.look_around(e, rig, film, look, W + "/shape.bin", 6)
    said = examine.judge(e)
    r = {s["name"]: s["result"] for s in said} | {"verdict": projected.judge(True, [], dict(status="ok", signals=said))[0]}
    ok = all(r.get(k) == v if isinstance(v, str) else r.get(k) in v for k, v in want.items())
    bad += not ok
    print("ok  " if ok else "BAD ", f"{name:28}", {k: v[:4] for k, v in r.items()}, "tint", e.get("face_tint"), "dots", e.get("face_lit"), "under", e.get("under"), "bent", e.get("bent_mm") and round(e["bent_mm"], 1), "gap", round(e.get("gap") or 0, 4), "unit", e.get("unit_m") and round(e["unit_m"], 2), "swing", e.get("face_swing") and [v and round(v, 2) for v in e["face_swing"].values()], "face lit", e.get("face_lit") and round(e["face_lit"], 2), "faces", list(e.get("face_seen", {}).values()),
          "scene", {k: v for k, v in (e["scene"] or {}).items() if k in ("lit", "lost", "holes", "sheet")}, "relief", e.get("relief"), "gap", e.get("gap"), "apart", e.get("apart_px") and round(e["apart_px"], 2), "share", e.get("share") and [v and round(v, 2) for v in e["share"].values()], "lag", list(e["lag_ms"].values()), f"{time.time() - t:.0f} s", flush=True)


yes, no, unsure = "supports", "contradicts", "not_enough_evidence"
only = sys.argv[2:]
if only:
    _go = go
    go = lambda name, *a: _go(name, *a) if any(o in name for o in only) else None
fr, ti, sl = bundle("person")
go("person", dict(projected_pattern=yes, one_shape=yes, takes_the_light=yes, solid_face=yes, follows_light=yes, solid_scene=yes, verdict="live"), fr, ti, sl)
n = len(sl)
go("replay of another session", dict(projected_pattern=no, verdict="rejected"), fr, ti, [(t, sl[(i + 37) % n][1]) for i, (t, _) in enumerate(sl)])
m = len(fr["right"])
go("right camera replayed", dict(projected_pattern=no), dict(left=fr["left"], right=[fr["right"][(i + 61) % m] for i in range(m)]), ti, sl)
# the right camera is knocked, two thirds of the way in
def knocked(f, down):
    return [im if i < 2 * m // 3 else np.roll(im, down, 0) for i, im in enumerate(f)]


go("knocked while recording", dict(projected_pattern=yes, one_shape="not_enough_evidence"), dict(left=fr["left"], right=knocked(fr["right"], 5)), ti, sl)
go("face pasted in both", dict(takes_the_light=no, follows_light=unsure, verdict=unsure), {c: smooth_face(f, dict(left=0.565, right=0.485)[c]) for c, f in fr.items()}, ti, sl)
length = 10
for k in ("photo", "bent"):  # a real room, and in it a picture of somebody: the room holds, the face does not
    go(k, dict(projected_pattern=yes, solid_face=no, solid_scene=yes, follows_light=yes), *bundle(k))
small = 0.5
for k in ("photo", "bent"):
    go("small " + k, dict(solid_face=no), *bundle(k))
small = 1.0
go("display", dict(takes_the_light=no, follows_light=unsure, verdict=unsure), *bundle("display"))
# a picture of a whole scene, a little bent, and nothing else: real light on it, and still no scene
go("print of a scene", dict(solid_scene=unsure, verdict=unsure), *bundle("print"))


def pasted(frames, at, wide=0.25, tall=0.4, top=0.25):
    """A still piece of the picture laid over the film: no face, any object"""
    h, w = frames[0].shape[:2]
    still = np.mean(frames[:: max(1, len(frames) // 10)], 0).astype(np.uint8)
    y, x, b, a = int(h * top), int(w * at), int(h * tall), int(w * wide)
    out = [f.copy() for f in frames]
    for f in out:
        f[y : y + b, x : x + a] = still[y : y + b, int(w * 0.1) : int(w * 0.1) + a]
    return out


fr, ti, sl = bundle("person")
length = 20
go("thing pasted in both", dict(follows_light=unsure, verdict=unsure), {c: pasted(f, dict(left=0.44, right=0.36)[c]) for c, f in fr.items()}, ti, sl)
go("small thing pasted", dict(follows_light=unsure, verdict=unsure), {c: pasted(f, dict(left=0.53, right=0.465)[c], 0.08, 0.12, 0.41) for c, f in fr.items()}, ti, sl)
print("ATTACKS OK" if not bad else f"{bad} WRONG")
sys.exit(bad > 0)
