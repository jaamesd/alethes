"""Did the person do what the recording asked, when it asked?

Every three seconds or so the pattern's seed picks one of sixteen actions. Face and hand landmarks (MediaPipe) say
which of them can be seen between one request and the next. Left and right are the person's own: a mirror swaps them
in the picture. Each request is worth log2 of how much likelier what was seen is if the person follows than if the
requests were drawn at random, so a film made without knowing them reaches S bits with chance 2^-S at most.

It cannot tell who did it, or a face put over somebody who did. It has not been tried on enough people
to count, so it is only shown. stdin {"dir", "slots", "segments", "actions", "stretches"}, stdout one JSON
object. Runs in .venv-vitals."""
import itertools
import json
import os
import sys
import tempfile

import cv2
import numpy as np

from shared import ROOT
from shared import picture
from shared import fast
from shared import films
from checks.actions import vitals

HANDS = os.path.join(ROOT, "work", "actions", "hand_landmarker.task")
HANDS_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
NAMES = ["wink left", "wink right", "touch nose", "touch left cheek", "touch right cheek", "touch chin", "touch forehead", "touch left ear",
         "touch right ear", "cover left eye", "cover right eye", "turn left", "turn right", "look up", "look down", "open mouth"]
SWAP = [1, 0, 2, 4, 3, 5, 6, 8, 7, 10, 9, 12, 11, 13, 14, 15]
EVERY = 2                       # of 60 frames a second
STARTS_MS, ENDS_MS = 300, 700   # nobody reacts sooner; the last action may still be going on when the next is asked for
HELD = {**{i: 3 for i in range(16)}, **{i: 5 for i in range(2, 15)}}  # frames something has to last
FOLLOWS, SEEN = 0.85, 0.5       # how often somebody who follows is seen to; how sure a single action has to be
ENOUGH = 10.0
# the places touched, as points of the face mesh; 'left' is the left of a face filmed directly
PLACES = {2: [1], 3: [280, 330, 425], 4: [50, 101, 205], 5: [152, 199], 6: [151, 9], 7: [454, 323], 8: [234, 93]}
EYES = {9: [263, 362, 386, 374], 10: [33, 133, 159, 145]}
TIPS = [4, 8, 12]


def ramp(v, none, sure):
    return float(np.clip((v - none) / (sure - none), 0, 1))


def looks(face, blink, jaw, hands):
    """How far each action can be seen in one frame, 0 to 1, and the head's two angles as shares of its size. `face` is the mesh in
    pixels, `blink` the left and right lid from 0 to 1, `hands` a list of 21 points in pixels."""
    s = np.zeros(16)
    wide = np.linalg.norm(face[454, :2] - face[234, :2])
    size = max(wide, 0.72 * np.linalg.norm(face[10, :2] - face[152, :2]))  # a turned head is narrow and as tall as before
    s[0], s[1] = ramp(blink[0] - blink[1], 0.15, 0.45), ramp(blink[1] - blink[0], 0.15, 0.45)
    s[15] = ramp(jaw, 0.2, 0.6)
    for hand in hands:
        near = {k: min(np.linalg.norm(hand[t] - face[p, :2]) for t in TIPS for p in ps) / size for k, ps in PLACES.items()}
        k = min(near, key=near.get)
        s[k] = max(s[k], ramp(near[k], 0.26, 0.12))
        hull = cv2.convexHull(hand.astype(np.float32))
        over = {e: cv2.pointPolygonTest(hull, tuple(map(float, face[ps, :2].mean(0))), True) / size for e, ps in EYES.items()}
        for e, other in ((9, 10), (10, 9)):
            if over[e] > 0.02 and over[other] < 0:
                s[e] = max(s[e], ramp(over[e], 0.0, 0.05))
    middle = (face[454, :2] + face[234, :2]) / 2
    across, down = (face[454, :2] - face[234, :2]) / max(wide, 1e-6), (face[152, :2] - face[10, :2])
    down = down / max(np.linalg.norm(down), 1e-6)
    nose = face[1, :2] - middle
    return s, float(nose @ across / size), float(nose @ down / size)


def turns(t, yaw, pitch):
    """What the head's angles say about turning, against how it is held in the seconds around."""
    out = np.zeros((len(t), 16))
    for i, at in enumerate(t):
        near = np.abs(t - at) < 7000
        y, p = yaw[i] - np.median(yaw[near]), pitch[i] - np.median(pitch[near])
        out[i, 11], out[i, 12], out[i, 13], out[i, 14] = ramp(y, 0.10, 0.22), ramp(-y, 0.10, 0.22), ramp(-p, 0.06, 0.14), ramp(p, 0.06, 0.14)
    return out


def lasting(v, n, anew=()):
    """The most that lasts for n frames running; at `anew` the count begins again, as nothing was seen just before."""
    return max((q[i:i + n].min() for q in np.split(v, anew) for i in range(len(q) - n + 1)), default=0.0)


def answers(t, s, asked, end, usual=None):
    """For each request how far each action began after it. `usual`: seconds between the pictures looked at, with a face or not"""
    out, usual = [], films.interval(t / 1000) if usual is None else usual
    for i, a in enumerate(asked):
        until = (asked[i + 1]["t_ms"] if i + 1 < len(asked) else min(end, a["t_ms"] + 3200)) + ENDS_MS
        w, before = (t > a["t_ms"] + STARTS_MS) & (t < until), (t > a["t_ms"] - 250) & (t < a["t_ms"] + 250)
        if w.sum() < 25 or until - a["t_ms"] < 2000:
            out.append(None)
            continue
        was = s[before].mean(0) if before.sum() else np.zeros(16)
        out.append(np.array([lasting(s[w][:, k], HELD[k], films.breaks(t[w] / 1000, usual)) for k in range(16)]) - was)
    return out


def odds(asked, seen):
    """Bits for having followed, against requests drawn at random"""
    bits, done = 0.0, []
    for a, v in zip(asked, seen):
        if v is None:
            done.append(None)
            continue
        found = np.flatnonzero(v >= SEEN)
        hit, luck = a["index"] in found, np.clip(len(found) / 16, 0.02, 0.98)
        bits += np.log2(FOLLOWS / luck if hit else (1 - FOLLOWS) / (1 - luck))
        done.append(bool(hit))
    return float(bits), done


def watch(film, swapped):
    """times, looks, angles of every frame with a face; `swapped(t)` says whether it is filmed in a mirror"""
    m = vitals._models()
    from mediapipe.tasks.python import BaseOptions, vision

    if not os.path.exists(HANDS):
        import urllib.request

        os.makedirs(os.path.dirname(HANDS), exist_ok=True)
        urllib.request.urlretrieve(HANDS_URL, HANDS + ".part")
        os.replace(HANDS + ".part", HANDS)
    finder = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HANDS), running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.4))
    image = lambda x: m["mp"].Image(image_format=m["mp"].ImageFormat.SRGB, data=np.ascontiguousarray(x[:, :, ::-1]))
    T, S, Y, P, box = [], [], [], [], None
    for at, frame in film:
        # a hand over the face hides it from the detector: then it is looked for where it was
        mirror = swapped(at)
        found = vitals._detect_face(frame)
        box = found if found is not None else box
        if box is None:
            continue
        x, y, w, h = box
        cx, cy, side = x + w / 2, y + h / 2, max(w, h)
        crop, x0, y0 = square(frame, cx, cy, 1.9 * side)
        r = m["landmarker"].detect(image(crop))
        if not r.face_landmarks:
            box = found
            continue
        face = np.array([[p.x * crop.shape[1] + x0, p.y * crop.shape[0] + y0, p.z] for p in r.face_landmarks[0]])
        shape = {b.category_name: b.score for b in r.face_blendshapes[0]}
        wide, x1, y1 = square(frame, cx, cy + 0.2 * side, 3.4 * side)
        k = min(1.0, 640 / wide.shape[0])
        hr = finder.detect(image(cv2.resize(wide, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)))
        hands = [np.array([[p.x * wide.shape[1] + x1, p.y * wide.shape[0] + y1] for p in q]) for q in hr.hand_landmarks]
        s, yaw, pitch = looks(face, (shape["eyeBlinkLeft"], shape["eyeBlinkRight"]), shape["jawOpen"], hands)
        if mirror:
            s, yaw = s[SWAP], -yaw
        T.append(at), S.append(s), Y.append(yaw), P.append(pitch)
    finder.close()
    return np.array(T, float), np.array(S).reshape(-1, 16), np.array(Y), np.array(P)


def square(frame, cx, cy, side):
    n = int(round(side))
    x0, y0 = int(round(cx - n / 2)), int(round(cy - n / 2))
    out = np.zeros((n, n, 3), np.uint8)
    h, w = frame.shape[:2]
    a, b, c, d = max(0, y0), min(h, y0 + n), max(0, x0), min(w, x0 + n)
    if b > a and d > c:
        out[a - y0:b - y0, c - x0:d - x0] = frame[a:b, c:d]
    return out, x0, y0


def judge(asked, t, s, end, usual=None):
    seen = answers(t, s, asked, end, usual)
    bits, done = odds(asked, seen)
    n, hits = sum(d is not None for d in done), sum(d is True for d in done)
    if n < 2:
        result, detail = "not_enough_evidence", "The face was not in view for long enough to see whether the person did what was asked."
    elif bits >= ENOUGH:
        result, detail = "supports", f"The person did {hits} of the {n} things they were asked to do, when asked; luck would do that well once in {2 ** min(bits, 40):,.0f}."
    else:
        result, detail = "not_enough_evidence", f"{hits} of the {n} things the person was asked to do were seen, too few to tell from luck."
    rows = [{**a, "done": d, "seen": [NAMES[k] for k in np.flatnonzero(v >= SEEN)] if v is not None else None} for a, d, v in zip(asked, done, seen)]
    return {"status": "ok", "bits": round(bits, 1), "asked": rows, "signals": [{"name": "asked_actions", "result": result, "strength": None, "detail": detail, "counted": False}]}


def front(d, segments, tmp):
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    if fast.is_fast(manifest):
        manifest = fast.common(manifest, {"segments": segments})
    return itertools.islice(picture.iter_frames(d, manifest, tmp), 0, None, EVERY)


def in_mirror(stretches):
    """Whether a time is within a stretch filmed in a mirror; stretches count from the first frame."""
    spans, zero = [(q["from_s"] * 1000, q["to_s"] * 1000) for q in stretches or [] if q["situation"] == "reflected"], []

    def swapped(t):
        zero or zero.append(t)
        return any(a - 0.1 <= t - zero[0] <= b + 0.1 for a, b in spans)  # wall clocks do not tell less apart
    return swapped


def main():
    job = json.load(sys.stdin)
    if not job.get("actions"):
        return {"status": "not_asked"}
    with tempfile.TemporaryDirectory(dir=os.path.join(job["dir"], "work")) as tmp:
        walls = []
        t, s, yaw, pitch = watch(((walls.append(f[0]), f)[1] for f in front(job["dir"], job["segments"], tmp)), in_mirror(job.get("stretches")))
    if len(t) < 30:
        return judge(job["actions"], np.zeros(0), np.zeros((0, 16)), 0)
    return judge(job["actions"], t, np.maximum(s, turns(t, yaw, pitch)), t[-1], films.interval(np.array(walls) / 1000))


if __name__ == "__main__":
    out = main()
    json.dump(out, sys.stdout)
