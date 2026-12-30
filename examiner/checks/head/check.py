"""A head's shape from many views.

It comes from triangulation alone: face points followed over the views of one camera, a known lens, and a
flat starting guess, so nothing is told to look like a head. The picture in 3D is scene3d.py's.

Judged is the depth that no flat or evenly bent sheet has: what is left of the face after the best
second-order surface, as a share of a real head's. Limits from 9 genuine views and 26 photo fakes, all
rendered fakes of one person: see HEAD3D.md. A mask is a head here, and so is a video of a turning head.

stdin {"dir"}, stdout one JSON object. Runs in .venv-vitals."""
import json
import os
import sys
import traceback

import cv2
import numpy as np

from checks.solid import solid

HEAD, FLAT = 0.60, 0.25
MIN_MATCH, MIN_VIEWS = 0.85, 10
MIN_HEAD_DEG, MIN_FLAT_DEG = 30, 40
# standard errors by which one answer has to fit the views better than another before only it counts; more to accuse
MIN_APART, MIN_APART_FLAT = 2.0, 3.0
# the landmarks' own mistakes last through many views, so a flat answer has to fit better by this much as well
MIN_WORSE = 1.15
# or the face has to have turned far: as measured, and also if it was a head after all, as a flat answer makes too much of the turn
SURE_DEG, SURE_DEG_AS_HEAD = 65, 35
MAX_FRAMES = 90
SIDE = 1008

_WIDTH = np.linalg.norm(solid.CANON[454] - solid.CANON[234])
C = solid.CANON[:468] / _WIDTH
# lips and chin move with speech
USE = np.array([i for i in range(468) if i not in set(solid._LIPS) and C[i, 1] < 0.38])


def similarity(a, b):
    """s, R, t with b = s R a + t."""
    ma, mb = a.mean(0), b.mean(0)
    x, y = a - ma, b - mb
    u, sv, vt = np.linalg.svd(y.T @ x)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    s = np.trace(np.diag(sv) @ d) / (x ** 2).sum()
    return s, r, mb - s * r @ ma


def relief(shape):
    """(share of a head's depth beyond any second-order surface, correlation with a head's)."""
    s, r, t = similarity(shape, C[USE])
    q = s * shape @ r.T + t
    x, y = C[USE, 0], C[USE, 1]
    base = np.c_[np.ones(len(x)), x, y, x * x, x * y, y * y]
    rest = lambda v: v - base @ np.linalg.lstsq(base, v, rcond=None)[0]
    a, b = rest(q[:, 2]), rest(C[USE, 2])
    return float(a @ b / (b @ b)), float(np.corrcoef(a, b)[0, 1])


def descend(p, k, start, rounds=60):
    """p: (views, points, 2) pixels. Alternates camera pose and points, from the shape `start`.
    Returns points, rotations, translations, error per view and point (in units of the image plane)."""
    n = len(p)
    shape, u, last = start, (p - k[:2, 2]) / [k[0, 0], k[1, 1]], None
    for _ in range(rounds):
        now = []
        for i in range(n):
            x = p[i].astype(np.float64)
            r, t = last[i] if last else cv2.solvePnP(shape, x, k, None, flags=cv2.SOLVEPNP_SQPNP)[1:]
            now.append(cv2.solvePnPRefineLM(shape, x, k, None, r, t))
        last = now
        rot = np.array([cv2.Rodrigues(r)[0] for r, _ in now])
        tr = np.array([t[:, 0] for _, t in now])
        c = shape @ rot.transpose(0, 2, 1) + tr[:, None]
        err = np.linalg.norm(c[..., :2] / c[..., 2:] - u, axis=-1)
        w = 1 / (1 + (err / np.median(err) / 2) ** 2) / c[..., 2] ** 2
        h, g = 0, 0
        for j in (0, 1):
            a = u[..., j:j + 1] * rot[:, None, 2] - rot[:, None, j]
            b = tr[:, None, j] - u[..., j] * tr[:, None, 2]
            h = h + np.einsum("nm,nmi,nmj->mij", w, a, a)
            g = g + np.einsum("nm,nmi,nm->mi", w, a, b)
        shape = np.linalg.solve(h + 1e-9 * np.eye(3) * np.trace(h, axis1=1, axis2=2)[:, None, None], g[..., None])[..., 0]
        shape -= shape.mean(0)
        shape *= 0.33 / np.sqrt((shape ** 2).sum(1).mean())
    return shape, rot, tr, err


def descents(p, k):
    """Two answers. A shape and the same shape inside out look nearly alike from afar, and one descent can
    end in the wrong one: the second starts from the first one's answer turned inside out."""
    one = descend(p, k, C[USE] * [1, 1, 0.05])
    s, r, t = similarity(one[0], C[USE])
    turned = (s * one[0] @ r.T + t) * [1, 1, -1]
    return one, descend(p, k, turned - turned.mean(0))


def apart(a, b):
    """By how many standard errors the first answer fits the views better than the second. A view's points err together, so a view
    counts once, and less where the views before and after it err alike."""
    far = 3 * np.median(a[3])
    d = (np.minimum(b[3], far) ** 2 - np.minimum(a[3], far) ** 2).mean(1)
    if len(d) < 3:
        return 0.0
    e = d - d.mean()
    alike = min(max(float((e[1:] * e[:-1]).sum() / max((e ** 2).sum(), 1e-24)), 0.0), 0.95)
    return float(d.mean() / max(d.std(ddof=1) * np.sqrt((1 + alike) / (1 - alike) / len(d)), 1e-12))


def ranked(p, k):
    """The two answers, the one that fits better first."""
    a, b = descents(p, k)
    return (a, b) if apart(a, b) >= 0 else (b, a)


def triangulate(p, k):
    return ranked(p, k)[0]


def widest(rot, tr):
    """Largest angle between two views, seen from the head. Turning the picture in its plane shows no other side of it."""
    d = solid.view_directions(rot, tr)
    return float(np.degrees(np.arccos(np.clip(d @ d.T, -1, 1))).max())


def lens(capture, camera, w, h):
    """Focal length and centre for pictures of w x h, from capture.json, or None where it does not give them for this camera."""
    entries = [c for c in capture.get("cameras") or [] if isinstance(c, dict) and c.get("position") == camera]
    if camera == "front":
        entries.append({"intrinsics": capture.get("intrinsics"), **(capture.get("frame") or {})})
    entry = next((c for c in entries if solid._matrix(c.get("intrinsics")) and c.get("width")), None)
    if entry is None:
        return None
    q, i = w / entry["width"], entry["intrinsics"]
    return np.array([[i["fx"] * q, 0, i["cx"] * q], [0, i["fy"] * q, i["cy"] * q], [0, 0, 1.0]])


def look(path):
    """Evenly spaced upright pictures with their times, and the face points in each that shows a whole face."""
    cap, finder = cv2.VideoCapture(path), solid.FaceFinder()
    # the frame count in the file cannot be trusted: some of the app's files say 150000
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, i, out = max(1, round(fps / 6)), 0, []
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            q = SIDE / max(f.shape[:2])
            f = cv2.resize(f, None, fx=q, fy=q, interpolation=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR)
            m = finder(cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            if m is not None:
                m = m[USE] / 2
                if ((m > 3) & (m < [f.shape[1] - 3, f.shape[0] - 3])).all(1).mean() > 0.97:
                    out.append((i / fps, f, m))
        i += 1
    cap.release()
    return [out[j] for j in np.unique(np.linspace(0, len(out) - 1, MAX_FRAMES).round().astype(int))] if len(out) > MAX_FRAMES else out


def deepened(p, k, answer):
    """The answer given as much depth as a head has. Seen over a small turn, a head and a shallower one that turned further look alike."""
    s, r, t = similarity(answer[0], C[USE])
    x = s * answer[0] @ r.T + t
    x[:, 2] += (HEAD - relief(answer[0])[0]) * C[USE, 2]
    # more rounds would only slide back to where it came from
    return descend(p, k, x - x.mean(0), 2)


def measure(views, k):
    """The numbers `judge` decides on, not rounded, and the shape with its poses."""
    p = np.array([v[2] for v in views])
    best, other = ranked(p, k)
    say = lambda a: {"degrees": widest(a[1], a[2]), **dict(zip(("relief", "match"), relief(a[0])))}
    size = np.median(np.linalg.norm(p.max(1) - p.min(1), axis=1))
    m = {"views": len(views), **say(best), "error": float(np.median(best[3])) * float(k[0, 0]) / float(size), "other": {**say(other), "apart": apart(best, other)}}
    if shape(m) == "flat":
        deep = deepened(p, k, best)
        m["deepened"] = {"degrees": widest(deep[1], deep[2]), "apart": apart(best, deep), "worse": float(np.median(deep[3]) / np.median(best[3]))}
    return m, best[:3]


def judge(m):
    if m["views"] < MIN_VIEWS:
        return "cannot_tell"
    says, other, deep = shape(m), m.get("other"), m.get("deepened")
    # answers that fit alike and say different things say nothing
    if says == "head" and other and other["apart"] < MIN_APART and shape(other) != says:
        return "cannot_tell"
    if says == "flat" and other and other["apart"] < MIN_APART_FLAT and other["relief"] > FLAT:
        return "cannot_tell"
    if says == "flat" and deep:
        clear, wide = deep["apart"] >= MIN_APART_FLAT, deep["degrees"] >= SURE_DEG_AS_HEAD
        if not (clear and (wide or deep["worse"] >= MIN_WORSE) or wide and m["degrees"] >= SURE_DEG):
            return "cannot_tell"
    return says


def shape(m):
    """What one answer says by itself."""
    if m["relief"] >= HEAD and m["match"] >= MIN_MATCH and m["degrees"] >= MIN_HEAD_DEG:
        return "head"
    # a face as deep the wrong way round is a failed fit, not a sheet
    if abs(m["relief"]) <= FLAT and m["degrees"] >= MIN_FLAT_DEG:
        return "flat"
    return "cannot_tell"


def told(m):
    """The numbers as they go into the report."""
    return {k: told(v) if isinstance(v, dict) else round(v, {"degrees": 1, "error": 5, "apart": 1}.get(k, 3)) if isinstance(v, float) else v for k, v in m.items()}


def one(path, capture, camera):
    """What one camera's film says."""
    views = look(path)
    k = lens(capture, camera, views[0][1].shape[1], views[0][1].shape[0]) if views else None
    if len(views) < 8 or k is None:
        return {"views": len(views), "status": "cannot_tell"}
    m, _ = measure(views, k)
    return {**told(m), "status": judge(m)}


def main():
    job = json.load(sys.stdin)
    d = job["dir"]
    capture = solid.described(os.path.join(d, "capture.json"))
    films = job.get("films") or {"front": os.path.join(d, "work", "video.mp4"), "back": os.path.join(d, "work", "video2.mp4")}
    seen = {}
    for camera in ("front", "back"):
        path = films.get(camera)
        if not path or not os.path.exists(path):
            continue
        try:
            seen[camera] = one(path, capture, camera)
        except Exception:
            # whatever is wrong with one camera's film, the other's stands
            traceback.print_exc()
            seen[camera] = {"views": 0, "status": "error"}
    said = [m["status"] for m in seen.values()]
    # a flat face to either camera is a flat face
    return {"status": next((s for s in ("flat", "head", "error") if s in said), "cannot_tell"), "cameras": seen}


if __name__ == "__main__":
    json.dump(main(), sys.stdout, default=float)
