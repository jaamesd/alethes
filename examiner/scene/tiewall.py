"""The joint solve once more, now with what was followed on the wall and in its mirror; left out where the rest would fit worse.
even() then brings the pictures of the wall to the focal length of the others, so that all that follows needs only one: even.py, once nothing reads them as filmed.

.venv-scene: tiewall.py FOLDER      after tie.py and wallpath.py
"""

import os
import runpy
import shutil
import sys

import cv2
import numpy as np

w = sys.argv[1]


def take(new):
    """Puts what was made in place, the poses last: they say that it is done. Goes on from where a stop left it."""
    for f in ("images", "person", "parts", "."):
        for a in sorted(os.listdir(f"{new}/{f}")) if os.path.isdir(f"{new}/{f}") else []:
            if os.path.isfile(f"{new}/{f}/{a}") and a not in ("ready", "poses.npz"):
                os.replace(f"{new}/{f}/{a}", f"{w}/{f}/{a}")
    if os.path.exists(new + "/poses.npz"):
        os.replace(new + "/poses.npz", w + "/poses.npz")
    shutil.rmtree(new)


def even():
    """Shrinks the pictures of the wall, and all that was marked in them, by as much as the lens had zoomed in."""
    new = w + "/evened"
    if os.path.exists(new + "/ready"):
        return take(new)
    P = dict(np.load(w + "/poses.npz"))
    if "zoom" not in P or np.abs(P["zoom"] - 1).max() < 1e-4:
        return
    side, marks = np.load(w + "/side.npz"), dict(np.load(w + "/marks.npz"))
    cams, zoom = [str(c) for c in P["cams"]], P["zoom"]
    near = np.stack([~side[c + "_direct"].astype(bool) & ~(side[c + "_apart"].astype(bool) if c + "_apart" in side.files else False) for c in cams])
    mid = {c: marks[c + "_k"][:2, 2] for c in cams}
    to = lambda uv, j, i, half=0.0: np.where(near[j, i][..., None], (uv - half - np.stack([mid[c] for c in cams])[j]) / zoom[j][..., None] + np.stack([mid[c] for c in cams])[j] + half, uv)
    shutil.rmtree(new, ignore_errors=True)
    for f in ("images", "person", "parts"):
        os.makedirs(f"{new}/{f}")
    for j, c in enumerate(cams):
        a = np.array([[1 / zoom[j], 0, mid[c][0] * (1 - 1 / zoom[j])], [0, 1 / zoom[j], mid[c][1] * (1 - 1 / zoom[j])]])
        for i in np.flatnonzero(near[j]):
            for f, how in ((f"images/{c}{i:04d}.jpg", cv2.BORDER_REPLICATE), (f"person/{c}{i:04d}.png", cv2.BORDER_CONSTANT), (f"person/rough_{c}{i:04d}.png", cv2.BORDER_CONSTANT), (f"parts/{c}{i:04d}.png", cv2.BORDER_CONSTANT)):
                q = cv2.imread(f"{w}/{f}", cv2.IMREAD_UNCHANGED)
                if q is not None:
                    cv2.imwrite(f"{new}/{f}", cv2.warpAffine(q, a, q.shape[1::-1], flags=cv2.INTER_AREA if f[0] == "i" else cv2.INTER_NEAREST if f[:2] == "pa" else cv2.INTER_LINEAR, borderMode=how), [cv2.IMWRITE_JPEG_QUALITY, 97] if f[0] == "i" else [])
        m = marks[c + "_marks"]
        marks[c + "_marks"] = np.concatenate([to(m[..., :2], np.full(m.shape[:2], j), np.repeat(np.arange(len(m))[:, None], m.shape[1], 1)), m[..., 2:]], -1)
    np.savez(new + "/marks.npz", **marks)
    if os.path.exists(w + "/codes.npz"):
        q = dict(np.load(w + "/codes.npz"))
        for k, c in (("marks", "f"), ("spots", "b")):
            if len(q[k]) and c in cams:
                q[k][:, 1:3] = to(q[k][:, 1:3], np.full(len(q[k]), cams.index(c)), q[k][:, 0].astype(int))
        np.savez(new + "/codes.npz", **q)
    if os.path.exists(w + "/wallpath.npz"):
        q = dict(np.load(w + "/wallpath.npz"))
        for k in [k for k in q if k.startswith("see")]:
            q[k][:, 3:5] = to(q[k][:, 3:5], q[k][:, 0].astype(int), q[k][:, 1].astype(int), 0.5)
        np.savez(new + "/wallpath.npz", **q)
    if os.path.exists(w + "/deep.npz"):
        q = dict(np.load(w + "/deep.npz"))
        for k, name in enumerate(q["names"].tolist()):
            j, i = cams.index(name[0]) if name[0] in cams else -1, int(name[1:])
            if j >= 0 and near[j, i]:
                for f in ("depth", "conf"):
                    H, W = q[f][k].shape
                    m = mid[name[0]] * [W / 720, H / 1280] * (1 - 1 / zoom[j])
                    a = np.array([[1 / zoom[j], 0, m[0]], [0, 1 / zoom[j], m[1]]])
                    q[f][k] = cv2.warpAffine(q[f][k].astype(np.float32), a, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        np.savez(new + "/deep.npz", **q)
    if len(P.get("wallsee", [])):
        q = P["wallsee"]
        q[:, 2:4] = to(q[:, 2:4], q[:, 0].astype(int), q[:, 1].astype(int))
    v = P["vo"]
    if len(v):  # as filmed, not turned over
        v[:, 2:4] = to(v[:, 2:4], v[:, 0].astype(int), v[:, 1].astype(int))
    P["zoomed"], P["zoom"] = zoom, np.ones(len(zoom))
    np.savez(new + "/poses.npz", **P)
    open(new + "/ready", "w").close()
    take(new)
    print("the pictures of the wall evened by", dict(zip(cams, zoom.round(4).tolist())), "pictures", dict(zip(cams, near.sum(1).tolist())))


def solve():
    """The joint solve; whether the wall goes with the rest"""
    try:
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tie.py"), run_name="__main__")
    except SystemExit:  # it has said why the wall is left out
        pass
    return bool(np.load(w + "/poses.npz")["joint"]) and not os.path.exists(w + "/wall.refused")


def as_good(before):
    """Whether room, reflections and codes fit about as well as without what was matched, over all and picture by picture"""
    a, b = np.load(before), np.load(w + "/poses.npz")
    d = (b["each"] - a["each"])[np.isfinite(a["each"]) & np.isfinite(b["each"])]
    few = a["codes"][0] < 40
    ok = bool((b["px"] <= np.maximum(1.1 * a["px"], a["px"] + 0.25))[: 2 if few else 3].all()) and np.mean(d > 1.5) < 0.02
    print("with what was matched, room, reflections, codes px", a["px"].round(2), "->", b["px"].round(2), "pictures worse by over 1.5 px", int((d > 1.5).sum()), "better", int((d < -1.5).sum()), "of", len(d), "" if ok else ": left out")
    return ok


if __name__ == "__main__":
    if os.path.exists(w + "/poses.first.npz"):  # stopped half way: from the start
        os.replace(w + "/poses.first.npz", w + "/poses.npz")
    done = os.path.exists(w + "/evened/ready") or "zoomed" in np.load(w + "/poses.npz").files  # the solve is over: its pictures are even already
    if os.path.exists(w + "/wallpath.npz") and not done:
        sys.argv.append("wall=1")
        first, once = w + "/poses.first.npz", w + "/poses.once.npz"
        if os.path.exists(w + "/wallmore.npz"):
            os.remove(w + "/wallmore.npz")
        shutil.copy(w + "/poses.npz", first)
        if solve():
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import wallmore

            for _ in range(2):  # and once more with those, and again from there: the nearer it is, the more is found
                if not wallmore.more(w):
                    break
                shutil.copy(w + "/poses.npz", once)
                walls = shutil.copy(w + "/wall.npz", w + "/wall.once.npz") if os.path.exists(w + "/wall.npz") else None
                shutil.copy(first, w + "/poses.npz")
                if not solve() or not as_good(once):
                    os.replace(once, w + "/poses.npz")
                    if walls:
                        os.replace(walls, w + "/wall.npz")
                    if os.path.exists(w + "/wall.refused"):
                        os.remove(w + "/wall.refused")
                    os.remove(w + "/wallmore.npz")
                    break
                os.remove(once)
                if walls:
                    os.remove(walls)
        os.remove(first)
