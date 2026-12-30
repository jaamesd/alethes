"""What the light of a projector proves about a recording (docs/PROTOCOL.md section 8, "Projected light").

examine.py JOB.json      JOB: {"bundle", "slots", "calibration", "out"}; run as a job by server.py
"""

import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field
import settle
import shape
import tints

SIDES = shape.SIDES
SURE, CLEAR = 0.45, 0.10  # how well a surface must agree, and by how much better than any other distance
MOST = int(os.environ.get("RIG_SLOTS", 400))  # slots looked at closely, spread over the recording
EVERY_MS = 95
CHANGE = 0.003  # seconds around a pair's change in which a frame may hold both
ROOM = int(os.environ.get("RIG_ROOM", 80))  # moments at which the whole scene is built


class Film:
    """Frames of both cameras, kept small, with their times in seconds and which slot lit each"""

    def __init__(s, frames, times, slots, slot_ms):
        """frames: {side: list of 8 bit frames}, times: {side: seconds}, slots: [(seconds asked for, seed)]"""
        s.frames, s.times = frames, {c: np.asarray(t, float) for c, t in times.items()}
        s.starts = np.array([t for t, _ in slots])
        s.codes = shape.Codes([q for _, q in slots])
        s.slot_ms, s.kept, s.said, s.own = slot_ms, {}, {}, None
        # how much of the picture before still shows in each: a projector's pixels turn slowly
        s.trace, s.usual = {c: 0.0 for c in frames}, {}
        s.pieces = {}  # by camera, from online.places()

    def light(s, side, i):
        if (side, i) not in s.kept:
            if len(s.kept) > 160:
                for k in list(s.kept)[:60]:
                    del s.kept[k]
            x = shape.light(s.frames[side][i])
            if s.own is not None:
                # against what that place usually looks like around then: cloth and skin have halves of their own that are always darker
                m = s.look(side, i)
                x = x / m
                if s.trace[side] and i:
                    x = x - s.trace[side] * (shape.light(s.frames[side][i - 1]) / m - 1)
            s.kept[side, i] = x
        return s.kept[side, i]

    def look(s, side, i, long=12, around=2):
        """The average picture of most of a second around a frame"""
        n = max(1, -(-len(s.frames[side]) // long))
        b = min(i // long, n - 1)
        a, z = max(0, b - around), min(n, b + around + 1)
        if (side, b) not in s.usual:
            for q in range(a, z):
                if (side, "sum", q) not in s.usual:
                    part = s.frames[side][q * long : (q + 1) * long]
                    s.usual[side, "sum", q] = sum(shape.light(f) for f in part) / len(part)
            for k in [k for k in s.usual if len(k) == 2]:
                del s.usual[k]
            for k in [k for k in s.usual if len(k) == 3 and k[0] == side and abs(k[2] - b) > 12]:
                del s.usual[k]
            s.usual[side, b] = sum(s.usual[side, "sum", q] for q in range(a, z)) / (z - a) + 1e-3
        return s.usual[side, b]

    def code(s, side, i):
        """What every pair was told to show at the moment a frame saw it, and how sure that is: less while it was changing. The projector draws its picture, and
        the camera reads its own, in stripes over many milliseconds, so one frame holds two patterns or three"""
        if s.own is None:
            k, into = s.slot(side, i)
            return s.codes[max(k, 0)], 1.0 if 0.15 < into < 0.95 else 0.0
        if (side, i) not in s.said:
            if len(s.said) > 1500:
                s.said.clear()
            t = s.times[side][i] - s.own[side]
            k = np.clip(np.searchsorted(s.starts, t, "right") - 1, 0, len(s.starts) - 1)
            since = t - s.starts[k]
            left = np.where(k + 1 < len(s.starts), s.starts[np.minimum(k + 1, len(s.starts) - 1)] - t, 1.0)
            code = np.zeros(k.shape, np.float32)
            for q in np.unique(k):
                code[k == q] = np.where(field.left(s.codes.seeds[q]), 1.0, -1.0)[k == q]
            s.said[side, i] = shape.T(code), shape.T(np.where(np.minimum(since, left) > CHANGE, 1.0, 0.2)), k
        return s.said[side, i][:2]

    def shows(s, side, i, k):
        """Which pairs show slot k in a frame"""
        if s.own is None:
            return torch.full((field.ROWS, field.PAIRS), s.slot(side, i)[0] == k, device=shape.dev)
        s.code(side, i)
        return torch.tensor(s.said[side, i][2] == k, device=shape.dev)

    def vote(s, rig, side, i, light=None, but=None):
        """shape.votes() of a frame for what it should show, without what it shows of slot `but`"""
        r, _ = rig.halves(s.light(side, i) if light is None else light, rig.at[side])
        code, sure = s.code(side, i)
        if but is not None:
            sure = sure * ~s.shows(side, i, but)
        return r * code * sure, (r.abs() + 0.03) * sure

    def slot(s, side, i):
        """The slot on show in the middle of a frame, and how far into it that was, 0 to 1"""
        t = s.times[side][i] - s.lag[side]
        k = int(np.searchsorted(s.starts, t, "right") - 1)
        end = s.starts[k + 1] if k + 1 < len(s.starts) else s.starts[-1] + s.slot_ms / 1000
        return k, (t - s.starts[k]) / max(end - s.starts[k], 1e-3) if k >= 0 else 0.0


def yunet():
    path = os.environ.get("ALETHES_YUNET")
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", revision="3cc26e7f1014a5ee5d74a42acee58bafc9d0a310")
    return cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 50)


def find_faces(film, every=6, around=4):
    """The largest face in each camera over time. Patterns cancel out over a few frames, and leave a picture a detector knows.
    {side: (seconds, boxes as middle x, middle y, half width, half height)}"""
    det, out = yunet(), {}
    for side in SIDES:
        t, boxes = [], []
        fr = film.frames[side]
        for i in range(around, len(fr) - around, every):
            m = np.mean([fr[j].astype(np.float32) for j in range(i - around, i + around + 1)], 0)
            m = np.clip(m * (110 / max(np.percentile(m, 90), 8)), 0, 255).astype(np.uint8)
            k = 640 / m.shape[1]
            s = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            det.setInputSize((s.shape[1], s.shape[0]))
            got = det.detect(s)[1]
            if got is None:
                continue
            x, y, w, h = max(got, key=lambda g: g[2] * g[3])[:4] / k
            t.append(film.times[side][i])
            boxes.append((x + w / 2, y + h / 2, w / 2, h / 2))
        out[side] = (np.array(t), np.array(boxes).reshape(-1, 4))
    return out


def face_at(faces, side, t):
    """The face's box at a time, or None when no face was seen near it"""
    T, B = faces[side]
    if len(T) == 0 or np.abs(T - t).min() > 0.5:
        return None
    return np.array([np.interp(t, T, B[:, k]) for k in range(4)])


def in_face(rig, side, box, inv, k=0.9):
    """Which rays end inside a face's oval, as a camera sees them, if they end at `inv`"""
    q = rig.ray.mean(0)
    z = 1 / np.maximum(inv, 1e-3)
    uv = rig.project(side, np.stack([q[..., 0] * z, q[..., 1] * z, np.broadcast_to(z, q.shape[:2])], -1))
    return (((uv - box[:2]) / (box[2:] * k)) ** 2).sum(-1) < 1


def reached(rig, side, box, inv, k=0.9):
    """The share of a face's oval that the projector's picture covers. Its light may end at the chin of somebody who stands, and says nothing of the rest"""
    q = rig.ray.mean(0)
    uv = rig.project(side, np.stack([q[..., 0] / inv, q[..., 1] / inv, np.full(q.shape[:2], 1 / inv)], -1))
    a, b = np.diff(uv, axis=0)[:, :-1], np.diff(uv, axis=1)[:-1]
    each = np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    due = in_face(rig, side, box, inv, k)
    near = due[:-1, :-1] if due[:-1, :-1].any() else np.ones(each.shape, bool)
    return float(min(due.sum() * np.median(each[near]) / (np.pi * k * k * box[2] * box[3]), 1.0))


REACHED = 0.6
TINTED = 0.3  # the share of a face that takes the issued colours, in the camera that sees less of it: real ones 0.56 to 0.97

FACE_TALL = 0.181  # metres an adult's face box is tall: 2.87 times the distance between the eyes, which is 63 mm


def face_tall(rig, side, box, X):
    """How tall a camera's face box is where the face stands, in the measurement's own unit"""
    g = rig.G[side]
    far = np.median((X @ np.array(g["R"], float).T + np.array(g["t"], float))[:, 2])
    return 2 * box[3] * far / g["K"][1][1]


LAGS = np.arange(0.0, 0.30, 0.01)


def find_lags(rig, film, tries=LAGS, most=5):
    """How much later than asked the light shows in each camera's frames. Only at the right delay does a surface appear."""
    film.lag, curve = {}, {}
    for side in SIDES:
        n = len(film.times[side])
        pick = np.linspace(0.15 * n, 0.9 * n, most).astype(int)
        got, up, base = np.zeros((len(tries), len(pick))), np.zeros(len(pick)), np.zeros(len(pick))
        for b, i in enumerate(pick):
            on = np.searchsorted(film.starts, film.times[side][i] - tries, "right") - 1
            said = shape.votes(rig, side, film.light(side, i), sorted({int(k) for k in on if k >= 0}), film.codes)
            done = {k: float((shape.best_of(rig, *v)[1] > 0.6).float().mean()) for k, v in said.items()}
            up[b], base[b] = shape.stands_out(list(done.values()))
            got[:, b] = [done.get(int(k), 0.0) for k in on]
        top = up > 0  # frames in which one slot stands out
        curve[side] = float(top.mean())
        if top.sum() < 2:
            film.lag[side] = None
            continue
        # every frame says between which delays its slot was on show; the delay is where they agree
        vote = (got[:, top] > (base + 0.6 * up)[top]).mean(1)
        film.lag[side] = float(np.mean(tries[vote >= vote.max() - 1e-9]))
    return curve


def pieces(z, ok):
    """Connected stretches of surface: a step in distance ends one. Labels, 0 where there is no surface"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = z.size
    at = np.arange(n).reshape(z.shape)
    I, J = [], []
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))), ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        k = ok[a] & ok[b] & (np.abs(z[a] - z[b]) < 0.025 * np.minimum(z[a], z[b]))
        I.append(at[a][k])
        J.append(at[b][k])
    I, J = np.concatenate(I), np.concatenate(J)
    lab = connected_components(coo_matrix((np.ones(len(I)), (I, J)), (n, n)), directed=False)[1].reshape(z.shape) + 1
    return np.where(ok, lab, 0)


def subject(z, ok):
    """Whoever or whatever stands in front: the nearest sizeable piece"""
    lab = pieces(z, ok)
    ids, num = np.unique(lab[lab > 0], return_counts=True)
    big = ids[num > 0.012 * z.size]
    if len(big) == 0:
        return np.zeros(z.shape, bool)
    near = min(big, key=lambda i: np.median(z[lab == i]))
    if len(big) > 1 and np.median(z[lab == near]) > 0.9 * np.median(z[ok]):
        return np.zeros(z.shape, bool)  # nothing stands out before the room
    return lab == near


def sheet_off(X, ok, across=0.26):
    """How far the upper part of something is from any smooth sheet, flat or bent, millimetres: a head is, a picture of one is not"""
    if ok.sum() < 80:
        return None
    top = np.percentile(X[ok][:, 1], 3)
    k = ok & (X[..., 1] < top + across)
    P = X[k]
    if len(P) < 80:
        return None
    c = np.median(P, 0)
    x, y, z = ((P - c) / 0.1).T
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    w = np.ones(len(P))
    for _ in range(12):
        q = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
        e = np.abs(A @ q - z)
        w = np.sqrt(1 / (1 + (e / max(np.median(e), 5e-3)) ** 2))
    flat = shape.plane_off(X, k)
    return dict(bent=float(np.percentile(e, 75) * 100), plane=float(flat[0] * 1000), points=int(len(P)))


def slots_of(film):
    by = {}
    for c in SIDES:
        for i in range(len(film.times[c])):
            k, into = film.slot(c, i)
            if k >= 0:
                by.setdefault(k, []).append((c, i, into))
    return by


def examine(G, film, faces=None, note=lambda *_: None):
    shape.let_go()
    rig, G0 = shape.Rig(G), G
    # worked out from this very recording, the delays came with it
    known = film.own is not None
    seen = {c: 1.0 for c in SIDES} if known else find_lags(rig, film)
    lost = [c for c in SIDES if film.lag[c] is None]
    if lost:
        for c in lost:
            off = settle.look_for(rig, film, c, LAGS)
            G = G if off is None else settle.tilted(G, c, off)
        if G is not G0:
            rig = shape.Rig(G)
            seen = find_lags(rig, film)
    out = dict(own_rig=known, lag_ms={c: None if film.lag[c] is None else round(1000 * film.lag[c]) for c in SIDES}, frames={c: len(film.times[c]) for c in SIDES}, lit_frames=seen)
    if any(film.lag[c] is None for c in SIDES):
        out["status"] = "no_pattern"
        return out, {}, rig
    by = slots_of(film)
    both = [k for k in sorted(by) if {c for c, _, _ in by[k]} == set(SIDES) and k >= 2]
    for _ in range(2):
        found = settle.refine(rig, film, by, [both[i] for i in np.unique(np.linspace(1, len(both) - 2, 8).astype(int))]) if len(both) > 5 else None
        if not found:
            break
        G, fit = found
        fit["before"] = out.get("settled", fit)["before"]
        rig = shape.Rig(G)
        if not known:
            find_lags(rig, film)
        if any(film.lag[c] is None for c in SIDES):
            out |= dict(status="no_pattern", lag_ms={c: None if film.lag[c] is None else round(1000 * film.lag[c]) for c in SIDES})
            return out, {}, rig
        by = slots_of(film)
        out |= dict(settled=fit, moved=settle.moved(G0, G), lag_ms={c: round(1000 * film.lag[c]) for c in SIDES})
        if fit["before"] < 0.12:
            break
    faces = film.faces = find_faces(film) if faces is None else faces
    out["face_seen"] = {c: len(faces[c][0]) for c in SIDES}
    full = [k for k in sorted(by) if {c for c, _, _ in by[k]} == set(SIDES) and k >= 2]
    n = min(MOST, max(12, int(len(full) * film.slot_ms / EVERY_MS)))
    chosen = [full[i] for i in np.unique(np.linspace(0, len(full) - 1, n).astype(int))] if full else []
    rows, look, tall, heads = [], {}, [], []
    for k in chosen:
        # the surface from the slots around this one, never from itself: what it then says of this slot was not fitted to it
        sums = {}
        for q in range(k - 2, k + 3):
            for c, i, into in by.get(q, []) if q != k else []:
                if known or 0.15 < into < 0.95:
                    up, low = film.vote(rig, c, i, but=k)
                    sums[c] = (sums[c][0] + up, sums[c][1] + low) if c in sums else (up, low)
        if len(sums) < 2:
            continue
        inv, best, other = shape.best_of(rig, *(a + b for a, b in zip(sums["left"], sums["right"])))
        ok = (best > SURE) & (best > other + CLEAR)
        alone = {c: shape.best_of(rig, *sums[c]) for c in SIDES}
        both = ok.clone()
        for c in SIDES:
            both &= (alone[c][1] > SURE) & (alone[c][1] > alone[c][2] + CLEAR)
        ok_, z = ok.cpu().numpy(), 1 / inv.cpu().numpy()
        body = subject(cv2.medianBlur(z.astype(np.float32), 5), ok_)
        row = dict(slot=k, sure=float(ok_.mean()), body=float(body.mean()), gap=tints.gap(ok_))
        if both.any():
            d = (1 / alone["left"][0] - 1 / alone["right"][0]).abs()[both].cpu().numpy() * 1000
            row["apart_mm"] = float(np.median(d))
            row["apart_part"] = float(np.median(d / 1000 * inv[both].cpu().numpy()))
            row["apart_px"] = float((alone["left"][0] - alone["right"][0]).abs()[both].median().cpu()) * rig.parallax
        X = shape.points(rig, inv.cpu().numpy())
        relief = tints.sheet_off(X[ok_]) if ok_.sum() > 400 else None
        if relief:
            row["relief"] = relief["most"]
        head, lit = np.zeros_like(ok_), []
        reach = np.median(inv.cpu().numpy()[body & ok_]) if (body & ok_).sum() > 40 else np.median(inv.cpu().numpy()[ok_]) if ok_.any() else 1.0
        for c in SIDES:
            box = face_at(faces, c, np.mean([film.times[c][i] for d, i, _ in by[k] if d == c]))
            if box is None:
                continue
            # rays that would end on a face there, and those that are seen to end on something there
            due, got = in_face(rig, c, box, reach), ok_ & in_face(rig, c, box, inv.cpu().numpy())
            if got.sum() >= 60:
                tall.append(face_tall(rig, c, box, X[got]))
            row["reached"] = min(row.get("reached", 1.0), reached(rig, c, box, float(reach)))
            if due.sum() >= 60 and row["reached"] >= REACHED:
                lit.append(min(got.sum() / due.sum(), 1.0))
                under = box + [0, 1.9 * box[3], 0.3 * box[2], -0.3 * box[3]]  # the neck and chest, about as far off as the face
                below, dots = in_face(rig, c, under, reach), ok_ & in_face(rig, c, under, inv.cpu().numpy())
                if below.sum() >= 60:
                    row.setdefault("under", []).append(float(min(dots.sum() / below.sum(), 1.0)))
                head |= got
            row["face"] = True
        if lit:
            row["face_lit"] = float(np.mean(lit))
        for c in SIDES:
            got, all_r, all_w = [], 0, 0
            for _, i, into in [e for q in (range(k - 2, k + 3) if known else (k,)) for e in by.get(q, []) if e[0] == c]:
                r, bright, inside = shape.read(rig, c, film.light(c, i), inv)
                if known:  # a slot's picture put together from the parts of the frames that show it
                    w = film.shows(c, i, k) * film.code(c, i)[1]
                    all_r, all_w, last = all_r + r * w, all_w + w, inside
                    continue
                got.append((r, inside))
            if known:
                got = [(all_r / all_w.clamp_min(1e-3), last & (all_w > 0.1))]
            for n_, (r, inside) in enumerate(got):
                use = (ok & inside & (r.abs() > 0.05)).cpu().numpy()
                right = ((r * film.codes[k]) > 0).cpu().numpy()
                got[n_] = (dict(n=int(use.sum()), right=int((right & use).sum()), body_n=int((use & body).sum()), body_right=int((right & use & body).sum()),
                                swing=float((r * film.codes[k])[ok & inside].median().cpu()) if bool((ok & inside).any()) else 0.0,
                                body_swing=float(np.median((r * film.codes[k]).cpu().numpy()[head & inside.cpu().numpy()])) if (head & inside.cpu().numpy()).any() else None))
            row[c] = max(got, key=lambda g: g["right"] / max(g["n"], 1))  # of the one or two frames of a slot, the one less mixed with its neighbour
        rows.append(row)
        heads.append((X, head))
        look[k] = dict(inv=inv.cpu().numpy().astype(np.float32), ok=ok_, body=head)
        note(len(rows), len(chosen))
        if len(rows) % 8 == 0:
            shape.let_go()
    # nobody has to know how far apart the lenses are, and a recorder cannot lie about it: the face itself says how large everything is
    out["unit_m"] = float(FACE_TALL / np.median(tall)) if tall else None
    for row, (X, head) in zip(rows, heads if tall else []):
        off = sheet_off(X * out["unit_m"], head)
        if off:
            row["off"] = off
    out |= dict(status="ok" if rows else "too_short", slots=rows)
    out["newest"] = newest(rig, film, look) if known and look else None
    return out, look, rig


@torch.no_grad()
def newest(rig, film, look, side="left", least=150, right=0.8):
    """For every frame the newest slot that can be read in it, if only in a part of the picture: the frame was not finished before that one was known"""
    at, out = np.array(sorted(look)), []
    for i in range(len(film.times[side])):
        k0 = film.slot(side, i)[0]
        near = look[int(at[np.abs(at - k0).argmin()])]
        r, _, inside = shape.read(rig, side, film.light(side, i), torch.tensor(near["inv"], device=shape.dev))
        code, sure = film.code(side, i)
        use = (inside & (r.abs() > 0.05) & (sure == 1)).cpu().numpy() & near["ok"]
        good, k = ((r * code) > 0).cpu().numpy(), film.said[side, i][2]
        out.append(next((int(q) for q in np.unique(k[use])[::-1] if (n := (use & (k == q)).sum()) >= least and (good & use & (k == q)).sum() >= right * n), None))
    return out


def median(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def sure_of_rig(e):
    """Where the cameras stand may be known poorly: too little stood still or was in focus. That they disagree is then the rig's fault, not the
    recording's. A good fit ends within 0.05 of a cell and a few millimetres of where it began, a poor one three and twenty times as far."""
    return (e.get("settled") or {}).get("after", 1.0) < 0.08 and all(m["mm"] < 25 for m in (e.get("moved") or {}).values())


OF_A_FACE = ("takes_the_light", "solid_face")
GAP = 0.02  # of all that has dots, the most that may lack them in one piece. Bare shiny floor and dark corners of real rooms reached 0.012, a face pasted over 0.037
LIT = 0.1  # the least of a picture that the light must reach to say anything of it


def coloured(e):
    """Whether both cameras see the issued colours. Dots that are too blurred to read are then no proof against a recording"""
    return bool(e.get("scene")) and min(e["scene"]["lit"].values()) >= LIT


def of_scene(e, add):
    """What holds for any scene, whatever is in it"""
    s = e.get("scene")
    if not s:
        why = "Too short to follow the issued colours."
        add("follows_light", None, None, why)
        return add("solid_scene", None, None, why)
    part, flat, gone = min(s["lit"].values()), s["sheet"], s["lost"]
    # something close by hides a few patches of the wall behind it from one camera; what both miss, no place of a camera explains
    hole = gone["both"] >= 4 or max(gone["left"], gone["right"]) >= 12 or max(s.get("holes", {}).values(), default=0) >= tints.HOLE
    e["gap"] = median([r.get("gap") for r in e.get("slots", [])]) or 0.0
    # pieces without the light are looked for only where the scene is known in 3D; not to have looked is not to have found none
    searched = "holes" in s
    add("follows_light", True if part >= LIT and not hole and e["gap"] < GAP and (searched or e["status"] != "ok") else None, None,
        "Too little of the picture could be followed: the projector's light missed it, or it moved all the time." if part < LIT else "Some of the projector's light is missing: it fell on a screen, on glass or on something black, or something was pasted over the picture." if hole
        else "The dots are missing in one part of the picture and there all around it: it moved too fast, gives light of its own, or was painted over." if e["gap"] >= GAP
        else "%.0f%% of the picture is lit by the projector%s" % (100 * part, ", and all of it changes colour as issued." if searched else " and changes colour as issued. Whether a piece was pasted over the rest could not be checked."))
    # patches are coarse and see the whole room; dots see what is sharp, a hundred times finer: a bent print measured 0.003
    e["relief"] = median([r.get("relief") for r in e.get("slots", [])]) if e.get("rig_sure") else None
    deep = bool(flat and part >= LIT and flat["typical"] > 0.03 and flat["off"] > 0.2) or (e["relief"] or 0) > 0.01
    add("solid_scene", True if deep else None, None,
        "The scene has real depth, so it is not a picture of one." if deep else "Too little of the scene was seen by both cameras to know its depth." if part < LIT or not flat
        else "The scene is nearly flat, as a wall is, or a picture of a scene.")


def judge(e):
    """The signals of a projected recording, in the shape of checks.signals(). The verdict rests on those that hold for any scene; what is said of a face is
    an extra for when there is one, and not counted"""
    out = []

    def add(name, result, power, detail):
        out.append(dict(name=name, **({} if name not in OF_A_FACE else dict(counted=False)), result={True: "supports", False: "contradicts", None: "not_enough_evidence"}[result], strength=None if power is None else dict(p_value=10.0 ** -min(power, 300), power=round(power)), detail=detail))

    if e["status"] != "ok":
        add("projected_pattern", False if e["status"] == "no_pattern" and not coloured(e) else None, None,
            "The dots are too blurred to read in one of the cameras." if e["status"] == "no_pattern" and coloured(e) else "The issued pattern was not found in %s." % " or ".join(f"the {c} camera" for c in SIDES if e["lag_ms"][c] is None) if e["status"] == "no_pattern" else "Too short to read the pattern.")
        of_scene(e, add)
        return out
    rows = e["slots"]
    say = {"left": "left", "right": "right"}
    share, power = {}, {}
    for c in SIDES:
        good = [r[c] for r in rows if r[c]["n"] >= 200]
        share[c] = median([g["right"] / g["n"] for g in good])
        power[c] = sum(shape.tosses(g["right"], g["n"]) for g in good)
    e["share"], e["power"] = share, power
    follows = [share[c] is not None and share[c] > 0.8 for c in SIDES]
    add("projected_pattern", True if all(follows) else False if any(s is not None and s < 0.6 for s in share.values()) else None, min(power.values()),
        "Both cameras follow the issued pattern, spot by spot." if all(follows) else "Too few dots could be read." if None in share.values() else "The dots in %s are not the ones issued." % " or ".join(f"the {c} camera" for c in SIDES if share[c] < 0.6) if min(share.values()) < 0.6 else "Both cameras show the dots only in part." if not any(follows) else "%s shows the dots only in part." % " and ".join(f"the {c} camera" for c in SIDES if share[c] <= 0.8).capitalize())
    # in pixels of parallax: the same error is many more millimetres on a far wall than on a face
    apart, mm = median([r.get("apart_px") for r in rows]), median([r.get("apart_mm") for r in rows])
    e["apart_px"], e["apart_mm"] = apart, mm
    # one place for each camera must explain the whole recording
    slots = (e.get("settled") or {}).get("slots", [])
    e["rig_sure"] = sure_of_rig(e)
    e["steady"] = sum(v is None or v > 0.25 for _, v in slots) < 2
    turned = {c: m["degrees"] for c, m in ({} if e.get("own_rig") else e.get("moved") or {}).items() if m["degrees"] >= 0.15 or m["mm"] >= 2}
    since = " %s had turned %.1f° since it was measured, which was corrected." % (max(turned, key=turned.get).capitalize() + " camera", max(turned.values())) if turned else ""
    add("one_shape", None if apart is None or not e["rig_sure"] or 2.5 <= apart < 5 or apart < 2.5 and not e["steady"] else apart < 2.5, None,
        "Too little of the scene was seen by both cameras." if apart is None else "Too little stood still and in focus to work out where the cameras stand." if not e["rig_sure"] else "A camera moved, or its picture changed, part way through." if apart < 2.5 and not e["steady"]
        else "Each camera alone finds the same 3D scene, to %s." % ("%.0f mm" % max(mm * e["unit_m"], 1) if e.get("unit_m") and all(follows) else "%.1f%% of its distance" % (100 * median([r.get("apart_part") for r in rows]))) + since if apart < 2.5
        else "The cameras agree on the scene only roughly." if apart < 5 else "The two cameras do not show the same 3D scene.")
    of_scene(e, add)
    seen = [r for r in rows if r.get("face")]
    e["face_share"] = len(seen) / len(rows)
    if len(seen) < 0.3 * len(rows):
        return out
    body = [r for r in seen if "face_lit" in r]
    if len(body) < 0.5 * len(seen):
        why = "The projector's picture does not reach the face."
        add("takes_the_light", None, None, why)
        add("solid_face", None, None, why)
        return out
    swing = {c: median([r[c]["body_swing"] / max(r[c]["swing"], 0.05) for r in body if r[c]["body_swing"] is not None]) for c in SIDES}
    e["face_lit"], e["face_swing"] = median([r["face_lit"] for r in body]), swing
    e["bent_mm"], e["plane_mm"] = median([r["off"]["bent"] for r in body if "off" in r]), median([r["off"]["plane"] for r in body if "off" in r])
    swings = min((v for v in swing.values() if v is not None), default=0.0)
    e["under"] = median([float(np.mean(r["under"])) for r in body if r.get("under")])
    tint = min((v for v in (e.get("face_tint") or {}).values() if v is not None), default=None)
    # a rig that is known poorly, or a pattern that is hardly followed, accuses nobody
    fair = e["rig_sure"] and all(follows)
    if not fair and not (e["face_lit"] > 0.6 and swings > 0.5):
        takes, why = None, "The face could not be measured well enough to say."
    elif (e["face_lit"] < 0.35 or swings < 0.3) and (tint is None or tint >= TINTED) and not (e["under"] or 0) >= 0.6:
        # out of focus the dots are gone from a real face too, but then from the chest below it as well, and the colours are still there
        takes, why = None, "The projector's colours fall on the face, but its dots are too blurred there to read." if tint is not None and tint >= 0.5 else "The pattern is only partly seen on the face."
    elif e["face_lit"] < 0.35 or swings < 0.3:
        takes, why = False, "The pattern does not light the face, as with a display or a pasted-in face."
    elif e["face_lit"] > 0.6 and swings > 0.5:
        takes, why = True, "The pattern falls on the face as it does on the room."
    else:
        takes, why = None, "The pattern is only partly seen on the face."
    add("takes_the_light", takes, None, why)
    b = e["bent_mm"]
    if not fair and (b is None or b <= 3.5):
        add("solid_face", None, None, "The face could not be measured well enough to know its shape.")
    elif takes is None and e["face_lit"] < 0.35:
        add("solid_face", None, None, "Too little of the face was measured to know its shape.")
    elif takes is False or b is None:
        add("solid_face", None if b is None or b >= 2.0 else False, None, "The face is flat or a bent sheet, as a picture is." if b is not None and b < 2.0 else "Too little of the face was measured to know its shape.")
    else:
        add("solid_face", True if b > 3.5 else False if b < 2.0 else None, None,
            "The face has a head's shape in 3D, so it is not a picture." if b > 3.5 else "The face is flat or a bent sheet, as a picture is." if b < 2.0 else "The face's shape could not be told from a bent picture.")
    return out


def load(bundle, slots):
    """Both cameras' frames of a bundle and their times, seconds on the recorder's clock"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from shared import fast

    manifest = json.load(open(bundle + "/manifest.json"))
    blocks = fast.index(manifest)
    zero = min(s["t_ms"] for s in slots)
    frames, times = {}, {}
    for side, init, video in (("left", "init", "video"), ("right", "init2", "video2")):
        commits = sorted((b for b in blocks.values() if b["kind"] == "commit" and any(l["rel"] == video for l in b["links"])), key=lambda b: b["seq"])
        part = lambda b, rel: next((manifest["files"].get(l["id"]) for l in b["links"] if l["rel"] == rel), None)
        path = f"{bundle}/work/{side}.mp4"
        os.makedirs(bundle + "/work", exist_ok=True)
        with open(path, "wb") as f:
            for name in [part(b, init) for b in commits if part(b, init)][:1] + [part(b, video) for b in commits]:
                assert name and "/" not in name
                f.write(open(f"{bundle}/parts/{name}", "rb").read())
        cap = cv2.VideoCapture(path)
        got = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            got.append(im)
        cap.release()
        n = min(len(got), len(commits))
        frames[side], times[side] = got[:n], [(b["data"]["t_start_ms"] - zero) / 1000 for b in commits[:n]]
    return frames, times, zero


def rig_from(film, measured=None, note=lambda *a: print(*a, flush=True), **known):
    """Where cameras and projector stand, from the recording itself; what was measured beforehand serves only where that says too little"""
    import online

    try:
        G = online.rig_of(film, note=note, **known)
    except (Exception, SystemExit) as x:
        print("not from the recording:", repr(x), flush=True)
        G = None
    if G is None:
        film.own = None
        return measured
    return G


def look_around(e, rig, film, look, path, moments, note=lambda *_: None):
    """What the colours say of the scene, the scene in 3D at `path`, and from both together which pieces of the pictures the light should have reached"""
    G, sure, points = rig.G, sure_of_rig(e), []
    e["scene"] = tints.scene(G if sure else None, film)
    if path:
        try:
            import room

            shape.let_go()
            by = slots_of(film)
            seen = [k for k in sorted(by) if {c for c, _, _ in by[k]} == set(SIDES) and k >= 1]
            e["room"] = room.build(path, G, film, by, seen[:: max(2, -(-len(seen) // moments))], note, points)
        except Exception as x:  # a recording is judged without it too
            print("no room:", repr(x), flush=True)
    if e["scene"]:
        # what is sharp is known better, and in plain things too, from the dots
        dots = [(film.starts[k], shape.points(rig, v["inv"])[v["ok"]]) for k, v in look.items()] if points and look else []
        points = [(t, np.concatenate([X, min(dots, key=lambda d: abs(d[0] - t))[1]])) for t, X in points] if dots else points
        tints.explain(e["scene"], G, points if sure else [])
        e["face_tint"] = tints.on_face(e["scene"], film.faces, film.frames["left"][0].shape[1])


def run(job, note=lambda *_: None):
    slots = job["slots"]
    frames, times, zero = load(job["bundle"], slots)
    with open(job["bundle"] + "/manifest.json") as f:
        opened = next(b["block"]["data"] for b in json.load(f)["blocks"] if b["block"]["kind"] == "open")
    film = Film(frames, times, [((s["t_ms"] - zero) / 1000, bytes.fromhex(s["seed"])) for s in slots], int(opened["slot_ms"]))
    G = rig_from(film, job.get("calibration"), lenses=job.get("lenses"), learn=job.get("learn", False))
    if not G:
        import online

        there = [online.present(film, c) for c in SIDES]
        absent, there = any(v is False for v in there), all(there)
        s = tints.scene(None, film)
        if s:
            tints.explain(s, None, [])
        e = dict(status="not_measured", scene=s, face_share=max(len(find_faces(film)[c][0]) / max(1, len(frames[c]) // 6) for c in SIDES))
        absent = absent and not coloured(e)
        e["signals"] = [dict(name="projected_pattern", result="contradicts" if absent else "not_enough_evidence", strength=None,
                                                         detail="The issued pattern is there, but too little stood still to work out where the cameras stand." if there else "The issued pattern was not found in the pictures." if absent else "The dots are too blurred to read." if coloured(e) else "Too short to find the issued pattern in.")]
        of_scene(e, lambda name, result, _, detail: e["signals"].append(dict(name=name, result="supports" if result else "not_enough_evidence", strength=None, detail=detail)))
        return e
    e, look, rig = examine(G, film, note=note)
    if job.get("calibration") and film.own is not None and not sure_of_rig(e):
        # too little to go by for where the rig stands, but enough for the delays: then the measurement has to do
        film.kept.clear()
        e, look, rig = examine(job["calibration"], film, note=note)
        e["own_rig"] = False
    if e.get("newest"):
        e["newest"] = [None if k is None else slots[k]["index"] for k in e["newest"]]
    look_around(e, rig, film, look, job.get("shape") if look else None, ROOM, note)
    e["signals"] = judge(e)
    e["lenses"] = G.get("lenses") if film.own is not None else None
    e["lens"] = {c: dict(width=g["size"][0], height=g["size"][1], intrinsics=dict(fx=g["K"][0][0], fy=g["K"][1][1], cx=g["K"][0][2], cy=g["K"][1][2])) for c in SIDES for g in [rig.G[c]]}
    for q in (e["scene"] or {}).get("stretches", []):
        q["at"] = [round(v * 1000 + zero, 1) for v in q["at"]]
    e["at_ms"] = [round(t * 1000 + zero, 1) for t in times["left"]]
    return e


if __name__ == "__main__":
    job = json.load(open(sys.argv[1]))
    e = run(job)
    json.dump(e, open(job["out"], "w"))
    print(e["status"], [s["name"] + " " + s["result"] for s in e["signals"]])
