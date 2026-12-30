"""The best of both fits in one scene, made on the same solve: fit.py's head, whose mouth opens, on net.py's body, which has arms.

.venv-scene: join.py FOLDER [room=net]      after netexport.py and export.py. Writes both/scene.json, scene.bin and the mirror's
pictures. The room is fit.py's unless told otherwise.
"""

import json
import os
import shutil
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(sys.path[0], "scene"))

import numpy as np

HEAD, BODY = 0.35, 0.5  # a piece's share in the head from which the old one stays, and up to which the new one does: they overlap at the neck
FACE = ("jaw", "oris", "tongue", "levator", "special", "orbic", "oculi", "risor", "eye", "tempor")


def split(scene, data):
    """Room and person as rows of bytes, and what follows them"""
    a = scene["room"]["count"] * scene["room"]["size"]
    b = a + scene["person"]["count"] * scene["person"]["size"]
    rows = lambda d, p: np.frombuffer(d, np.uint8).reshape(-1, p["size"])
    return rows(data[:a], scene["room"]), rows(data[a:b], scene["person"]), data[b + b % 2 :]


def join(old, new, head, body, room="fit", back=None):
    """(scene, bytes) of two scenes given the same way, with the pieces to take of the old person and of the new one;
    back are pieces of the new one drawn in the view from the side alone"""
    (a, ab), (b, bb) = old, new
    assert len(a["t"]) == len(b["t"]) and abs(a["unit_m"] - b["unit_m"]) < 1e-3
    (ra, pa, _), (rb, pb, paths) = split(*old), split(*new)
    s = {k: v for k, v in a.items() if k != "arm"} | dict(nodes=b["nodes"], light_body=b["light_person"], person_seen=b["person_seen"], joined=True, **({"whole": True} if b.get("whole") else {}))
    if "arm" in a:
        s["towards"] = a["arm"]["of"]  # which side of the phone lights the head
    if room == "net":
        s |= {k: b[k] for k in ("room", "light_room", "wall") if k in b}
        ra = rb
    s["person"] = a["person"] | dict(count=int(head.sum()))
    s["body"] = b["person"] | dict(count=int(body.sum()))
    if back is not None and back.any():
        s["body"] |= dict(count=int(body.sum() + back.sum()), back=int(back.sum()))  # they come last
    # each number is of its own fit's kept-out frames; the joined scene has none of its own
    s["held_out_db"] = dict(room=(b if room == "net" else a)["held_out_db"]["room"], person=min(f["held_out_db"]["person"] for f, of in ((a, head), (b, body)) if of.any() or not head.any() and not body.any()))
    data = ra.tobytes() + pa[head].tobytes() + pb[body].tobytes() + (b"" if back is None else pb[back].tobytes())
    return s, data + b"\0" * (len(data) % 2) + paths


def places(rows, p):
    x = rows[:, :6].copy().view("<u2") / 65535
    return x * (np.array(p["high"]) - p["low"]) + p["low"]


def turned(q):
    from scipy.spatial.transform import Rotation as Ro

    return Ro.from_quat(np.array(q)[[1, 2, 3, 0]]).as_matrix()


def posed(rows, s, j):
    """The old person's pieces at moment j, as viewer/scene.js puts them, without the arm that goes with the phone"""
    b = rows[:, 18 : 18 + 3 * s["shapes"]].copy().view(np.int8).reshape(len(rows), s["shapes"], 3) / 127 * s["person"]["reach"]
    x = places(rows, s["person"]) + np.einsum("a,nak->nk", np.array(s["coef"][j]), b)
    f = rows[:, 17:18] / 255
    return (1 - f) * (x @ turned(s["qh"][j]).T + s["th"][j]) + f * (x @ turned(s["qt"][j]).T + s["tt"][j])


def choose(w, old, new):
    """Which pieces of the old person are head, and which of the new one are not: by the bones of the nearest skin"""
    from lay import HEAD as OF_HEAD
    from skin import Body

    (a, ab), (b, bb) = old, new
    if b.get("whole") or not os.path.exists(w + "/views/body.npz"):  # with a head of its own, or no bones to part them by: the new person whole
        return np.zeros(a["person"]["count"], bool), np.ones(b["person"]["count"], bool)
    B, T, f0 = Body(w + "/views/body.npz"), np.array(b["nodes"]["times"]), a["unit_m"]
    of = np.array([n.startswith(OF_HEAD) for n in B.names])
    pa, pb = split(a, ab)[1], split(b, bb)[1]
    t = np.array(a["t"])
    seen = np.flatnonzero(np.array(b["person_seen"]) > 0.5)
    if not len(seen):
        return np.zeros(a["person"]["count"], bool), np.ones(b["person"]["count"], bool)
    share = []
    for j in seen[np.linspace(0, len(seen) - 1, 9).astype(int)]:
        i = int(np.abs(T - t[j]).argmin())
        j = int(np.abs(t - T[i]).argmin())
        share.append(B.share(B.at(i)[1], posed(pa, a, j) * f0)[0][:, of].sum(1))
    head = np.median(share, 0) > HEAD
    if "arm" in a:
        head &= pa[:, 18 + 3 * a["shapes"]] == 0
    return head, B.share(B.tree, places(pb, b["person"]) * f0)[0][:, of].sum(1) <= BODY


def backing(w, old, new, head, body, under=0.003, paler=0.1):
    """The new person's hair, skull and ears: no camera saw the old head from the side, and there one looks between its strands. Only what lies
    under the old head's surface or beside it, since the old face stays the one to look at, and nothing paler than
    what is around it in either head: at the outline a piece can have taken the wall's colour"""
    from scipy.spatial import cKDTree
    from skin import Body

    none = np.zeros(len(body), bool)
    if not head.any() or not os.path.exists(w + "/views/body.npz"):
        return none
    (a, _), (b, _) = old, new
    B, f0, pa, pb = Body(w + "/views/body.npz"), b["unit_m"], split(*old)[1][head], split(*new)[1]
    x, T, t = places(pb, b["person"]) * f0, np.array(b["nodes"]["times"]), np.array(a["t"])
    share = B.share(B.tree, x)[0]
    J = np.flatnonzero(~body & (share[:, [n.startswith(FACE) for n in B.names]].sum(1) < 0.25) & (pb[:, 9] > 25))
    solid, seen = pa[:, 9] > 100, np.flatnonzero(np.array(b["person_seen"]) > 0.5)
    if len(J) < 100 or solid.sum() < 100:
        return none
    # which way the face looks at rest: from the middle of the head to the eyes, level with the neck
    of = lambda *n: B.rest[np.isin(B.b[np.arange(len(B.b)), B.w.argmax(1)], [k for k, c in enumerate(B.names) if c.startswith(n)])].mean(0)
    up = of("head") - of("neck01")
    up /= np.linalg.norm(up)
    way = of("eye") - of("head")
    way -= way @ up * up
    way /= np.linalg.norm(way)
    flat = np.stack([up, np.cross(up, way)], 1)
    deep = []
    for j in seen[np.linspace(0, len(seen) - 1, 5).astype(int)]:
        i = int(np.abs(T - t[j]).argmin())
        y = B.back(posed(pa[solid], a, int(np.abs(t - T[i]).argmin())) * f0, i)[0]
        d, k = cKDTree(y @ flat).query(x[J] @ flat, 16, workers=-1)
        beside = d[:, 7] > 0.01  # the old head has nothing there
        deep.append(np.where(beside, (of("head") - x[J]) @ way, np.median(y[k] @ way, 1) - x[J] @ way))
    keep = np.median(deep, 0) > under
    J = J[keep]
    if len(J) < 100:
        return none
    bright = lambda rows: rows[:, 14:17].mean(1) / 255 * 1.5 - 0.25
    light, own = bright(pb[J]), bright(pa[solid])
    k, k_ = cKDTree(x[J]).query(x[J], 48, workers=-1)[1], cKDTree(y).query(x[J], 48, workers=-1)[1]
    J = J[light < np.minimum(np.median(light[k], 1), np.median(own[k_], 1)) + paler]
    J = J[np.sort(np.exp(pb[J, 6:9] / 255 * 16 - 12), 1)[:, 1] * f0 > 2e-4]  # thinner than a strand they are drawn as black specks
    none[J[together(np.r_[y, x[J]])[len(y) :]]] = True
    return none


def carried(rows, s, paths):
    """The new person's pieces in metres at any moment of its own, as viewer/scene.js puts them: each goes with the four nodes nearest to it at rest"""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Ro

    N, p = s["nodes"], s["body"] if "body" in s else s["person"]
    x, rest, reach = places(rows, p), np.array(N["rest"]).reshape(-1, 3), np.array(N["reach"])
    path = np.frombuffer(paths, "<i2", len(N["times"]) * len(rest) * 7).reshape(len(N["times"]), len(rest), 7).astype(float)
    to = (path[..., 4:] + 32767) / 65534 * (np.array(N["high"]) - N["low"]) + N["low"]
    d, k = cKDTree(rest).query(x, 4, workers=-1)
    g = np.exp(-0.5 * (d / reach[k]) ** 2) + 1e-6
    g = (g / g.sum(1, keepdims=True))[..., None]

    def at(i):
        R = Ro.from_quat(path[i][:, [1, 2, 3, 0]]).as_matrix()
        return (g * (np.einsum("nkab,nkb->nka", R[k], x[:, None] - rest[k]) + to[i][k])).sum(1) * s["unit_m"]

    return at


def moving(rows, s, paths):
    """The same at any time of the scene, between its moments too, and as the viewer turns them: places in metres, turns, and how much of each piece is there"""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Ro

    N, p = s["nodes"], s["body"]
    x, rest, reach, T = places(rows, p), np.array(N["rest"]).reshape(-1, 3), np.array(N["reach"]), np.array(N["times"])
    path = np.frombuffer(paths, "<i2", len(T) * len(rest) * 7).reshape(len(T), len(rest), 7).astype(float)
    to, hold = (path[..., 4:] + 32767) / 65534 * (np.array(N["high"]) - N["low"]) + N["low"], np.array(N["hold"])
    d, k = cKDTree(rest).query(x, 4, workers=-1)
    g = np.exp(-0.5 * (d / reach[k]) ** 2) + 1e-6
    g /= g.sum(1, keepdims=True)

    def at(t):
        a = int(np.clip(np.searchsorted(T, t, "right") - 1, 0, len(T) - 1))
        b = min(a + 1, len(T) - 1)
        f = float(np.clip((t - T[a]) / (T[b] - T[a]), 0, 1)) if b > a else 0.0
        q = path[a, :, :4] * (1 - f) + path[b, :, :4] * f
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        R = Ro.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        c = to[a] * (1 - f) + to[b] * f - np.einsum("nab,nb->na", R, rest)
        A, turn = np.zeros((len(x), 3, 3)), np.zeros((len(x), 4))
        y = np.zeros((len(x), 3))
        for e in range(4):
            v = q[k[:, e]]
            A += g[:, e, None, None] * R[k[:, e]]
            y += g[:, e, None] * c[k[:, e]]
            turn += (g[:, e] * np.where((v * turn).sum(1) < 0, -1, 1))[:, None] * v
        there = [(rows[:, 17] >> 2 * int(hold[m]) & 3) / 3 for m in (a, b)]
        return (np.einsum("nab,nb->na", A, x) + y) * s["unit_m"], turn / np.linalg.norm(turn, axis=1, keepdims=True), there[0] * (1 - f) + there[1] * f

    return at


def groups(x, wide, link=0.012, widths=1.5):
    """Pieces that hang together, each reaching as far as it is wide: a number for each"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    tree, far = cKDTree(x), np.flatnonzero(wide > link / 2)
    near = tree.query_ball_point(x[far], link / 2 + widths * wide[far], workers=-1)
    of = np.concatenate([tree.query_pairs(link, output_type="ndarray"), np.c_[np.repeat(far, [len(q) for q in near]), np.concatenate([*near, []]).astype(int)]])
    return connected_components(coo_matrix((np.ones(len(of)), of.T), (len(x), len(x))), False)[1]


def lone(x, wide, solid, ring=0.025, most=0.15):
    """Which pieces are part of a small pile with hardly anything around it: a few wisps may bridge the gap, so it is no patch adrift"""
    from scipy.spatial import cKDTree

    of, tree = groups(x, wide, 0.008, 1), cKDTree(x)
    own = np.bincount(of, solid)
    mid = np.stack([np.bincount(of, solid * x[:, k]) for k in range(3)], 1) / np.maximum(own, 1e-12)[:, None]
    far = np.zeros(len(own))
    np.maximum.at(far, of, np.linalg.norm(x - mid[of], axis=1))
    out = np.zeros(len(own), bool)
    for g in np.flatnonzero((own > 3e-4) & (far < 0.03)):
        near = np.array(tree.query_ball_point(mid[g], far[g] + ring))
        out[g] = solid[near][of[near] != g].sum() < most * own[g]
    return out[of]


def adrift(rows, s, paths, spared, gap=0.008, small=0.1, looks=9):
    """Which pieces to hide while the phone is held one way, (pieces, holds): small patches that then mostly float beside the body. A hand laid on
    the hip leaves some of its skin there, and that stays behind when the hand goes"""
    from scipy.spatial import cKDTree

    at, hold = carried(rows, s, paths), np.array(s["nodes"]["hold"])
    size = np.sort(np.exp(rows[:, 6:9] / 255 * 16 - 12), 1)[:, ::-1] * s["unit_m"]
    out = np.zeros((len(rows), 4), bool)
    for h in np.unique(hold[hold < 4]):
        there = rows[:, 9] / 255 * ((rows[:, 17] >> (2 * h)) & 3) / 3
        on = np.flatnonzero(there > 0.15)
        seen, loose = np.flatnonzero(hold == h), np.zeros(len(on))
        seen = seen[np.unique(np.linspace(0, len(seen) - 1, looks).astype(int))]
        if len(on) < 1000:
            continue
        wide = size[on, 1]
        solid = 2 * np.pi * size[on, 0] * wide * there[on]
        for i in seen:
            x = at(i)[on]
            of, stray = groups(x, wide), lone(x, wide, solid)
            low, high = np.full((of.max() + 1, 3), np.inf), np.full((of.max() + 1, 3), -np.inf)
            np.minimum.at(low, of, x - wide[:, None])
            np.maximum.at(high, of, x + wide[:, None])
            little = np.linalg.norm(high - low, axis=1) < small  # as far as it goes: how many lie on top of each other says nothing
            main = ~little[of]
            if main.any() and not main.all():
                d, k = cKDTree(x[main]).query(x[~main], workers=-1)
                free = np.full(len(little), np.inf)
                np.minimum.at(free, of[~main], d - 1.5 * wide[~main] - 1.5 * wide[main][k])
                stray[~main] |= free[of[~main]] > gap
            loose += stray
        out[on, h] = loose > len(seen) / 2
    return out & ~spared[:, None]


def together(x, link=0.008):
    """Which points hang together with most of the others, going from one to the next in steps of at most link"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not len(x):
        return np.zeros(0, bool)
    of = cKDTree(x).query_pairs(link, output_type="ndarray")
    group = connected_components(coo_matrix((np.ones(len(of)), of.T), (len(x), len(x))))[1]
    return group == np.bincount(group).argmax()


def limbs(B, x):
    """Which part of the body each place at rest belongs to: 0 trunk, 1 and 2 the arms, 3 neck and head"""
    from lay import HEAD as OF_HEAD

    W = B.share(B.tree, x)[0]
    part = lambda *b, side="": np.array([q.startswith(b) and q.endswith(side) for q in B.names])
    arm = [W[:, part("upperarm", "lowerarm", "wrist", "finger", "metacarpal", side=q)].sum(1) for q in (".L", ".R")]
    head = W[:, part("neck", *OF_HEAD)].sum(1)
    return np.where(head > 0.1, 3, np.where(arm[0] > 0.5, 1, np.where(arm[1] > 0.5, 2, 0)))


def in_phone(B, x, to, Z, hold, most=12, slack=0.003):
    """Which places at rest lie inside the phone, or have it between them and the skin `x` they were lifted off, in a third of the instants in which it is held each way: (places, 4).
    `Z`: poses.npz; `hold`: the way at every instant"""
    from bodyfit import HALF, MIDDLE, THICK

    out, known = np.zeros((len(x), 4), bool), Z["seen"].max(0) >= 12
    W, middle = B.share(B.tree, x)[0] if len(x) else None, np.array(MIDDLE.get(str(Z["cams"][0]), (0.0, 0.0)))
    for h in range(4 if len(x) else 0):
        I = np.flatnonzero(known & (hold == h))
        if len(I) < 5:
            continue
        I, inside = I[np.unique(np.linspace(0, len(I) - 1, most).astype(int))], np.zeros(len(x))
        for i in I:
            a, b = ((B.forth(W, q, i)[0] - Z["C"][0][i]) @ Z["R"][0][i] for q in (x, to))
            hit = np.zeros(len(x), bool)
            for f in np.linspace(0, 1, 6):  # nothing is lifted by more than five times the phone's thickness
                y = a + f * (b - a)
                hit |= (np.abs(y[:, :2] - middle) < np.array(HALF) + slack).all(1) & (y[:, 2] < slack) & (y[:, 2] > -THICK - slack)
            inside += hit
        out[:, h] = inside > len(I) / 3
    return out


def boxed(rows, p, low, high):
    """The same pieces with their places told within another box"""
    out = rows.copy()
    out[:, :6] = ((places(rows, p) - low) / (high - low) * 65535).round().clip(0, 65535).astype("<u2").view(np.uint8).reshape(-1, 6)
    return out


def usual(x, c, part, at, of, cell=0.01, k=40):
    """The middle colour of the same limb about each place: the outermost pieces have some of the wall behind them, and an average would too.
    A sleeve goes round an arm and ends at one height, so on the arms, straight at rest, a step along counts as much as four around"""
    from scipy.spatial import cKDTree

    out = np.zeros((len(at), 3))
    for a in np.unique(of):
        i, j = np.flatnonzero(part == a), np.flatnonzero(of == a)
        _, to = np.unique(np.floor(x[i] / cell).astype(int), axis=0, return_inverse=True)
        many = np.bincount(to.ravel())
        mean = lambda v: np.stack([np.bincount(to.ravel(), v[i, q]) for q in range(3)], 1) / many[:, None]
        y, tone = mean(x), mean(c)
        far = np.eye(3)
        if a in (1, 2):
            axis = np.linalg.svd(at[j] - at[j].mean(0), full_matrices=False)[2][0]
            far += 3 * np.outer(axis, axis)
        d, q = cKDTree(y @ far).query(at[j] @ far, range(1, min(k, len(y)) + 1), workers=-1)
        g = np.exp(-0.5 * (d / np.maximum(d[:, :1] + 0.01, 0.02)) ** 2)
        for e in range(3):
            v = tone[q, e]
            o = np.argsort(v, 1)
            up = np.cumsum(np.take_along_axis(g, o, 1), 1)
            out[j, e] = np.take_along_axis(v, np.take_along_axis(o, (up >= up[:, -1:] / 2).argmax(1)[:, None], 1), 1)[:, 0]
    return out


def between(x, part, at, of, step=0.02, least=5):
    """Which places on the arms, straight at rest, lie between skin filmed further up and further down"""
    out = np.zeros(len(at), bool)
    for a in (1, 2):
        i, j = part == a, np.flatnonzero(of == a)
        if i.sum() < least or len(j) < 3:
            continue
        mid = at[j].mean(0)
        axis = np.linalg.svd(at[j] - mid, full_matrices=False)[2][0]
        cell, many = np.unique(np.floor((x[i] - mid) @ axis / step), return_counts=True)
        cell = cell[many >= least]
        if len(cell):
            h = (at[j] - mid) @ axis / step
            out[j] = (h > cell[0]) & (h < cell[-1] + 1)
    return out


def of_face(B, x):
    """Which places at rest belong to the face: from the brows down, and no further back than the cheeks"""
    of = lambda *n: B.rest[np.isin(B.b[np.arange(len(B.b)), B.w.argmax(1)], [k for k, c in enumerate(B.names) if c.startswith(n)])]
    if not len(of("eye")) or not len(of("neck")):
        return np.ones(len(x), bool)
    up = of("head").mean(0) - of("neck").mean(0)
    up /= np.linalg.norm(up)
    way = of("eye").mean(0) - of("head").mean(0)
    way -= way @ up * up
    way /= np.linalg.norm(way)
    d = x - of("eye").mean(0)
    return (d @ way > -0.04) & (d @ up < 0.05) | (B.share(B.tree, x)[0][:, [q.startswith(FACE) for q in B.names]].sum(1) > 0.25)


def five(old, new):
    """Moments at which the head was filmed, spread over the recording: of the old scene, and the skeleton's"""
    (a, _), (b, _) = old, new
    T, t, seen = np.array(b["nodes"]["times"]), np.array(a["t"]), np.flatnonzero(np.array(b["person_seen"]) > 0.5)
    I = [int(np.abs(T - t[j]).argmin()) for j in (seen[np.linspace(0, len(seen) - 1, 5).astype(int)] if len(seen) else ())]
    return [(int(np.abs(t - T[i]).argmin()), i) for i in I]


def at_rest(B, old, new, head):
    """The solid pieces of the old head where the new skeleton has them at rest, in the middle of five moments, their colours, and how far each goes with the trunk"""
    pa, when = split(*old)[1][head], five(old, new)
    pa = pa[pa[:, 9] > 90]
    if len(pa) < 100 or not when:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.median([B.back(posed(pa, old[0], j) * new[0]["unit_m"], i)[0] for j, i in when], 0), pa[:, 14:17].astype(float), pa[:, 17] / 255


def donors(B, x, whose, rest, trunk):
    """Which piece of the head each of these places goes with: on the skull always one that turns with the head, though filmed skin of the neck be nearer"""
    from lay import HEAD as OF_HEAD
    from scipy.spatial import cKDTree

    skull, free = B.share(B.tree, x)[0][:, [q.startswith(OF_HEAD) and not q.startswith("neck") for q in B.names]].sum(1) > 0.5, np.flatnonzero(trunk < 0.2)
    out = whose.copy()
    if len(free) and skull.any():
        out[skull] = free[cKDTree(rest[free]).query(x[skull], workers=-1)[1]]
    return out


def on_head(B, old, new, head, rows, p, whose):
    """The other way: pieces given at rest (`rows` of the body, in its box `p`) as pieces of the old head, each moving and lit as the solid piece `whose` of it.
    The head is turned by a fit of its own, and what goes by the skeleton is left behind where the two differ. Gives rows and their places"""
    from scipy.spatial.transform import Rotation as Ro

    a, f0 = old[0], new[0]["unit_m"]
    pa = split(*old)[1][head]
    out = pa[pa[:, 9] > 90][whose].copy()
    x, f = places(rows, p) * f0, out[:, 17].astype(float)[:, None, None] / 255
    b = out[:, 18 : 18 + 3 * a["shapes"]].copy().view(np.int8).reshape(len(out), a["shapes"], 3) / 127 * a["person"]["reach"]
    W, own, y, turn = B.share(B.tree, x)[0], turned_all(rows[:, 10:14].copy().view(np.int8)), [], 0
    for j, i in five(old, new):
        z, q = B.forth(W, x, i)
        M = (1 - f) * turned(a["qh"][j]) + f * turned(a["qt"][j])
        c = (1 - f[..., 0]) * np.array(a["th"][j]) + f[..., 0] * np.array(a["tt"][j])
        y.append(np.linalg.solve(M, (z / f0 - c)[..., None])[..., 0] - np.einsum("a,nak->nk", np.array(a["coef"][j]), b))
        turn = turn + np.linalg.solve(M, turned_all(q) @ own)
    u, _, v = np.linalg.svd(turn)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]
    out[:, 6:10], out[:, 14:17] = rows[:, 6:10], rows[:, 14:17]
    out[:, 10:14] = (Ro.from_matrix(u @ v).as_quat()[:, [3, 0, 1, 2]] * 127).round().astype(np.int8).view(np.uint8)
    out[:, -2:] = 0  # filmed from no side
    return out, np.median(y, 0)


def turned_all(q):
    from scipy.spatial.transform import Rotation as Ro

    return Ro.from_quat(np.asarray(q, float)[:, [1, 2, 3, 0]]).as_matrix()


def healed(B, rows, p, unit, phone=None, head=None, reach=0.07, step=0.004, bare=0.006):
    """Rows for the skin no picture showed, and for each the piece of the head nearest to it, or -1 where one of the body is nearer. Filled is where filmed skin is not far, or an arm was filmed on both sides of the gap: one filmed from one side alone is a row of flakes from the other.
    Each lies on the skeleton's skin, as far off it as the clothes beside it do, in the colours beside it, and is there whenever its neighbours are.
    `phone`: poses.npz and the way of holding at every instant, for what in_phone() leaves out"""
    from lay import sample
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Ro

    x, tone, bits = places(rows, p) * unit, rows[:, 14:17].astype(float), rows[:, 17]
    J = np.flatnonzero((rows[:, 9] > 90) & (bits > 0))
    if len(J) < 200:
        return rows[:0], J[:0]
    head = head if head is not None and len(head[0]) else None
    if head is not None:  # the head fitted by itself, which is there whenever the person is
        J = np.r_[J, len(x) + np.arange(len(head[0]))]
        x, tone, bits = np.r_[x, head[0]], np.r_[tone, head[1]], np.r_[bits, np.full(len(head[0]), 255, np.uint8)]
    tri, bary, n = sample(B, step)
    at = np.einsum("mk,mkj->mj", bary, B.rest[tri])
    skin = np.zeros(len(B.rest), bool)
    skin[B.skin] = True
    part = limbs(B, at)
    ok = skin[tri].all(1) & ((part < 3) | (head is not None) & ~of_face(B, at))  # the hair is filled too, but the old face stays the one to look at
    at, n, part = at[ok], n[ok], part[ok]
    own_part = limbs(B, x[J])

    def about(j):
        """The 64 of these pieces nearest to each place: how far above its skin, how far along it, and the nearest of its own limb"""
        k = j[cKDTree(x[J[j]]).query(at, range(1, min(64, len(j)) + 1), workers=-1)[1]]
        d = x[J][k] - at[:, None]
        up = np.einsum("mkj,mj->mk", d, n)
        along = np.linalg.norm(d - up[..., None] * n[:, None], axis=2)
        same = own_part[k] == part[:, None]
        # what covers a place lies on this side of the limb, and no arm's skin on a shirt
        return up, np.where(same & (up > -0.015) & (up < 0.045), along, 9.0), np.where(same, np.linalg.norm(d, axis=2), 9.0).min(1)

    def nearest(j, at, part):
        """Of these pieces, the nearest of its own limb"""
        out = np.zeros(len(at), int)
        for a in np.unique(part):
            i, m = j[own_part[j] == a], part == a
            out[m] = i[cKDTree(x[J][i]).query(at[m], workers=-1)[1]]
        return out

    show, done = np.zeros(len(at), np.uint8), {}
    for hold in range(4):  # held another way, other skin was filmed, and other skin is missing
        there = bits[J] >> 2 * hold & 3
        j = np.flatnonzero(there)
        if not len(j):
            continue
        if there.tobytes() not in done:
            _, along, near = about(j)
            gap = between(x[J][there > 1], own_part[there > 1], at, part)
            ok = (along.min(1) > bare) & ((near < reach) | gap | (part >= 3) & (near < 1))  # a head is closed all round
            value = np.zeros(len(at), np.uint8)
            value[ok] = np.where(gap[ok], 3, there[nearest(j, at[ok], part[ok])])
            done[there.tobytes()] = value
        show |= done[there.tobytes()] << 2 * hold
    ok = show > 0
    if not ok.any():
        return rows[:0], J[:0]
    at, n, part, show = at[ok], n[ok], part[ok], show[ok]
    up, along, near = about(np.arange(len(J)))
    g = np.exp(-0.5 * (along / np.maximum(0.6 * near, 0.006)[:, None]) ** 2) + 1e-12
    g /= g.sum(1, keepdims=True)
    to = at + n * np.clip((up * g).sum(1) - 0.002, -0.004, 0.03)[:, None]  # what was filmed stays on top
    if phone is not None:
        for hold, there in enumerate(in_phone(B, at, to, *phone).T):
            show[there] &= 255 - (3 << 2 * hold)
        to, n, part, show = to[show > 0], n[show > 0], part[show > 0], show[show > 0]
    at = to
    low, high = np.array(p["low"]), np.array(p["high"])
    where = (at / unit - low) / (high - low)
    ok = ((where >= 0) & (where <= 1)).all(1)
    out = np.zeros((int(ok.sum()), 20), np.uint8)
    out[:, :6] = (where[ok] * 65535).round().astype("<u2").view(np.uint8).reshape(-1, 6)
    wide = np.log(np.array([1.3 * step, 1.3 * step, 0.3 * step]) / unit)
    out[:, 6:9] = ((wide + 12) / 16 * 255).round()
    out[:, 9] = 235
    z = n[ok]
    a = np.cross(z, np.where(np.abs(z[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    turn = Ro.from_matrix(np.stack([a, np.cross(z, a), z], 2)).as_quat()[:, [3, 0, 1, 2]]
    out[:, 10:14] = (turn * 127).round().astype(np.int8).view(np.uint8)
    out[:, 14:17] = usual(x[J], tone[J], own_part, at[ok], part[ok]).round()
    out[:, 17] = show[ok]
    whose = J[nearest(np.arange(len(J)), at[ok], part[ok])]
    out[:, 18:20] = np.r_[rows[:, 18:20], np.zeros((len(x) - len(rows), 2), np.uint8)][whose]
    return out, np.maximum(whose - len(rows), -1)


if __name__ == "__main__":
    w, room = os.path.abspath(sys.argv[1]), "net" if "room=net" in sys.argv else "fit"
    two = []
    for f in ("fit", "net"):
        with open(f"{w}/{f}/scene.json") as j, open(f"{w}/{f}/scene.bin", "rb") as b:
            two.append((json.load(j), b.read()))
    head, body = choose(w, *two)
    s, data = join(*two, head, body, room, backing(w, *two, head, body) if head.any() else None)
    if room == "fit" and not two[1][0].get("whole") and s["body"]["size"] == 20 and os.path.exists(w + "/views/body.npz"):
        from skin import Body

        B, n = Body(w + "/views/body.npz"), s["body"]["count"] - s["body"].get("back", 0)
        a = s["room"]["count"] * s["room"]["size"] + s["person"]["count"] * s["person"]["size"]
        b = a + s["body"]["count"] * 20
        rows = np.frombuffer(data, np.uint8, n * 20, a).reshape(-1, 20).copy()
        neck = B.share(B.tree, places(rows, s["body"]) * s["unit_m"])[0][:, [k for k, q in enumerate(B.names) if q.startswith(("neck", "head"))]].sum(1) > 0.3
        gone = adrift(rows, s, data[b + b % 2 :], neck)  # at the neck they hang on to the old head, which is not among them
        rows[:, 17] &= np.bitwise_and.reduce(np.where(gone, 255 - (3 << 2 * np.arange(4)), 255), 1).astype(np.uint8)
        rows = np.r_[rows, np.frombuffer(data, np.uint8, b - a - n * 20, a + n * 20).reshape(-1, 20)]
        low, high = (f([f(B.rest, 0) / s["unit_m"] + c * 0.05 / s["unit_m"], s["body"][k]], 0) for f, c, k in ((np.min, -1, "low"), (np.max, 1, "high")))  # what is filled in lies past what was filmed
        rows = boxed(rows, s["body"], low, high)
        s["body"] |= dict(low=low.tolist(), high=high.tolist())
        held = np.array(s["nodes"]["hold"])[np.abs(np.load(w + "/times.npz")["t"][:, None] - np.array(s["nodes"]["times"])).argmin(1)]
        more, whose = healed(B, rows[:n], s["body"], s["unit_m"], (np.load(w + "/poses.npz"), held), solid := at_rest(B, *two, head))
        paths, front = data[b + b % 2 :], data[:a]
        # what lay under the old head to close it goes with it too
        rest, under = solid[0], rows[n:]
        if len(rest) and len(under):
            from scipy.spatial import cKDTree

            near = cKDTree(rest).query(places(under, s["body"]) * s["unit_m"])[1]
            rows, more, whose = rows[:n], np.r_[under, more], np.r_[near, whose]
            s["body"] |= dict(count=n, back=0)
        if len(rest) and len(more):
            whose = donors(B, places(more, s["body"]) * s["unit_m"], whose, rest, solid[2])
        hair = whose >= 0
        if hair.any():
            p, first = s["person"], s["room"]["count"] * s["room"]["size"]
            add, x = on_head(B, *two, head, more[hair], s["body"], whose[hair])
            kept, more = np.frombuffer(data[first:a], np.uint8).reshape(-1, p["size"]), more[~hair]
            low, high = np.minimum(p["low"], x.min(0)), np.maximum(p["high"], x.max(0))
            add[:, :6] = ((x - low) / (high - low) * 65535).round().clip(0, 65535).astype("<u2").view(np.uint8).reshape(-1, 6)
            front = data[:first] + boxed(kept, p, low, high).tobytes() + add.tobytes()
            s["person"] = p | dict(count=len(kept) + len(add), low=low.tolist(), high=high.tolist(), back=len(add))
        data = front + rows.tobytes() + more.tobytes()
        data += b"\0" * (len(data) % 2) + paths
        s["body"] |= dict(count=s["body"]["count"] + len(more), back=s["body"].get("back", 0) + len(more))
        print("skin no picture showed, filled from beside it", len(more), "and on the head", int(hair.sum()))
        print("patches left floating, hidden for each way of holding", gone.sum(0).tolist())
    if room == "fit" and (s.get("glass") or s.get("mirror") or s.get("wall")):
        import cv2
        from inglass import light, relit

        mask = cv2.imread(f"{w}/{room}/wallmask.png")[..., 1] if s.get("wall") else None
        a = s["room"]["count"] * s["room"]["size"]
        on_body = {}
        if s["body"]["size"] == 20 and s.get("nodes"):
            b = a + s["person"]["count"] * s["person"]["size"]
            rows, end = np.frombuffer(data, np.uint8, (s["body"]["count"] - s["body"].get("back", 0)) * 20, b).reshape(-1, 20), b + s["body"]["count"] * 20
            on_body = light(w, s, rows, mask, "body", moving(rows, s, data[end + end % 2 :]))
        s = relit(s, light(w, s, np.frombuffer(data, np.uint8, a).reshape(-1, s["room"]["size"]), mask), on_body)
    os.makedirs(w + "/both", exist_ok=True)
    for f in ("wall.jpg", "wallmask.png"):
        if os.path.exists(f"{w}/{room}/{f}"):
            shutil.copy(f"{w}/{room}/{f}", f"{w}/both/{f}")
    with open(w + "/both/scene.bin", "wb") as f:
        f.write(data)
    with open(w + "/both/scene.json", "w") as f:
        json.dump(s, f)
    print("room of", room, s["room"]["count"], "head", s["person"]["count"], "of", len(head), "body", s["body"]["count"], "of", len(body), "MB", round(len(data) / 1e6, 1))
