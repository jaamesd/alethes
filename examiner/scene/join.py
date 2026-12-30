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
    s = {k: v for k, v in a.items() if k != "arm"} | dict(nodes=b["nodes"], light_body=b["light_person"], person_seen=b["person_seen"], joined=True)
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
    s["held_out_db"] = dict(room=(b if room == "net" else a)["held_out_db"]["room"], person=min(a["held_out_db"]["person"], b["held_out_db"]["person"]))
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
    if not os.path.exists(w + "/views/body.npz"):  # no bones to part them by: the new person whole
        return np.zeros(a["person"]["count"], bool), np.ones(b["person"]["count"], bool)
    B, T, f0 = Body(w + "/views/body.npz"), np.array(b["nodes"]["times"]), a["unit_m"]
    of = np.array([n.startswith(OF_HEAD) for n in B.names])
    pa, pb = split(a, ab)[1], split(b, bb)[1]
    t = np.array(a["t"])
    seen = np.flatnonzero(np.array(b["person_seen"]) > 0.5)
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


if __name__ == "__main__":
    w, room = os.path.abspath(sys.argv[1]), "net" if "room=net" in sys.argv else "fit"
    two = []
    for f in ("fit", "net"):
        with open(f"{w}/{f}/scene.json") as j, open(f"{w}/{f}/scene.bin", "rb") as b:
            two.append((json.load(j), b.read()))
    head, body = choose(w, *two)
    s, data = join(*two, head, body, room, backing(w, *two, head, body))
    if room == "fit" and s["body"]["size"] == 20 and os.path.exists(w + "/views/body.npz"):
        from skin import Body

        B, n = Body(w + "/views/body.npz"), s["body"]["count"] - s["body"].get("back", 0)
        a = s["room"]["count"] * s["room"]["size"] + s["person"]["count"] * s["person"]["size"]
        b = a + s["body"]["count"] * 20
        rows = np.frombuffer(data, np.uint8, n * 20, a).reshape(-1, 20).copy()
        neck = B.share(B.tree, places(rows, s["body"]) * s["unit_m"])[0][:, [k for k, q in enumerate(B.names) if q.startswith(("neck", "head"))]].sum(1) > 0.3
        gone = adrift(rows, s, data[b + b % 2 :], neck)  # at the neck they hang on to the old head, which is not among them
        rows[:, 17] &= np.bitwise_and.reduce(np.where(gone, 255 - (3 << 2 * np.arange(4)), 255), 1).astype(np.uint8)
        data = data[:a] + rows.tobytes() + data[a + n * 20 :]
        print("patches left floating, hidden for each way of holding", gone.sum(0).tolist())
    os.makedirs(w + "/both", exist_ok=True)
    for f in ("wall.jpg", "wallmask.png"):
        if os.path.exists(f"{w}/{room}/{f}"):
            shutil.copy(f"{w}/{room}/{f}", f"{w}/both/{f}")
    with open(w + "/both/scene.bin", "wb") as f:
        f.write(data)
    with open(w + "/both/scene.json", "w") as f:
        json.dump(s, f)
    print("room of", room, s["room"]["count"], "head", s["person"]["count"], "of", len(head), "body", s["body"]["count"], "of", len(body), "MB", round(len(data) / 1e6, 1))
