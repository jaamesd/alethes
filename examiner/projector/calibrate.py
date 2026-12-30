"""Where the two cameras and the projector stand, from the pictures `Measure` took (apps/projector/Sources/AlethesProjector/Measure.swift).

calibrate.py MEASUREMENT_FOLDER BASELINE_METRES [OUT.json]     BASELINE: from the middle of one lens to the middle of the other
"""

import json
import os
import sys

import cv2
import numpy as np

SIDES = ("left", "right")
W, H = 1920, 1080


def decode(read, axis, least=3):
    """The projector's column or row at every camera pixel, and where every bit from `least` up was clear"""
    white, black = read("white").astype(np.float32), read("black").astype(np.float32)
    lit = white - black
    ok = lit > 12
    code = np.zeros(white.shape, np.int32)
    gray = np.zeros(white.shape, np.int32)
    for bit in range(10, -1, -1):
        d = read(f"{axis}{bit}p").astype(np.float32) - read(f"{axis}{bit}n").astype(np.float32)
        # stripes finer than the camera resolves only blur the last bits; those are averaged away later
        if bit >= least:
            ok &= np.abs(d) > 0.12 * lit
        gray = gray ^ (d > 0)
        code = code << 1 | gray
    return code, ok


def matches(read, cell=12):
    """Projector cell -> where its middle shows in a camera, to a fraction of a pixel"""
    x, okx = decode(read, "x")
    y, oky = decode(read, "y")
    ok = okx & oky & (x < W) & (y < H)
    v, u = np.nonzero(ok)
    px, py = x[ok].astype(float) + 0.5, y[ok].astype(float) + 0.5
    key = (py // cell).astype(int) * (W // cell) + (px // cell).astype(int)
    order = np.argsort(key, kind="stable")
    ids, first, num = np.unique(key[order], return_index=True, return_counts=True)
    out = {}
    for i, a, n in zip(ids, first, num):
        k = order[a : a + n]
        if n < 8:
            continue
        cu, cv = np.median(u[k]), np.median(v[k])
        near = (np.abs(u[k] - cu) < 25) & (np.abs(v[k] - cv) < 25)
        if near.mean() < 0.8 or near.sum() < 8:
            continue  # an edge of something: two places at once
        k = k[near]
        c = np.array([(i % (W // cell) + 0.5) * cell, (i // (W // cell) + 0.5) * cell])
        A = np.c_[px[k] - c[0], py[k] - c[1], np.ones(len(k))]
        if np.linalg.matrix_rank(A, 1e-3) < 3:
            continue
        s = np.linalg.lstsq(A, np.c_[u[k], v[k]].astype(float), rcond=None)[0]
        off = np.abs(A @ s - np.c_[u[k], v[k]]).max(1)
        if np.median(off) < 1.5:
            out[i] = (c, s[2])
    return out


def spots(read, cell=48, least=4):
    """matches(), and one spot for each bigger cell where few of those were found, from the wider stripes only: away from where the projector is sharp
    the narrow ones blur, but the wide ones' edges stay put. Without them a room is measured by the one thing in focus, and all that is farther comes out wrong."""
    fine = matches(read)
    (x, okx), (y, oky) = decode(read, "x", least), decode(read, "y", least)
    ok = okx & oky & (x < W) & (y < H)
    v, u = np.nonzero(ok)
    px, py = (((c[ok] >> least) << least) + 2.0 ** (least - 1) for c in (x, y))
    wide = W // cell
    home = {i: (i // (W // 12) * 12 + 6) // cell * wide + (i % (W // 12) * 12 + 6) // cell for i in fine}
    full = {i for i, n in zip(*np.unique(list(home.values()), return_counts=True)) if n > 0.5 * (cell // 12) ** 2}
    key = (py // cell).astype(int) * wide + (px // cell).astype(int)
    order = np.argsort(key, kind="stable")
    ids, first, num = np.unique(key[order], return_index=True, return_counts=True)
    out = {}
    for i, a, n in zip(ids, first, num):
        if n < 200 or i in full:
            continue
        k = order[a : a + n]
        at = np.array([np.median(u[k]), np.median(v[k])])
        near = (np.abs(np.c_[u[k], v[k]] - at) < 2 * cell).all(1)
        if near.mean() < 0.9:
            continue
        k = k[near]
        c = np.array([(i % wide + 0.5) * cell, (i // wide + 0.5) * cell])
        # the stripes' steps are errors of the projector's side, so that side is the one fitted
        A = np.c_[u[k] - at[0], v[k] - at[1], np.ones(len(k))]
        s = np.linalg.lstsq(A, np.c_[px[k], py[k]], rcond=None)[0]
        off = np.abs(A @ s - np.c_[px[k], py[k]])
        if abs(np.linalg.det(s[:2])) < 0.05 or np.percentile(off, 90) > 0.75 * 2**least:
            continue
        spot = at + np.linalg.solve(s[:2].T, c - s[2])
        if np.abs(spot - at).max() < cell / 2:
            out[-1 - i] = (c, spot)
    # single narrow ones amid blur are chance
    return {i: v for i, v in fine.items() if home[i] in full} | out


def camera(p, X):
    """Pixels from [turn 3, shift 3, f, cx, cy, k1, k2]"""
    Y = X @ cv2.Rodrigues(p[:3])[0].T + p[3:6]
    q = Y[:, :2] / Y[:, 2:]
    r = (q**2).sum(1, keepdims=True)
    return q * (1 + p[9] * r + p[10] * r * r) * p[6] + p[7:9]


# standard deviations of what is believed beforehand of a camera: middle of the picture, distortion; and of the projector's axis, sideways only
CENTRE, BEND, AXIS = 0.015, 0.3, 15.0
THROW = 0.05  # the projector's distortion
KEYSTONE = 0.1  # a projector that straightens its picture by itself stretches and skews it: shares of its focal length
# Two cameras side by side can trade how wide they see, and where they point, for depth almost freely: fits equally good to a hundredth of a
# pixel make the same room twice or ten times as deep. guess.py says roughly how deep it is and how wide they see (both as shares).
WIDE, DEEP = 0.05, 0.15
# errors shared by whole stretches of spots make them say more than they know; what is believed must hold against that
STIFF = 4.0
# A lens known from earlier recordings is all but fixed: one recording's spots fit as well with the middles 250 pixels off and half the depth.
# Focusing changes how wide a lens sees a little, and hardly anything else.
LENS = np.array([4.0, 0.3, 0.3, 1e-4, 1e-4])


def model(c, q):
    """Pixels in left, right and projector of points q = [x/z, y/z, 1/z]; c = left 11, right 11, projector f cx cy k1, stretch, skew.
    Lengths are in baselines. With two more, the guessed distances' scales, also the logarithm of the distance from each camera."""
    X = np.c_[q[:, :2], np.ones(len(q))] / q[:, 2:]
    p = q[:, :2] * (1 + c[25] * (q[:, :2] ** 2).sum(1, keepdims=True)) @ np.array([[1, 0], [c[27], 1 + c[26]]])
    out = [camera(c[:11], X), camera(c[11:22], X), p * c[22] + c[23:25]]
    if len(c) > 28:
        out.append(np.stack([np.log(np.maximum(X @ cv2.Rodrigues(v[:3])[0][2] + v[5], 1e-3)) + s for v, s in ((c[:11], c[28]), (c[11:22], c[29]))], 1))
    return np.stack(out, 1)


def beliefs(c, size, focal=None, lenses=None):
    (w, h), far = size, max(size)
    if lenses is not None:
        rest = np.r_[(c[23] - W / 2) / AXIS, c[25] / THROW, c[26:28] / KEYSTONE]
        return np.r_[STIFF * rest, ((np.stack([c[6:11], c[17:22]]) - lenses) / LENS).ravel(), apart(c), (c[28:29] - c[29:]) / 0.1, c[28:] / 10]
    own = np.r_[(c[7:9] - [w / 2, h / 2]) / (CENTRE * far), (c[18:20] - [w / 2, h / 2]) / (CENTRE * far), c[9:11] / BEND, c[20:22] / BEND,
                (c[23] - W / 2) / AXIS, c[25] / THROW, c[26:28] / KEYSTONE, 0 if focal is None else np.log(np.sqrt(c[6] * c[17]) / focal) / WIDE]
    return np.r_[STIFF * own, apart(c), (c[28:29] - c[29:]) / 0.1, c[28:] / 10]


def apart(c):
    place = lambda p: -cv2.Rodrigues(p[:3])[0].T @ p[3:6]
    return (np.linalg.norm(place(c[:11]) - place(c[11:22])) - 1) / 1e-5


STEP = np.r_[[1e-5] * 6, 1e-2, 1e-2, 1e-2, 1e-5, 1e-5, [1e-5] * 6, 1e-2, 1e-2, 1e-2, 1e-5, 1e-5, [1e-2] * 3, [1e-5] * 5]


def adjust(c, q, obs, size, rounds=120, sigma=0.1, known=None, focal=None, lenses=None):
    """Levenberg-Marquardt with the points eliminated (Schur complement). Returns cameras, points, cost, covariance of the cameras.
    sigma: one, one for each point, or for each point and picture. known: (cameras, standard deviations) from an earlier measurement"""
    believe = lambda c: beliefs(c, size, focal, lenses) if known is None else np.r_[apart(c), (c - known[0]) / known[1]]
    sigma, step = np.broadcast_to(sigma if np.ndim(sigma) == 2 else np.reshape(sigma, (-1, 1)), obs.shape[:2]).repeat(2, 1), STEP[: len(c)]
    each = sigma[..., None]

    def errors(c, q):
        e = (model(c, q) - obs).reshape(len(q), -1) / sigma
        r = np.linalg.norm(e.reshape(len(q), -1, 2), axis=2)
        w = np.sqrt(1 / (1 + (r / 4) ** 2)).repeat(2, 1)  # Cauchy
        return e, w, float((16 * np.log1p((r / 4) ** 2)).sum() + (believe(c) ** 2).sum())

    e, w, cost = errors(c, q)
    lam, S = 1e-3, None
    for _ in range(rounds):
        base = model(c, q)
        A = np.stack([(model(c + d, q) - base).reshape(len(q), -1) / step[i] for i, d in enumerate(np.diag(step))], 2) / each * w[..., None]
        B = np.stack([(model(c, q + d) - base).reshape(len(q), -1) / 1e-6 for d in np.eye(3) * 1e-6], 2) / each * w[..., None]
        b0 = believe(c)
        P = np.stack([(believe(c + d) - b0) / step[i] for i, d in enumerate(np.diag(step))], 1)
        r = (e * w)[..., None]
        U, V, Wm = np.einsum("nij,nik->jk", A, A) + P.T @ P, B.transpose(0, 2, 1) @ B, A.transpose(0, 2, 1) @ B
        ga, gb = np.einsum("nij,ni->j", A, r[..., 0]) + P.T @ b0, B.transpose(0, 2, 1) @ r
        better = False
        while lam < 1e10:
            Vi = np.linalg.inv(V + lam * V * np.eye(3) + 1e-12 * np.eye(3))
            Y = Wm @ Vi
            S = U + lam * np.diag(np.diag(U)) - np.einsum("nij,nkj->ik", Y, Wm)
            try:
                dc = np.linalg.solve(S, -(ga - (Y @ gb)[..., 0].sum(0)))
            except np.linalg.LinAlgError:
                lam *= 8
                continue
            dq = -(Vi @ (gb + Wm.transpose(0, 2, 1) @ dc[:, None]))[..., 0]
            c2, q2 = c + dc, q + dq
            if (q2[:, 2] > 1e-4).mean() > 0.98 and c2[6] > 0 and c2[17] > 0 and c2[22] > 0:
                q2[:, 2] = np.maximum(q2[:, 2], 1e-3)
                e2, w2, cost2 = errors(c2, q2)
                if np.isfinite(cost2) and cost2 < cost:
                    better = True
                    break
            lam *= 6
        if not better:
            break
        gain, (c, q, e, w, cost), lam = cost - cost2, (c2, q2, e2, w2, cost2), max(lam / 8, 1e-9)
        if gain < 1e-6 * cost + 1e-4:
            break
    Y = Wm @ np.linalg.inv(V + 1e-12 * np.eye(3))
    return c, q, cost, np.linalg.pinv(U - np.einsum("nij,nkj->ik", Y, Wm))


def starts(P, U, size, note, lenses=None):
    """First guesses at places, for some focal lengths and heights of the projector's axis"""
    w, h = size
    flat = [None, None] if lenses is None else [np.r_[v[3:5], 0, 0] for v in lenses]
    for f0 in np.array([0.55, 0.8, 1.15, 1.8]) * max(w, h) if lenses is None else lenses[:1, 0]:
        one, two = ([f0, w / 2, h / 2, 0, 0],) * 2 if lenses is None else map(list, lenses)
        K, K2 = (np.array([[v[0], 0, v[1]], [0, v[0], v[2]], [0, 0, 1.0]]) for v in (one, two))
        for g in (1900.0, 2700.0):
            for low in (H / 2, 0.95 * H):
                q = np.c_[(P[:, 0] - W / 2) / g, (P[:, 1] - low) / g]
                n = cv2.undistortPoints(U[0][:, None].copy(), K, flat[0])[:, 0]
                E, inl = cv2.findEssentialMat(q, n, np.eye(3), cv2.RANSAC, 0.999, 3 / f0)
                if E is None or E.shape != (3, 3):
                    continue
                _, Ra, ta, _, X4 = cv2.recoverPose(E, q, n, np.eye(3), distanceThresh=1e3, mask=inl.copy())
                with np.errstate(all="ignore"):
                    X = (X4[:3] / X4[3]).T
                good = np.isfinite(X).all(1) & (X[:, 2] > 0.5) & (X[:, 2] < 300)
                if good.sum() < 60:
                    continue
                done, rv, tv, _ = cv2.solvePnPRansac(X[good], U[1][good], K2, flat[1], reprojectionError=15, iterationsCount=300)
                if not done:
                    continue
                s = 1 / max(np.linalg.norm(-Ra.T @ ta.ravel() + cv2.Rodrigues(rv)[0].T @ tv.ravel()), 1e-6)
                mid = np.median(X[good, 2])
                inv = 1 / (np.where(good, np.clip(X[:, 2], mid / 5, mid * 5), mid) * s)
                yield np.r_[cv2.Rodrigues(Ra)[0].ravel(), ta.ravel() * s, one, rv.ravel(), tv.ravel() * s, two, g, W / 2, low, 0, 0, 0], np.c_[q, inv]


def placed(c, P, U):
    """Where the projector's spots P are, by what cameras c see of them"""
    q = np.c_[(P - c[23:25]) / c[22], np.zeros(len(P))]
    tries = np.linspace(0.02, 1.5, 300)
    q[:, 2] = tries[np.stack([np.linalg.norm(model(c[:28], np.c_[q[:, :2], np.full(len(q), t)])[:, :2] - U.transpose(1, 0, 2), axis=2).sum(1) for t in tries]).argmin(0)]
    return q


def distances(deep, U, size):
    """The guessed distance at every spot in both pictures: spots by 2"""
    return np.stack([deep[k][np.clip((u[:, 1] * deep[k].shape[0] / size[1]).astype(int), 0, deep[k].shape[0] - 1), np.clip((u[:, 0] * deep[k].shape[1] / size[0]).astype(int), 0, deep[k].shape[1] - 1)] for k, u in enumerate(U)], 1)


def triangulated(c, V):
    """Points [x/z, y/z, 1/z] as told from the projector, from their pixels in left and right"""
    poses, rays = [], []
    for p, v in ((c[:11], V[0]), (c[11:22], V[1])):
        K = np.array([[p[6], 0, p[7]], [0, p[6], p[8]], [0, 0, 1.0]])
        rays.append(cv2.undistortPoints(v[:, None].astype(np.float64), K, np.array([p[9], p[10], 0, 0]))[:, 0])
        poses.append(np.c_[cv2.Rodrigues(p[:3])[0], p[3:6]])
    X = cv2.triangulatePoints(*poses, *(r.T for r in rays))
    with np.errstate(all="ignore"):
        X = (X[:3] / X[3]).T
        q = np.c_[X[:, :2] / X[:, 2:], 1 / X[:, 2:]]
    return np.where(np.isfinite(q), q, -1.0)


def solve(L, R, size, note=print, focal=None, deep=None, plain=None, least=300, lenses=None):
    """Bundle adjustment over spots the projector lit and both cameras saw. The projector is the origin; its picture may be thrown far off its axis."""
    both = sorted(set(L) & set(R))
    if len(both) < least:
        raise SystemExit(f"Only {len(both)} spots were seen by both cameras. Is the projector in focus, and are both cameras aimed at its picture?")
    rng = np.random.RandomState(0)
    P, U = np.array([L[i][0] for i in both]), np.stack([[L[i][1] for i in both], [R[i][1] for i in both]])
    big = np.array([i < 0 for i in both])
    # as many of the far and blurred spots as of the sharp ones, or whatever is in focus decides alone
    share = lambda most: np.r_[rng.permutation(np.nonzero(~big)[0])[: most - min(big.sum(), most // 2)], rng.permutation(np.nonzero(big)[0])[: most // 2]]
    few = share(400)
    # the guessed distance of every spot in both pictures; 0 and certain of nothing where there is none
    D = None if deep is None else distances(deep, U, size)

    def setting(i, sharp, wide):
        obs, sigma = np.stack([U[0][i], U[1][i], P[i]], 1), np.where(big[i], wide, sharp)[:, None].repeat(3, 1)
        if D is None:
            return obs, sigma
        d = np.log(D[i])
        none = ~np.isfinite(d).all(1)
        return np.concatenate([obs, np.where(none[:, None], 0, d)[:, None]], 1), np.c_[sigma, np.where(none, 1e6, DEEP)]

    def scaled(c, q, obs, sigma):
        """The cameras with the scales at which the guessed distances fit best"""
        if D is None:
            return c
        c, k = np.r_[c[:28], 0, 0], sigma[:, 3] < 1
        return np.r_[c[:28], np.median((obs - model(c, q))[k, 3], 0)] if k.any() else c
    got = []
    for c, q in starts(P[few], U[:, few], size, note, lenses):
        obs, sigma = setting(few, 0.3, 0.3)
        c, q, cost, _ = adjust(scaled(c, q, obs, sigma), q, obs, size, 12, sigma, focal=focal, lenses=lenses)
        got.append((cost, c, q))
    # a start that is far behind after some rounds does not win
    got = [adjust(c, q, obs, size, 60, sigma, focal=focal, lenses=lenses)[:3] for _, c, q in sorted(got, key=lambda g: g[0])[:5]]
    got = [(cost, c) for c, _, cost in got]
    if not got:
        raise SystemExit("The measurement does not fit any place for the cameras. Aim them at something that is not one flat wall.")
    got.sort(key=lambda g: g[0])
    note("  costs of the starts", [round(g[0]) for g in got])
    c = got[0][1]
    many = share(4000)
    obs, sigma = setting(many, 0.1, 0.25)
    # every point placed by the cameras found so far, then all together
    q = placed(c, P[many], U[:, many])
    if plain is not None and len(plain[0]) >= 30:
        # What both cameras see of the room by itself. The projector says nothing of these points, so its part in them counts for nothing
        V = np.stack(plain)
        z = triangulated(c, V)
        k = (z[:, 2] > 0.02) & (z[:, 2] < 1.5)
        V, z = V[:, k], z[k]
        more, much = np.stack([V[0], V[1], np.zeros_like(V[0])], 1), np.tile([0.4, 0.4, 1e6], (len(z), 1))
        if D is not None:
            d = np.log(distances(deep, V, size))
            none = ~np.isfinite(d).all(1)
            more, much = np.concatenate([more, np.where(none[:, None], 0, d)[:, None]], 1), np.c_[much, np.where(none, 1e6, DEEP)]
        obs, sigma, q = np.concatenate([obs, more]), np.concatenate([sigma, much]), np.concatenate([q, z])
        note(f"  {len(z)} plain matches of the room as well")
    c, q, cost, cov = adjust(c, q, obs, size, 120, sigma, focal=focal, lenses=lenses)
    n = len(many)
    return c, q[:n], np.linalg.norm((model(c, q) - obs)[:n, :3], axis=2), cov


def guessed(read, note=print):
    """What guess.py makes of the unlit pictures: distances left and right, focal length. It lives beside the Python this runs in"""
    if os.environ.get("RIG_GUESS") == "0":  # simulated pictures mean nothing to it
        return {}
    sys.path.append(os.path.dirname(sys.prefix))
    try:
        import guess

        def picture(c):
            """The room as it is, or in the projector's light where it is dark; as bright as a daylight photo"""
            im = read(c, "black")
            if np.median(im) < 25:
                im = read(c, "white")
            return np.clip(im * min(8.0, 215 / max(float(np.percentile(im, 97)), 1)), 0, 255).astype(np.uint8)

        got = [guess.look(picture(c)) for c in SIDES]
        return dict(deep=[z for z, _ in got], focal=float(np.sqrt(got[0][1] * got[1][1])))
    except Exception as e:
        note("without a guess of the depth:", e)
        return {}


def calibrate(read, sizes, baseline, note=print, **guess):
    M = {c: spots(lambda n, c=c: read(c, n)) for c in SIDES}
    note({c: int(sum(i < 0 for i in v)) for c, v in M.items()}, "of them from wide stripes;")
    note({c: len(v) for c, v in M.items()}, "spots;", len(set(M["left"]) & set(M["right"])), "seen by both")
    return finish(M, sizes, baseline, note, **guess)


def lens_of(c):
    """[f, cx, cy, k1, k2] of left and right"""
    return np.stack([c[6:11], c[17:22]])


def fits(found, lenses):
    """Whether these can be the lenses known: one far from both, or left and right exchanged, shows in how wide they came out"""
    r = found[:, 0] / lenses[:, 0]
    return bool((np.abs(r - 1) < 0.15).all() and abs(r[0] / r[1] - 1) < 0.05)


def believable(found, size):
    """Whether a recording told its lenses by itself: real ones have their middle near the picture's, and good recordings found it within 4 %"""
    return bool((np.abs(found[:, 1:3] - np.array(size) / 2) < 0.07 * max(size)).all())


def finish(M, sizes, baseline, note=print, lenses=None, **guess):
    """The rig as rig.json holds it, from the places of the projector's spots in both cameras. lenses: as lens_of() gives them, from earlier recordings"""
    lenses = None if lenses is None else np.array(lenses, float)
    c, q, off, cov = solve(M["left"], M["right"], sizes["left"], note, lenses=lenses, **guess)
    if lenses is not None and not fits(lens_of(c), lenses):
        note("  not the lenses known:", lens_of(c)[:, 0].round(), "for", lenses[:, 0].round())
        lenses = None
        c, q, off, cov = solve(M["left"], M["right"], sizes["left"], note, **guess)
    G = dict(projector=dict(K=[[c[22], c[22] * c[27], c[23]], [0, c[22] * (1 + c[26]), c[24]], [0, 0, 1]], dist=[c[25], 0, 0, 0, 0], size=[W, H]))
    for side, p in zip(SIDES, (c[:11], c[11:22])):
        G[side] = dict(K=[[p[6], 0, p[7]], [0, p[6], p[8]], [0, 0, 1]], dist=[p[9], p[10], 0, 0, 0], size=list(sizes[side]), R=cv2.Rodrigues(p[:3])[0].tolist(), t=(p[3:6] * baseline).tolist())
    sd = np.sqrt(np.diag(cov))
    z = baseline / q[:, 2]
    G["quality"] = dict(px=round(float(np.median(off)), 3), px_worst_tenth=round(float(np.percentile(off, 90)), 3), spots=len(q), depth_m=[round(float(v), 3) for v in np.percentile(z, [2, 50, 98])],
                        baseline_m=baseline, focal_sure=[round(float(sd[k] / c[k]), 4) for k in (6, 17, 22)], centre_sure_px=[round(float(sd[k]), 1) for k in (7, 8, 18, 19, 24)], guess=dict(focal=round(guess["focal"], 1), lenses_m=[round(float(np.exp(v)), 3) for v in c[28:]]) if "focal" in guess else None)
    G["lenses"] = dict(known=lenses is not None, believable=believable(lens_of(c), sizes["left"]), found=lens_of(c).tolist())
    note("  lenses", "known:" if lenses is not None else "of its own:" if G["lenses"]["believable"] else "of its own, NOT believable:", lens_of(c)[:, :3].round().tolist())
    return json.loads(json.dumps(G, default=float))


def folder_reader(folder, sizes):
    return lambda side, name: np.fromfile(f"{folder}/{side}_{name}.luma", np.uint8).reshape(sizes[side][1], sizes[side][0])


if __name__ == "__main__":
    folder, base = sys.argv[1], float(sys.argv[2])
    info = json.load(open(folder + "/measure.json"))
    sizes = {c: tuple(info[c]["size"]) for c in SIDES}
    read = folder_reader(folder, sizes)
    G = calibrate(read, sizes, base, **guessed(read))
    G["cameras"] = {c: info[c]["id"] for c in SIDES}
    out = sys.argv[3] if len(sys.argv) > 3 else folder + "/rig.json"
    json.dump(G, open(out, "w"), indent=1)
    print(out, G["quality"])
