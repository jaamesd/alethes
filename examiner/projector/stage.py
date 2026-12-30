"""One recording as a scene for the page, made with time to spare: the still room as surfaces, the person as one that moves with an outline cut to the pixel.

stage.py BUNDLE HINTS.json WORK OUT.bin     in .venv-scene, with pyfqmr installed as well, and S2M2's largest weights (CH384NTR3.pth) in projector/models

For looking at only: no check reads it. Distances are the two cameras' own, matched with S2M2 while the pattern lies on everything; `still` measures the same room by how every
spot blinks over the recording, without a learned model, and says how far the two are apart. What neither camera saw is wall and floor in the shade.
HINTS: {"person": {"left": [[moment, [[x, y] ...], [1 or 0 ...]] ...], "right": ...}, "glass": {"left": [[x, y] ...], "right": ..., "plane": [a, b, c], "until": moment, "shown": true},
"window": {"left": [0.1, 0.9], "right": [0, 0.8]}}: the part of each film's width that the page shows, if not all; nothing is taken from beside it,
nor from outside "take", which is told alike. Places are in the
straightened pictures, 1280 wide: spots on the person (1) and beside them (0), and a mirror or a dark screen, which shows a room that is not there. WORK keeps every step, so that a second run goes on.

A recording can fit two sets of lenses equally well, and the wrong one makes a relief of the room, less than half as deep. Compare the lenses in WORK/solved.json with those of other
recordings by the same cameras, and the angle of wall and floor; a better solution, with "up" if known, can be put there before anything else is made."""

import json
import os
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SIDES, W, H = ("left", "right"), 1280, 736
EVERY = 2  # of the left film's pictures, which are moments of the scene
box = lambda n, m=None: np.ones((n, m or n), np.uint8)
kept = lambda work, name: np.load(os.path.join(work, name), mmap_mode="r")
began = time.time()
say = lambda *a: print(f"{time.time() - began:5.0f} s", *a, flush=True)


class Pair:
    """Both cameras turned to look the same way, so that a thing is at the same height in both, and never further right in the right one than in the left"""

    def __init__(s, G, w=W, h=H):
        K, d, R, t = ({c: np.array(G[c][k], float) for c in SIDES} for k in ("K", "dist", "R", "t"))
        turn = R["right"] @ R["left"].T
        shift = t["right"] - turn @ t["left"]
        size = tuple(G["left"]["size"])
        R1, R2, P1, P2, *_ = cv2.stereoRectify(K["left"], d["left"], K["right"], d["right"], size, turn, shift.reshape(3, 1), flags=0, alpha=-1, newImageSize=(size[0], -(-size[1] // 32) * 32))  # the same view at every width
        P1[:2] *= w / size[0]
        P2[:2] *= w / size[0]
        P2[0, 2] = P1[0, 2]
        s.f, s.base, s.fb = P1[0, 0], float(np.linalg.norm(shift)), P1[0, 0] * float(np.linalg.norm(shift))
        s.c = {"left": P1[:2, 2], "right": P2[:2, 2]}
        s.maps = {c: cv2.initUndistortRectifyMap(K[c], d[c], r, p[:, :3], (w, h), cv2.CV_32FC1) for c, r, p in (("left", R1, P1), ("right", R2, P2))}
        s.back = {c: (R[c].T @ r.T, -R[c].T @ t[c]) for c, r in (("left", R1), ("right", R2))}
        s.inside = {c: cv2.erode(cv2.remap(np.full(size[::-1], 255, np.uint8), *s.maps[c], cv2.INTER_NEAREST, borderValue=0), box(5), borderValue=0) > 0 for c in SIDES}


def solved(bundle, work):
    """Where cameras and projector stand and when each picture was taken, as the examiner finds them"""
    path = os.path.join(work, "solved.json")
    if not os.path.exists(path):
        import examine

        job = json.load(open(os.path.join(bundle, "work", "rig.json")))
        frames, times, zero = examine.load(bundle, job["slots"])
        with open(os.path.join(bundle, "manifest.json")) as f:
            opened = next(b["block"]["data"] for b in json.load(f)["blocks"] if b["block"]["kind"] == "open")
        film = examine.Film(frames, times, [((s["t_ms"] - zero) / 1000, bytes.fromhex(s["seed"])) for s in job["slots"]], int(opened["slot_ms"]))
        e, _, rig = examine.examine(examine.rig_from(film), film)
        plain = lambda v: v.tolist() if hasattr(v, "tolist") else {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else [plain(x) for x in v] if isinstance(v, (list, tuple)) else v
        json.dump(dict(G=plain(rig.G), times=plain(times), lag={c: e["lag_ms"][c] / 1000 for c in SIDES}), open(path, "w"))
    return json.load(open(path))


def pictures(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, im = cap.read()
        if not ok:
            return
        yield im


def straighten(bundle, work, S, pair):
    """Both films, straightened, a pair of pictures taken at the same time for every moment"""
    path = os.path.join(work, "moments.json")
    if not os.path.exists(path):
        T = {c: np.array(S["times"][c]) - S["lag"][c] for c in SIDES}
        L = list(range(0, len(T["left"]), EVERY))
        R = [int(np.abs(T["right"] - T["left"][i]).argmin()) for i in L]
        for c, I in (("left", L), ("right", R)):
            out, want = np.lib.format.open_memmap(os.path.join(work, f"film_{c}.npy"), "w+", np.uint8, (len(I), H, W, 3)), {}
            for n, i in enumerate(I):
                want.setdefault(i, []).append(n)
            for i, im in enumerate(pictures(f"{bundle}/work/{c}.mp4")):
                for n in want.get(i, []):
                    out[n] = cv2.remap(im, *pair.maps[c], cv2.INTER_AREA)
        json.dump(dict(t=[S["times"]["left"][i] for i in L]), open(path, "w"))
    return json.load(open(path))["t"]


def still(bundle, work, S, w=960, h=544):
    """The room without a learned model: a spot is where both cameras see the same blinking, over the whole recording. Disparity, and how alike the blinking is"""
    path = os.path.join(work, "still.npz")
    if not os.path.exists(path):
        import torch

        dev, pair = "mps" if torch.backends.mps.is_available() else "cpu", Pair(S["G"], w, h)
        tones, told = np.sort(np.random.default_rng(1).uniform(0.6, 17, 64)), {}
        for c in SIDES:
            T = np.array(S["times"][c]) - S["lag"][c]
            waves = np.concatenate([f(2 * np.pi * tones[:, None] * T) for f in (np.cos, np.sin)]) * np.hanning(len(T) + 2)[1:-1]
            waves = (waves - waves.mean(1, keepdims=True)).astype(np.float32)
            total, some = torch.zeros((128, h, w), device=dev), []
            for i, im in enumerate(pictures(f"{bundle}/work/{c}.mp4")):
                if i < len(T):
                    some.append(np.sqrt(cv2.GaussianBlur(cv2.remap(im, *pair.maps[c], cv2.INTER_AREA), (0, 0), 0.6).astype(np.float32).mean(-1) + 1))
                if len(some) == 40 or i == len(T) - 1:
                    total += torch.einsum("ct,thw->chw", torch.tensor(waves[:, i + 1 - len(some) : i + 1], device=dev), torch.tensor(np.stack(some), device=dev))
                    some = []
            told[c] = total / (total.pow(2).sum(0).sqrt() + 1e-3)
        found = {}
        for c, o, way in (("left", "right", 1), ("right", "left", -1)):
            best, at, before, after, last, new = (torch.zeros((h, w), device=dev) for _ in range(6))
            for d in range(int(pair.fb / 9), int(pair.fb / 0.42)):
                q = torch.zeros((h, w), device=dev)
                a, b = (told[c][:, :, d:], told[o][:, :, : w - d]) if way > 0 else (told[c][:, :, : w - d], told[o][:, :, d:])
                (q[:, d:] if way > 0 else q[:, : w - d]).copy_((a * b).sum(0))
                q = torch.nn.functional.avg_pool2d(q[None, None], 3, 1, 1)[0, 0]
                after = torch.where(new > 0, q, after)
                new = (q > best).float()
                before, at, best, last = torch.where(new > 0, last, before), torch.where(new > 0, float(d), at), torch.maximum(q, best), q
            found[c] = (at + ((before - after) / (2 * (before + after - 2 * best) - 1e-6)).clamp(-0.5, 0.5)).cpu().numpy(), best.cpu().numpy()
        out, x = {}, np.arange(w, dtype=np.float32)[None].repeat(h, 0)
        for c, o, way in (("left", "right", 1), ("right", "left", -1)):
            d, q = found[c]
            there = cv2.remap(found[o][0].astype(np.float32), (x - way * d).astype(np.float32), np.arange(h, dtype=np.float32)[:, None].repeat(w, 1), cv2.INTER_NEAREST, borderValue=1e9)
            # brought to the straightened pictures the rest works in; both ways must agree
            big, (Y, X) = Pair(S["G"]), np.mgrid[:H, :W].astype(np.float32)
            u, v = ((a - big.c[c][i]) / big.f * pair.f + pair.c[c][i] for i, a in ((0, X), (1, Y)))
            out[c] = cv2.remap(np.where((np.abs(there - d) < 1) & (q > 0.8), d, np.nan).astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST, borderValue=np.nan) * (big.fb / pair.fb)
        np.savez(path, **out)
    return np.load(path)


def deep(work):
    """Every moment's disparities, both ways, by the largest S2M2; last, those of the whole recording as one picture, in which the patterns cancel out"""
    n = len(kept(work, "film_left.npy")) + 1
    if os.path.exists(os.path.join(work, "deep.done")):
        return
    import torch

    sys.path.insert(0, HOME)
    from s2m2.core.model.s2m2 import S2M2

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    net = S2M2(feature_channels=384, dim_expansion=1, num_transformer=3, use_positivity=True, refine_iter=3)
    net.my_load_state_dict(torch.load(os.path.join(HOME, "CH384NTR3.pth"), weights_only=True, map_location="cpu")["state_dict"])
    net = net.eval().to(dev)
    film = {c: kept(work, f"film_{c}.npy") for c in SIDES}
    out = {(k, c): np.lib.format.open_memmap(os.path.join(work, f"{k}_{c}.npy"), "w+", np.uint16 if k == "d" else np.uint8, (n, H, W)) for k in "ds" for c in SIDES}
    for i in range(n):
        im = {c: np.clip(film[c][i].astype(np.float32) * 1.4 if i < n - 1 else np.mean(film[c], 0, dtype=np.float32) * 1.7, 0, 255).astype(np.uint8) for c in SIDES}
        # the right one against the left is the same task in a mirror
        for c, o, m in (("left", "right", 1), ("right", "left", -1)):
            x = [torch.tensor(np.ascontiguousarray(im[k][:, ::m, ::-1]), device=dev).permute(2, 0, 1)[None].float() for k in (c, o)]
            with torch.inference_mode():
                d, seen, sure = (v[0, 0].float().cpu().numpy()[:, ::m] for v in net(*x))
            out["d", c][i], out["s", c][i] = np.clip(d * 64, 0, 65535), (seen > 0.5) + 2 * (sure > 0.25)
        if i % 20 == 0:
            say("distances", i, "of", n)
    open(os.path.join(work, "deep.done"), "w").close()


def who(work, hints):
    """The person at every moment in both films, by SAM 2, told once or twice where they are"""
    if all(os.path.exists(os.path.join(work, f"who_{c}.npy")) for c in SIDES):
        return
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    name, dev = "facebook/sam2.1-hiera-large", "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = Sam2VideoModel.from_pretrained(name).to(dev, dtype=torch.float32).eval(), Sam2VideoProcessor.from_pretrained(name)
    for c in SIDES:
        film = kept(work, f"film_{c}.npy")
        s = proc.init_video_session(video=[np.clip(f[..., ::-1].astype(np.float32) * 1.5, 0, 255).astype(np.uint8) for f in film], inference_device=dev, video_storage_device="cpu", dtype=torch.float32)
        out = np.zeros((len(film), H // 2, W // 2), np.int8)
        with torch.inference_mode():
            for at, spots, on in hints["person"][c]:
                proc.add_inputs_to_inference_session(inference_session=s, frame_idx=at, obj_ids=1, input_points=[[spots]], input_labels=[[on]])
                model(inference_session=s, frame_idx=at)
            for back in (False, True):
                for o in model.propagate_in_video_iterator(s, start_frame_idx=hints["person"][c][0][0], reverse=back):
                    m = proc.post_process_masks([o.pred_masks], original_sizes=[[H // 2, W // 2]], binarize=False)[0][0, 0]
                    out[o.frame_idx] = (m.float() * 6).clamp(-127, 127).cpu().numpy()
        np.save(os.path.join(work, f"who_{c}.npy"), out)
        say("outline in the", c, "film")


def empty(work):
    """The room of each camera from the moments in which nobody is before a spot: disparity, how much it wavers, how often it was free, and its colour"""
    path = os.path.join(work, "room.npz")
    if not os.path.exists(path):
        out = {}
        for c in SIDES:
            d, film, sam = (kept(work, f"{k}_{c}.npy") for k in ("d", "film", "who"))
            free = lambda n: cv2.dilate((cv2.resize(sam[n].astype(np.float32), (W, H)) > -4).astype(np.uint8), box(25)) == 0
            some = range(0, len(film), 3)
            x = np.stack([np.where(free(n), d[n].astype(np.float32) / 64, np.nan) for n in some])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mid = np.nanmedian(x, 0)
                out[c + "_waver"] = np.nan_to_num(np.nanmedian(np.abs(x - mid), 0), nan=99)
            total, often = np.zeros((H, W, 3)), np.zeros((H, W, 1))
            for n in range(0, len(film), 2):
                k = free(n)[..., None]
                total += film[n] * k
                often += k
            out.update({c + "_d": mid, c + "_free": np.isfinite(x).sum(0), c + "_look": (total / np.maximum(often, 1)).astype(np.float32), c + "_often": often[..., 0]})
        np.savez(path, **out)
    return np.load(path)


def scale(room):
    """How large a step in disparity a step in depth is here, against a rig where the room lies about 215 pixels apart"""
    return float(np.clip(np.nanmedian(room["left_d"]) / 215, 0.2, 1.5))


def cut(args):
    """The outline at one moment: SAM 2's in both films together, set right where the distance jumps"""
    work, n, room, k_ = args
    least = max(1.2, 4 * k_)  # less than this is no jump
    d = {c: kept(work, f"d_{c}.npy")[n].astype(np.float32) / 64 for c in SIDES}
    m = {c: cv2.resize(kept(work, f"who_{c}.npy")[n].astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) > 0 for c in SIDES}
    out = {}
    for c, o, way in (("left", "right", 1), ("right", "left", -1)):
        # a strip of wall within a wide outline would be carried over as a sliver
        out_of_room = ~(d[o] < np.nan_to_num(room[o], nan=-1.0) + 0.75 * least)
        y, x = np.nonzero(cv2.erode((m[o] & out_of_room).astype(np.uint8), box(5)))
        far = d[o][y, x]
        u = np.round(x + way * far).astype(int)
        k = (u >= 0) & (u < W)
        y, u, far = y[k], u[k], far[k]
        same = np.abs(d[c][y, u] - far) < max(1.2, 2.5 * k_)
        other = np.zeros((H, W), np.uint8)
        other[y[same], u[same]] = 1
        a = (m[c] | (cv2.morphologyEx(other, cv2.MORPH_CLOSE, box(5)) > 0)).astype(np.uint8)
        behind, inner = np.nan_to_num(room[c], nan=-1.0), (cv2.erode(a, box(13)) > 0).astype(np.float32)
        weight = cv2.GaussianBlur(inner, (0, 0), 9)
        own = cv2.GaussianBlur(d[c] * inner, (0, 0), 9) / np.maximum(weight, 1e-4)
        band = (cv2.dilate(a, box(19)) > 0) & ~(cv2.erode(a, box(17)) > 0) & (weight > 1e-3) & (behind > 0) & (own - behind > least)
        a = np.where(band, np.abs(d[c] - own) < np.abs(d[c] - behind), a > 0) & ~((behind > 0) & (d[c] < behind - 0.75 * least))
        a = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, box(3))
        for flip, few in ((0, 250), (1, 120)):  # specks, and pinholes
            k, lab, st, _ = cv2.connectedComponentsWithStats(1 - a if flip else a)
            small = np.isin(lab, [i for i in range(1, k) if st[i, 4] < few])
            a = np.where(small, flip, a).astype(np.uint8)
        out[c] = np.packbits(a)
    return out


def outlines(work, room):
    path = os.path.join(work, "outlines.npz")
    if not os.path.exists(path):
        with ProcessPoolExecutor(8) as p:
            got = list(p.map(cut, [(work, n, {c: room[c + "_d"] for c in SIDES}, scale(room)) for n in range(len(kept(work, "film_left.npy")))], chunksize=4))
        np.savez(path, **{c: np.stack([g[c] for g in got]) for c in SIDES})
    return np.load(path)


def carried(im, m):
    """Colours or distances carried on over what has none, smoothly, from all around"""
    im, m = np.atleast_3d(im).astype(np.float32) * m[..., None], m.astype(np.float32)
    down = [(im, m)]
    while min(down[-1][1].shape) > 2:
        down.append(tuple(cv2.pyrDown(v).reshape(*np.array(down[-1][1].shape) + 1 >> 1, *v.shape[2:]) for v in down[-1]))
    out = down[-1][0] / np.maximum(down[-1][1], 1e-4)[..., None]
    for v, k in down[-2::-1]:
        up, q = cv2.resize(out, k.shape[::-1]).reshape(v.shape), np.clip(k * 1.5, 0, 1)[..., None]
        out = np.where(k[..., None] > 1e-3, v / np.maximum(k, 1e-4)[..., None], up) * q + up * (1 - q)
    return out


def plane(x, y, d, near=0.6):
    """The plane most of these lie in: a plane in space is one in disparity too"""
    P, rng, best = np.stack([x, y, np.ones_like(x)], -1).astype(float), np.random.default_rng(3), (0, None)
    for _ in range(400):
        i = rng.choice(len(d), 3, replace=False)
        if abs(np.linalg.det(P[i])) > 1:
            v = np.linalg.solve(P[i], d[i])
            best = max(best, ((np.abs(P @ v - d) < near).sum(), v.tolist()))
    k = np.abs(P @ best[1] - d) < near
    return np.linalg.lstsq(P[k], d[k], rcond=None)[0]


def holds(d, tick):
    """Whether each spot and the next along a row are one surface: a small step is, and a larger one if a step beside it is alike, as on a side seen at a slant"""
    step = np.diff(d, axis=1)
    beside = np.pad(step, ((0, 0), (1, 1)), constant_values=np.nan)
    with np.errstate(invalid="ignore"):
        even = (np.abs(beside[:, :-2] - step) < 0.35 + 0.25 * np.abs(step)) | (np.abs(beside[:, 2:] - step) < 0.35 + 0.25 * np.abs(step))
        return (np.abs(step) < 0.45 + 1.15 * tick) | even & (np.abs(step) < 3)


def surface(D, keep, triangles, marks, tick):
    """A picture's distances as a mesh that ends where they jump, with flat parts told by few corners. Corners are (x, y, disparity)"""
    import pyfqmr
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    z, at, (Y, X) = np.where(keep, D, np.nan).ravel(), np.arange(H * W).reshape(H, W), np.mgrid[:H, :W]
    a, b, c, e = at[:-1, :-1], at[:-1, 1:], at[1:, :-1], at[1:, 1:]
    d = z.reshape(H, W)
    across, down = (holds(v, tick) for v in (d, d.T))
    down = down.T
    T = np.concatenate([np.stack([a, c, b], -1)[across[:-1] & down[:, :-1] & np.isfinite(d[1:, :-1] + d[:-1, 1:])], np.stack([b, c, e], -1)[across[1:] & down[:, 1:] & np.isfinite(d[1:, :-1] + d[:-1, 1:])]])
    lab = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (H * W, H * W)), directed=False)[1]
    T = T[np.bincount(lab[T[:, 0]], minlength=lab.max() + 1)[lab[T[:, 0]]] > 1500]
    used, T = np.unique(T, return_inverse=True)
    s = pyfqmr.Simplify()
    s.setMesh(np.stack([X.ravel()[used], Y.ravel()[used], z[used] * 1.5], -1).astype(np.float64), T.reshape(-1, 3))
    s.simplify_mesh(target_count=triangles, aggressiveness=4, preserve_border=False, verbose=0)
    V, T = (np.asarray(v) for v in s.getMesh()[:2])
    x, y = (np.clip(np.round(V[:, i]).astype(int), 0, n - 1) for i, n in ((0, W), (1, H)))
    return V / [1, 1, 1.5], T, sum(m[y, x].astype(np.uint8) << i for i, m in enumerate(marks))


class Parts:
    """What goes to the page, each part squeezed by itself"""

    def __init__(s):
        s.blobs, s.at = [], {}

    def put(s, name, data, squeeze=True):
        raw = zlib.compress(np.ascontiguousarray(data).tobytes(), 9) if squeeze else data
        s.at[name] = [sum(map(len, s.blobs)), len(raw)]
        s.blobs.append(raw)

    def jpeg(s, name, im, size, quality=86):
        s.put(name, cv2.imencode(".jpg", np.clip(cv2.resize(im.astype(np.float32), size, interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes(), False)

    @staticmethod
    def steps(v, wide=3):
        """Steps from one number to the next, small ones either way first, their bytes apart"""
        v = np.diff(v.astype(np.int64), prepend=0)
        v = (v << 1) ^ (v >> 63)
        return np.stack([(v >> (8 * i)) & 255 for i in range(wide)]).astype(np.uint8)

    def mesh(s, name, V, T, marks):
        o = np.lexsort((V[:, 0], V[:, 1] // 16))
        new = np.empty(len(o), int)
        new[o] = np.arange(len(o))
        T = new[T]
        q = np.round(V[o] * [16, 16, 32]).clip(0, None).astype(np.int64)
        s.put(name + "_v", np.concatenate([s.steps(q[:, i]) for i in range(3)]))
        s.put(name + "_t", s.steps(T[np.argsort(T.min(1))].ravel()))
        s.put(name + "_f", marks[o].astype(np.uint8))
        s.at[name] = [len(V), len(T)]


def thick(a, metre):
    """How far behind each spot of an outline the other side of the body is, in pixels: a limb is as deep as it is wide, a trunk a good hand's length"""
    inside = cv2.distanceTransform(a, cv2.DIST_L2, 5)
    middle, small = inside, cv2.resize(inside, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    for n in (5, 9, 17, 25):  # how far it is from the edge to the middle of the limb it belongs to
        near = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
        middle = np.where(cv2.resize(near, inside.shape[::-1]) * 1.0 > 0, np.maximum(middle, np.minimum(cv2.resize(near, inside.shape[::-1]), inside + n * 2)), middle)
    middle = np.minimum(cv2.GaussianBlur(middle.astype(np.float32), (0, 0), 6), 0.12 * metre)
    e = np.minimum(inside, middle)
    return cv2.GaussianBlur((2 * np.sqrt(np.maximum(2 * middle * e - e * e, 0))).astype(np.float32), (0, 0), 2) * (a > 0)


def body(work, c, masks, fb, f, metre, grid=5, fine=3):
    """The person in one camera's picture: distances on a grid that goes on beyond the outline, and how far every spot is from it, 128 on it and 8 a pixel"""
    m, d = masks[c], kept(work, f"d_{c}.npy")
    y, x = np.nonzero(np.unpackbits(m.max(0)).reshape(H, W))
    x0, y0, x1, y1 = max(0, x.min() - 24) // 12 * 12, max(0, y.min() - 24) // 12 * 12, min(W, x.max() + 24), min(H, y.max() + 24)
    here = (slice(y0, y1), slice(x0, x1))
    far, edge, deep_ = [], [], []
    for n in range(len(m)):
        a = np.unpackbits(m[n]).reshape(H, W)
        far.append(carried(d[n][here].astype(np.float32) / 64, cv2.erode(a, box(5))[here])[..., 0])
        s = cv2.GaussianBlur(cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5), (0, 0), 1.0)[here]
        edge.append(np.clip(s[::fine, ::fine] * 8 + 128, 0, 255).astype(np.uint8))
        z = fb / np.maximum(far[-1], 1)  # a pixel is z / f wide there
        t = thick(a, metre * f / np.median(z[a[here] > 0]) if a[here].any() else 1)[here] * z / f
        deep_.append(np.clip((far[-1] - fb / (z + t))[::grid, ::grid] * 16, 0, 255).astype(np.uint8))
    far = np.stack(far)
    # steady from moment to moment, unless something moved
    p, q = np.concatenate([far[:1], far[:-1]]), np.concatenate([far[1:], far[-1:]])
    a, b = (np.exp(-(((v - far) / 0.8) ** 2)) for v in (p, q))
    far = (far + a * p + b * q) / (1 + a + b)
    far = np.stack([np.clip(cv2.GaussianBlur(v, (0, 0), 1.2)[::grid, ::grid] * 32, 0, 65535).astype(np.uint16) for v in far])
    edge = np.stack(edge)
    return far, edge, np.stack(deep_), dict(x=int(x0), y=int(y0), grid=grid, cols=far.shape[2], rows=far.shape[1], fine=fine, mcols=edge.shape[2], mrows=edge.shape[1])


def build(bundle, hints, work, out, corners=(160000, 60000)):
    S = solved(bundle, work)
    pair = Pair(S["G"])
    times = straighten(bundle, work, S, pair)
    blink = still(bundle, work, S)
    say("the still room by its blinking")
    who(work, hints)
    deep(work)
    room = empty(work)
    masks, tick = outlines(work, room), scale(room)
    say("outlines")
    Y, X = np.mgrid[:H, :W].astype(np.float32)
    ever = {c: cv2.dilate(np.unpackbits(masks[c].max(0)).reshape(H, W), box(15)) > 0 for c in SIDES}
    D, waver, look = ({c: room[f"{c}_{k}"].astype(np.float32) for c in SIDES} for k in ("d", "waver", "look"))
    for c in SIDES:
        k = np.isfinite(blink[c]) & ~ever[c]
        off = (D[c] - blink[c])[k]
        say(f"{c}: model against blinking {np.median(off):+.2f} px, half within {np.median(np.abs(off - np.median(off))):.2f}, {100 * (np.abs(off) < 1).mean():.0f} % within one, of {k.sum()} spots")
    # where single moments waver, in the dark, the whole recording's mean picture is steadier
    calm = {c: (kept(work, f"s_{c}.npy")[-1] == 3) & ~ever[c] & (waver[c] > 1) for c in SIDES}
    D = {c: np.where(calm[c], kept(work, f"d_{c}.npy")[-1].astype(np.float32) / 64, D[c]) for c in SIDES}
    glass = {c: np.zeros((H, W), bool) for c in SIDES}
    if hints.get("glass"):  # it shows another room: it is where its frame is, and looks as it did before anybody else came by
        a, b, e = hints["glass"]["plane"]
        for c in SIDES:
            glass[c] = cv2.fillPoly(np.zeros((H, W), np.uint8), [np.array(hints["glass"][c], np.int32)], 1) > 0
            D[c] = np.where(glass[c], (a * X + b * Y + e) / (1 if c == "left" else 1 - a), D[c]).astype(np.float32)
            look[c] = np.where(glass[c][..., None], np.median(kept(work, f"film_{c}.npy")[: hints["glass"]["until"] : 3], 0), look[c])
    for c in SIDES:  # nothing hangs halfway between a thing and what is behind it
        q = np.nan_to_num(D[c], nan=-1.0)
        solid_ = np.where(q > 0, q, 1e6).astype(np.float32)
        high, low = cv2.dilate(q, box(5)), cv2.erode(solid_, box(5))
        # a slanted side goes on beyond, an edge does not
        ends = cv2.dilate(q, box(11)) - cv2.erode(solid_, box(11)) < 1.6 * (high - low)
        D[c] = np.where(ends & (high - low > 0.8 + 3.2 * tick) & (q > 0) & (low < 1e5), np.where(high - q < q - low, high, low), D[c])
    never = {c: room[c + "_free"] == 0 for c in SIDES}
    window = {c: hints.get("window", {}).get(c, [0, 1]) for c in SIDES}
    hidden = {}
    for c in SIDES:
        share = pair.maps[c][0] / S["G"][c]["size"][0]
        a, b = hints.get("take", window).get(c, window[c])
        hidden[c] = (a > 0) & (share < a + 0.004) | (b < 1) & (share > b - 0.004)
    if not (hints.get("glass") or {}).get("shown", True):
        hidden = {c: hidden[c] | glass[c] for c in SIDES}
    there = {c: np.isfinite(D[c]) & (D[c] > 0) & pair.inside[c] & ~never[c] & ~hidden[c] for c in SIDES}
    same = {}
    for c, o, way in (("left", "right", -1), ("right", "left", 1)):
        d = np.nan_to_num(D[c])
        same[c] = np.abs(cv2.remap(np.where(there[o] | never[o] & ~hidden[o], D[o], -99).astype(np.float32), (X + way * d).astype(np.float32), Y, cv2.INTER_NEAREST, borderValue=-99) - d) < 0.7 + 1.3 * tick
    # a guess by one camera alone, or a distance that wavers from moment to moment, is not shown
    firm = {}
    most = max(SIDES, key=lambda c: (glass[c] & pair.inside[c]).sum())
    for c in SIDES:
        steady = waver[c] < 2.5
        m = (calm[c] | (same[c] | np.isfinite(blink[c])) & steady).astype(np.uint8)
        # beside a nearer thing the other camera cannot see it, and the model carries the surface on
        q = cv2.erode(np.where((m > 0) & there[c], D[c], 1e6).astype(np.float32), box(3, 61))
        m |= ((cv2.dilate(m, box(3, 61)) > 0) & (q - 4 * tick < D[c]) & steady).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, box(9))
        for flip, least in ((1, 3000), (0, 400)):
            k, lab, st, _ = cv2.connectedComponentsWithStats(1 - m if flip else m)
            m = np.where(np.isin(lab, [i for i in range(1, k) if st[i, 4] < least]), flip, m).astype(np.uint8)
        # a cut that no edge of a thing asks for is made smooth; glass is shown whole by the camera that sees more of it
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 7) > 0.5
        firm[c] = there[c] & (m | glass[c] if c == most else m & ~glass[c])
    left = surface(D["left"], firm["left"], corners[0], [same["left"], glass["left"]], tick)
    # of the right picture only what the left one does not show, and a seam's width more
    more = (firm["right"] & (~same["right"] | glass["right"])).astype(np.uint8)
    right = surface(D["right"], firm["right"] & (cv2.dilate(cv2.morphologyEx(more, cv2.MORPH_OPEN, box(3)), box(5)) > 0), corners[1], [same["right"], glass["right"]], tick)
    say("surfaces", len(left[1]), "and", len(right[1]), "triangles")

    # what nobody saw: the wall behind and the floor, never before anything that was measured there
    d, k = D["left"], firm["left"] & ~glass["left"]
    up, down = k & (Y < 0.41 * H) & np.isfinite(blink["left"]) & (X < 0.7 * W), k & (Y > 0.87 * H) & (X > 0.33 * W) & (X < 0.7 * W)
    wall, floor = plane(X[up], Y[up], d[up]), plane(X[down], Y[down], d[down])
    end = np.nonzero(glass["left"].any(0))[0] if (hints.get("glass") or {}).get("shown", True) else []
    cover = np.nonzero((hidden["left"] & pair.inside["left"] & (X > 0.5 * W)).sum(0) > 0.5 * H)[0]
    x, y = np.linspace(0.03 * W, (1.1 if len(end) else cover[0] / W if len(cover) else 0.97) * W, 161), np.linspace(0.005 * H, H, 93)
    gx, gy = np.meshgrid(x, y)
    flat = lambda v, a, b: v[0] * a + v[1] * b + v[2]
    both = lambda a, b: np.maximum(flat(wall, a, b), np.where(b > 0.57 * H, flat(floor, a, b), -1e9))
    low = cv2.erode(np.where(k, d, 1e6).astype(np.float32), box(41))
    low = cv2.remap(low, gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    back = both(gx, gy)
    back = np.minimum(back - 2.5 * tick, np.where(low < 1e5, np.maximum(low - 1.5 * tick, back - 60 * tick), back))
    # towards the side, where for a long way nothing is as far as that wall, it comes along with the room
    upright = np.array([np.percentile(v, 3) if len(v) > 60 else np.nan for v in (d[:, i][k[:, i] & (Y[:, i] < 0.9 * H)] for i in range(W))])
    upright = np.interp(x, np.arange(W)[np.isfinite(upright)], ndimage.gaussian_filter1d(upright[np.isfinite(upright)], 12))
    side = np.where(gx > 0.75 * W, upright - 2 * tick, -1e9)
    back = np.maximum(back, side)
    if len(end):  # from a screen on, the screen's own plane, down behind what stands before it
        back = np.where(gx > end[0] + 4, a * gx + b * gy + e - 2 * tick, back)
    back = cv2.GaussianBlur(back.astype(np.float32), (0, 0), 1)
    bare = cv2.erode((k & (np.abs(d - both(X, Y)) < 0.8 + 1.7 * tick) & (room["left_often"] > 20)).astype(np.uint8), box(5))
    behind = carried(look["left"], bare)
    # and it lies in the shade: how much darker the same wall is beside the projector's picture
    lit, rim = look["left"][(bare > 0) & (Y < 0.41 * H)], look["left"][pair.inside["left"] & ~never["left"] & ~np.isfinite(blink["left"]) & (Y > 0.06 * H) & (Y < 0.2 * H) & (X < 0.035 * W)]
    shade = np.clip(np.median(rim, 0) / np.maximum(np.median(lit, 0), 1), 0.05, 1) if len(rim) > 200 else np.full(3, 0.35)
    bad = {c: never[c] | ~pair.inside[c] | hidden[c] for c in SIDES}
    look = {c: np.where(bad[c][..., None], carried(look[c], (~bad[c]).astype(np.uint8)), look[c]) for c in SIDES}
    clear = same["left"] & ~glass["left"] & (look["left"].min(-1) > 12) & (look["left"].max(-1) < 200)
    other = cv2.remap(look["right"].astype(np.float32), (X - np.nan_to_num(D["left"])).astype(np.float32), Y, cv2.INTER_LINEAR)
    say("in the shade a spot is", shade[::-1].round(2), "as bright")
    gain = [float(np.median(look["left"][..., i][clear] / np.maximum(other[..., i][clear], 1))) for i in (2, 1, 0)]

    # somebody who sits is about 1.3 m high, who stands 1.7: enough to know how thick a trunk may be
    a = np.unpackbits(masks["left"][len(times) // 2]).reshape(H, W) > 0
    high = np.ptp(np.nonzero(a.any(1))[0]) * pair.fb / np.median(kept(work, "d_left.npy")[len(times) // 2][a] / 64) / pair.f
    metre = high / (1.3 if np.ptp(np.nonzero(a.any(0))[0]) > 0.5 * np.ptp(np.nonzero(a.any(1))[0]) else 1.7)
    parts, boxes = Parts(), {}
    parts.mesh("left", *left)
    parts.mesh("right", *right)
    parts.put("back", np.round(back * 32).clip(0, 65535).astype("<u2"))
    parts.jpeg("backs", behind, (480, 276), 84)
    for c in SIDES:
        parts.jpeg("plate_" + c, look[c], (960, 552))
        far, edge, behind_, boxes[c] = body(work, c, masks, pair.fb, pair.f, metre)
        v = np.diff(far.astype(np.int32), axis=0, prepend=0)
        v = (v << 1) ^ (v >> 31)
        parts.put("depth_" + c, np.stack([v & 255, v >> 8]).astype(np.uint8))
        if c == "left":
            parts.put("deep_" + c, np.diff(behind_, axis=0, prepend=np.uint8(0)).astype(np.uint8))
        parts.put("edge_" + c, np.diff(edge, axis=0, prepend=np.uint8(0)).astype(np.uint8))
        say("person in the", c, "picture")
    G, plain = S["G"], lambda v: np.asarray(v).tolist()
    head = dict(kind="stage", up=S.get("up", [0.0, -1.0, 0.0]), size=[W, H], f=float(pair.f), unit=pair.base, off=0.0, t=times, gain=gain, shade=[float(v) for v in shade[::-1]],
                back=dict(cols=len(x), rows=len(y), x=[float(x[0]), float(x[-1])], y=[float(y[0]), float(y[-1])]), parts=parts.at,
                cameras={c: dict(turn=plain(pair.back[c][0]), place=plain(pair.back[c][1]), c=plain(pair.c[c]), R=G[c]["R"], at=G[c]["t"], K=G[c]["K"], dist=(list(G[c]["dist"]) + [0] * 5)[:5], film=G[c]["size"], window=window[c], box=boxes[c]) for c in SIDES})
    with open(out + ".part", "wb") as f:
        f.write(json.dumps(head).encode() + b"\n" + b"".join(parts.blobs))
    os.replace(out + ".part", out)
    say(f"{os.path.getsize(out) / 1e6:.1f} MB, {len(times)} moments")


if __name__ == "__main__":
    os.makedirs(sys.argv[3], exist_ok=True)
    build(sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4])
