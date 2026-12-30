"""The same real points found by both cameras at one instant, and whether they fit one space: the page's Matches view. Never part of the verdict or the score.

    python -m checks.matches.view RECORDING-FOLDER      runs in .venv-scene; writes work/matches.json, ten instants a second

One camera sees the person and the other the mirror. A mirror image turned over is what a second camera behind the mirror would film, so the pictures of one
instant are a stereo pair: room and person together obey a single camera movement. That movement is fitted to half of the points, and only the other half is told.
Numbers and limits: notes/MATCHES.md."""
import hashlib
import json
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np

from shared import ROOT, films, made

STEP = 0.1                    # seconds between instants
APART = 0.02                  # the two pictures of an instant are never further apart, in seconds
SURE = 0.5                    # of the matcher, that a point is in both pictures
ACROSS = 720.0                # errors are told in pixels of a picture this wide
FITS = 3.0                    # of those; what is further off does not fit
FITS_CODES = 6                 # the same, where the phone's codes tell the cameras' places: only one turn of the back lens for the whole recording is found from the points then
CELL, LEAST, MOST = 16, 60, 400  # one point per cell of so many pixels, so that no part of the picture outvotes the rest; points an instant needs, and shows
MADE = 2                      # goes up when the matches have to be found anew
WHERE = os.path.join(os.path.dirname(ROOT), "third_party", "RoMaV2")
SHA256 = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"


class RoMa:
    """Parskatt/RoMaV2 at 95c9968 (MIT) with its weights v2.0.1 as weights.pt; its picture features are facebookresearch/dinov3 at adc25445, in dinov3/"""

    def __init__(self):
        import torch

        with open(os.path.join(WHERE, "weights.pt"), "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise RuntimeError("the matcher's weights are not the ones that were tested")
        sys.path.insert(0, os.path.join(WHERE, "src"))
        fetch, read = torch.hub.load, torch.hub.load_state_dict_from_url
        # both would go to the network
        torch.hub.load = lambda repo_or_dir, model, skip_validation=None, **how: fetch(os.path.join(WHERE, "dinov3"), model, source="local", **how)
        torch.hub.load_state_dict_from_url = lambda url, map_location=None: torch.load(os.path.join(WHERE, "weights.pt"), map_location=map_location, weights_only=True)
        try:
            from romav2 import RoMaV2

            self.net = RoMaV2(RoMaV2.Cfg(setting=os.environ.get("ALETHES_MATCHER", "base")))
        finally:
            torch.hub.load, torch.hub.load_state_dict_from_url = fetch, read
        self.net.eval()
        torch.manual_seed(0)

    def __call__(self, a, b):
        """Points of picture a and where they are in b, in pixels"""
        import torch

        with torch.inference_mode():
            q, sure = self.net.sample(self.net.match(a[..., ::-1].copy(), b[..., ::-1].copy()), 6000)[:2]
            p = self.net.to_pixel_coordinates(q, *a.shape[:2], *b.shape[:2])
        good = (sure > SURE).cpu().numpy()
        return tuple(x.float().cpu().numpy().astype(float)[good] for x in p)


def spread(a, b):
    """One pair per cell of either picture, in an order that says nothing"""
    some = np.random.default_rng(0).permutation(len(a))
    for x in (a, b):
        some = some[np.sort(np.unique((x[some] // CELL).astype(int) @ [1, 10000], return_index=True)[1])]
    return some


def fit(a, b, ka, kb, wide=(ACROSS, ACROSS)):
    """How far each pair is, in pixels ACROSS wide, from the camera movement the pairs of even number tell; None where they tell none. `wide`: the two pictures' widths"""
    if len(a) < LEAST:
        return None
    rays = lambda x, k: np.c_[(x - k[:2, 2]) / k[[0, 1], [0, 1]], np.ones(len(x))]
    p, q = rays(a, ka), rays(b, kb)
    px = ACROSS * (ka[0, 0] / wide[0] + kb[0, 0] / wide[1]) / 2
    e = cv2.findEssentialMat(p[::2, :2], q[::2, :2], np.eye(3), method=cv2.USAC_MAGSAC, prob=0.9999, threshold=1.5 / px, maxIters=5000)[0]
    if e is None or e.shape[0] < 3:
        return None
    x, y = p @ e[:3].T, q @ e[:3]
    return px * np.abs((q * x).sum(1)) / np.sqrt((x[:, :2] ** 2).sum(1) + (y[:, :2] ** 2).sum(1))


def instants(ta, tb):
    """Pairs of picture numbers taken at the same time, STEP apart: the same two that the page shows together (viewer.second_view)"""
    out, due, steps = [], -np.inf, np.diff(ta)
    half = float(np.median(steps[steps > 0])) / 2 if (steps > 0).any() else 0.017
    for i, t in enumerate(ta):
        if t >= due:
            j = max(0, int(np.searchsorted(tb, t + half, "right")) - 1)
            if abs(tb[j] - t) <= APART:
                out.append((i, j))
                due = t + STEP - 1e-6
    return out


def pictures(path, wanted, tall=1280):
    """(number, picture) of those pictures of a film, no taller than that, in order and one at a time: together they would fill the memory"""
    cap, left, i = cv2.VideoCapture(path), set(wanted), 0
    while left and cap.grab():
        if i in left:
            left.discard(i)
            ok, f = cap.retrieve()
            if ok:
                s = tall / max(f.shape[:2])
                yield i, cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f
        i += 1
    cap.release()


def lens_told(d):
    """What the recording says of its lenses, to know when it says something else"""
    c = made.told(os.path.join(d, "capture.json"))
    return hashlib.sha256(json.dumps([c.get("cameras"), c.get("intrinsics"), c.get("frame")], sort_keys=True).encode()).hexdigest()[:16]


def lenses(d, a, b):
    from checks.head import check as head

    capture = made.told(os.path.join(d, "capture.json"))
    return head.lens(capture, "front", *a.shape[1::-1]), head.lens(capture, "back", *b.shape[1::-1])


def paths(d):
    """Both films, where both are there and it is known when their pictures were taken"""
    both = made.film(d), made.film(d, made.BACK)
    return both if all(both) and all(films.seconds(p) is not None for p in both) else None


def by_place(d, found, k, wide, t):
    """How far each pair is, in pixels ACROSS wide, from where the phone's own codes put the two cameras; None where they do not tell, and None at all where too few pictures do"""
    from checks.matches import place

    known = place.known(d)
    if len(known) < 10:
        return None
    lens, at = place.PHONES[place.phone(d)][1], [place.between(known, t, i) for i, *_ in found]
    turn = place.askew([(p[::2], q[::2], *k, *m) for (_, _, p, q), m in zip(found, at) if m is not None and len(p) >= LEAST], lens)
    if turn is None:
        return None
    px = ACROSS * (k[0][0, 0] / wide[0] + k[1][0, 0] / wide[1]) / 2
    return [None if m is None or len(p) < LEAST else px * np.abs(place.off(p, q, *k, *place.pair(*m, lens, turn))) for (_, _, p, q), m in zip(found, at)]


def look(d, matcher):
    """What the page shows. A point is [x, y in the front picture, x, y in the back one, in thousandths of its width and height, tenths of a pixel off]"""
    both = paths(d)
    if both is None:
        return None
    told = {"films": [made.of(p, keep=False) for p in both], "stats": [made.stat(p) for p in both], "lens": lens_told(d), "made": MADE, "place": place_told(d), "fits": FITS, "n": [], "n2": [], "points": []}
    pairs = instants(*(films.seconds(p) for p in both))
    k, found, back, last = None, [], pictures(both[1], {j for _, j in pairs}), (-1, None)
    of = dict(pairs)
    for i, front in pictures(both[0], of):
        j = of[i]
        while last is not None and last[0] < j:
            last = next(back, None)
        if last is None or last[0] != j:
            continue
        # which of the two sees the mirror does not matter: turning over the other one gives the same pair seen from behind
        a, b = front[:, ::-1], last[1]
        if k is None:
            k = lenses(d, a, b)
            if any(q is None for q in k):
                return {**told, "why": "the lenses are not known"}
            k[0][0, 2] = a.shape[1] - 1 - k[0][0, 2]
        p, q = matcher(a, b)
        s = spread(p, q)
        found.append((i, j, p[s], q[s]))
        sizes = np.array([a.shape[1::-1], b.shape[1::-1]])
    if not found:
        return told
    offs = by_place(d, found, k, sizes[:, 0], films.seconds(both[0]))
    told["by"], told["fits"] = ("points", FITS) if offs is None else ("codes", FITS_CODES)
    for (i, j, p, q), off in zip(found, offs or [fit(p, q, *k, sizes[:, 0]) for _, _, p, q in found]):
        some = np.arange(1, 0 if off is None else len(p), 2)[:MOST]
        told["n"].append(i)
        told["n2"].append(j)
        p = np.c_[sizes[0, 0] - 1 - p[:, 0], p[:, 1]]
        told["points"].append(np.c_[1000 * (p[some] + 0.5) / sizes[0], 1000 * (q[some] + 0.5) / sizes[1], 10 * np.minimum(off[some], 99)].round().astype(int).tolist() if len(some) else [])
    return told


def place_told(d):
    """Which work/place.json there is, to know when there is another"""
    file = os.path.join(d, "work", "place.json")
    return made.stat(file) if os.path.exists(file) else None


def fits(d, told):
    """Whether what a matches.json holds belongs to the films as they are now; reads neither"""
    both = paths(d)
    if both is None or not told:
        return False
    stats, names = told.get("stats") or [], told.get("films") or []
    return len(stats) == len(names) == 2 and told.get("made") == MADE and told.get("lens") == lens_told(d) and told.get("place") == place_told(d) and all(s == made.stat(p) or f == made.known(p) for p, s, f in zip(both, stats, names))


def current(d):
    """Whether there is nothing to do: work/matches.json fits, or none can be made here"""
    return paths(d) is None or not os.path.exists(os.path.join(WHERE, "weights.pt")) or fits(d, made.told(os.path.join(d, "work", "matches.json")))


def main(d):
    file = os.path.join(d, "work", "matches.json")
    if paths(d) is None:
        raise SystemExit("not filmed by both cameras")
    told = look(d, RoMa())
    with open(file + ".part", "w") as f:
        json.dump(told, f, separators=(",", ":"))
    os.replace(file + ".part", file)
    off = [np.array(p)[:, 4] / 10 for p in told["points"] if p]
    print(len(told["n"]), "instants,", len(off), "with matches, judged by the", told.get("by"), ";", "in the middle one %.0f %% fit, in the worst %.0f %%" % tuple(100 * f([(q <= told["fits"]).mean() for q in off]) for f in (np.median, np.min)) if off else "")


if __name__ == "__main__":
    main(sys.argv[1])
