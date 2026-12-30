"""Where the phone stands before the mirror, by its own codes, and so where the front camera's mirror picture is taken from, as the back camera sees it.

That place is not fitted to the person or the room: the size of the codes, their place beside the front lens and that of the back lens are the phone's own. Only how askew the back lens stands is found from matched points, once for a whole recording.

.venv/bin/python -m checks.matches.place BUNDLE   writes work/place.json"""
import hashlib
import json
import os
import sys

if __name__ == "__main__":
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from checks.matches import view
from shared import films, made, picture, rigid

# metres, in the front camera's axes (right, down, out of the screen): the middle of the screen, and the back lens
PHONES = {"iPhone17,3": (np.array([0.0112, 0.0655, 0.0]), np.array([-0.0150, 0.0195, -0.0080]))}
OVER, ROUND = np.diag([-1.0, 1, 1]), np.diag([-1.0, 1, -1])  # a picture turned over; the back camera's axes
MISFIT = 1.5, 0.007  # pixels in a film 1080 wide, and of the codes' height in it, which near the glass counts for more: beyond both together, they were not found where they are
LEAST = 5  # marks
INSTANTS = 5  # with matches, to tell how askew the back lens stands
MADE = 2  # goes up when the places have to be found anew


def codes(im, which, session, layout):
    """The marks of both codes in a picture: (where on the screen, metres; where in the picture), or None"""
    ours = [(which.get(t), q) for t, q in picture.read_qr(im) if picture.is_alethes_qr(t, session)]
    found = rigid.locate(im if im.ndim == 2 else im.mean(2).astype(np.uint8), ours, layout) if ours else None
    if not found or isinstance(found, tuple) or not found["located"] or not found["mirrored"] or len(found["image_points"]) < LEAST:
        return None
    return np.asarray(found["layout_points"], float) / 1000, np.asarray(found["image_points"], float)


def mirror(on, at, k, screen):
    """(normal, metres, pixels off): the mirror that shows the codes there. A phone is rigid, so its codes have three ways to move, not six"""
    p = np.c_[on, np.zeros(len(on))] @ rigid.B.T + screen

    def off(x):
        n = np.array([x[0], x[1], 1.0]) / np.sqrt(x[0] ** 2 + x[1] ** 2 + 1)
        u = (p - 2 * np.outer(p @ n - x[2], n)) @ k.T
        return (u[:, :2] / u[:, 2:] - at).ravel()

    far = k[0, 0] * np.linalg.norm(p[0] - p[-1]) / max(np.linalg.norm(at[0] - at[-1]), 1e-6) / 2
    x, w = np.array([0.0, 0.0, far]), np.ones(2 * len(on))
    for _ in range(12):
        e = off(x)
        J = np.stack([(off(x + h) - e) / 1e-6 for h in 1e-6 * np.eye(3)], 1)
        w = np.repeat(1 / np.sqrt(1 + np.hypot(e[::2], e[1::2]) ** 2), 2)  # a mark found wrongly pulls little
        x = x - np.linalg.lstsq(J * w[:, None], e * w, rcond=None)[0]
        if not (np.abs(x[:2]) < 3).all() or not 0.02 < x[2] < 10:
            return np.array([0.0, 0, 1]), far, np.inf
    n = np.array([x[0], x[1], 1.0])
    return n / np.linalg.norm(n), float(x[2]), float(np.sqrt(2 * (off(x) ** 2).mean()))


def pair(n, far, lens, turn=np.eye(3)):
    """(R, t): from the turned-over mirror picture's camera to the back one; `turn`: how the back lens stands askew"""
    return turn @ ROUND @ (np.eye(3) - 2 * np.outer(n, n)) @ OVER, turn @ ROUND @ (2 * far * n - lens)


def askew(some, lens, most=4.0):
    """How the back lens stands askew to the front one: one small turn for a whole recording, that every phone has its own of.

    some: [(a, b, ka, kb, normal, metres)]. None where it comes out larger than a phone's can be"""
    some = [(a[:: max(1, len(a) // 60)], b[:: max(1, len(b) // 60)], *r) for a, b, *r in some if len(a)]
    if len(some) < INSTANTS:
        return None
    all_ = lambda x: np.concatenate([1e3 * off(a, b, ka, kb, *pair(n, far, lens, turned(x))) for a, b, ka, kb, n, far in some])
    x = np.zeros(3)
    for _ in range(25):
        e = all_(x)
        J = np.stack([(all_(x + h) - e) / 1e-4 for h in 1e-4 * np.eye(3)], 1)
        w = 1 / np.sqrt(1 + (e / 3) ** 2)
        step = np.linalg.lstsq(J * w[:, None], e * w, rcond=None)[0]
        x = x - step * min(1, 0.02 / max(np.linalg.norm(step), 1e-9))
        if np.linalg.norm(step) < 1e-5:
            break
    return turned(x) if np.degrees(np.linalg.norm(x)) < most else None


def turned(x):
    a = np.linalg.norm(x)
    if a < 1e-12:
        return np.eye(3)
    k = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]) / a
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def off(a, b, ka, kb, R, t):
    """How far, with a sign, matched points are from where these two cameras allow them, in units of the pictures' focal length"""
    a, b = np.c_[a, np.ones(len(a))] @ np.linalg.inv(ka).T, np.c_[b, np.ones(len(b))] @ np.linalg.inv(kb).T
    t = t / np.linalg.norm(t)
    e = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    x, y = a @ e.T, b @ e
    return (b * x).sum(1) / np.sqrt((x[:, :2] ** 2).sum(1) + (y[:, :2] ** 2).sum(1))


def phone(d):
    c = made.told(os.path.join(d, "capture.json"))
    return next((str(c[k]) for k in ("device_model", "device", "model") if str(c.get(k)) in PHONES), None)


def source(d):
    both = view.paths(d)
    report = made.told(os.path.join(d, "report.json"))
    if both is None or phone(d) is None or not (report.get("structural") or {}).get("slots"):
        return None
    told = [report.get("session"), report["structural"]["slots"], [made.told(os.path.join(d, "capture.json")).get(k) for k in ("layout", "screen")]]
    return {"stats": [made.stat(p) for p in both], "lens": view.lens_told(d), "codes": hashlib.sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:16], "made": MADE}


def current(d):
    """Whether there is nothing to do: work/place.json belongs to the film as it is, or the phone's measures are not known"""
    of = source(d)
    return of is None or {k: v for k, v in made.told(os.path.join(d, "work", "place.json")).items() if k in of} == of


def known(d):
    """{picture number: (normal, metres)} of the front film, empty where there are none or they are of another film"""
    told = made.told(os.path.join(d, "work", "place.json"))
    return {int(n): (np.array(m[:3]), m[3]) for n, m in zip(told["n"], told["mirror"])} if told and source(d) is not None and current(d) else {}


def between(places, t, n, most=0.4):
    """The mirror at picture n: as found there, or from the pictures before and after where a pattern was just changing"""
    if n in places:
        return places[n]
    a, b = max((i for i in places if i < n), default=None), min((i for i in places if i > n), default=None)
    if a is None or b is None or t[b] - t[a] > most:
        return None
    w = (t[n] - t[a]) / (t[b] - t[a])
    m = (1 - w) * places[a][0] + w * places[b][0]
    return m / np.linalg.norm(m), (1 - w) * places[a][1] + w * places[b][1]


def main(d):
    of = source(d)
    if of is None:
        raise SystemExit("this phone's measures are not known")
    report, both, layout = made.told(os.path.join(d, "report.json")), view.paths(d), rigid.Layout(made.told(os.path.join(d, "capture.json")))
    which = {text: k for text, (_, k) in picture.symbol_index(sorted(report["structural"]["slots"], key=lambda s: s["index"])).items()}
    n, out, seen, screen = [], [], 0, PHONES[phone(d)][0]
    for i, im in view.pictures(both[0], [i for i, _ in view.instants(*(films.seconds(p) for p in both))], 9999):
        seen += 1
        got, k = codes(im, which, report["session"], layout) if layout.metric else None, view.lenses(d, im, im)[0]
        if got is None or k is None:
            continue
        normal, far, wrong = mirror(*got, k, screen)
        if wrong <= MISFIT[0] * im.shape[1] / 1080 + MISFIT[1] * np.ptp(got[1][:, 1]):
            n.append(i)
            out.append([*(round(float(v), 6) for v in normal), round(far, 5)])
    file = os.path.join(d, "work", "place.json")
    with open(file + ".part", "w") as f:
        json.dump({**of, "n": n, "mirror": out}, f, separators=(",", ":"))
    os.replace(file + ".part", file)
    print(len(n), "of", seen, "pictures tell where the phone stands")


if __name__ == "__main__":
    main(sys.argv[1])
