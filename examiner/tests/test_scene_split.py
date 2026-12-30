"""What a picture kept out may teach: no colour, no light. With made-up pictures and stand-ins for the learned models also a rear camera without a face, and when a lens zoomed.
.venv-scene: test_scene_split.py"""

import contextlib
import io
import json
import os
import runpy
import shutil
import sys
import types

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
w = os.path.join(HERE, "work", "test_scene_split")
bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, more)


def script(name, args, **modules):
    """Runs a program of scene/ in here, with these modules in place of the real ones: what it printed, and what stopped it"""
    said, argv, had, wrong = io.StringIO(), sys.argv, {k: sys.modules.get(k) for k in modules}, None
    path = list(sys.path)
    sys.modules.update(modules)
    sys.argv = [os.path.join(HERE, "scene", name), *args]
    try:
        with contextlib.redirect_stdout(said):
            runpy.run_path(sys.argv[0], run_name="__main__")
    except (Exception, SystemExit) as e:
        wrong = e
    finally:
        sys.argv, sys.path[:] = argv, path
        for k, v in had.items():
            sys.modules.pop(k) if v is None else sys.modules.update({k: v})
    return said.getvalue(), wrong


DARK = 70  # picture i is all of one grey, 8 i above this


def people(n, boxed, rear=False):
    """people.py on n pictures of one large face, a person being found in those of `boxed`: what each session was given to follow, and from where"""
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w + "/images")
    number = lambda a: int(round((float(np.asarray(a, float).mean()) - DARK) / 8))
    for c in "fb" if rear else "f":
        for i in range(n):
            cv2.imwrite(f"{w}/images/{c}{i:04d}.jpg", np.full((64, 36, 3), DARK + 8 * i, np.uint8))
    m = np.zeros((n, 468, 2))
    m[:, :, 1] = np.linspace(10, 40, 468)
    z = dict(f_k=np.eye(3), f_gyro=np.repeat(np.eye(3)[None], n, 0), f_marks=m, f_size=[36, 64])
    if rear:
        z.update(b_k=np.eye(3), b_gyro=np.repeat(np.diag([1.0, -1, -1])[None], n, 0), b_marks=np.full((n, 468, 2), np.nan), b_size=[36, 64])
    np.savez(w + "/marks.npz", **z)
    np.savez(w + "/times.npz", t=np.arange(n) / 15)
    sessions = []

    class Model:
        def to(self, *a, **k):
            return self

        eval = to

    class Detector(Model):
        def __call__(self, x):
            here = number(x[0].cpu().numpy() * 255) in boxed
            k = int(here)
            return [dict(labels=torch.ones(k, dtype=torch.int64), scores=torch.ones(k), boxes=torch.tensor([[2.0, 2, 10, 20]] * k).reshape(-1, 4), masks=torch.full((k, 1, 32, 18), 0.2))]

    class Sam(Model):
        from_pretrained = classmethod(lambda cls, *a, **k: cls())

        def __call__(self, inference_session, frame_idx):
            pass

        def propagate_in_video_iterator(self, s, start_frame_idx, reverse):
            for k in range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, len(s["of"])):
                yield types.SimpleNamespace(frame_idx=k, pred_masks=torch.full((1, 1, 64, 36), 9.0))

    class Ready:
        from_pretrained = classmethod(lambda cls, *a, **k: cls())

        def init_video_session(self, video, **k):
            sessions.append(dict(of=[number(v) for v in video], seeds=[]))
            return sessions[-1]

        def add_inputs_to_inference_session(self, inference_session, frame_idx, **k):
            inference_session["seeds"].append(inference_session["of"][frame_idx])

        def post_process_masks(self, m, **k):
            return m

    vision = types.ModuleType("torchvision")
    vision.models = types.SimpleNamespace(detection=types.SimpleNamespace(maskrcnn_resnet50_fpn_v2=lambda **k: Detector()))
    learned = types.ModuleType("transformers")
    learned.Sam2VideoModel, learned.Sam2VideoProcessor = Sam, Ready
    said, wrong = script("people.py", [w], torchvision=vision, transformers=learned)
    return sessions, said, wrong


s, said, wrong = people(17, set(range(17)), rear=True)
check(wrong is None and os.path.exists(w + "/side.npz") and "no face close" in said, "a rear camera without a face close to it is said, and no more", wrong or "")


def film(late_ms, changes, rear=True):
    """film.py on a dot at (360, 1140), the front camera beginning `late_ms` after the rear one: for each picture the seconds since either began, and where the dot is"""
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    start, im = 1_700_000_000_000.0, np.zeros((1280, 720, 3), np.uint8)
    cv2.circle(im, (360, 1140), 6, (255, 255, 255), -1)
    camera = lambda name: dict(position=name, width=720, height=1280, intrinsics=dict(fx=950.0, fy=950.0, cx=360.0, cy=640.0), focal=changes)
    json.dump(dict(cameras=[camera("front"), camera("back")]), open(w + "/capture.json", "w"))
    json.dump({}, open(w + "/report.json", "w"))
    times = dict(a=start + late_ms + np.arange(60) * 1000 / 30, b=start + np.arange(66) * 1000 / 30)
    checks, align, viewer = (types.ModuleType(q) for q in ("checks", "align", "viewer"))
    checks.part_files = lambda d, m, kind: [1] if rear else []
    checks.iter_frames = lambda d, m, tmp, name="a.mp4", **k: ((t, im) for t in times[name[0]])
    align.BACK_LEAD_MS = 0
    viewer.read_manifest = lambda d, r: ({}, None)
    with_ = types.ModuleType("shared"); with_.picture, with_.align = checks, align
    said, wrong = script("film.py", [w, w + "/out"], shared=with_, viewer=viewer)
    if wrong:
        return said, wrong, None
    T, out = np.load(w + "/out/times.npz"), []
    for c, t in (("f", T["t"]), ("b", T["tb"])):
        for i, v in enumerate(t):
            y, x = np.nonzero(cv2.imread(f"{w}/out/images/{c}{i:04d}.jpg", 0) > 127)
            out.append((c, (T["wall0"] + 1000 * v - (start if rear else start + late_ms)) / 1000, y.mean(), T["zoomed"]["fb".index(c), i]))
    return out, None, T


NEAR = 640 + 500 * 950 / 969  # where the dot goes once the lens has zoomed
for late, rear in ((200, True), (200, False)):
    got, wrong, T = film(late, [[0, 950], [1, 969]], rear)
    check(wrong is None and all(abs(y - (NEAR if t > 0.999 else 1140)) < 0.6 for _, t, y, _ in got), "a lens's change is found by the time both films share" + ("" if rear else ", or the one there is"), wrong or [(c, round(t, 2), round(y, 1)) for c, t, y, _ in got if 0.85 < t < 1.15])
    check(wrong is None and T["t"][0] >= 0 and T["t"][0] < 0.1 and T["wall0"] == 1_700_000_000_000.0 + late, "and the times told still count from the front camera's first picture")


import ast

import scene3d

sys.path.insert(0, os.path.join(HERE, "scene"))
from scene.split import kept_out


def part(name, begins, at, **known):
    """Runs one piece of a program that cannot be run as a whole here: the statements that begin so"""
    text = open(os.path.join(HERE, "scene", name)).read()
    of = [q for q in ast.walk(ast.parse(text)) if isinstance(q, (ast.For, ast.If)) and (ast.get_source_segment(text, q) or "").startswith(begins)]
    assert len(of) == 1, (name, begins, len(of))
    exec(compile(ast.Module(of, []), name, "exec"), known)
    return known[at]


# how much a picture's colours count goes by how sharp it is beside the others
views = [(0, i) for i in range(16)]
direct = {k: True for k in views}
held = {k for k in views if kept_out(k[1])}
sharp = np.array([10.0 if i < 3 else 1.0 for i in range(16)])
weights = []
for v in (1.0, 10.0):
    sharp[4] = v
    weights.append(part("fit.py", "for q, k in enumerate(views):\n", "fw", np=np, views=views, bl=sharp, direct=direct, test=held, fw={}))
check(all(weights[0][k] == weights[1][k] for k in views if k not in held), "a sharper picture kept out makes no other count less", [round(q[0, 5], 2) for q in weights])

# the bare ceiling round a head, which learned depth takes for part of it: as far as the person instead of six times that
d, p = np.full((40, 40), 2.4), np.zeros((40, 40), np.uint8)
d[20:], p[20:] = 0.4, 255
d[10:20] = 0.5
md = part("fit.py", "if (p > 127).mean() > 0.02:", "md", np=np, p=p, d=d, md=d.copy(), o=dict(beyond=1.6))
check((md[10:20] == 0).all() and (md[:10] == 2.4).all() and (md[20:] == 0.4).all(), "a room hardly farther than the person is not taken as measured; what is, and the person, are")

# net.py never finds the light of a picture kept out: it stays 0, which is no light that was filmed
V = dict(mirror=np.zeros(24, bool), cam=np.zeros(24, int), cams=np.array(["b"]), i=np.arange(24))
lr = np.full((24, 9), 0.5)
lr[kept_out(V["i"])] = 0
at = np.arange(24) / 15
told = part("netexport.py", 'for k in ("lr", "lp"):', "L", np=np, V=V, q=dict(lr=torch.tensor(lr), lp=torch.tensor(lr), main=0), kept_out=kept_out, jm=0, T_=at, t=at, P={}, L={})
check(max(np.abs(told[k][1]).max() for k in told) < 1e-9, "a steady light is told as steady, over the pictures kept out too", round(float(np.abs(told["lr"][1]).max()), 3))

# one picture of the mirror alone, and that kept out
known = dict(cams=["b"], T=None, unscored=[], train=[(0, i) for i in range(16) if not kept_out(i)], test={(0, 4)}, direct={(0, i): i != 4 for i in range(16)})
try:
    r = part("fit.py", "for k in sorted(test, key=lambda k: (k[1], k[0])):", "unscored", **known)
except IndexError as e:
    r = e
check(r == ["b0004"], "fit.py names a picture like which none may teach, and goes on", r)
known = dict(unscored=[], kind=np.array([2, 2, 2, 3]), train=[0, 1, 2], test={3}, V=dict(name=np.array(["b0001", "b0002", "b0003", "b0004"])))
try:
    r = part("net.py", "for q in sorted(test, key=lambda q: (kind[q], q)):", "unscored", **known)
except ValueError as e:
    r = e
check(r == ["b0004"], "and so does net.py", r)

# the glass laid flat: what hangs beside it is coloured by the pictures that may teach
from scipy.spatial.transform import Rotation as Ro


def flat_wall(tint_of):
    """glassmap.py on 24 pictures of a plain wall, those of `tint_of` red: the middle of the wall's picture"""
    shutil.rmtree(w, ignore_errors=True)
    for f in ("images", "views", "net"):
        os.makedirs(f"{w}/{f}")
    n = 24
    K = np.array([[870.0, 0, 360], [0, 870, 640], [0, 0, 1]])
    C = np.c_[0.02 * np.sin(np.arange(n)), 0.02 * np.cos(np.arange(n)), np.full(n, -0.5)]
    for i in range(n):
        cv2.imwrite(f"{w}/images/f{i:04d}.jpg", np.full((1280, 720, 3), (30, 30, 220) if i in tint_of else (120, 120, 120), np.uint8))
    np.savez(w + "/poses.npz", R=np.repeat(np.eye(3)[None, None], n, 1), C=C[None], seen=np.full((1, n), 50), mirror=[0, 0, -1.0, 0], down=[0, 1.0, 0], cams=["f"], focal=[1.0], k1=[0.0], screen=np.zeros(3))
    np.savez(w + "/marks.npz", f_k=K, f_size=[720, 1280])
    np.savez(w + "/side.npz", f_direct=np.zeros(n, bool))
    np.savez(w + "/times.npz", t=np.arange(n) / 15)
    np.savez(w + "/headpose.npz", I=np.arange(n), R=np.repeat(np.eye(3)[None], n, 0), C=np.zeros((n, 3)), width=0.14)
    np.savez(w + "/deep.npz", names=[f"f{i:04d}" for i in range(n)], depth=np.full((n, 64, 36), 0.5, np.float32))
    np.savez(w + "/scale.npz", keys=[(0, i) for i in range(n)], v=[(1.0, 0.0, 1.0, 1.0)] * n)
    np.savez(w + "/glass.npz", keys=np.zeros((0, 2), int), v=np.zeros((0, 2)))
    np.savez(w + "/views/views.npz", name=np.array([f"f{i:04d}" for i in range(n)]))
    torch.save(dict(lr=torch.zeros(n, 6), cam=torch.eye(4)[None, :3]), w + "/net/duo.pt")
    said, wrong = script("glassmap.py", [w])
    if wrong:
        return wrong
    a = cv2.imread(w + "/net/wall.jpg")
    return a[a.shape[0] // 2, a.shape[1] // 2].astype(int)


plain, red = flat_wall(()), flat_wall(range(4, 24, 8))
check(np.array_equal(plain, red), "red pictures kept out do not redden the wall beside the glass", (plain, red))
check(not np.array_equal(plain, flat_wall(range(0, 24, 8))), "those that may teach do")

# the older method: what is measured, in how many pictures, and when they were taken
e = torch.full((100, 100), 10 ** (-1.9))
person, nobody = torch.ones(100, 100, dtype=torch.bool), torch.zeros(100, 100, dtype=torch.bool)
db, many = scene3d.summed([[scene3d.mean_db(e, nobody if i == 9 else person), None] for i in range(10)])
check(abs(db[0] - 19) < 0.01 and many == [9, 0] and db[1] == 0, "a picture without the person is no measurement of them", (db, many))
few = person.clone()
few[20:] = False
check(scene3d.mean_db(e, few) is None, "nor is one that shows a scrap")
made = lambda n_: dict(held_out_db=dict(person=30.0, room=30.0), scores={"person f": [30.0, 0.9, n_], "reflected person f": [30.0, 0.9, 9]})
check(not scene3d.measured(made(2)) and scene3d.measured(made(3)) and not scene3d.measured(dict(held_out_db=dict(room=30.0))), "too few pictures of the person are no pass")
s = scene3d.Scene.__new__(scene3d.Scene)
rng = np.random.default_rng(0)
s.n, s.test, s.images, s.masks = 16, [4, 12], torch.tensor(rng.integers(90, 110, (16, 64, 64, 3)).astype(np.uint8)), torch.full((16, 64, 64), 255, dtype=torch.uint8)
s.images[:3] = torch.tensor(rng.integers(0, 255, (3, 64, 64, 3)).astype(np.uint8))
a = s.crispness()
s.images[4] = torch.tensor(rng.integers(0, 255, (64, 64, 3)).astype(np.uint8))
b = s.crispness()
check(np.array_equal(np.delete(a, [4, 12]), np.delete(b, [4, 12])), "there too a sharper picture kept out makes no other count less", np.round(np.abs(a - b).max(), 2))
from shared import films

shutil.rmtree(w, ignore_errors=True)
os.makedirs(w)
path = w + "/video.mp4"
open(path, "wb").write(b"film")
check(scene3d.clock(path)(120) == 4.0, "without kept times a picture is placed by its number")
films.keep(path, 1_700_000_000_000 + np.arange(200) * 1000 / 60)
check(abs(scene3d.clock(path)(120) - 2.0) < 1e-3, "with them picture 120 of a film of 60 a second is taken at 2 s", scene3d.clock(path)(120))
shutil.rmtree(w, ignore_errors=True)
print("SCENE SPLIT", "OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
