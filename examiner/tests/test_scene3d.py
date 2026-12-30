"""scene3d.py on a made-up room and person whose places are known: scale, poses, the fit, and the file for the viewer.
Needs the GPU; about half a minute. Runs in .venv-scene."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

import scene3d as S

fails = 0


def expect(name, ok, got=""):
    global fails
    fails += not ok
    print("ok  " if ok else "FAIL", name, got)


def turn(x, y):
    return cv2.Rodrigues(np.array([0, y, 0.0]))[0] @ cv2.Rodrigues(np.array([x, 0, 0.0]))[0]


W, H, N, FAR = 180, 320, 40, 7.3  # FAR: the unit the camera path comes in, unknown to the fit
K = np.array([[220.0, 0, 90], [0, 220, 160], [0, 0, 1]])
rng = np.random.default_rng(1)
u, v = rng.uniform(-6, 6, (2, 9000))
wall = np.c_[u, v, 7 + 0.8 * np.sin(u)]
ball = rng.normal(size=(5000, 3))
ball = ball / np.linalg.norm(ball, axis=1, keepdims=True) * [0.55, 0.75, 0.6]
paint = lambda x, s: 0.5 + 0.4 * np.sin(x * s + [0, 2, 4])
rooms, people = paint(wall, 2.0), paint(ball, 6.0)

t = np.linspace(0, 1, N)
rc = np.array([turn(0.03 * np.sin(5 * a), 0.25 * np.sin(6 * a)) for a in t])
cc = np.c_[0.5 * np.sin(6 * t), 0.2 * np.cos(4 * t), 0.1 * t]
rh = np.array([turn(0.1 * np.sin(7 * a), 0.6 * np.sin(4 * a)) for a in t])
th = np.c_[0.1 * np.sin(3 * t), 0.05 * t, 2.6 + 0.1 * np.cos(5 * t)]


def picture(i):
    from metal_gauss.metal_backend import render

    x = np.r_[(wall - cc[i]) @ rc[i].T, (ball @ rh[i].T + th[i] - cc[i]) @ rc[i].T]
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="mps")
    n, m = len(x), len(wall)
    sizes = np.r_[np.full((m, 3), 0.075), np.full((n - m, 3), 0.028)]
    shot = lambda c: render(f(x), f(np.tile([1.0, 0, 0, 0], (n, 1))), f(sizes), f(np.full(n, 0.95)), f((c - 0.5) / S.C0)[:, None], torch.tensor(K, dtype=torch.float32), torch.eye(4), W, H, sh_degree=0)[0].cpu().numpy()
    who = np.r_[np.zeros(m), np.ones(n - m)][:, None]
    deep = shot(np.repeat(1 / x[:, 2:], 3, 1))[..., 0]
    return shot(np.r_[rooms, people]), shot(np.repeat(who, 3, 1))[..., 0], 1 / np.clip(deep, 0.05, None)


with tempfile.TemporaryDirectory(dir=os.path.join(S.HERE, "work") if os.path.isdir(os.path.join(S.HERE, "work")) else S.HERE) as w:
    os.makedirs(os.path.join(w, "images")), os.makedirs(os.path.join(w, "person")), os.makedirs(os.path.join(w, "work"))
    depth = []
    for i in range(N):
        im, m, d = picture(i)
        light = 1 + 0.15 * np.sin(i)  # the picture's brightness wanders
        cv2.imwrite(os.path.join(w, "images", f"{i:04d}.png"), (im * light * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(os.path.join(w, "person", f"{i:04d}.png"), (m * 255).clip(0, 255).astype(np.uint8))
        depth.append(cv2.resize(d, (90, 160)) * 0.4)
    spots = wall[:: 40]
    uv, xyz, at = [], [], []
    for i in range(N):
        p = (spots - cc[i]) @ rc[i].T
        q = p[:, :2] / p[:, 2:] * [220, 220] + [90, 160]
        ok = (q > 2).all(1) & (q < [W - 2, H - 2]).all(1)
        back = cv2.imread(os.path.join(w, "person", f"{i:04d}.png"), 0)
        ok[ok] = back[q[ok, 1].astype(int), q[ok, 0].astype(int)] < 5
        uv.append(q[ok]), xyz.append(spots[ok] * FAR), at.append(np.full(ok.sum(), i))
    np.savez(os.path.join(w, "path.npz"), ids=np.arange(N), rot=rc, tr=-np.einsum("nij,nj->ni", rc, cc) * FAR, uv=np.concatenate(uv), xyz=np.concatenate(xyz), at=np.concatenate(at))
    face = ball[ball[:, 2] < -0.35][:200]
    head = [i for i in range(N) if i not in (17, 18)]  # two frames without face points
    rot, tr = np.array([rc[i] @ rh[i] for i in head]), np.array([rc[i] @ (th[i] - cc[i]) for i in head])
    marks = [(lambda p: p[:, :2] / p[:, 2:] * [220, 220] + [90, 160])(face @ r.T + v) for r, v in zip(rot, tr)]
    np.savez(os.path.join(w, "faces.npz"), ids=head, rot=rot, tr=tr, points=face, marks=marks, inside=np.ones((len(head), len(face)), bool))
    np.savez(os.path.join(w, "depth.npz"), depth=np.array(depth, np.float32), shots=np.arange(N))
    np.save(os.path.join(w, "times.npy"), t * 4)
    json.dump({"camera": "back", "lens": K.tolist()}, open(os.path.join(w, "stretch.json"), "w"))

    S.ROOM, S.PERSON = 20000, 12000
    s = S.Scene(w)
    expect("camera and head share one scale", np.abs(s.world["cc"] - cc).max() < 0.05, f"{np.abs(s.world['cc'] - cc).max():.3f}")
    expect("head stands where it was put", np.abs(s.world["th"][head] - th[head]).max() < 0.05)
    s.fit(700)
    q = s.check()
    expect("held-out frames look like the truth", min(q) > 24, f"person {q[0]:.1f} dB, room {q[1]:.1f} dB")
    out = s.save(w, q)
    size = os.path.getsize(os.path.join(w, "scene.bin"))
    expect("file is as long as its header says", size == sum(out[k]["count"] * out[k]["size"] for k in ("room", "person")), f"{size} bytes")
    expect("every frame has a place", all(len(out[k]) == N for k in ("t", "qc", "cc", "qh", "th", "qt", "tt", "coef", "light_room", "light_person")))
    raw = np.frombuffer(open(os.path.join(w, "scene.bin"), "rb").read(), np.uint8)[: out["room"]["count"] * 20].reshape(-1, 20)
    x = raw[:, :6].copy().view("<u2") / 65535 * (np.array(out["room"]["high"]) - out["room"]["low"]) + out["room"]["low"]
    near = np.abs(x[:, 2] - (7 + 0.8 * np.sin(x[:, 0])))
    expect("the wall is where the wall was", np.median(near) < 0.25, f"{np.median(near):.3f} face widths off")

from scene.join import join, together

rows_ = lambda n, size, of: bytes(k * 10 + of for k in range(n) for _ in range(size))
old_ = (dict(t=[0, 1], unit_m=0.14, room=dict(count=2, size=20), person=dict(count=3, size=97, reach=1), light_room=[1], light_person=[2], person_seen=[1], coef=[0], shapes=24, wall="a", arm=dict(of=[0, 1]), held_out_db=dict(room=27.0, person=30.0)), rows_(2, 20, 1) + rows_(3, 97, 2))
new_ = (dict(t=[0, 1], unit_m=0.14, room=dict(count=1, size=20), person=dict(count=3, size=20), light_room=[5], light_person=[6], person_seen=[0], nodes=dict(count=1), shapes=2, wall="b", held_out_db=dict(room=20.0, person=26.0)), rows_(1, 20, 3) + rows_(3, 20, 4) + b"N" * 14)
head_, body_ = np.array([True, False, False]), np.array([False, True, True])
got_, data_ = join(old_, new_, head_, body_)
expect("joined: the old room and head, then the new body and its paths, at an even place", data_ == rows_(2, 20, 1) + bytes([2]) * 97 + bytes([14]) * 20 + bytes([24]) * 20 + b"\0" + b"N" * 14)
expect("each part keeps its own light", (got_["light_room"], got_["light_person"], got_["light_body"], got_["wall"], got_["towards"]) == ([1], [2], [6], "a", [0, 1]) and "arm" not in got_)
expect("and the worse score is the one told", got_["held_out_db"] == dict(room=27.0, person=26.0) and (got_["person"]["count"], got_["body"]["count"]) == (1, 2))
worse_ = (old_[0] | dict(held_out_db=dict(room=27.0, person=19.0)), old_[1])
expect("but not that of a person nothing is left of", join(worse_, new_, np.zeros(3, bool), np.ones(3, bool))[0]["held_out_db"]["person"] == 26.0)
got_, data_ = join(old_, new_, head_, body_, "net")
expect("or the new room, with its own light and wall", data_[:20] == rows_(1, 20, 3) and got_["light_room"] == [5] and got_["wall"] == "b" and got_["room"]["count"] == 1)
got_, data_ = join(old_, new_, head_, np.array([False, True, False]), back=np.array([True, False, False]))
expect("what backs the head comes after the body, and is told apart", bytes([2]) * 97 + bytes([14]) * 20 + bytes([4]) * 20 in data_)
expect("and is counted with it", (got_["body"]["count"], got_["body"]["back"]) == (2, 1))

line_ = np.c_[np.arange(40) * 0.005, np.zeros((40, 2))]
expect("hair that floats free of the head is told from what hangs together with it", together(np.r_[line_, line_[:5] + [0, 0.03, 0]]).tolist() == [True] * 40 + [False] * 5)

HEAD = [p for _, p, needed in S.WHOLE if needed is False]
ALONE = [p for _, p, needed in S.WHOLE if needed is None]


RIG = [p for _, p in S.RIG]


def in_turn(ran):
    """Each program once, and none before what it needs: the ones of its own row, and what runs beside it by the time it is needed"""
    names = [r[0] for r in ran]
    row = [p for _, p, _ in S.WHOLE if p not in S.BESIDE]
    split = row.index("headmodel.py")
    turn = {p: k for k, p in enumerate(names)}
    after = lambda a, b: a not in turn or b not in turn or turn[a] < turn[b]
    rig = [p for p in RIG if p != "scene/hands.py"]
    pairs = [(a, b) for q in (row, row[:split] + rig) for a, b in zip(q, q[1:])] + [(a, q) for q, (a, _) in S.BESIDE.items()] + [(q, b) for q, (_, b) in S.BESIDE.items()] + [("scene/hands.py", "scene/bodyfit.py")]
    return len(turn) == len(names) and all(after(a, b) for a, b in pairs)


def job(d, breaks=(), db=30.0, flat=False, stopped=None, rig=False, rig_db=30.0, cover=0.95, turns_flat=False):
    """The job with its programs replaced by notes of which ran; returns those, and what the viewer would get."""
    ran, stages = [], S.STAGES
    os.makedirs(os.path.join(d, "work"), exist_ok=True)
    json.dump({"content": {"signals": [{"name": "solid_face", "result": "contradicts" if flat else "supports"}]}}, open(os.path.join(d, "report.json"), "w"))  # as server.py writes it

    def run(venv, program, *a):
        ran.append((program, *(x for x in a if "=" in x)))
        if turns_flat and program == "scene/fit.py" and len([r for r in ran if r[0] == program]) == 1:  # examined again while this runs
            json.dump({"content": {"signals": [{"name": "solid_face", "result": "contradicts"}]}}, open(os.path.join(d, "report.json"), "w"))
        dressed = os.path.join(a[0], "views", "dressed.npz")
        if program == "scene/dress.py":
            os.makedirs(os.path.dirname(dressed), exist_ok=True)
            open(dressed, "wb").close()
        if program == "scene/net.py" and "a whole person" in breaks and os.path.exists(dressed):
            raise SystemExit("broken on purpose")
        if program == stopped:
            raise InterruptedError("stopped")
        if program in breaks or (program in RIG + ["scene/glassmap.py"] and not rig):
            raise SystemExit("broken on purpose")
        for last, folder, score in (("scene/export.py", "fit", db), ("scene/netexport.py", "net", rig_db)):
            if program == last:
                os.makedirs(os.path.join(a[0], folder), exist_ok=True)
                json.dump({"shown": True, "by": folder, "cover": cover if folder == "net" else 1.0, "held_out_db": {"person": score, "room": 30.0}}, open(os.path.join(a[0], folder, "scene.json"), "w"))
                open(os.path.join(a[0], folder, "scene.bin"), "wb").write(b"whole")
        if program == "scene/join.py":
            os.makedirs(os.path.join(a[0], "both"), exist_ok=True)
            json.dump({"shown": True, "by": "both"}, open(os.path.join(a[0], "both", "scene.json"), "w"))
            open(os.path.join(a[0], "both", "scene.bin"), "wb").write(b"whole")
        return []

    def first(d, w, out):
        ran.append(("stretch",))
        S.write(os.path.join(out, "scene.json"), b'{"shown": true, "old": true}')

    keep = S.run, S.stretch
    S.run, S.stretch = run, first
    try:
        S.main(d)
    except InterruptedError:
        return ran, None
    finally:
        S.run, S.stretch = keep
    return ran, json.load(open(os.path.join(d, "work", "scene.json")))


older = lambda ran: [r[0] for r in ran if r[0] not in RIG + ["scene/join.py"]]
before = [p for _, p, _ in S.WHOLE]
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True)
    expect("every program of both fits in its turn, then the new body joined to the older room and head", in_turn(ran) and {r[0] for r in ran} == {*before, *RIG, "scene/join.py"} and ran[-1] == ("scene/join.py",) and got.get("by") == "both")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/fit.py",))
    expect("where the older fit fails the new one makes a room too, and is shown alone", got.get("by") == "net" and ran[-3:] == [("scene/net.py", "alone=0", "steps=12000"), ("scene/glassmap.py",), ("scene/netexport.py",)])
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, db=15.0)
    expect("or where it is poor", got.get("by") == "net" and ran[-3][1] == "alone=0")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, db=float("nan"))
    expect("or its score is no number", got.get("by") == "net" and ran[-3][1] == "alone=0")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/fit.py", "scene/glassmap.py"))
    expect("and where that fails too, the best stretch", got.get("old"))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/join.py",))
    expect("where they cannot be joined the older fit is shown whole", got.get("by") == "fit")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/bodies.py",))
    expect("without the body model the rig goes on without a skeleton", "scene/lay.py" not in [r[0] for r in ran] and got.get("by") == "both")
LEARNED = [p for _, p in S.LEARNED]
for broken in LEARNED:
    with tempfile.TemporaryDirectory() as d:
        ran, got = job(d, rig=True, breaks=(broken,))
        names = [r[0] for r in ran]
        expect(f"without {os.path.basename(broken)} there is no whole person, and the body comes from the pictures", got.get("by") == "both" and "scene/net.py" in names and not any(p in names for p in LEARNED[LEARNED.index(broken) + 1 :]))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("a whole person",))
    expect("a whole person that cannot be fitted is let go, and the body fitted without", got.get("by") == "both" and [r[0] for r in ran].count("scene/net.py") == 2 and not os.path.exists(os.path.join(d, "work", "views", "dressed.npz")))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/lay.py",))
    expect("nor without a skeleton to carry them", got.get("by") == "both" and not any(r[0] in LEARNED for r in ran))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/hands.py", "scene/parts.py"))
    expect("without the hands or the parts the skeleton is still made", "scene/lay.py" in [r[0] for r in ran] and got.get("by") == "both")
    expect("and the parts are not tried twice", [r[0] for r in ran].count("scene/parts.py") == 1)
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/depth.py",))
    expect("what runs beside and is needed ends it when it fails", got.get("old") and "scene/scale.py" not in [r[0] for r in ran])
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, rig_db=15.0)
    expect("where the rig's scene is poor the older fit makes it", sorted(older(ran)) == sorted(before) and in_turn(ran) and got.get("by") == "fit")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, cover=0.3)
    expect("a person mostly not drawn is no person, however many dB the dark gives", got.get("by") == "fit")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, breaks=("scene/net.py",))
    expect("where the rig's fit fails, with a whole person and without, the older one makes it", sorted(older(ran)) == sorted(before) and in_turn(list(dict.fromkeys(ran))) and got.get("by") == "fit")
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d)
    expect("every program runs once, in order", sorted(older(ran)) == sorted(before) and in_turn(ran) and got["shown"] and "old" not in got)
    expect("the working folder is gone afterwards", not os.path.exists(os.path.join(d, "work", "scene")))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, flat=True, rig=True)
    made = os.path.join(d, "made.json")
    now = lambda flat_then, result: (json.dump({"shown": True, "flat_face": flat_then}, open(made, "w")), json.dump({"content": {"signals": [{"name": "solid_face", "result": result}]}}, open(os.path.join(d, "report.json"), "w")), S.outdated(d, made))[2]
    expect("a scene made for a head is not kept for a face found flat since, nor the other way", now(False, "contradicts") and now(True, "supports") and not now(False, "supports") and not now(True, "contradicts"))
    expect("a flat face is never given a head's depth", not any(r[0] in HEAD + RIG for r in ran) and ("scene/fit.py", "flat=1") in ran)
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, rig=True, turns_flat=True)
    fits = [r for r in ran if r[0] == "scene/fit.py"]
    expect("a face found flat while its scene is made: the round one is thrown away and a flat one made", len(fits) == 2 and "flat=1" in fits[1] and got["flat_face"] is True and not S.outdated(d, os.path.join(d, "work", "scene.json")))
with tempfile.TemporaryDirectory() as d:
    first_, _ = job(d, stopped="scene/export.py")
    again, got = job(d, flat=True)
    expect("a build broken off and taken up after another examination starts afresh", ("scene/fit.py", "flat=1") in again and got["flat_face"] is True)
    first_, _ = job(d, stopped="scene/export.py") if not os.remove(os.path.join(d, "work", "scene.json")) else None
    again, got = job(d)
    expect("and after the same one goes on where it was", older(again) == ["scene/export.py"])
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "work", "scene"))
    open(os.path.join(d, "work", "scene", "depth.npz"), "w").close()  # from an earlier try, for a round face
    open(os.path.join(d, "work", "scene", "whole.failed"), "w").close()
    ran, got = job(d, flat=True, breaks=("scene/fit.py",))
    expect("a flat face gets no scene from the short way, nor from what an earlier try left", ("stretch",) not in ran and got["shown"] is False and got["flat_face"] is True)
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, breaks=("scene/shape.py",))
    expect("without the learned surfaces the scene is still made", [r[0] for r in ran if r[0] in HEAD] == HEAD[:2] and "old" not in got)
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, breaks=ALONE)
    expect("without the codes or the reflection the scene is still made, head and all", sorted(older(ran)) == sorted(before) and in_turn(ran) and "old" not in got)
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, breaks=("scene/path.py",))
    expect("where the whole fails, the best stretch is shown", ran[-1] == ("stretch",) and got.get("old"))
with tempfile.TemporaryDirectory() as d:
    ran, got = job(d, db=15.0)
    expect("a poor fit is not shown", ran[-1] == ("stretch",) and got.get("old"))
with tempfile.TemporaryDirectory() as d:
    first, got = job(d, stopped="scene/people.py")
    ran, got = job(d)
    done = [r[0] for r in first if r[0] != "scene/people.py"]
    expect("a job stopped halfway goes on from there, and does nothing twice", sorted(done + older(ran)) == sorted(before) and got["shown"])


def held(limit, work, pause):
    """A program that works for `work` seconds, in a job held still for `pause` seconds as server.py does it."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "v", "bin"))
        os.symlink(sys.executable, os.path.join(d, "v", "bin", "python"))
        with open(os.path.join(d, "slow.py"), "w") as f:
            f.write(f"import sys,time\nfor _ in range({work * 10}): time.sleep(.1)\nprint('finished', file=sys.stderr)\n")
        code = f"import sys; sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r}); import scene3d as S; S.HERE, S.HUNG = {d!r}, {limit}; print(S.run('v', 'slow.py'))"
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        time.sleep(1.5)
        if pause:
            os.killpg(p.pid, signal.SIGSTOP)
            time.sleep(pause)
            os.killpg(p.pid, signal.SIGCONT)
        return p.communicate(timeout=60)[0]


got = held(limit=6, work=4, pause=9)
expect("a long pause for an examination does not end a program", "finished" in got, got[-200:].strip())
got = held(limit=3, work=30, pause=0)
expect("a program that hangs is ended and says so", "did not finish within 3 s" in got, got[-60:].strip())

print("SCENE3D", "OK" if not fails else f"{fails} FAILED")
sys.exit(bool(fails))
