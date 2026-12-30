"""What counts as movement in the rig's scene. .venv-scene/bin/python projector/test_room.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import field
import room

bad = 0


def check(name, ok, said=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, said)


rng = np.random.default_rng(1)
M, H, W = 40, 120, 90
seeds = [rng.bytes(32) for _ in range(6 * M)]
light = room.thrown(seeds, range(3, 3 + 4 * M, 4), 33)
rows, cols = light.shape[1:3]
patch = (np.arange(H)[:, None] * rows // H) * cols + np.arange(W)[None] * cols // W
patch[:, 70:] = -1  # beside the projector's picture
skin = rng.uniform(0.1, 0.7, (H, W, 3))


def filmed(swell=0.0, noise=0.03):
    on = np.where((patch >= 0)[None, ..., None], light.reshape(M, -1, 3)[:, np.maximum(patch, 0)], 0)
    room_ = 0.05 * (1 + swell * np.sin(np.arange(M))[:, None, None, None])
    return (skin * (room_ + on * 0.4) * (1 + rng.normal(0, noise, (M, H, W, 1)))).astype(np.float32)


raw = filmed().mean(-1)
check("the pattern itself makes a wall flicker", np.median((np.abs(raw - np.median(raw, 0)) / np.median(raw, 0)).mean(0)) > 0.05)
check("a still room does not move, whatever is thrown on it", not room.changes(filmed(), patch, light).any())
check("nor when its lamps swell and fade", not room.changes(filmed(0.2), patch, light).any())
walk, where = filmed(), np.zeros((M, H, W), bool)
for m in range(M):
    where[m, 30:90, 5 + m : 25 + m] = True
walk = np.where(where[..., None], 0.02, walk).astype(np.float32)
found = room.about(room.changes(walk, patch, light))
check("somebody who walks through does", found[where].mean() > 0.9, f"{found[where].mean():.2f}")
check("and what is far from him stays", found[:, :, 80:][:20].mean() < 0.02 and found[:, 116:].mean() < 0.35)
red, there = filmed(), np.zeros((M, H, W), bool)
for m in range(M):
    there[m, 30:90, 2 * m : 2 * m + 20] = True
plain = np.full((H, W, 3), 0.2)
on = np.where((patch >= 0)[None, ..., None], light.reshape(M, -1, 3)[:, np.maximum(patch, 0)], 0) * 0.4 + 0.05
wall, cloth = (on * np.array(c) * (1 + rng.normal(0, 0.03, (M, H, W, 1))) for c in ((0.2, 0.2, 0.2), (0.5, 0.05, 0.05)))
got = room.about(room.changes(np.where(there[..., None], cloth, wall).astype(np.float32), patch, light))
check("something red before a grey wall moves, though it is as bright", got[there].mean() > 0.9, f"{got[there].mean():.2f}")
for n, step, way in ((50, 2, lambda m: m), (60, 3, lambda m: 5 * m // 6)):
    few = [rng.bytes(32) for _ in range(step * n + 2)]
    lamp, there = room.thrown(few, range(1, 1 + step * n, step), 17), np.zeros((n, H, W), bool)
    for m in range(n):
        there[m, 30:90, way(m) : way(m) + 20] = True
    on = np.where((patch >= 0)[None, ..., None], lamp.reshape(n, -1, 3)[:, np.maximum(patch, 0)], 0) * 0.4 + 0.05
    wall, cloth, grey = (on * np.array(c) * (1 + rng.normal(0, 0.03, (n, H, W, 1))) for c in ((0.2, 0.2, 0.2), (0.5, 0.05, 0.05), (0.35, 0.35, 0.35)))
    seen = {k: room.about(room.changes(np.where(there[..., None], v, wall).astype(np.float32), patch, lamp))[there].mean() for k, v in (("dark", 0.02), ("cloth", cloth), ("grey", grey))}
    check(f"in {n * step * 0.017:.1f} s with few colours too", min(seen.values()) > 0.9 and not room.changes(wall.astype(np.float32), patch, lamp).any(), str({k: round(float(v), 2) for k, v in seen.items()}))
lone = filmed()
lone[20, 50:60, 50:60] = 0
check("a flash in one moment is nobody", not room.changes(lone, patch, light).any())
# distances: a sleeve 1 m away that moves its own width between moments, before a wall 2 m away
step, wall, arm = 1 / 140, 0.5, 1.0
usual, near, sleeve = np.full((H, W), wall, np.float32), np.ones((M, H, W), bool), np.zeros((M, H, W), bool)
for m in range(M):
    sleeve[m, 30:90, 8 * m % 80 : 8 * m % 80 + 8] = True
told = np.where(sleeve, arm, wall).astype(np.float32)
inv, moves = room.followed(told, near, near, usual, step)
inner = sleeve & moves
check("a sleeve that moves its own width between moments keeps its distance", inner.sum() > 0.9 * sleeve.sum() and np.abs(inv[inner] - arm).max() < 0.01, f"{inner.sum() / sleeve.sum():.2f} of it")
check("and leaves the wall where it is", np.abs(np.where(moves, inv, usual) - wall)[~sleeve].max() < 0.01)
body = np.zeros((M, H, W), bool)
body[:, 30:90, 20:60] = True
true = np.where(body, 0.8, wall).astype(np.float32)
sure = np.ones((M, H, W), bool)
sure[20, 30:90, 20:60] = False
seen = np.where(sure, true + rng.normal(0, 0.5 * step, true.shape), 0.62).astype(np.float32)
inv, moves = room.followed(seen, sure, near, usual, step)
out = np.where(moves, inv, usual)[:, 35:85, 25:55]
check("what is lost for a moment does not leap to the wall and back", np.abs(out - 0.8).max() < 2 * step, f"{np.abs(out - 0.8).max() / step:.1f} px")
check("and jitters less than it is matched", np.diff(out[:18], axis=0).std() < 0.75 * np.diff(seen[:18, 35:85, 25:55], axis=0).std())
check("a wall that is matched anew for every pattern stays still", not room.followed(np.full((M, H, W), wall, np.float32) + rng.normal(0, 3 * step, (M, H, W)).astype(np.float32), near, ~near, usual, step)[1].any())
G = dict(K=[[2000, 0, 960], [0, 2000, 540], [0, 0, 1]], dist=[0] * 5)
P = np.array([[[0.0, 0, 2], [-0.9, -0.5, 2], [2.0, 0, 2], [0, 0, -2]]])
check("a point is lit by the patch it lies in", room.patch_of(P, G).tolist() == [[4 * 15 + 7, 0, -1, -1]], room.patch_of(P, G).tolist())
# two cameras whose pictures sit off their middles, as a lens and a crop leave them: a far thing lies further right in the right picture than in the left
flat = dict(R=np.eye(3).tolist(), dist=[0.0] * 5, size=[1920, 1080])
two = dict(left=dict(flat, K=[[1900, 0, 700], [0, 1900, 540], [0, 0, 1]], t=[0.125, 0, 0]), right=dict(flat, K=[[1900, 0, 1200], [0, 1900, 540], [0, 0, 1]], t=[-0.125, 0, 0]))
for name, rig in (("off their middles", two), ("the other way", dict(left=dict(two["left"], K=two["right"]["K"]), right=dict(two["right"], K=two["left"]["K"])))):
    pair, X = room.Pair(rig), np.array([[0.1, 0.05, z] for z in (0.6, 1.4, 1.8, 6.0, 50.0)])
    at = {c: (((X - pair.back[c][1]) @ pair.back[c][0])[:, :2] / ((X - pair.back[c][1]) @ pair.back[c][0])[:, 2:]) * pair.f + pair.c[c] for c in room.SIDES}
    apart = (at["left"] - at["right"])[:, 0]
    check(f"with pictures {name}, whatever is in front has a disparity the model can say", (apart >= 0).all() and np.abs(at["left"] - at["right"])[:, 1].max() < 1e-6, apart.round(1).tolist())
    check("and its distance is read back from it", np.abs((apart - pair.away) / (pair.f * pair.base) - 1 / X[:, 2]).max() < 1e-9)
print("ROOM", f"{bad} FAILED" if bad else "OK")
sys.exit(bad > 0)
