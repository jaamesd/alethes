"""The instants whose colours no step may learn from: the same for every step and for both cameras, so that a score means what it says.
Where things are may be learned from them too: matches, depths, outlines, the places of cameras and head."""

import os
import shutil

import numpy as np

EVERY = 8


def kept_out(i, every=EVERY):
    return np.asarray(i) % every == every // 2 if every else np.zeros(np.shape(i), bool)


def heads(w):
    """The head's places as head.py left them: headmodel.py and track.py go on from there, for the older fit, while the rig is at work"""
    return next(p for p in (f"{w}/headpose{k}.npz" for k in ("0", "1", "")) if os.path.exists(p))


def put_aside(now, first):
    """Keeps a file before it is written anew. It is never missing meanwhile: another program may be reading it."""
    if not os.path.exists(first):
        shutil.copy(now, first + ".part")
        os.replace(first + ".part", first)


def write_anew(now, **what):
    with open(now + ".part", "wb") as f:
        np.savez(f, **what)
    os.replace(now + ".part", now)


def hands_shown(i, score, hold_of, holds, every=8, held=()):
    """For each way of holding the phone, whether the left and the right hand were in view at all: i, score are the instants
    and the point scores of the pictures of hands; held is "L" or "R" where that hand was followed on the phone, behind which
    its fingertips never score"""
    i, may = np.asarray(i), ~kept_out(np.asarray(i), every)
    clear, of = np.stack([(score[may][:, a : a + 21] > 2.5).sum(1) >= 15 for a in (91, 112)], 1), np.asarray(hold_of)[i[may]]
    shown = np.array([clear[of == k].sum(0) >= max(3, 0.1 * (of == k).sum()) for k in range(holds)])
    for k, side in enumerate(held[:holds]):
        if side:
            shown[k, "LR".index(side)] = True
    return shown


def believed(seen):
    """How far the pictures may be believed about a piece, 0 to 1, from how much of it they saw: half at 3 of its own size"""
    return 1 - 1 / (1 + (seen / 3) ** 2)


def tinted(c, ref, most, dark=0.6):
    """Colours no brighter than ref by more than most, no darker by more than the larger of most and dark, and no further off in hue than a fifth of most (tensors).
    A limb a little off its place would otherwise leave skin on the shirt behind it, and take the shirt's colour; a watch may be black"""
    import torch

    most = torch.as_tensor(most, dtype=c.dtype, device=c.device)
    u = ref / ref.norm(dim=1, keepdim=True).clamp_min(1e-6)
    d = c - ref
    a = (d * u).sum(1, keepdim=True)
    b = d - a * u
    a = torch.minimum(torch.maximum(a, -torch.maximum(most, torch.as_tensor(dark, dtype=c.dtype, device=c.device))), most)
    left = (1 + a / ref.norm(dim=1, keepdim=True).clamp_min(1e-6)).clamp(0, 1)  # the darker, the less it takes to change a hue
    return ref + a * u + b * (left * most / 5 / b.norm(dim=1, keepdim=True).clamp_min(1e-9)).clamp(max=1)
