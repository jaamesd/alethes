"""Keeps what only the mirror showed of the head's path when a later step finds the path anew from the direct views."""

import numpy as np


def mid(rs):  # the rotation nearest to the sum of these
    a, _, b = np.linalg.svd(np.sum(rs, 0))
    return a @ np.diag([1, 1, np.linalg.det(a @ b)]) @ b


def carried(h, I, R, C):
    """(I, R, C, glass) with the instants of `h` that only the mirror showed put back among the new ones, moved as the others were from old to new."""
    I, R, C = np.asarray(I), np.asarray(R), np.asarray(C)
    only = np.asarray(h["glass"], bool) if "glass" in h else np.zeros(len(h["I"]), bool)
    old = {int(i): k for k, i in enumerate(h["I"]) if not only[k]}
    put = [k for k in np.flatnonzero(only) if h["I"][k] not in I]
    same = [(old[int(i)], k) for k, i in enumerate(I) if int(i) in old]
    if not put or len(same) < 3:
        return I, R, C, np.zeros(len(I), bool)
    a, b = np.array(same).T
    turn = mid(np.einsum("nji,njk->nik", h["R"][a], R[b]))
    shift = np.median(np.einsum("nji,nj->ni", h["R"][a], C[b] - h["C"][a]), 0)
    I2, R2, C2 = np.r_[I, h["I"][put]], np.r_[R, h["R"][put] @ turn], np.r_[C, h["C"][put] + h["R"][put] @ shift]
    o = np.argsort(I2)
    return I2[o], R2[o], C2[o], np.r_[np.zeros(len(I), bool), np.ones(len(put), bool)][o]
