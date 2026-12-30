"""What a projector throws for one slot: docs/PROTOCOL.md section 5, "Projected field"."""

import hashlib
import os
import sys

import numpy as np

CELL, COLS, ROWS = 8, 240, 135
PAIRS, PATCH_PAIRS, PATCH_ROWS = COLS // 2, 8, 15
W, H = CELL * COLS, CELL * ROWS
FLASH_MS = 200
PALETTE = np.array([(0, 228, 248), (0, 240, 48), (120, 225, 184), (184, 210, 248), (184, 222, 0), (216, 207, 184), (248, 186, 240), (248, 198, 72)], np.uint8)
linear = lambda c: np.where(np.asarray(c) <= 10.31, np.asarray(c) / 255 / 12.92, ((np.asarray(c) / 255 + 0.055) / 1.055) ** 2.4)


def bits(seed):
    n = -(-(PAIRS * ROWS + 3 * 135) // 256)
    raw = b"".join(hashlib.sha256(b"boreal/2/field\0" + seed + i.to_bytes(4, "big")).digest() for i in range(n))
    return np.unpackbits(np.frombuffer(raw, np.uint8))


def left(seed):
    """Which cell of each pair is lit: rows by pairs, true for the left one"""
    return bits(seed)[: PAIRS * ROWS].reshape(ROWS, PAIRS).astype(bool)


def colours(seed):
    b = bits(seed)[PAIRS * ROWS : PAIRS * ROWS + 405].reshape(-1, 3)
    return (b @ [4, 2, 1]).reshape(ROWS // PATCH_ROWS, PAIRS // PATCH_PAIRS)


def epoch(k, slot_ms):
    return k - k % max(1, -(-FLASH_MS // max(slot_ms, 1)))


def picture(seed, colour_seed):
    """Linear light of every cell: rows by columns by RGB"""
    on = left(seed)
    lit = np.stack([on, ~on], -1).reshape(ROWS, COLS)
    c = linear(PALETTE)[np.kron(colours(colour_seed), np.ones((PATCH_ROWS, 2 * PATCH_PAIRS), int))]
    return (c * lit[..., None]).astype(np.float32)


if __name__ == "__main__":
    import json

    v = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../notary/vectors/field.json")))
    for c in v["cases"]:
        seed = bytes.fromhex(c["seed"])
        assert hashlib.sha256(np.packbits(left(seed)).tobytes()).hexdigest() == c["left_sha256"]
        assert left(seed).ravel()[:64].astype(int).tolist() == c["left_first"] and colours(seed).ravel().tolist() == c["colours"]
    print("FIELD OK")
