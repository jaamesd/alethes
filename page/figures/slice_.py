from kit import *
LABEL = "Nine frames in a row from one recording, each with its hash, and every hash takes in the one before. All the hashes are published. The three frames in the middle are published too. A neutral third party has done a black-box check of the two on either side of them: it saw them and reports only that they passed. The first and the last frame are kept private."
H = ("eccc0", "76571", "95a43", "236a3", "4e0c4", "b918c", "ac8d9", "3be0d", "f11fa")
def withheld(x, y, w, h): return f'<rect class="a-line a-dash" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{R}"/>'
def sealed(x, y, w, h):
    """a frame that only a third party has seen: a black box with its verdict"""
    a, b = x + w / 2, y + h / 2; k = w / 88
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{R}" fill="#0b1118" stroke="var(--a-ink)" stroke-width="1.2"/><path d="M{f(a-13*k)} {f(b)}l{f(9*k)} {f(10*k)}l{f(17*k)} {f(-21*k)}" fill="none" stroke="#5fcf95" stroke-width="{f(4*k)}" stroke-linecap="round" stroke-linejoin="round"/>'
def row(X, w, y, yh, keys, kinds, n):
    o = ""; h = w * SH; small = n == 4; e = vw("0" * n, small) / 2 + (3 if small else 5); v = (VHS if small else VH) / 2
    for i, (x, q) in enumerate(zip(X, kinds)):
        o += frame(x - w / 2, y, w, keys[i] + "~236a3") if q == "p" else (sealed if q == "c" else withheld)(x - w / 2, y, w, h)
        o += arrow([(x, y + h + 8), (x, yh - v - 5)]) + value(x, yh, keys[i][:n], small=small)
        if i: o += arrow([(X[i-1] + e, yh), (x - e, yh)])
    return o
def wide():
    q = "nccpppccn"; X = [44]
    for a, b in zip(q, q[1:]): X.append(X[-1] + (104 if a == b else 114))
    top = lambda x, t, a="middle": text(x, 14, t, "name", a)
    return 176, row(X, 88, 32, 153, H, q, 5) + top(0, "kept private", "start") + top(X[8] + 44, "kept private", "end") + top(X[4], "published") + "".join(top((X[k] + X[k+1]) / 2, "black-box checked") for k in (1, 6))
def phone():
    X = [30, 105, 180, 255, 330]
    o = row(X, 56, 46, 134, [hexof(f"short {i}", 4) + "0" for i in range(5)], "ncpcn", 4)
    for x, t in zip(X, (("kept", "private"), ("black-box", "checked"), ("published",), ("black-box", "checked"), ("kept", "private"))): o += "".join(text(x, 31 - 17 * (len(t) - 1 - k), v, "name", "middle") for k, v in enumerate(t))
    return 154, o
