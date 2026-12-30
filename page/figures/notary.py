from kit import *
LABELS = dict(after="Three notaries, A, B and C, each publish a chain of three signed values, and every value goes into the next value of all three. B has rewritten its second value, 4add, to b996, so its third value changes from 18ca to 6f39. A's e784 and C's 0d6e were made from 4add, so their links to B's second value are broken.")
V = dict(A=("6433", "1857", "e784"), B=("937b", "4add", "18ca"), C=("c33d", "cf4e", "0d6e")); NEW = (None, "b996", "6f39")
X, Y = (120, 264, 408), dict(A=22, B=98, C=174)
def curve(a, b, cls=""):
    """from the right side of one value to the left side of the next, level at both ends, so that lines to one value run together"""
    (x, y), (u, v) = a, b; m = (x + u) / 2
    return f'<g class="a-line{cls}"><path d="M{f(x)} {f(y)}C{f(m)} {f(y)} {f(m)} {f(v)} {f(u)} {f(v)}"/></g>'
def on(a, b, t):
    (x, y), (u, v) = a, b; m = (x + u) / 2; p, q, r, s = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
    return p * x + (q + r) * m + s * u, (p + q) * y + (r + s) * v
def chains(new):
    e = vw("0000", True) / 2; o = bad = ""
    for k in (0, 1):
        for n, y in Y.items():
            for to, v in Y.items():
                a, b = (X[k] + e + 4, y), (X[k+1] - e - 11, v)
                if new and k and n == "B" and to != "B": bad += curve(a, b, " a-bad a-x") + cross(*on(a, b, .3))
                else: o += curve(a, b, " a-dim" if new else " a-thin")
        o += "".join(f'<g class="a-line">{line([(X[k+1] - e - 11, y), (X[k+1] - e - 9, y)])}</g>' + f'<path class="a-dot" d="M{f(X[k+1] - e - 4)} {y}l-8 -4v8z"/>' for y in Y.values())
    for n, y in Y.items():
        bad += text(0, y + 6, f"notary {n}")
        for k, x in enumerate(X): bad += value(x, y, NEW[k], "hash bad", V[n][k], small=True) if new and n == "B" and k else value(x, y, V[n][k], small=True)
    return o + bad + arrow([(88, 214), (440, 214)], cls="soft") + text(264, 236, "time", "soft", "middle")
def after(): return chains(True)
def preview(): return f'<div style="width:560px">{svg(after(), 442, 240, LABELS["after"], "s")}</div>', 320
