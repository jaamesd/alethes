from kit import *
LABEL = "One column per frame. Random values go into a pattern hash, which also takes in the pattern hash before it. The pattern hash decides the pattern, the pattern lights the scene, and the camera films it as a frame. The frame hash also takes in the frame hash before it, and the notaries sign it. The signature on an earlier frame joins the line into the last pattern hash. A bracket beside the last frame, its window, runs from its random values to its signature."
PH, FH, SG, AT = ("60a62", "a94fc", "00349", "72ef2"), ("40db7", "56f5a", "6ad50", "5c95e"), ("82d4c", "6ee2f", "08518", "ea552"), ("12:00:07.31", ".39", ".47", ".55")

def graph(X, w, ys, back, small, bar):
    """X column centres, w picture width, ys: number, random values, pattern hash, pattern, frame, frame hash, signature"""
    yn, yv, yp, yt, yf, yh, ys_ = ys; h = w * SH; o = ""; last = len(X) - 1; a, g1, g2, yb = back; v = (VHS if small else VH) / 2; e = vw("00000", small) / 2; m = 4 if small else 5; r = 7 if small else 8
    q = lambda y0, y1, x: arrow([(x, y0), (x, y1)])
    for i, x in enumerate(X):
        o += text(x, yn, f"frame {i+1}", "name", "middle") + runs(x - w / 2, yv, w, ("drand now", "NIST now", f"chain {i > 1}", f"notaries {i}"), bar, 3.5 if small else 7)
        o += q(yv + r + 4, yp - v - 6, x) + value(x, yp, PH[i], small=small) + q(yp + v + 6, yt - 6, x) + pattern(x - pattern_h(w) / .875 / 2, yt, pattern_h(w) / .875, PH[i] + "~60a62", False) + q(yt + pattern_h(w) + 5, yf - m - 6, x) + frame(x - w / 2, yf, w, PH[i] + "~60a62")
        o += q(yf + h + m + 5, yh - v - 6, x) + value(x, yh, FH[i], small=small) + q(yh + v + 6, ys_ - v - 6, x) + value(x, ys_, SG[i], "signed", small=small)
        if i: o += arrow([(X[i-1] + e + 6, yp), (x - e - 6, yp)]) + arrow([(X[i-1] + e + 6, yh), (x - e - 6, yh)])
    return o + hop([(X[a], g1), (X[a], yb), (g2, yb), (g2, yp)], yh, 6 if small else 8) + dot(g2, yp)
def wide():
    X = (214, 386, 558, 730); ys = (14, 44, 100, 151, 247, 412, 475); yb = 545
    o = graph(X, 128, ys, (1, 523, 640, yb), False, 14)
    for y, t in ((44, "random values"), (100, "pattern hash"), (180, "pattern"), (303, "frame"), (412, "frame hash"), (475, "signature")): o += text(0, y + 6, t)
    for x, t in zip(X, AT): o += text(x, 513, t if t[0] == "1" else "12:00:07" + t, "mono soft", "middle")
    o += text(513, yb + 23, "signature on frame 2", "soft", "middle") + timebar(838, 44, 475)
    for i, t in enumerate(("window for", "frame 4")): o += text(856, 254 + i * 23, t, "name")
    return yb + 30, o
def phone():
    X = (96, 187, 302); w = 74; ys = (13, 34, 84, 126, 190, 303, 360); yb = 413
    o = graph(X, w, ys, (0, 397, 241, yb), True, 12)
    for y, t in ((30, "random"), (47, "values"), (81, "pattern"), (98, "hash"), (148, "pattern"), (227, "frame"), (300, "frame"), (317, "hash"), (365, "signature")): o += text(0, y, t, "soft")
    for x, t in zip(X, AT): o += text(138 if x == X[0] else x, 391, t, "mono soft", "end" if x == X[0] else "middle")
    o += text(168, yb + 19, "signature on frame 1", "soft", "middle") + timebar(355, 34, 360, 10) + text(357, 414, "window for", "name", "end") + text(357, 432, "frame 3", "name", "end")
    return yb + 30, o
