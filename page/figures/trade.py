from kit import *
from people import _box, _leaf, _poly, _spline
LABEL = "Above, four videos that somebody relies on, each from the person who films it to the one who would insure it. A delivery, a parcel at a door: driver to delivery company. Moving out, an empty room with keys on the floor: tenant to landlord. A disaster claim, a house with half its roof torn off and a tree fallen onto it: homeowner to home insurer. News footage of a burning building: freelancer to newsroom. Below, how such a video is insured against forgery. The filmer gives it to the buyer, who relies on it. The buyer pays an insurer a premium of fifty-five dollars and gives it the video, which the insurer checks first. Checkers get the video too. Anyone can be one, at any time. If a checker proves that the video was forged, the insurer pays the buyer fifty thousand dollars and the checker a bounty of five thousand. A checker who is wrong pays five hundred dollars."
FW, FH = 186, 140
def still(x, y, body):
    """a picture drawn in the units of the delivery video, 130 x 98, so that lines and hatching come out the same"""
    return picture(x, y, FW, FH, f'<g transform="scale({round(FW / 130, 4)})">{body}</g>')
def stroke(d, w, c="print"): return f'<path d="{d}" fill="none" stroke="var(--a-{c})" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
def limb(pts, a, b):
    """a tapering branch through the points, a wide at the first and b at the last"""
    l, r, n = [], [], len(pts) - 1
    for i, (x, y) in enumerate(pts):
        (u, v), (s, t) = pts[max(i - 1, 0)], pts[min(i + 1, n)]; q = math.hypot(s - u, t - v); w = (a + (b - a) * i / n) / 2; l.append((x - (t - v) / q * w, y + (s - u) / q * w)); r.append((x + (t - v) / q * w, y - (s - u) / q * w))
    return _poly(l + r[::-1])
def cutout(ds, w=2.6):
    """shapes in ink with a pale edge around all of them together"""
    return f'<g fill="var(--a-pale)" stroke="var(--a-pale)" stroke-width="{w}" stroke-linejoin="round">' + "".join(f'<path d="{d}"/>' for d in ds) + "</g>" + ink(*(("i", d) for d in ds))
def delivery(x, y): return video(x, y, FW)
def moving(x, y):
    p = lambda X, Y, s: (65 + X * s, 40 + Y * s); quad = lambda *q: _poly([p(*a) for a in q])         # X, Y on the back wall, s how much nearer
    boards = "".join(_poly([p(X - .15, 24, 1), p(X + .15, 24, 1), p(X + .35, 24, 2.6), p(X - .35, 24, 2.6)]) for X in [-31 + 7.75 * i for i in range(1, 8)])
    ends = "".join(quad((-31 + 7.75 * i, 24, s), (-31 + 7.75 * (i + 1), 24, s), (-31 + 7.75 * (i + 1), 24, s * 1.015), (-31 + 7.75 * i, 24, s * 1.015)) for i, s in ((0, 1.5), (1, 1.2), (2, 1.75), (3, 1.35), (4, 1.95), (5, 1.45), (6, 1.8), (7, 1.3)))
    leaf = lambda u, v: (102.2 - u, 23.2 + v)
    o = ink(("h", quad((-31, -25, 1), (-31, 24, 1), (-31, 24, 3), (-31, -25, 3))), ("w", quad((-31, -16, 1.3), (-31, 3, 1.3), (-31, 3, 1.82), (-31, -16, 1.82))), ("f", _box(34, 15, 62, 49)),
        ("i", boards + ends), ("i", quad((-31, 22.5, 1), (31, 22.5, 1), (31, 24, 1), (-31, 24, 1)) + quad((-31, 22.5, 1), (-31, 24, 1), (-31, 24, 3), (-31, 22.5, 3)) + quad((31, 22.5, 1), (31, 24, 1), (31, 24, 3), (31, 22.5, 3))))
    o += stroke("M34 64V15H96V64M34 15L0 -12.400M96 15L130 -12.400", 1.2) + f'<path class="p-edge" style="stroke-width:.7" d="{quad((-31, -16, 1.3), (-31, 3, 1.3), (-31, 3, 1.82), (-31, -16, 1.82))}"/>'
    o += ink(("i", _box(40, 21, 30, 27) + _box(38, 47, 34, 3.5)), ("w", _box(43, 24, 11, 9) + _box(56, 24, 11, 9) + _box(43, 35, 11, 10) + _box(56, 35, 11, 10)))
    o += ink(("i", quad((31, -16, 1.17), (31, 24, 1.17), (31, 24, 1.86), (31, -16, 1.86))), ("w", quad((31, -14.3, 1.21), (31, 24, 1.21), (31, 24, 1.77), (31, -14.3, 1.77))), ("i", quad((31, -13, 1.25), (31, 24, 1.25), (31, 24, 1.72), (31, -13, 1.72)))) + ink(*_leaf(21, 45.6, leaf))
    return still(x, y, o + stroke("M76 4V15", 1.2) + ink(("i", "M72 4.500L73.500 2H78.500L80 4.500Z")) + ink(("i", _box(74.2, 13, 3.6, 4))) + '<circle cx="76" cy="20" r="3.6" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="1.4"/>' + keys(42, 87))
def keys(x, y):
    """two keys on a ring, dropped on the floor"""
    one = lambda a: f'<g transform="translate({x} {y}) rotate({a})"><circle cx="6" cy="0" r="2.500"/><path d="M8.500 0H18.500M14.500 0V3M17.800 0V3"/></g>'
    b = f'<circle cx="{x}" cy="{y}" r="3.800"/>' + one(-32) + one(22)
    return "".join(f'<g fill="none" stroke="var(--a-{c})" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round">{b}</g>' for c, w in (("pale", 4.4), ("print", 1.7)))
def rubble(*q):
    """broken blocks: corner points of each, pale with an ink edge"""
    return "".join(f'<path d="{_poly(p)}" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="1.8" stroke-linejoin="round"/>' for p in q)
def disaster(x, y):
    """a family house after a storm: half the roof gone, a tree across the bare rafters, one wall broken out"""
    o = ink(("f", "M0 0H130V84H0Z"), ("i", _box(28, 7, 11, 16)), ("w", _box(30, 10, 7, 10)), ("i", _box(26.5, 6, 14, 3.5)))
    o += ink(("i", "M12 48H100V85H12Z"), ("w", "M14.500 50H68L72 56 67 61 73 67 69 73 76 78 73 84H14.500Z"), ("h", "M14.500 50H68L71 55H14.500Z"))
    o += ink(("w", "M50 17H78L100 49H54Z")) + ink(*(("i", limb(q, 2.6, 2.6)) for q in ([(58, 18.5), (76, 18.5)], [(60, 49), (103, 49)], [(66, 19), (68, 49)], [(75, 19), (78, 49)], [(84, 30), (88, 49)])))
    o += ink(("i", "M20 16H56L60 20 56 25 62 30 57 35 64 40 59 45 63 51H5Z"), ("r", "M22 19H54L56 21 52 25 58 30 53 35 60 40 55 45 58 48H10Z"))
    o += ink(("i", _box(21, 60, 14, 14) + _box(44, 58, 14, 26)), ("w", _box(23, 62, 4, 10) + _box(29, 62, 4, 10) + _box(46, 60, 10, 24)), ("i", _box(53, 70, 2, 3)))
    o += ink(("w", "M0 86H130V98H0Z"), ("i", "M0 84H130V86.500H0Z"))
    o += rubble([(91, 50), (103, 49), (119, 85), (96, 86)]) + ink(("h", _poly([(92, 51), (103, 50), (107, 58), (93, 58)]))) + stroke("M101 67L106 72 104 77 109 84", 1.2)
    o += rubble([(77, 85), (81, 77), (90, 79), (89, 87)], [(66, 90), (68, 83), (77, 84), (76, 91)], [(86, 91), (87, 84), (98, 82), (101, 90)], [(103, 91), (106, 84), (113, 85), (115, 92)], [(78, 93), (80, 88), (87, 89), (86, 94)]) + ink(("i", "M59 91L60 88 64 87 65 91ZM118 91L119 88 123 87 125 90ZM93 95L94 92 98 93 99 95Z"))
    tree = [limb(_spline(p), a, b) for p, a, b in (
        ([(136, 67), (120, 57), (104, 45), (88, 34), (74, 22), (66, 13)], 11, 5.5), ([(67, 15), (60, 8), (52, 6), (44, -2)], 5, 1.6), ([(69, 17), (70, 8), (75, 1), (74, -6)], 4.4, 1.6),
        ([(85, 32), (87, 20), (95, 12), (98, 3), (106, -4)], 5, 1.6), ([(93, 14), (102, 13), (110, 8)], 2.8, 1), ([(108, 48), (111, 36), (119, 29), (121, 21)], 4.4, 1.4), ([(117, 31), (124, 29), (129, 24)], 2.4, 1))]
    return still(x, y, o + cutout(tree, 3) + stroke("M127 61L114 52M109 49L98 41M122 61L118 58M92 37L83 29", 1, "pale"))
def flame(x, y, k):
    """a flame standing on a window's sill, taller than the window"""
    return f'<path transform="translate({x} {y}) scale({f(k * .82)} {f(k * 1.15)})" d="M-9 0C-14 -7 -12 -14 -8 -19C-8 -14 -6 -12 -5 -12C-5 -20 -3 -27 3 -32C2 -25 5 -22 6 -17C8 -19 8 -21 8 -23C13 -16 13 -6 9 0Z" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="{1.7 / k:.2f}" stroke-linejoin="round"/>'
def smoke():
    """one dark mass out of three windows, wider toward the top, with pale cuts that follow the way it rolls"""
    edge = [(54, 51), (50, 44), (54, 36), (46, 29), (51, 19), (40, 12), (42, -5), (136, -5), (136, 17), (127, 27), (117, 30), (114, 39), (106, 43), (104, 54), (96, 54), (94, 45), (87, 41), (83, 52), (74, 52), (73, 43), (65, 40), (61, 51)]
    d = "M54 51" + "".join(f"A{f(q)} {f(q)} 0 0 1 {x} {y}" for (a, b), (x, y) in zip(edge, edge[1:] + edge[:1]) for q in [round(math.hypot(x - a, y - b) * .58, 1)]) + "Z"
    roll = lambda x, y, r, a: f'<path transform="translate({x} {y}) rotate({a})" d="M{f(-r)} {f(r*.1)}A{f(r)} {f(r)} 0 0 1 {f(r*.65)} {f(-r*.76)}A{f(r*1.18)} {f(r*1.18)} 0 0 0 {f(-r)} {f(r*.1)}Z" fill="var(--a-pale)" stroke="var(--a-pale)" stroke-width=".5" stroke-linejoin="round"/>'
    return ink(("i", d)) + "".join(roll(*q) for q in ((59, 30, 8, -30), (77, 37, 7, -10), (99, 38, 8, 15), (89, 25, 11, 0), (111, 28, 8, 25), (55, 12, 8, -35), (72, 17, 12, -20), (99, 10, 13, 5), (122, 16, 9, 25), (80, 3, 8, -10)))
def crowd():
    def one(x, y, r, more=(), hair=(), w=2.6):
        X, Y = lambda t: f(x + t * r), lambda t: f(y + t * r)
        body = f"M{X(-2.300)} 102V{Y(3.300)}Q{X(-2.200)} {Y(2.100)} {X(-1.200)} {Y(1.800)}Q{X(-.45)} {Y(1.600)} {X(-.45)} {Y(.7)}H{X(.45)}Q{X(.45)} {Y(1.600)} {X(1.200)} {Y(1.800)}Q{X(2.200)} {Y(2.100)} {X(2.300)} {Y(3.300)}V102Z"
        head = f"M{X(-.86)} {Y(0)}A{f(.86*r)} {f(r)} 0 1 1 {X(.86)} {Y(0)}A{f(.86*r)} {f(r)} 0 1 1 {X(-.86)} {Y(0)}Z"
        return cutout([*more, body, head, *hair], w)
    film = lambda x, y: [limb([(x + d * 8, y + 14), (x + d * 11, y + 4), (x + d * 7.5, y - 12)], 5.8, 3.4) for d in (-1, 1)] + [_box(x - 8.5, y - 20, 17, 10)]
    point = lambda x, y: [limb([(x + 7, y + 14), (x + 15, y + 5), (x + 20, y - 7)], 6, 3.4), limb([(x + 19.5, y - 5), (x + 22, y - 13)], 2.2, 1.6)]
    return (one(64, 84, 4.6, hair=["M59.700 83Q58 92 61 94H67Q70 92 68.300 83Z"]) + one(11, 81, 4.8) + one(119, 81, 4.8, hair=["M116.400 75.200a2.600 2.600 0 1 1 5.200 0a2.600 2.600 0 1 1 -5.200 0Z"])
            + one(37, 85, 5, film(37, 85), w=6) + ink(("w", _box(30.3, 66.8, 13.4, 6.4))) + one(88, 85, 5, point(88, 85)))
def news(x, y):
    top, low = lambda a: 40 + abs(a - 44) * (.12 if a > 44 else .28), lambda a: 108 - abs(a - 44) * (.12 if a > 44 else .28)
    q = lambda a, b, u, v: _poly([(a, top(a) + (low(a) - top(a)) * u), (b, top(b) + (low(b) - top(b)) * u), (b, top(b) + (low(b) - top(b)) * v), (a, top(a) + (low(a) - top(a)) * v)])
    o = ink(("i", q(14, 44, 0, 1) + q(44, 114, 0, 1)), ("w", q(16, 43, .07, .98) + q(45, 112, .07, .98)), ("h", q(16, 43, .07, .98)))
    o += ink(("i", "".join(q(a, a + 13, u, u + .17) for u in (.12, .33, .54) for a in (51, 72, 93)) + "".join(q(a, a + 7, u, u + .17) for u in (.12, .33, .54) for a in (20, 32))))
    return still(x, y, ink(("i", "M0 86H130V88.500H0Z"), ("w", "M14 80H114V98H14Z")) + o + smoke() + flame(57.5, 59.8, .54) + flame(78.5, 61.4, .58) + flame(99.5, 62.8, .54) + flame(78.5, 74.6, .44) + crowd())
USES = ((delivery, "delivery", "driver", "delivery company"), (moving, "moving out", "tenant", "landlord"), (disaster, "disaster claim", "homeowner", "home insurer"), (news, "news footage", "freelancer", "newsroom"))
def use(i, x, y):
    fn, name, a, b = USES[i]; return fn(x, y) + marks(x, y, FW, FH) + text(x, y + FH + 28, name, "name") + text(x, y + FH + 49, f"{a} → {b}", "soft")
def tiles(x, y, w, h, names, dx, dy): return "".join(outline(x + i * dx, y + i * dy, w, h) + text(x + i * dx + w / 2, y + i * dy + h / 2 + 6, t, "", "middle") for i, t in enumerate(names))
def lines(x, y, l, a="start", step=21): return "".join(text(x, y + i * step, t, c, a) for i, (t, c) in enumerate(l))
def party(x, y, w, h, who, part): return outline(x, y, w, h, "") + text(x + w / 2, y + h / 2 - 4, who, "name", "middle") + text(x + w / 2, y + h / 2 + 16, part, "soft", "middle")
def pay(*pts): return arrow(list(pts), True)
def owed(*pts): return arrow(list(pts), True, "bad")        # paid only once a forgery is proven
ROLES = (("filmer", "makes it"), ("buyer", "relies on it"), ("insurer", "checks it first"), ("checkers", "can be anyone"))
def wide():
    """who gives what to whom: thin arrows carry the video, bold ones money, red ones only if the video is proven to be forged"""
    o = "".join(use(i, 6 + i * 254, 6) for i in range(4)); w = 128; X = [1 + i * (958 - w) / 3 for i in range(4)]; t = 276; c = t + 88; M = [x + w / 2 for x in X]
    o += "".join(party(x, c - 30, w, 60, *r) for x, r in zip(X, ROLES)); gap = lambda i, dy=0: ((X[i] + w + 7, c + dy), (X[i+1] - 7, c + dy)); mid = lambda i: (X[i] + w + X[i+1]) / 2
    o += arrow(list(gap(0))) + text(mid(0), c - 10, "video", "", "middle")
    o += line([(M[1], c - 38), (M[1], t + 14), (M[2], t + 14)]) + dot(M[2], t + 14) + arrow([(M[2], t + 14), (M[2], c - 38)]) + arrow([(M[2], t + 14), (M[3], t + 14), (M[3], c - 38)]) + text(mid(1), t + 5, "video", "", "middle")
    o += pay(*gap(1, -12)) + text(mid(1), c - 22, "$55 premium", "name", "middle") + owed(*gap(1, 12)[::-1]) + text(mid(1), c + 35, "$50,000", "bad", "middle")
    o += owed(*gap(2, -12)) + text(mid(2), c - 22, "$5,000 bounty", "bad", "middle") + pay(*gap(2, 12)[::-1]) + text(mid(2), c + 35, "$500 if wrong", "name", "middle")
    return c + 84, o + line([(M[1] + 40, c + 74), (M[1] + 84, c + 74)], True, "bad") + text(M[1] + 94, c + 80, "only if the video is proven to be forged", "bad")
def phone():
    o = ""
    for i in range(4):
        fn, name, a, b = USES[i]; x, y = 4 + i % 2 * 186, 4 + i // 2 * 186; o += at(x, y, fn(0, 0) + marks(0, 0, FW, FH), 166 / FW) + text(x, y + 147, name, "name") + text(x, y + 166, f"{a} → {b}", "soft")
    w = 136; Y = (430, 530, 654, 778); x0 = 112; m = x0 + w / 2; l, r = m - 26, m + 26
    o += "".join(party(x0, y - 26, w, 52, *q) for y, q in zip(Y, ROLES)); down = lambda x, i: ((x, Y[i] + 33), (x, Y[i+1] - 33)); mid = lambda i: (Y[i] + Y[i+1]) / 2 + 5
    o += arrow(list(down(m, 0))) + text(m + 10, mid(0), "video")
    o += line([(x0 + w + 7, Y[1]), (340, Y[1]), (340, Y[2])]) + dot(340, Y[2]) + arrow([(340, Y[2]), (x0 + w + 7, Y[2])]) + arrow([(340, Y[2]), (340, Y[3]), (x0 + w + 7, Y[3])]) + text(294, Y[1] - 9, "video", "", "middle")
    o += pay(*down(l, 1)) + text(l - 9, mid(1), "$55 premium", "name", "end") + owed(*down(r, 1)[::-1]) + text(r + 10, mid(1), "$50,000", "bad")
    o += owed(*down(l, 2)) + text(l - 9, mid(2), "$5,000 bounty", "bad", "end") + pay(*down(r, 2)[::-1]) + text(r + 10, mid(2), "$500 if wrong", "name")
    return Y[3] + 62, o + line([(84, Y[3] + 52), (118, Y[3] + 52)], True, "bad") + text(126, Y[3] + 57, "only if proven forged", "bad")
