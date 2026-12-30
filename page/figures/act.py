import hashlib, re
from kit import *
import people as p
LABEL = "The second digit of a new hash picks one of 16 actions, for example: cover your left eye. The person filmed now does it a moment later. In a video made in advance, the person does a different action from the same list."
ACT = ["Wink with your left eye", "Wink with your right eye", "Touch your nose", "Touch your left cheek", "Touch your right cheek", "Touch your chin", "Touch your forehead", "Touch your left ear", "Touch your right ear", "Cover your left eye", "Cover your right eye", "Turn left", "Turn right", "Look up", "Look down", "Open your mouth"]
NOW, OLD = (9, 15, 2, 1), (2, 10, 15, 9)                                                # numbers of the actions, as in docs/PROTOCOL.md: asked for, and in the video made in advance
def find(want):
    """a chain of hashes whose first bytes & 15, their second digits, ask for these actions"""
    for i in range(10**7):
        h, o = hashlib.sha256(f"now {i}".encode()).digest(), []
        for a in want:
            h = hashlib.sha256(b"boreal/2/action" + b"\0" + h).digest(); o.append(h.hex()[:5])
            if h[0] & 15 != a: break
        else: return o
HASH = find(NOW)
STEP = 3.5; T = STEP * 4; LATE, SEEN = (.9, .4), 1.6                                  # seconds from the new hash to the action, and to the verdict
C = ["sky", "sun", "pink", "leaf"]                                                     # each hash also sets the light, one even color; an attacker can relight a video
show = lambda b, i, a=0., z=STEP: during(b, i * STEP + a, i * STEP + z, T, i == 0 and z == STEP).replace("<animate ", '<animate begin="-2s" ', 1)   # starts with the first action done

# ---- the actions, in the units of the portrait; the person's right hand, on the left of the picture; flip: the left one ----
def pointing():
    """a right hand from behind, wrist at 0, 0: the index finger stretched, the others folded away from us, the thumb behind them"""
    P = [(-27, 16), (-28, -4), (-36, -22), (-41, -44), (-43, -70), (-43, -92), (-38, -104), (-28, -108), (-6, -112), (18, -108), (34, -99), (45, -86), (48, -70), (45, -46), (38, -24), (29, -4), (28, 16)]; o, late = [], []
    for x, y, r, l, d in ((36, -84, 9.8, 24, 5), (16.5, -96, 11, 27, 2), (-6, -100, 11.6, 29, -1)):
        g = p._straight(x, y, l, r, d); a, b, *c = g.cuts((), (.4, 5, 1.1)); o += [a, b] + c
    t = p._Finger([(-14, -20, 16), (-36, -36, 15), (-52, -54, 12.6), (-60, -71, 11.8), (-64, -87, 10.8), (-65, -98, 9.2)], .95); ta, tb, *tc = t.cuts((3,), (1, 4.6, .8))
    g = p._straight(-29, -92, 90, 11.6, -2); a, b, *c = g.cuts((), (.8, 5, .8)); q = lambda t, a: " ".join(p._n(v) for v in g.at(t, a))
    nail = ("i", "".join(f"M{q(t, .62)}Q{q(t+b_, .05)} {q(t, -.6)}Q{q(t+b_*1.8, .05)} {q(t, .62)}Z" for t, b_ in ((1.7, .3), (2.2, -.26), (3.5, .2))) + f"M{q(4.2, .66)}Q{q(4.05, 0)} {q(4.2, -.62)}L{q(4.95, -.55)}L{q(4.3, -.42)}Q{q(4.2, 0)} {q(4.35, .5)}L{q(4.95, .6)}Z")
    o += [ta, a, ("i", p._smooth(p._grown(P))), tb, b, ("w", p._smooth(P))] + tc + c + [nail]
    for x, y in ((-28, -90), (-5, -95), (18, -91), (37, -79)): o.append(("i", f"M{x+9} {y+3}Q{x+7} {y-7} {x-3} {y-8}Q{x+4} {y-3} {x+4} {y+5}Z"))
    return o + [("i", "M-22 -78L-15 -44 -18 -56ZM0 -82L2 -46 -2 -60ZM21 -78L16 -46 17 -60Z"), ("h", "M28 14L28 -4 38 -24 46 -48 48 -72 39 -64 34 -40 22 -20 4 -8 -10 14Z")]
SLEEVE = [("w", "M-38 1L38 1 42 60 54 150 64 340H-64L-52 150 -42 60Z"), ("i", "M-34 5L34 5 38 62 50 152 60 340H-60L-48 152 -38 62Z")] + p._SLEEVE[2:]      # a sleeve that leaves the picture before the elbow
HANDS = dict(nose=(pointing, 23, 277, .9, 50, 42), cover=(p._back, 52, 212, .9, 14, 36))          # wrist, size, way of the hand, way of the forearm
FORM = {0: ("wink", True), 1: ("wink", False), 2: ("nose", False), 9: ("cover", True), 10: ("cover", False), 15: ("mouth", False)}
def flipped(l): return [(k, p._move(d, lambda x, y: (244 - x, y))) for k, d in l]
def winking(right):
    """the head with one eye pressed shut under a lowered brow; right: the person's right, on the left of the picture"""
    of = lambda d, near: "".join("M" + q for q in d.split("M")[1:] if (float(re.match(r"[\d.]+", q)[0]) < 122) == (near == right)); x = lambda v: v if right else 244 - v; y = lambda v: v if right else v - 2.5
    lid = [("w", "M68 117Q88 108 112 121L111 135 90 141 69 133Z"), ("f", "M92 114Q104 114 111 122L110 128 99 130Z"),
           ("i", "M66 122Q88 134 112 127Q104 133.500 94 134Q86 134.500 80 132.500L74 136 76 131Q70 128 66 122ZM73 118Q90 112 108 121Q90 116 73 118ZM77 139Q91 145 105 138Q92 149 77 139ZM55 122L65 126 56 126.500ZM57 134L67 130 60 137Z")]
    brow = lambda d: of(d, False) + p._move(of(d, True), lambda u, v: (u, v + 5))
    head = [(k, brow(d) if d.startswith(("M65 112", "M72 108")) else d) for k, d in p._HEAD]
    return p._headcuts([(k, p._move(d, lambda u, v: (x(u), y(v)))) for k, d in lid] + [(k, of(d, False)) for k, d in p._EYES], head)
def doing(a):
    """id of the person doing action a"""
    form, flip = FORM[a]; i = f"k-act-{a}"
    def make():
        p.patterns(); p._sil(); hand = form in HANDS; coat = p._coat(not flip, flip) if hand else p._COAT; o = p.cuts(coat)
        if hand: o += f'<clipPath id="{i}c"><path d="{coat[0][1]}"/></clipPath><g clip-path="url(#{i}c)" class="p-glow"><path class="p-up" d="M-260 240H30V254L-39 278Q-65 289 -73 321L-105 480H-260ZM500 240H207L285 272Q310 281 318 305L360 480H500Z"/></g>'
        o += p.cuts(winking(not flip) if form == "wink" else p._headcuts()) + f'<g clip-path="url(#k-silc)" class="p-mul">{p._light("".join(p._ALL), "".join(p._NEAR))}</g>'
        g = ("M79 124L84 121 86 126ZM98 122L104 126 98 127Z" if form != "wink" or flip else "") + ("M140 124L145 120 146 125ZM159 118L165 119 159 123Z" if form != "wink" or not flip else ""); o += p.cuts([("w", g)])
        if hand:
            make_, x, y, k, d, e = HANDS[form]; h, s = p._set(make_(), x, y, k, d), p._set(SLEEVE, x, y - 4, 1, e)
            if flip: h, s = flipped(h), flipped(s)
            glow = lambda l: f'<g class="p-glow">{"".join(f"""<path class="p-up" d="{q}"/>""" for n, q in l if n == "w")}</g>'
            o += p.cuts(h) + glow(h) + p.cuts(s) + f'<g class="p-glow"><path class="p-up" d="{s[1][1]}"/></g>'
        return f'<g id="{i}" class="p-plate">{o}</g>'
    return p._act("mouth") if form == "mouth" else p.K._def(i, make)
def who(x, y, k, a, c): return f'<use href="#{doing(a)}" transform="translate({f(x-122*k)} {f(y-122*k)}) scale({k})"{p._tint(c)}/>'

# ---- the pictures ----
def around(w, h):
    """the room of scene(), wider and without its screen: the window on the left, a sill all along"""
    s = round(h * .77); a, b = round(w * .24), round(w * .88)
    return ink(("v", f"M0 0H14V{s*.58:.0f}H0ZM{a+6} 0H{a+40}V{s}H{a+6}ZM0 {s*.58:.0f}H{a+6}V{s}H0ZM{b} 0H{w}V{s}H{b}Z"), ("i", f"M14 0H19V{s*.56:.0f}H{a}V0H{a+6}V{s*.58:.0f}H14ZM19 {s*.2:.0f}H{a}V{s*.2+5:.0f}H19ZM{b} 0H{b+3}V{s}H{b}ZM{b+10} 0H{b+11}V{s}H{b+10}Z"),
               ("h", f"M0 {s+10}H{w}V{h}H0Z"), ("w", f"M0 {s}H{w}V{s+10}H0Z"), ("i", f"M0 {s-2}H{w}V{s+2}H0ZM0 {s+6}H{w}V{s+8}H0Z"))
def clip_(x, y, w, h, k, ey, seq, late):
    o = around(w, h) + "".join(show(f'<rect class="p-far" width="{w}" height="{h}" style="fill:{p._hue(c)}"/>', i) for i, c in enumerate(C))
    o += "".join(show(person(w / 2, ey, k, "rest", c), i, 0, late) for i, c in enumerate(C)) + "".join(show(who(w / 2, ey, k, a, c), i, late) for i, (a, c) in enumerate(zip(seq, C)))
    return picture(x, y, w, h, o) + marks(x, y, w, h)
def picked(x, y, h):
    """a hash, left end at x; its second digit, the one that picks the action, stands on paper"""
    w = vw(h) + 10; at_ = lambda i: x + 14 + 11 * i + (0 if i < 1 else 5 if i == 1 else 10); l = at_(1)
    return (f'<g class="a-v a-hash"><rect class="a-block" x="{f(x)}" y="{f(y-VH/2)}" width="{w}" height="{VH}" rx="{R}"/><rect x="{f(l-9)}" y="{f(y-12)}" width="18" height="24" rx="2" fill="var(--a-bg)"/>'
            + "".join(f'<text class="a-hex" x="{f(at_(i))}" y="{f(y+6.5)}" text-anchor="middle"{" style=" + chr(34) + "fill:var(--a-ink);font-weight:700" + chr(34) if i == 1 else ""}>{c}</text>' for i, c in enumerate(h)) + "</g>")
def verdicts(x, y, old): return "".join(show((no if old else yes)(x - 8, y - 6), i, SEEN) for i in range(4))
def wide():
    w, h, y = 460, 290, 64; o = text(6, 26, "new hash", "soft")
    for i, (hx, a) in enumerate(zip(HASH, NOW)): o += show(picked(92, 20, hx) + arrow([(180, 20), (214, 20)]) + text(224, 26, ACT[a], "name"), i)
    for j, (x, seq, n) in enumerate(((6, NOW, "filmed now"), (W - w - 6, OLD, "made in advance"))): o += clip_(x, y, w, h, .7, 98, seq, LATE[j]) + text(x, y + h + 32, n) + verdicts(x + w, y + h + 32, j)
    return y + h + 40, o
def phone():
    w, h = 348, 226; o = text(6, 25, "new hash", "soft")
    for i, (hx, a) in enumerate(zip(HASH, NOW)): o += show(picked(72, 20, hx) + arrow([(159, 20), (178, 20)]) + text(185, 25, ACT[a], "name"), i)
    for j, (y, seq, n) in enumerate(((58, NOW, "filmed now"), (58 + h + 56, OLD, "made in advance"))): o += clip_(6, y, w, h, .54, 78, seq, LATE[j]) + text(6, y + h + 27, n) + verdicts(6 + w, y + h + 27, j)
    return 58 + 2 * h + 56 + 34, o
