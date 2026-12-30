import math, re
from kit import *
import people as Q
from people import _case, _box, _Finger, _smooth, _move
LABEL = "A press conference, seen from behind the press. Two projectors, hung over the press on either side, take turns lighting the speaker with a pattern of colored light. Two radio beacons stand beside the lectern. A photographer, two people with phones and a TV camera film the speaker, and a reporter takes notes. Below, the frame each of the four cameras filmed at the same moment, from its own angle and in the same light. The values sent by the two beacons go into the hash of every frame, and each camera signs the hashes of the others."

# ---- cuts ------------------------------------------------------------------------------------------
def edged(d, w=6): return f'<path d="{d}" fill="var(--a-print)" stroke="var(--a-pale)" stroke-width="{w}" stroke-linejoin="round" paint-order="stroke"/>'      # ink that stands clear of what is behind it
def paper(d, w=5, out=5): return f'<path d="{d}" fill="none" stroke="var(--a-pale)" stroke-width="{w + 2 * out}" stroke-linejoin="round"/><path d="{d}" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="{w}" stroke-linejoin="round" paint-order="stroke"/>'
def lock(a, b, c, w=7):
    """one cut of hair: a sliver from a over b to c, w wide in the middle"""
    dx, dy = c[0] - a[0], c[1] - a[1]; q = math.hypot(dx, dy); u, v = b[0] - dy / q * w, b[1] + dx / q * w
    return f"M{f(a[0])} {f(a[1])}Q{f(b[0])} {f(b[1])} {f(c[0])} {f(c[1])}Q{f(u)} {f(v)} {f(a[0])} {f(a[1])}Z"
def locks(l): return "".join(lock(*q) for q in l)
def limb(j, tip=.6): return _smooth(_Finger(j, tip).edge())
def finger(j, creases=(1,), hat=(0, None, .8)): return cuts(_Finger(j, .95, True).cuts(creases, hat, ink=4))
cuts = Q.cuts

# ---- the speaker, from any side ------------------------------------------------------------------------
def turned(a):
    """the person's cuts, the head turned by a (radians, to the right): every point goes round a cylinder"""
    def head(x, y):
        u = max(-1, min(1, (x - 122) / 98)); s = max(-1.5, min(1.5, math.asin(u) + a * (1 if y > 60 else .5))); return 122 + 98 * math.sin(s) + (x - 122 - 98 * u), y
    def pupil(m): x, y, r = map(float, m.groups()); return f"M{x} {y}Q{x} {y-r} {x+r} {y-r}Q{x+2*r} {y-r} {x+2*r} {y}Q{x+2*r} {y+r} {x+r} {y+r}Q{x} {y+r} {x} {y}Z"
    flat = lambda d: re.sub(r"M([\d.]+) ([\d.]+)a([\d.]+)[^Z]*Z", pupil, d)                     # circles as curves, which can be turned
    c = math.cos(a * 1.2); coat = lambda x, y: (122 + (x - 122) * c + a * 26 * (1 if 0 < x < 244 else 0), y)
    return Q._small([(k, _move(d, coat)) for k, d in Q._COAT] + [(k, _move(flat(d), head)) for k, d in Q._headcuts()])
KEYS, T = ("adb1e", "40db7"), 6                              # the two projectors' patterns, and how long a turn of both takes
def turns(draw): return K.swap([draw(0), draw(1)], T)
def lit(x, y, w, clip=""):
    """the pattern of whichever projector has its turn, on what is already drawn, w wide; the clip has to be on the light itself, or it no longer mixes with the drawing"""
    return turns(lambda n: f'<g class="p-wall"{clip}>{Q._use(K.cells(KEYS[n]), x, y, w / K.GRID[0])}</g>')
def shot(w, h, a, k, x=.5, y=.42):
    """what a camera shows that stands a to the side (radians, positive: on the left): the speaker turned, the lectern with one side"""
    i = f"k-turn{100 + round(a * 100)}"; Q.patterns()
    K = Q.K._def(i, lambda: f'<g id="{i}">{cuts(turned(a))}</g>'); X, Y = w * x, h * y; t = Y + 262 * k; s = a * 95 * k; r = 200 * k
    o = f'<rect class="p-w" width="{f(w)}" height="{f(h)}"/>'
    o += f'<use href="#{K}" transform="translate({f(X - 122 * k)} {f(Y - 122 * k)}) scale({round(k, 4)})"/>'
    e = X - r if a > 0 else X + r
    o += ink(("i", f"M{f(X-r-2)} {f(t)}H{f(X+r+2)}V{f(h)}H{f(X-r-2)}Z"), ("w", _box(X - r, t + 1, 2 * r, 2.2) + _box(X - r, t + 7, 2 * r, h)), ("i", _box(min(e, e - s * 2), t, abs(s * 2), h - t)))
    o += "".join(small_mic(X + d * k, t, k, b) for d, b in ((-90, 18), (-10, 5), (76, -18)))
    return o + lit(0, 0, w)
def small_mic(x, y, k, b): return f'<path d="M{f(x)} {f(y)}L{f(x+b*k)} {f(y-54*k)}" stroke="var(--a-pale)" stroke-width="{f(26*k)}" stroke-linecap="round"/><path d="M{f(x)} {f(y)}L{f(x+b*k)} {f(y-54*k)}" stroke="var(--a-print)" stroke-width="{f(15*k)}" stroke-linecap="round"/>'

# ---- the stage -------------------------------------------------------------------------------------------
def mic(x, y, tx, ty, kind):
    """a microphone on a bent neck from x, y on the lectern to its head at tx, ty; kind: ball, foam, cube (a station's cube below the head) or slim"""
    a = math.degrees(math.atan2(tx - x, y - ty)) * .8; d = f"M{x} {y}Q{f(x + (tx-x)*.15)} {f((y+ty)/2)} {tx} {ty}"; st = lambda c, w: f'<path d="{d}" fill="none" stroke="var(--a-{c})" stroke-width="{w}"/>'
    o = st("pale", 5.5) + st("print", 2.6)
    h = dict(ball=paper("M-6 -9a6 6.500 0 1 1 12 0Q6 -4 3 -3L2 9H-2L-3 -3Q-6 -4 -6 -9Z", 1.6, 1.2) + ink(("h", "M-5 -9a5 5.500 0 1 1 10 0L4 -5H-4Z"), ("i", "M-5.500 -5.500H5.500V-3.800H-5.500ZM-3 -3H3L2 9H-2Z")),
             foam=edged("M-5.500 -7Q-5.500 -14 0 -14Q5.500 -14 5.500 -7V2Q5.500 6 0 6Q-5.500 6 -5.500 2Z", 2.6) + ink(("w", "M-3 -7Q-3 -11 0 -11.500Q-2 -9 -2 -3V1H-3Z")),
             cube=edged("M-5 -14a5 5 0 1 1 10 0V-8H-5Z", 2.6) + paper("M-6.500 -8H6.500V5H-6.500Z", 1.8, 1) + ink(("i", "M-3 -4.500H3V-2.500H-3ZM-3 -.5H1V1.500H-3Z")),
             slim=edged("M-3 -12Q-3 -14 0 -14Q3 -14 3 -12V5H-3Z", 2.6) + ink(("w", "M-3 -6H3V-4.800H-3Z")))[kind]
    return o + f'<g transform="translate({tx} {ty}) rotate({f(a)})">{h}</g>'
def desk(x, y, w, h):
    """the lectern: a slab on top, a straight solid front with a panel, a base on the floor; the slab's near edge centred on x, y"""
    a = w / 2; b = a - 7; d = f"M{x-a+9} {y-9}H{x+a-9}L{x+a} {y}V{y+9}H{x+b}V{y+h-8}H{x+a}V{y+h}H{x-a}V{y+h-8}H{x-b}V{y+9}H{x-a}V{y}Z"; l, t, u, v = x - b + 15, y + 42, 2 * b - 44, h - 64
    return ink(("o", d), ("i", d), ("w", f"M{x-a+11} {y-7}H{x+a-11}L{x+a-5} {y-1}H{x-a+5}Z"), ("w", _box(x - b + 2.4, y + 11.5, 2*b - 4.800, h - 21)), ("h", _box(x - b + 2.4, y + 11.5, 2*b - 4.800, 6) + _box(x + b - 17, y + 17.500, 14.600, h - 27)),
               ("i", _box(x + b - 18, y + 11.5, 1.4, h - 21)), ("i", Q._ring(l, t, u, v, 1.6)))
def transmitter(x, y):
    """the radio beacon: a box with a rod, standing on y, and its radio arcs"""
    t = y - 26; c = t - 25; arc = lambda r: "".join(f"M{f(x + d*r*.72)} {f(c - r*.69)}A{r} {r} 0 0 {int(d > 0)} {f(x + d*r*.72)} {f(c + r*.69)}" for d in (-1, 1))
    return f'<path d="{arc(13)}{arc(22)}{arc(31)}" fill="none" stroke="var(--a-print)" stroke-width="2.2" stroke-linecap="round"/>' + Q.antenna(x, t + 1, 26) + ink(("i", _case(x - 17, t, 34, 26)), ("w", _box(x - 11, t + 7, 14, 2) + _box(x - 11, t + 12, 14, 2) + _box(x - 11, t + 17, 14, 2)), ("w", f"M{x+7} {t+13}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z"))
def table(x, y, w, h): a = w / 2; return ink(("i", _box(x - a, y, w, 5) + _box(x - a + 5, y + 5, 4, h) + _box(x + a - 9, y + 5, 4, h) + _box(x - a + 9, y + 13, w - 18, 2)), ("h", _box(x - a + 9, y + 5, w - 18, 8)))

# ---- the press, from behind; the units of the portrait: head 190 wide, crown at y 0, shoulders at 280 --------
SHOULDERS = "M-100 620L-76 340Q-68 294 -38 282L48 250Q122 266 196 250L282 282Q312 294 320 340L344 620Z"
def neck(): return paper("M78 170H168L172 236Q186 252 204 258Q122 292 40 258Q60 250 72 236Z") + ink(("h", "M80 172H166L170 206Q122 226 76 206ZM140 210L170 206 172 236Q186 252 202 258Q170 268 146 270Z"), ("i", "M118 214Q120 236 114 252Q124 236 121 214Z"))
def ear(x, d): return at(x, 142, f'<g transform="scale({d} 1)">' + paper("M4 -34Q-14 -40 -20 -20Q-22 4 -10 22Q-4 32 6 26Z") + ink(("i", "M2 -24Q-8 -28 -11 -14Q-12 2 -4 14Q-6 0 2 -24Z")) + "</g>")
def bob():
    """long hair over the shoulders, parted"""
    o = edged(SHOULDERS) + ink(("r", "M-60 330Q-54 306 -30 296L10 282 20 330 -20 420ZM206 284L276 300Q300 310 304 340L290 380 236 330Z"))
    o += edged("M118 -4Q52 -8 28 46Q12 86 16 150Q20 214 0 268Q8 292 40 298Q60 312 96 304Q122 316 150 304Q184 314 206 298Q238 292 246 268Q224 214 228 150Q232 86 216 46Q188 -8 118 -4Z")
    return o + ink(("w", locks([((108, 4), (36, 30), (30, 150), 9), ((30, 170), (34, 220), (14, 268), 7), ((114, 8), (54, 60), (54, 190), 8), ((54, 210), (54, 250), (40, 288), 7), ((118, 12), (84, 90), (84, 210), 7), ((86, 226), (88, 262), (78, 298), 6), ((124, 10), (122, 110), (114, 250), 6),
        ((130, 8), (164, 90), (152, 220), -7), ((152, 238), (150, 270), (160, 298), -6), ((132, 6), (200, 60), (188, 190), -8), ((188, 208), (190, 250), (204, 288), -7), ((140, 4), (216, 40), (214, 150), -8), ((214, 172), (214, 220), (232, 264), -6)])))
def ponytail():
    o = edged(SHOULDERS) + ink(("r", "M-62 332Q-54 308 -30 296L30 274 44 330 -20 440Z"), ("w", "M200 280L272 300Q296 312 300 350L286 320Q270 304 200 280ZM250 330L276 420 262 350Z")) + neck() + ear(40, 1) + ear(204, -1)
    o += edged("M122 -4Q50 -6 34 60Q26 110 44 150Q56 186 82 204Q122 220 162 204Q188 186 200 150Q218 110 210 60Q194 -6 122 -4Z")
    c = (122, 74); ends = [((44, 146), -6), ((62, 176), -6), ((90, 200), -5), ((156, 200), 5), ((184, 174), 6), ((200, 144), 6), ((38, 96), -6), ((206, 96), 6), ((42, 50), -6), ((202, 50), 6), ((68, 16), -6), ((176, 16), 6)]
    o += ink(("w", locks([((c[0] + (e[0]-c[0])*.24, c[1] + (e[1]-c[1])*.24), ((c[0]+e[0])/2 + (8 if e[0] > 122 else -8), (c[1]+e[1])/2 - 6), (c[0] + (e[0]-c[0])*.93, c[1] + (e[1]-c[1])*.93), w) for e, w in ends])))
    o += edged("M106 74Q96 50 122 46Q148 50 140 74Q176 120 164 190Q160 246 134 300Q128 270 118 262Q112 280 104 286Q106 250 92 216Q76 130 106 74Z", 7)
    return o + ink(("w", locks([((112, 86), (88, 140), (104, 220), 7), ((122, 86), (112, 160), (122, 254), 6), ((132, 86), (150, 150), (134, 276), 7), ((140, 92), (168, 140), (156, 200), 5)]) + "M104 72Q122 82 142 72L143 80Q122 90 103 80Z"))
def balding():
    """a bald crown with a ring of hair, a pale jacket"""
    o = paper(SHOULDERS) + ink(("h", "M216 262L282 284Q310 296 318 340L342 620H230Q262 440 216 262ZM-60 400L-40 620H-20Q-30 500 -60 400Z"), ("i", "M120 330Q126 460 122 620H126Q130 460 120 330ZM-30 330Q-10 430 -20 560Q-24 440 -30 330ZM270 330Q250 430 262 560Q262 440 270 330Z")) + neck()
    o += edged("M50 246Q70 238 82 226Q122 250 164 226Q178 238 196 246L214 268Q160 296 122 294Q84 296 32 268Z", 3) + ink(("w", "M48 262Q84 282 122 281Q160 282 198 262L204 267Q160 289 122 288Q84 289 42 267Z")) + ear(38, 1) + ear(206, -1)
    o += paper("M122 0Q58 0 42 60Q34 100 44 140Q54 184 82 202Q122 214 162 202Q190 184 200 140Q210 100 202 60Q186 0 122 0Z") + ink(("h", "M150 6Q196 20 202 62Q206 90 202 110Q170 96 168 60Q166 30 150 6Z"), ("i", "M41 92Q50 112 74 122Q122 134 170 122Q194 112 203 92Q212 140 188 178Q164 212 122 212Q80 212 56 178Q32 140 41 92Z"), ("w", "M80 20Q62 32 58 56Q70 36 92 26Z"))
    o += ink(("w", locks([((52, 118), (52, 150), (70, 178), -6), ((70, 128), (72, 160), (90, 194), -6), ((94, 134), (96, 168), (108, 202), -5), ((122, 136), (122, 170), (124, 204), 5), ((148, 134), (148, 168), (138, 202), 5), ((174, 128), (172, 160), (156, 192), 6), ((192, 118), (192, 150), (176, 178), 6)])))
    return o
def hand_up(d):
    """a hand that holds the end of a phone lying across, thumb on the glass; the phone's lower corner at 0, 0; d: 1 on the left end"""
    t = lambda l: [(x * d, y, r) for x, y, r in l]
    return paper(limb(t([(-34, 62, 22), (-26, 24, 24), (-14, -8, 23), (-9, -34, 17)]), .5), 5, 3) + finger(t([(-14, -58, 10), (-2, -72, 10), (10, -76, 9)]), ()) + finger(t([(-16, 8, 12), (4, -8, 12), (28, -18, 10.5), (42, -22, 9)]), (2,)) + ink(("i", locks([((-30 * d, 40), (-22 * d, 20), (-14 * d, 14), 3)])))
def arm(j, e): """a sleeve from the shoulder over the elbow to the wrist"""; x, y, r = j[e]; d = 1 if j[-1][0] < x else -1; return edged(limb(j, .5)) + ink(("w", locks([((x + d*r*.9, y + 6), (x + d*r*.2, y + 2), (x - d*r*.35, y - 16), 6), ((x + d*r*.85, y + 26), (x + d*r*.2, y + 26), (x - d*r*.2, y + 12), 5)])))
def filming(body, shows, w=252, h=126, k=.46):
    """somebody with both arms up and a phone lying across, w x h units, over their head; shows: a, zoom of what the phone shows; k: the scale it is drawn at"""
    l, g = 122 - w / 2, w / 2; o = "".join(arm([(122 + d * 168, 350, 46), (122 + d * (g + 74), 240, 42), (122 + d * (g + 74), 140, 38), (122 + d * (g + 60), 70, 32), (122 + d * (g + 38), 12, 26)], 2) for d in (-1, 1))
    o += edged(_case(l, -38 - h, w, h).replace("+-", "-")) + at(l + 9, -29 - h, at(0, 0, screen(round((w - 18) * k), round((h - 18) * k), *shows), 1 / k)) + at(l, -38, hand_up(1)) + at(l + w, -38, hand_up(-1))
    return o + body
def photographer():
    """turned to the right, a camera with a long white lens at the eye"""
    o = arm([(330, 420, 34), (346, 300, 30), (346, 200, 24)], 1)                                                       # the far arm, its hand under the lens
    cam = ink(("o", "M196 72H232L240 52H270L278 72H300V160H196Z"), ("i", _case(196, 72, 104, 90) + "M230 74L240 50Q256 46 272 50L280 74Z"), ("w", "M206 82H288V86H206ZM246 58H266V62H246Z"))
    q = lambda x, y, w, h: f"M{x} {y}H{x+w}V{y+h}H{x}Z"
    cam += edged(q(298, 86, 28, 64)) + paper(q(326, 90, 84, 56), 6, 4) + ink(("h", q(328, 122, 80, 22)), ("i", q(346, 90, 7, 56) + q(384, 90, 7, 56))) + edged(q(410, 80, 48, 76)) + ink(("w", q(418, 88, 4, 60)))
    o += f'<g transform="rotate(-7 200 120)">{cam}</g>' + at(352, 142, "".join(finger([(x, 32, 12), (x + 4, 8, 11.500), (x + 6, -10, 10)], ()) for x in (30, 10, -10)) + paper(limb([(-6, 62, 22), (4, 38, 24), (6, 24, 22)], .5), 5, 3))
    o += paper("M84 170H182L176 232Q182 248 196 256Q122 284 44 260Q68 250 80 232Z") + ink(("h", "M86 176H180L175 232Q180 246 192 254Q150 266 118 268Q112 220 86 204Z"))
    o += paper("M140 80L200 60Q212 84 208 112L212 150Q214 186 190 206Q170 216 142 196Z") + ink(("h", "M150 160Q176 176 208 166Q208 188 188 202Q168 210 146 192ZM176 96L204 84 206 110 186 116Z"))
    o += edged("M76 214Q40 184 34 118Q26 62 62 26Q104 -14 160 0Q204 10 212 52Q214 70 204 86Q196 70 178 74Q180 100 172 122L160 116Q140 126 146 158L152 184Q140 196 128 214Q100 222 76 214Z")
    o += ink(("w", locks([((74, 34), (40, 74), (46, 130), -8), ((92, 26), (62, 70), (62, 160), -8), ((108, 30), (84, 80), (82, 186), -7), ((120, 40), (104, 90), (104, 196), -6), ((132, 48), (122, 90), (126, 130), -6), ((86, 14), (140, -8), (196, 38), 7), ((104, 26), (150, 10), (196, 58), 7), ((128, 38), (156, 30), (174, 66), 6)])))
    o += at(158, 142, paper("M-10 -26Q6 -36 14 -18Q18 0 6 18Q0 30 -8 22Q-16 0 -10 -26Z") + ink(("i", "M-4 -20Q8 -24 8 -8Q6 6 -2 14Q0 0 -4 -20Z")))
    o += edged("M-100 640L-84 350Q-78 300 -40 286L58 248Q116 274 184 246L240 272Q290 290 312 360L362 496Q364 530 330 540L300 640Z")
    o += ink(("w", "M-52 322Q-34 400 -40 520L-52 420ZM26 282L64 420 76 620H69L56 424 18 285Z"), ("r", "M-66 340Q-60 306 -34 296L12 280 44 400 0 390Z"))
    o += edged(limb([(320, 486, 42), (300, 360, 34), (276, 240, 27)], .5)) + ink(("w", locks([((206, 340), (236, 440), (262, 600), 9), ((292, 330), (310, 400), (308, 450), 6), ((338, 440), (324, 470), (296, 476), 5)])))
    return o + at(262, 176, paper(limb([(16, 50, 25), (4, 10, 28), (-8, -26, 24)], .6), 5, 3) + "".join(finger([(-22 + 2 * i, y, 11), (8 + 2 * i, y - 6, 11.500), (30, y + 2, 10)], (1,)) for i, y in enumerate((-46, -26, -6))))
def writing():
    """the notepad and the hand with the pen, beside the right shoulder"""
    pad = paper("M0 0H92V122H0Z") + ink(("i", "M0 0H92V12H0Z"), ("w", "".join(f"M{x} 3h5v6h-5Z" for x in range(8, 88, 13))), ("i", "".join(f"M12 {y}H{e}V{y+3.5}H12Z" for y, e in ((28, 78), (42, 70), (56, 80), (70, 46)))))
    pen = f'<g transform="translate(52 76) rotate(38)">' + edged("M-3.500 -8L0 4 3.500 -8V-70H-3.500Z", 5) + "</g>"
    hand = paper(limb([(116, 168, 24), (104, 132, 27), (92, 104, 24), (80, 90, 15)], .6), 5, 3) + finger([(100, 92, 11), (82, 70, 11), (62, 66, 9)], (1,)) + finger([(92, 116, 11), (74, 100, 11), (58, 84, 9)], (1,))
    sleeve = paper(limb([(120, 158, 33), (134, 210, 38), (140, 300, 44)], .3)) + ink(("h", "M128 170L156 164 176 300H142Z"))
    return f'<g transform="rotate(7)">{pad}{pen}{hand}{sleeve}</g>'
def one_hand(screen):
    """a phone upright in the left hand, 78 x 148, seen from its screen; top left at 0, 0"""
    m = lambda l: [(q, _move(d, lambda u, v: (378 - .84 * u, v))) for q, d in l]; b = lambda l: [(q, _move(d, lambda u, v: (402 - u, v))) for q, d in l]
    o = cuts(b(Q._HOLD[:4])) + edged(_case(162, 164, 78, 148), 3) + at(167, 170, screen) + cuts(m(Q._HOLD[4:8])) + edged(limb([(186, 316, 34), (200, 436, 36), (262, 570, 46)], .3), 7) + ink(("w", locks([((162, 366), (166, 440), (206, 530), 9), ((198, 374), (216, 440), (246, 490), -8), ((154, 346), (180, 358), (208, 340), 5)])))
    return at(-162, -164, o)
def tvcamera():
    """a broadcast camera from its left side on a tripod, facing left; the lens front at 0, 0"""
    q = lambda x, y, w, h: f"M{x} {y}H{x+w}V{y+h}H{x}Z"
    o = edged("M58 34H76L70 200H62ZM52 40L22 220H14L42 40ZM82 40L92 40 122 220H114Z", 4) + edged(_case(44, 26, 46, 16), 4)
    o += edged("M0 -17L10 -14V14L0 17Z", 4) + edged(q(10, -11, 24, 22), 4) + ink(("w", q(15, -11, 2, 22) + q(21, -11, 2, 22) + q(27, -11, 2, 22))) + edged("M34 -20Q34 -23 37 -23H106Q109 -23 109 -20V20Q109 26 103 26H40Q34 26 34 20Z", 4)
    o += edged("M44 -23V-33Q44 -37 48 -37H92Q96 -37 96 -33V-23H91V-32H49V-23Z", 3) + edged(_case(8, -42, 36, 9), 3) + ink(("w", q(14, -42, 2, 9) + q(20, -42, 2, 9)))      # the handle and its microphone
    return o + ink(("w", _box(41, -17.5, 56, 38) + "M100 -15h5v5h-5ZM100 -6h5v2h-5ZM100 0h5v2h-5ZM100 6h5v2h-5Z")) + at(42.5, -16, screen(53, 35, -.4, .1))
def operator(k=.42):
    """a cap and headphones, one hand on the camera's handle; the eye at 0, 0"""
    o = edged("M-10 300L20 262Q60 236 140 256Q180 290 190 340L240 660H-40Q-30 420 -10 300Z") + Q.profile(188, 125, 1, None, "cap")
    o += edged("M70 100Q64 40 84 -12L98 -14Q80 40 86 100Z", 5) + edged("M62 96Q104 88 108 132Q110 178 84 186Q58 184 56 140Q54 106 62 96Z", 5) + ink(("w", "M72 108Q94 104 96 136Q96 166 82 172Q90 150 86 130Q84 114 72 108Z"))
    o += ink(("w", locks([((112, 380), (92, 440), (86, 560), 9), ((60, 330), (30, 420), (36, 540), 8)]))) + edged(limb([(128, 506, 42), (180, 430, 35), (214, 352, 27)], .4)) + at(234, 312, f'<g transform="rotate(24)">' + paper(limb([(0, 34, 22), (-2, 4, 25), (-4, -22, 22)], .6), 5, 3) + "".join(finger([(-20, y, 10), (6, y - 4, 10.500), (24, y + 2, 9)], ()) for y in (-34, -16, 2)) + "</g>")
    return f'<g transform="scale({-k} {k}) translate(-188 -125)">{o}</g>'
def screen(w, h, a, k, x=.5, y=.34): return picture(0, 0, w, h, shot(w, h, a, k, x, y))
def both(a, b, k=1):
    """a link between two devices: a thin line on a paper edge, a head at both ends"""
    x, y = b[0] - a[0], b[1] - a[1]; q = math.hypot(x, y); x, y = x / q, y / q; m = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    d = f"M{f(a[0]+x*6)} {f(a[1]+y*6)}L{f(b[0]-x*6)} {f(b[1]-y*6)}"
    return f'<path class="p-halo" d="{d}"/>' + arrow([a, b], cls="print").replace(f"M{f(a[0])} {f(a[1])}", f"M{f(a[0]+x*6)} {f(a[1]+y*6)}", 1) + arrow([m, a], cls="print")
def bar(x, y): return edged(f"M{x} {y}L{x+38} {y+66}L{x+33} {y+69}L{x-5} {y+3}Z", 3)                                    # the camera's handle
def rod(x, y): return edged(_box(x - 2.5, 0, 5, y) + _box(x - 11, 0, 22, 5), 4)                                             # what a projector hangs on
def stage(x0, x1, top, fl, lens, k, up):
    """the light on the stage between x0 and x1: two projectors that take turns, each with its beam, hung over the press with their lenses at a height of up"""
    i = f"press-lit{x0}"; ends = ((lens, x0, "r"), (lens2 := x0 + x1 - lens, x1, "l")); w = max(x1 - x0, (fl - top) / .875)
    o = f'<clipPath id="{i}"><path d="M{x0} {top}H{x1}V{fl}H{x0}Z"/></clipPath>' + lit(x0, top, w, f' clip-path="url(#{i})"')
    o += turns(lambda n: f'<path d="M{ends[n][0]} {up}L{ends[n][1]} {top}V{fl}Z" fill="#f8dd8e" fill-opacity=".62" stroke="var(--a-print)" stroke-width="1"/>')
    return o + "".join(rod(x + (-42 if d == "r" else 42) * k, up - 14 * k) + projector(x, up, d, k, True) for x, _, d in ends)
def signed(X, y, w, small, angles, values, yb, xb):
    """each camera's frame of the same moment; its hash also takes in the beacons' values; and every camera signs the others' hashes. yb: where the beacons' wire starts, xb: its x"""
    h = w * SH; bus = y + h + (22 if small else 28); yh = bus + (36 if small else 38); e = vw("0000", True) / 2 + 6; o = ""
    for x, a, t in zip(X, angles, values):
        o += picture(x - w / 2, y, w, h, shot(w, h, a, w * .0027, y=.4)) + marks(x - w / 2, y, w, h, 4, 9) + arrow([(x, y + h + 9), (x, yh - VHS / 2 - 5)]) + dot(x, bus) + turns(lambda n: value(x, yh, t[n], small=True))
    o += line([(X[0], bus), (X[-1], bus)]) + line([(xb, yb), (xb, bus)]) + dot(xb, bus)
    for a, b in zip(X, X[1:]): o += arrow([((a + b) / 2, yh), (a + e, yh)], True) + arrow([((a + b) / 2, yh), (b - e, yh)], True)
    return yh, o
HASHES = (("7c1e", "a05d"), ("e09b", "3f72"), ("44d2", "c816"), ("b13a", "592e"))
def beacons(x, y, w):
    """what the two beacons sent, side by side around x, joined below"""
    return "".join(turns(lambda n: noise(q, y, f"beacon {q > x} {n}", w)) + line([(q + w / 2, y + 11), (q + w / 2, y + 20), (x, y + 20)]) for q in (x - w - 5, x + 5))
def wide():
    w, h, d = W, 440, 30; fl = 322 + d
    o = ink(("v", _box(0, 0, 166, fl) + _box(782, 0, 178, fl)), ("i", _box(166, 0, 3, fl) + _box(779, 0, 3, fl)), ("i", _box(0, fl, w, 3)), ("h", _box(0, fl + 7, w, 90)))
    t = f'<g clip-path="url(#{clip(w, 178)})">' + Q.shade(486, 72, .4) + person(480, 66, .4, "rest", None) + "</g>" + desk(480, 178, 186, 164)
    for q in ((428, 171, 440, 142, "foam"), (458, 171, 464, 138, "cube"), (484, 171, 482, 143, "ball"), (512, 171, 503, 139, "slim"), (536, 171, 522, 144, "ball")): t += mic(*q)
    o += at(0, d, t + table(345, 178, 66, 156) + transmitter(345, 178) + table(612, 178, 66, 156) + transmitter(612, 178)) + stage(292, 668, 8, fl, 232, .95, 124)
    o += text(201, 32, "projector", "print") + text(759, 32, "projector", "print", "end") + text(696, 172, "beacons", "print")
    t = at(268, 250, filming(bob(), (.3, .125)), .46) + at(400, 280, balding() + at(256, 60, writing()), .42)
    t += at(650, 160, one_hand(at(0, 0, screen(41, 83, -.18, .125, y=.36), 1 / .6)), .6) + at(690, 262, ponytail(), .46)
    o += at(0, d, t + at(764, 200, tvcamera() + bar(96, 38)) + at(906, 232, operator()) + at(-4, 152, photographer(), .47))
    X = (110, 325, 677, 850); yh, u = signed(X, 474, 130, False, (.45, .3, -.18, -.42), HASHES, 546, 501)
    return round(yh + 52), picture(0, 0, w, h, o) + "".join(arrow([(x, h + 5), (x, h + 25)]) for x in X) + u + text(501, 498, "beacon values", "", "middle") + beacons(501, 526, 44) + text(480, yh + 44, "each camera signs the others’ hashes", "", "middle")
def phone():
    w, d = P, 44; h, fl, c = 510 + d, 284 + d, 132
    o = ink(("i", _box(0, fl, w, 3)), ("v", _box(0, 0, 14, fl) + _box(346, 0, 14, fl)), ("i", _box(14, 0, 3, fl) + _box(343, 0, 3, fl)), ("i", _box(0, 398 + d, w, 2)), ("h", _box(0, 405 + d, w, 105)))
    t = f'<g clip-path="url(#{clip(w, 178)})">' + Q.shade(c + 6, 72, .4) + person(c, 66, .4, "rest", None) + "</g>" + desk(c, 178, 186, 118)
    for a, b, e, g, m in ((-52, 171, -40, 142, "foam"), (-22, 171, -16, 138, "cube"), (4, 171, 2, 143, "ball"), (32, 171, 23, 139, "slim"), (56, 171, 42, 144, "ball")): t += mic(c + a, b, c + e, g, m)
    o += at(0, d, t + table(288, 178, 104, 112) + at(260, 178, transmitter(0, 0), .8) + at(316, 178, transmitter(0, 0), .8)) + stage(50, 310, 30, fl, 41, .6, 104)
    o += text(180, 20, "projectors", "print", "middle") + text(340, 110 + d, "beacons", "print", "end")
    t = at(19, 398, filming(bob(), (.3, .11), 204, 112, .42), .42) + at(180, 336, one_hand(at(0, 0, screen(37, 74, -.18, .115, y=.36), 1 / .54)), .54) + at(212, 406, ponytail(), .42)
    o += at(0, d, t + at(276, 360, tvcamera(), .78))
    yh, u = signed((58, 180, 302), h + 60, 98, True, (.3, -.18, -.42), HASHES[1:], h + 45, 119)
    return round(yh + 46), picture(0, 0, w, h, o) + u + beacons(119, h + 25, 32) + text(166, h + 30, "beacon values") + text(180, yh + 40, "each camera signs the others’ hashes", "", "middle")
