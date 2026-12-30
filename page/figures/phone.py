from kit import *
from people import _hue
LABELS = dict(side="From the side: a person holds a phone with its screen toward a mirror. The light of the screen comes back from the mirror onto the person, its two colors mixed into one, and the flash beside the back camera lights the face directly. The front camera films the mirror, the back camera films the person.",
 front="The front camera's picture: the person in the mirror, holding the phone. Each half of its screen shows a color and a QR code, reversed by the mirror. Together the two colors light the person evenly in one, paler when the flash is on.",
 back="The back camera's picture: the same person seen directly, brighter or darker with the phone's flash.")
T, C = 12, [("sky", "sun", "leaf"), ("leaf", "sky", "teal"), ("sun", "leaf", "lime"), ("sky", "leaf", "teal"), ("sun", "sky", "leaf"), ("leaf", "sun", "lime")]     # above, below, and what the two add up to on whatever they light
K = [(hexof(f"phone {i}") if i else "adb1e", hexof(f"phone low {i}")) for i in range(6)]
FLASH = (3, 0, 2, 0, 3, 1)                                                             # its brightness, from off to 3, at the same moments
def under(i, body): return f'<g style="--o:{(1, .75, .5, .3)[FLASH[i]]}">{body}</g>'   # the flash adds white to the color of the screen
def rays(x, y, n):
    a = [math.radians(d) for d in (150, 165, 180, 195, 210)]; r = 9 + 6 * n
    return f'<path class="p-pin" d="{"".join(f"M{f(x + 7 * math.cos(q))} {f(y + 7 * math.sin(q))}L{f(x + r * math.cos(q))} {f(y + r * math.sin(q))}" for q in a)}"/>' if n else ""
def side():
    mx = 244; px, py = 180, 122                                                        # the mirror; the front camera
    now = lambda i: under(i, reflection(mx, 28, 52, 200, C[i][:2], K[i], C[i][2]) + profile(94, 122, .62, C[i][2]) + phone_side(px, py, .68, C[i][:2], C[i][2])) + rays(px - 14, py, FLASH[i])
    o = ink(("v", "M0 0H21V256H0Z"), ("h", "M0 206H198L172 256H0Z"), ("i", "M0 202H300V205H0Z")) + mirror(mx, 28, 52, 200) + swap([now(i) for i in range(6)], T)
    o += text(172, 18, "back camera", "", "end") + text(188, 18, "front camera") + text(238, 248, "mirror", "", "end")
    return picture(0, 0, 300, 256, o + pin([(px - 13, 26), (px - 13, py)]) + pin([(px + 14, 26), (px + 14, py), (px, py)]))
def front():
    who = lambda i: under(i, f'<rect class="p-far" width="300" height="256" fill="{_hue(C[i][2])}"/><g transform="translate(272 0) scale(-1 1)">{person(136, 84, .61, "rest", C[i][2])}</g>' + phone_held(180, 114, .64, C[i], K[i], True, _hue(C[i][2])))   # the camera films a mirror: hair and codes are reversed
    return picture(0, 0, 300, 256, wall(300, 256, 232, .15, .2) + swap([who(i) for i in range(6)], T))
def back():
    now = lambda i: under(i, f'<rect class="p-far" width="300" height="256" fill="{_hue(C[i][2])}"/>' + (shade(154, 104, .86) if FLASH[i] > 1 else "") + person(150, 100, .86, "rest", C[i][2])) + (f'<rect class="p-dim" width="300" height="256" opacity="{(.3, .16, .06)[FLASH[i]]}"/>' if FLASH[i] < 3 else "")
    return picture(0, 0, 300, 256, f'<g transform="translate(300 0) scale(-1 1)">{wall(300, 256, None, .15, .2)}</g>' + swap([now(i) for i in range(6)], T))   # seen directly, so the window is on the other side
def preview():
    return '<div style="display:grid;grid-template-columns:repeat(3,300px);gap:24px">' + "".join(svg(fn(), 300, 256, LABELS[fn.__name__], "s") for fn in (side, front, back)) + "</div>", 256
