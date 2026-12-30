import hashlib, math, random
from kit import *
LABELS = dict(g1="GPS, Galileo and BeiDou satellites each broadcast their own encrypted signal. A camera and a reference receiver on the ground both receive all three.",
 g2="The three signals are hashed, and the hash decides the pattern that lights a person in a room.",
 g3="The signals saved with the video match the ones a reference receiver recorded. Signals guessed by an attacker don't match.")
NATION = dict(GPS="US", Galileo="EU", BeiDou="China"); rnd = random.Random(4)
SENT = [[1] + [rnd.randint(0, 1) for _ in range(14)] + [1] for _ in NATION]; GUESS = [[1] + [rnd.randint(0, 1) for _ in range(14)] + [1] for _ in range(3)]
KEY = hashlib.sha256(b"sky").hexdigest()[:4]
def own(i, b, pic=False): return f'<g class="s-{i}{" s-p" if pic else ""}">{b}</g>'    # everything that belongs to one system, in its color
def signals(x, y, rows, c=11, h=13, gap=4, pic=False):
    """one row of cells for each system"""
    return "".join(own(i, bits_of(x, y + i * (h + gap), [r], c=c, h=h), pic) for i, r in enumerate(rows))
def g1():
    o = ink(("i", "M0 186H300V189H0Z")); X = (52, 150, 248)
    for i, (x, (n, c), b) in enumerate(zip(X, NATION.items(), SENT)):
        s = ""
        for u, v in ((104, 138), (212, 138)):                                            # every signal reaches both
            g = math.hypot(u - x, v - 101); s += line([(x + (u - x) / g * 3, 104), (u - (u - x) / g * 7, v - (v - 101) / g * 7)])
        o += own(i, s + satellite(x, 20) + text(x, 56, n, "name", "middle") + bits_of(x - 40, 84, [b], c=5), True) + text(x, 74, f"({c})", "", "middle")
    for x, t in ((88, "camera"), (212, "reference receiver")): o += signals(x - 40, 200, SENT, c=5, h=8, gap=3, pic=True) + text(x, 248, t, "", "middle")
    return picture(0, 0, 300, 256, o + camera(60, 168, "l", .9) + antenna(104, 151, 13) + mast(212, 187))
def g2():
    o = own(0, line([(104, 6), (126, 6), (126, 20)])) + own(2, line([(104, 36), (126, 36), (126, 22)])) + own(1, line([(104, 21), (126, 21)])) + arrow([(126, 21), (161, 21)]) + dot(126, 21)
    return signals(0, 1, SENT, c=6, h=10, gap=5) + o + value(198, 21, KEY) + arrow([(198, 42), (198, 60)]) + f'<g clip-path="url(#{clip(300, 192)})" transform="translate(0 64)">{scene(0, -10, 300, KEY)}</g>'
def g3():
    o = ""
    for y, t, b in ((0, "from a reference receiver", SENT), (90, "saved with the video", SENT), (180, "guessed by an attacker", GUESS)): o += text(0, y + 14, t) + signals(0, y + 25, b)
    return o + yes(204, 138) + text(222, 144, "match", "good") + no(204, 228) + text(222, 234, "no match", "bad")
def preview(): return '<div style="display:grid;grid-template-columns:repeat(3,300px);gap:24px">' + "".join(svg(fn(), 300, 256, LABELS[fn.__name__], "s") for fn in (g1, g2, g3)) + "</div>", 256
