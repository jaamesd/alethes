from kit import *
LABELS = dict(a1="Your hash and other people's hashes go to notary A. Its next value covers all of them, and goes into the next value of notary B, which refused to serve you.",
 a2="A piece of a file, sent as if it were a hash, and a salt are hashed together. Only that hash is published.")
def flow(starts, x, y):
    """smooth curves from the starts that run together into one arrow to x, y"""
    m = x - 26; return "".join(f'<g class="a-line"><path d="M{f(a)} {f(b)}C{f((a+m)/2+6)} {f(b)} {f((a+m)/2-6)} {f(y)} {f(m)} {f(y)}"/></g>' for a, b in starts) + arrow([(m - 1, y), (x, y)])
def a1():
    """three hashes, one of them yours, into a value of one notary, and that into a value of the other"""
    o = text(0, 81, "yours", "name")
    for y, h in ((19, "5fab"), (75, "fc65"), (131, "8958")): o += value(92, y, h)
    o += flow([(133, 19), (133, 75), (133, 131)], 206, 75)
    return o + value(243, 75, "2d37") + text(243, 45, "notary A", "", "middle") + arrow([(284, 75), (344, 75)]) + value(381, 75, "b1c9") + text(381, 45, "notary B", "", "middle")
def a2():
    o = text(92, 45, "piece of a file", "", "end") + '<g class="a-line"><path d="M104 8H160V72H104Z' + "".join(f"M112 {20+10*i}H{q}" for i, q in enumerate((152, 144, 152, 148, 132))) + '"/></g>'
    o += text(92, 125, "salt", "", "end") + noise(108, 119, "salt", 48, 18) + flow([(168, 40), (164, 119)], 238, 79)
    return o + value(275, 79, "e736") + arrow([(316, 79), (346, 79)]) + text(354, 85, "public")
def preview(): return '<div style="display:grid;grid-template-columns:repeat(2,420px);gap:50px">' + "".join(svg(fn(), 420, 150, LABELS[fn.__name__], "s") for fn in (a1, a2)) + "</div>", 180
