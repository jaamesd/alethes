from kit import *
LABELS = dict(one="One key in the camera. A fake made on Friday, an ordinary picture without a pattern, is signed with the camera's stolen key, which dates it Monday. It passes as Monday's.",
 three="Three notaries. A fake made on Friday is sent to notary C, which was paid and signs it with Monday's date. Notaries A and B never signed it on Monday, so two of the three signatures are missing.")
Y = 90
FW = 100; FH = FW * SH
def plain(x, y, w):
    """an ordinary picture of the same person: daylight, no pattern, no screen"""
    from people import _thing, _use, _person, _ROOM
    return at(x, y, f'<g clip-path="url(#{clip(w, w * SH)})">' + _use(_thing("room", _ROOM, True), 0, 0, w / 320) + _use(_thing("person", _person(), True), 80 * w / 320, 18 * w / 320, .78 * w / 320) + "</g>") + marks(x, y, w, w * SH)
def fake(code): return (frame(5, Y - FH / 2, FW, code) if code else plain(5, Y - FH / 2, FW)) + text(55, Y + 73, "fake made", "", "middle") + text(55, Y + 94, "on Friday", "", "middle")
def one():
    o = fake(None) + arrow([(116, Y), (189, Y)]) + value(226, Y, "b31e", "signed") + key(203, 31, "stolen") + text(226, 13, "stolen key", "", "middle") + arrow([(226, 45), (226, Y - 23)])
    return o + text(226, Y + 41, "Monday", "bad", "middle") + arrow([(263, Y), (318, Y)]) + text(326, Y - 5, "passes as") + text(326, Y + 17, "Monday’s")
def three():
    o = fake("f21da") + arrow([(116, Y + 62), (158, Y + 62)])
    for i, (n, h, d) in enumerate((("A", None, "not signed"), ("B", None, "not signed"), ("C", "91d4", "Monday"))):
        y = Y + (i - 1) * 62; w = vw("0000")
        o += value(195, y, h, "signed") if h else f'<rect class="a-line a-dash" x="{f(195-w/2)}" y="{f(y-VH/2)}" width="{f(w)}" height="{VH}" rx="{R}"/>'
        o += text(241, y - 4, f"notary {n}") + text(241, y + 17, d, "bad" if h else "soft")
    return o + text(241, Y + 100, "paid to lie", "soft")
def preview(): return "".join(f'<div style="width:560px">{svg(fn(), 420, 190, LABELS[fn.__name__], "s")}</div>' for fn in (one, three)) + f'<div style="width:330px;margin-left:-50px">{svg(three(), 420, 190, "", "s")}</div>', 270
