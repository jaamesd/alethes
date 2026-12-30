#!/usr/bin/env python3
"""readme.py [name...]: draws the READMEs' diagrams with the page's kit and writes docs/img/NAME.svg (light) and docs/img/NAME-dark.svg.
Each file stands alone, because GitHub shows it through <img>: colors written in, only the rules and drawings it uses.
In all of them a block's digits are the start of its id; outlined it is signed, solid it is only a hash.
Arrows named after a link (prev, names) point at the older block, all others the way things travel."""
import os, re, sys
import xml.etree.ElementTree as ET
H = os.path.dirname(os.path.abspath(__file__)); ART = H; sys.path.insert(0, ART); sys.dont_write_bytecode = True
import kit
from kit import *
W = 880

# ---- files that stand alone -----------------------------------------------------------------------
PAGE = dict(light={"--bg": "#ffffff", "--ink": "#172637", "--soft": "#465766"}, dark={"--bg": "#0d1117", "--ink": "#f5f1e8", "--soft": "#c3ced4"})
def _rules(css): return [(s.strip(), d.strip()) for s, d in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]
def _sheet():
    """the page's rules, for both modes and for dark only"""
    css = re.sub(r"/\*.*?\*/", "", "".join(open(f"{ART}/{n}").read() for n in ("style.css", "styleX.css")), flags=re.S); dark = []
    def take(m): dark.append(m[1]); return ""
    css = re.sub(r"@media \(prefers-color-scheme:dark\)\{((?:[^{}]*\{[^{}]*\})*)\}", take, css); assert "@media" not in css
    return _rules(css), _rules("".join(dark))
def _vars(rules, sel): return {k.strip(): v.strip() for s, d in rules if s == sel for k, v in (p.split(":", 1) for p in d.split(";") if p.strip()) if k.strip().startswith("--")}
def _solve(s, v):
    while (m := re.search(r"var\((--[\w-]+)(?:,([^()]*))?\)", s)):
        if m[1] in ("--o", "--d"): s = s[:m.start()] + f"VAR({m[1]},{m[2]})" + s[m.end():]; continue
        if m[1] in ("--u", "--l", "--h"): s = s[:m.start()] + f"VAR({m[1]},none)" + s[m.end():]; continue      # set on the drawing itself
        assert m[1] in v or m[2], m[0]; s = s[:m.start()] + v.get(m[1], m[2]) + s[m.end():]
    return s
def _css(used, mode):
    both, dark = _sheet(); rules = both + (dark if mode == "dark" else []); v = PAGE[mode] | _vars(both, ".art") | (_vars(dark, ".art") if mode == "dark" else {})
    p = v | _vars(both, ".p-print"); o = []
    for sel, d in rules:
        d = ";".join(q for q in d.split(";") if q.strip() and not q.strip().startswith("--"))
        keep = [s.strip() for s in sel.split(",") if set(re.findall(r"\.([a-zA-Z][\w-]*)", s)) <= used and s.strip() != ".art"]
        if not d or not keep: continue
        a, b = _solve(d, v), _solve(d, p); o.append(",".join(keep) + "{" + a + "}")
        if a != b and "p-print" in used: o.append(",".join(s.replace(".art ", ".art .p-print ") if s.startswith(".art ") else ".p-print " + s for s in keep) + "{" + b + "}")
    return "".join(o).replace("VAR(", "var("), v
def _still(e):
    """takes out what only moves or only answers a pointer"""
    for c in list(e):
        t = c.tag
        if t in ("animate", "animateTransform", "animateMotion", "title") or c.get("visibility") == "hidden" or c.get("class") == "hit0": e.remove(c); continue
        c.attrib.pop("visibility", None)
        for a in ("tabindex", "role", "aria-label"): c.attrib.pop(a, None)
        if c.get("class") == "tip": c.attrib.pop("class")
        _still(c)
def write(name, w, h, body, title, cls="s"):
    root = ET.fromstring(f"<g>{body}</g>"); _still(root); have = {}
    for e in ET.fromstring(f"<g>{''.join(kit._defs.values())}</g>").iter():
        if e.get("id"): have[e.get("id")] = e
    top = {e.get("id"): e for e in ET.fromstring(f"<g>{''.join(kit._defs.values())}</g>")}; out = lambda e: ET.tostring(e, encoding="unicode").strip()
    home = {q.get("id"): i for i, e in top.items() for q in e.iter() if q.get("id")}
    body = "".join(out(c) for c in root); both, _ = _sheet(); need, seen, css = [], "", ""
    while True:                                             # drawings use other drawings, and so do rules
        used = {"art", cls} | {c for m in re.findall(r'class="([^"]*)"', body + seen) for c in m.split()}
        css = _css(used, "light")[0]; ids = {home[i] for i in re.findall(r"(?:href=\"#|url\(#)([\w.-]+)", body + seen + css) if i in home}
        if ids == set(need): break
        need = [i for i in top if i in ids]; seen = "".join(out(top[i]) for i in need)
    os.makedirs(H + "/svg", exist_ok=True)
    for mode in ("light", "dark"):
        css, v = _css(used, mode); inline = lambda s: _solve(s, v).replace("VAR(", "var(")
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" class="art {cls}" width="{W}" height="{f(round(h * W / w, 1))}" viewBox="0 0 {f(w)} {f(h)}" role="img" aria-labelledby="t"><title id="t">{title}</title><style>{css}</style>' + (f"<defs>{inline(seen)}</defs>" if seen else "") + inline(body) + "</svg>\n"
        ET.fromstring(svg); missing = set(re.findall(r"(?:href=\"#|url\(#)([\w.-]+)", svg)) - set(re.findall(r'id="([^"]+)"', svg)); assert not missing, missing
        open(f"{H}/../../docs/img/{name}{'-dark' if mode == 'dark' else ''}.svg", "w").write(svg)
    return len(svg)

# ---- the notary -----------------------------------------------------------------------------------
# one hash followed through all four drawings: 56f5 is sent, salted into 5e1b, and lies under the root b6e4 of tick 42
T41, T42, T43, SENT, REC = "9c41", "d27a", "18ef", "56f5", "5e1b"
LEAVES = ("c05d", REC, "77a2"); ROOT = "b6e4"; CLOCK = "12:00:07.31"
def signed(x, y, h, small=False): return value(x, y, h, "signed", small=small)
def hashed(x, y, h, small=False): return value(x, y, h, small=small)
V = vw("0000") / 2                                                          # half a block with four digits, and a small one
S = vw("0000", True) / 2
def flow(starts, x, y):
    """smooth curves from the starts that run together into one arrow to x, y"""
    m = x - 24; return "".join(f'<g class="a-line"><path d="M{f(a)} {f(b)}C{f((a+m)/2+6)} {f(b)} {f((a+m)/2-6)} {f(y)} {f(m)} {f(y)}"/></g>' for a, b in starts) + arrow([(m - 1, y), (x, y)])

def notary_overview():
    top, y = 62, 176; nx, nw = 262, 262; cx, cw = 606, W - 607; o = ""
    # the one message
    o += text(0, 40, "recorder", "name") + outline(1, top, 176, 150, "")
    for q, n, g in ((top + 32, "hash", hashed(162 - S, top + 32, SENT, True)), (top + 76, "previous", hashed(162 - S, top + 76, "40db", True)), (top + 120, "number", text(162, top + 126, "18", "mono", "end"))): o += text(15, q + 6, n) + g
    # what the notary makes of it
    hx = nx + nw - 16 - V; o += text(nx, 40, "notary", "name") + outline(nx, top, nw, 230, "") + line([(178, top + 32), (nx + 18, top + 32)])
    o += text(nx + 16, y - 22, "time") + text(nx + 16, y + 34, "salt") + noise(nx + 56, y + 28, "salt of the receipt", 40)
    o += flow([(nx + 17, top + 32), (nx + 58, y - 28), (nx + 104, y + 28)], hx - V - 6, y) + hashed(hx, y, REC)
    # the ticks
    bh = 60; ys = (y - bh / 2 - 84, y - bh / 2, y - bh / 2 + 84); o += text(cx, 40, "public chain of ticks", "name")
    for k, (q, n, leaves) in enumerate(zip(ys, (41, 42, 43), (("1d6b", "90fe"), LEAVES, ("e3a8",)))):
        o += outline(cx, q, cw, bh, "") + text(cx + 14, q + bh / 2 + 6, f"tick {n}", "name") + "".join(hashed(cx + cw - 14 - S - (len(leaves) - 1 - i) * 60, q + bh / 2, h, True) for i, h in enumerate(leaves))
        if k: o += arrow([(cx + 40, q - 1), (cx + 40, ys[k-1] + bh + 7)])
    o += arrow([(hx + V + 1, y), (cx - 6, y)], True)
    # and what goes back
    r = 262; o += arrow([(hx, y + 21), (hx, r), (2 * V + 7, r)]) + signed(V, r, REC) + text(178, r - 10, "receipt", "", "end") + text(0, r + 44, "signed, with time and salt")
    return 312, o, "The recorder sends one kind of message: a hash, the previous hash and a number, signed. The notary hashes it together with the time and a salt. Only that salted hash goes into the next tick of its public chain. The recorder gets it back as a signed receipt with the time and the salt."

def notary_tick():
    xs = (150, 262, 374); ya, yb = 82, 206; cx, cw = 500, 254; vx = cx + cw - 14; a, c = V, W - V - 1; root = 284; top = 74; o = ""
    # arriving hashes, salted one by one
    o += text(0, ya + 6, "hashes") + text(0, ya + 27, "arrive") + text(0, yb + 6, "salted")
    for x, s, h in zip(xs, ("2b9e", SENT, "f417"), LEAVES):
        o += hashed(x, ya, s) + noise(x + 14, ya + 48, "salt of " + h, 40) + arrow([(x, ya + 21), (x, yb - 25)]) + hashed(x, yb, h)
    o += text(xs[0] - 12, ya + 61, "salt", "", "end")
    o += "".join(line([(x, yb + 21), (x, root)]) + dot(x, root) for x in xs[1:]) + arrow([(xs[0], yb + 21), (xs[0], root), (cx - 6, root)], False) + text(xs[0] + 12, root + 27, "hashed together")
    # what the tick holds
    o += outline(cx, 14, cw, 304, "") + text(cx + 14, 44, "tick 42", "name")
    for q, n, g in ((82, "tick 41", hashed(vx - S, 82, T41, True)), (132, "drand, NIST, …", runs(vx - 53, 132, 53, ["bits of drand 0", "bits of NIST beacon 0"])),
                    (182, "other notaries’ ticks", hashed(vx - S, 182, "e784", True)), (232, "random value", noise(vx - 53, 232, "entropy of tick 42", 53)), (root, "salted hashes", hashed(vx - S, root, ROOT, True))):
        o += text(cx + 14, q + 6, n) + g
    o += text(c, 44, "tick 43", "name", "middle") + signed(c, 82, T43) + arrow([(c - V - 1, 82), (cx + cw + 7, 82)])
    return 324, o, "What tick 42 holds: the hash of tick 41, public random values from drand, NIST and others, other notaries’ newest ticks, a random value of its own, and one hash over all salted hashes. Three hashes arrived since tick 41, and each was salted first. Tick 43 holds the hash of tick 42."

def notary_window():
    ya, yr, yb = 90, 228, 366; A, B = (150, 716), (182, 786); sx, hx = 286, 640; end = W; o = ""
    def lane(y, a, off):
        p, q = "", [(118, a[0] - V - 8), (a[0] + V + 8, a[1] - V - 8), (a[1] + V + 8, end)]
        for u, v in q:
            p += "" if v - u < 8 else arrow([(u, y), (v, y)], cls="soft") if v == end else line([(u, y), (v, y)], cls="soft")
            p += "".join(line([(x, y - 6), (x, y + 6)], cls="soft") for x in range(off - 32, end - 8, 32) if u + 4 < x < v - 4)
        return p
    o += text(0, ya + 6, "notary A", "name") + text(0, yr + 6, "recorder", "name") + text(0, yb + 6, "notary B", "name") + lane(ya, A, A[0]) + lane(yb, B, B[0])
    for y, X, t, r, s in ((ya, A, T41, REC, -1), (yb, B, "f35a", "3f19", 1)):
        ly = y - 27 if s < 0 else y + 38; o += signed(X[0], y, t) + signed(X[1], y, r) + text(X[0], ly, "tick", "", "middle") + text(X[1], ly, "receipt", "", "middle")
        b = y + s * 70; o += timebar_h(X[0], X[1], b, 14, -s) + text((X[0] + X[1]) / 2, b + (24 if s < 0 else -12), f"window {'A' if s < 0 else 'B'}", "name", "middle")
    o += arrow([(A[0], ya + 23), (A[0], yr - 8), (sx - V - 6, yr - 8)]) + arrow([(B[0], yb - 23), (B[0], yr + 8), (sx - V - 6, yr + 8)]) + hashed(sx, yr, "3b90")
    px, pw = 344, 84; o += arrow([(sx + V + 1, yr), (px - 5, yr)]) + pattern(px, yr - pw * SH / 2, pw, "3b90", False) + text(px + pw / 2, yr - 47, "pattern", "", "middle")
    fx, fw = 466, 84; o += arrow([(px + pw + 4, yr), (fx - 9, yr)]) + frame(fx, yr - fw * SH / 2, fw, "3b90") + text(fx + fw / 2, yr - 47, "filmed", "", "middle")
    o += arrow([(fx + fw + 8, yr), (hx - V - 6, yr)]) + hashed(hx, yr, SENT) + text(hx, yr - 29, "hash", "", "middle")
    r = hx + V; o += arrow([(r + 1, yr - 8), (A[1], yr - 8), (A[1], ya + 23)]) + arrow([(r + 1, yr + 8), (B[1], yr + 8), (B[1], yb - 23)])
    return yb + 80, o, "Time runs to the right. The newest ticks of notary A and notary B are hashed into a pattern, the pattern is shown and filmed, and the hash of the film goes to both notaries. Each answers with a receipt. The window of each notary runs from its tick to its receipt, on its own clock."

def notary_check():
    y0, y1, y2 = 74, 158, 242; cw = 214; ex = cw - 14; o = outline(1, 14, cw, 274, "") + text(15, 42, "in the recording", "name")
    for q, n, g in ((y0, "hash", hashed(ex - S, y0, SENT, True)), (y0 + 42, "time", text(ex, y0 + 48, CLOCK, "mono", "end")), (y0 + 84, "salt", noise(ex - 48, y0 + 84, "salt of the receipt", 48)),
                    (y0 + 126, "neighbors", hashed(ex - S, y0 + 126, LEAVES[0], True)), (y0 + 168, "", hashed(ex - S, y0 + 168, LEAVES[2], True))): o += text(15, q + 6, n) + g
    # hashed again, step by step, up to the root
    a, b, c = 340, 476, 612; q = y0 + 42; j = 262
    o += flow([(cw + 8, y0), (cw + 8, q), (cw + 8, y0 + 84)], a - V - 6, q) + hashed(a, q, REC) + text(a, q - 31, "salted", "", "middle")
    o += arrow([(a + V + 1, q), (b - V - 6, q)]) + hashed(b, q, "4f2e") + arrow([(b + V + 1, q), (c - V - 6, q)]) + hashed(c, q, ROOT)
    o += arrow([(cw + 8, y0 + 126), (b, y0 + 126), (b, q + 25)]) + arrow([(cw + 8, y0 + 168), (c, y0 + 168), (c, q + 25)])
    # and the notary's own word
    kx = 734; o += outline(kx, q - 58, W - 1 - kx, 82, "") + text(kx + 14, q - 32, "tick 42", "name") + text(kx + 14, q + 6, "signed", "soft") + hashed(W - 15 - S, q, ROOT, True)
    o += line([(c + V + 6, q), (676, q)]) + yes(693, q) + line([(710, q), (kx - 6, q)]) + text(693, q - 18, "same", "good", "middle")
    return 294, o, "A recording holds the hash, the time and the salt, and the neighboring hashes in the tick. Hashed again step by step they give the salted hash, then a root, which has to be the one in the notary’s signed tick 42. Nobody has to be asked."

# ---- the other READMEs ----------------------------------------------------------------------------
def parts():
    code = "adb1e"; ax, aw = 0, 176; bus = 210; o = text(bus, 20, "while filming: hashes, not the video", "name") + text(bus, 252, "afterwards, if you want: the video", "name")
    o += outline(ax + 1, 36, aw, 352, "") + picture(ax + 57, 58, 64, 104, phone_stand(10, 10, 44, "sky", code)) + text(ax + 89, 190, "apps/phone", "mono", "middle")
    o += projector(ax + 122, 262) + camera(ax + 122, 316) + text(ax + 89, 362, "apps/projector", "mono", "middle")
    o += line([(bus, 222), (880, 222)], cls="dim"); nx, ex = 560, 560
    # while filming
    o += outline(nx, 36, 319, 158, "") + text(nx + 16, 64, "notary", "mono") + "".join(outline(x, 84, 136, 86, "") + text(x + 68, 133, t, "name", "middle") for x, t in ((nx + 16, "notary A"), (nx + 167, "notary B")))
    o += line([(aw + 1, 84), (bus + 36, 84)]) + stream(bus + 42, 74, 220, 12) + arrow([(bus + 268, 84), (nx - 6, 84)]) + text(bus + 152, 62, "hashes", "", "middle")
    o += line([(nx - 1, 146), (bus + 268, 146)]) + stream(bus + 42, 136, 220, 12, "signed") + arrow([(bus + 36, 146), (aw + 7, 146)]) + text(bus + 152, 178, "signatures", "", "middle")
    # afterwards
    y = 328; o += line([(aw + 1, y), (bus + 34, y)]) + "".join(frame(x, y - 35, 80, hexof(f"whole {i}")) for i, x in enumerate((bus + 46, bus + 140), 1)) + arrow([(bus + 232, y), (ex - 6, y)])
    o += outline(ex, 290, 130, 76, "") + text(ex + 65, y + 6, "examiner", "mono", "middle") + over([(ex + 65, 232), (ex + 65, 212)]) + arrow([(ex + 65, 289), (ex + 65, 200)]) + text(ex + 77, 252, "checks with the notaries")
    o += arrow([(ex + 131, y), (ex + 183, y)]); bx, bw = ex + 189, 130; o += outline(bx, 276, bw, 104, "") + line([(bx, 292), (bx + bw, 292)]) + scene(bx + 25, 300, 80, hexof("whole 1")) + text(bx + bw / 2, 402, "in a browser", "", "middle")
    return 410, o, "While filming, the apps, apps/phone and apps/projector, send hashes, not the video, to two notaries and get signatures back. Afterwards, if you want, the video goes to the examiner, which checks it with the notaries and shows it in a browser."

def examiner_flow():
    y = 190; top, h = 92, 196; o = text(0, 64, "recording", "name") + outline(1, top, 156, h, "") + text(15, top + 28, "manifest.json", "mono") + text(15, top + 62, "parts/", "mono") + frame(33, top + 84, 92, "adb1e")
    sx, sw = 192, 416; o += arrow([(158, y), (sx - 6, y)]) + outline(sx, 56, sw, 268, "") + text(sx + 14, 304, "server.py", "mono")
    a, b, cw = sx + 14, sx + 224, 178
    o += outline(a, top, cw, 170, "") + text(a + 14, top + 28, "alethes verify", "mono") + "".join(text(a + 14, top + 62 + 26 * i, t) for i, t in enumerate(("signatures", "links", "times")))
    o += arrow([(a + cw, y), (b - 6, y)]) + outline(b, top, cw, 170, "") + text(b + 14, top + 28, "the picture") + "".join(text(b + 14, top + 62 + 24 * i, t) for i, t in enumerate(("pattern", "light", "motion", "shape", "sensor noise")))
    rx, rw = 662, 217; o += outline(rx, 56, rw, 208, "") + text(rx + 14, 84, "report: one verdict", "name"); vs = (118, 156, 194, 232); bus = 640
    o += line([(b + cw, 175), (bus, 175)]) + dot(bus, 175) + line([(bus, vs[0]), (bus, vs[3])])
    for q, t in zip(vs, ("rejected", "suspect", "live", "not enough evidence")): o += arrow([(bus, q), (rx + 36, q)]) + text(rx + 44, q + 6, t)
    o += arrow([(a + cw / 2, top - 1), (a + cw / 2, 26), (rx + 190, 26), (rx + 190, vs[0]), (rx + 118, vs[0])], True, "bad") + text(a + cw / 2 + 12, 18, "any of these fails", "bad")
    o += arrow([(rx + rw / 2, 265), (rx + rw / 2, 298)]) + text(rx + rw / 2, 320, "viewer.py", "mono", "middle")
    return 332, o, "A recording, manifest.json and parts/, goes to server.py. First alethes verify checks signatures, links and times, then the picture is checked for pattern, light, motion, shape and sensor noise. The report gives one verdict: rejected, suspect, live or not enough evidence. If signatures, links or times fail, it is always rejected. viewer.py shows the report."

def _seen_from(lens, x0, x1, wall, blockers, n):
    """where the projector's n columns of light end: for every border between two columns, the first thing its ray meets"""
    out = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n; dx, dy = x - lens[0], wall - lens[1]; best = (1, None)
        for k, p in enumerate(blockers):
            for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]):
                ex, ey = bx - ax, by - ay; d = dx * ey - dy * ex
                if abs(d) < 1e-9: continue
                t = ((ax - lens[0]) * ey - (ay - lens[1]) * ex) / d; u = ((ax - lens[0]) * dy - (ay - lens[1]) * dx) / d
                if 0 < t < best[0] and 0 <= u <= 1: best = (t, k)
        out.append((lens[0] + dx * best[0], lens[1] + dy * best[0], best[1]))
    return out
def projector_setup():
    lens, L, Rr = (440, 420), (300, 424), (580, 424); wall = 30; x0, x1 = 182, 698; n = GRID[0] * 2
    ball = [(390 + 23 * math.cos(q * math.pi / 18), 138 + 23 * math.sin(q * math.pi / 18)) for q in range(36)]; turn = lambda p: [(552 + u * .92 - v * .39, 142 + u * .39 + v * .92) for u, v in p]; seat = turn([(-33, -30), (33, -30), (33, 34), (-33, 34)]); back = turn([(-35, -46), (35, -46), (35, -34), (-35, -34)])
    table = (296, 104, 160, 84); front = table[1] + table[3]; fan = 20 * n; fine = _seen_from(lens, x0, x1, wall, [ball, seat, back], fan)
    o = f'<path class="a-beam" d="M{f(lens[0])} {f(lens[1])}' + "".join(f"L{f(x)} {f(y)}" for i, (x, y, _) in enumerate(fine) if i in (0, fan) or not (fine[i-1][2] == fine[i][2] == fine[i+1][2] == None)) + 'z"/>'
    o += line([(x0, wall), lens, (x1, wall)], cls="thin") + view(L, (182, wall), (752, wall)) + view(Rr, (128, wall), (698, wall))
    o += line([(100, wall - 6), (780, wall - 6)], True) + outline(*table, "") + "".join(f'<g class="a-line"><path d="M{"L".join(f"{f(x)} {f(y)}" for x, y in p)}z"/></g>' for p in (ball, seat, back))
    # its cells, one column of light each, drawn on whatever the column meets first; the low front of the table gets the rows further down
    top, low = pattern_cells("adb1e")[4] + pattern_cells("adb1e")[5], pattern_cells("adb1e")[15] + pattern_cells("adb1e")[16]; c = ""
    def cell(p, q, color):
        if not color: return ""
        d = math.hypot(q[0] - p[0], q[1] - p[1]); nx, ny = (p[1] - q[1]) / d, (q[0] - p[0]) / d; ny, nx = (ny, nx) if ny > 0 else (-ny, -nx)
        return f'<path class="a-{color}" stroke-width="9" d="M{f(p[0]+nx*5.5)} {f(p[1]+ny*5.5)}L{f(q[0]+nx*5.5)} {f(q[1]+ny*5.5)}"/>'
    def faces(p, q):                                        # not where the light only grazes
        (a, b), (u, v) = (q[0] - p[0], q[1] - p[1]), (p[0] - lens[0], p[1] - lens[1]); d = math.hypot(a, b); return d > .8 and abs(a * v - b * u) / d / math.hypot(u, v) > .45
    for i in range(n):
        seg = fine[20 * i:20 * i + 21]; runs_ = [[seg[0]]]
        for p in seg[1:]: runs_[-1].append(p) if p[2] == runs_[-1][-1][2] else runs_.append([p])
        c += "".join(cell(r[0], r[-1], top[i]) for r in runs_ if faces(r[0], r[-1]))
        t = (front - lens[1]) / (wall - lens[1]); p, q = (lens[0] + (x0 + (x1 - x0) * j / n - lens[0]) * t for j in (i, i + 1)); p, q = max(p, table[0]), min(q, table[0] + table[2])
        if q - p > .8: c += cell((p, front), (q, front), low[i])
    o += f'<g class="a-cells">{c}</g>'
    o += projector(*lens, "u") + camera(*L, "u", tilt=-26) + camera(*Rr, "u", tilt=26)
    o += text(238, 470, "left camera", "", "end") + text(642, 470, "right camera") + text(468, 470, "projector")
    m = 524; o += line([(276, 474), (276, m + 18), (398, m + 18)]) + line([(604, 474), (604, m + 18), (482, m + 18)]) + line([(440, 483), (440, m)]) + outline(398, m, 84, 36, "") + text(440, m + 24, "Mac", "name", "middle")
    dx = 800; o += arrow([(dx, 300), (dx, front)]) + arrow([(dx, 330), (dx, 420)]) + text(dx, 321, "1 to 2 m", "", "middle")
    return m + 38, o, "Seen from above: a projector with a camera on its left and one on its right, all aimed at a table with an object on it and a chair, 1 to 2 m away. The projector’s light falls as colored dots on the sides that face it, and both cameras see them. All three are connected to a Mac."

# ---- two of the page's figures ----------------------------------------------------------------------
def how_it_works():
    import whole
    h, o = whole.wide(); return h, o, whole.LABEL
def phone_setup():
    import phone
    k = (W - 40) / 900; fs = (phone.side, phone.front, phone.back)
    o = "".join(at(i * (300 * k + 20), 0, fn(), k) for i, fn in enumerate(fs)); return 256 * k + 30, o + "".join(text(i * (300 * k + 20), 256 * k + 24, t) for i, t in enumerate(("from the side", "what the front camera films", "what the back camera films"))), " ".join(phone.LABELS[fn.__name__] for fn in fs)

ALL = "notary-overview notary-tick notary-window notary-check parts examiner-flow projector-setup how-it-works phone-setup".split()
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        kit._defs.clear(); h, body, title = globals()[n.replace("-", "_")](); wide = n == "how-it-works"
        print(n, f"{write(n, kit.W if wide else W, h, body, title, 'w' if wide else 's') / 1000:.0f} KB")
