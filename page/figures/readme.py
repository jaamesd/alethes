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
# Three drawings with one example: tick 32 is time zero, the hash 56f5 gets its receipt at 48 ms, and tick 42 holds it.
# Drawn without the kit, since they show relations and not the page's objects. The accent always follows the example.
TONES = dict(light=dict(paper="#ffffff", ink="#172637", soft="#465766", accent="#006b68", tint="#e1f3f1", rule="#82929e"),
             dark=dict(paper="#0d1117", ink="#f5f1e8", soft="#c3ced4", accent="#65e1ce", tint="#133c3c", rule="#71828e"))
NUMBER, HASH, SALT, RECEIPT, ROOT = "18", "56f5", "a9e2", "5e1b", "b6e4"
NEIGHBORS = ("c05d", "77a2"); PATTERN_TICK, TICK_MS, RECEIPT_MS = 32, 5, 48
HELD = PATTERN_TICK + -(-RECEIPT_MS // TICK_MS)                             # the first tick after the receipt
def t(x, y, s, size=16, tone="ink", bold=False, anchor="start"):
    return f'<text x="{f(x)}" y="{f(y)}" font-size="{size}" fill="{{{tone}}}"' + (' font-weight="700"' if bold else "") + (f' text-anchor="{anchor}"' if anchor != "start" else "") + f">{s}</text>"
def lines(x, y, rows, anchor="start", tone="ink"): return "".join(t(x, y + 22 * i, r, tone=tone, anchor=anchor) for i, r in enumerate(rows))
def stroke(d, tone="soft", w=2, fill="none"): return f'<path d="{d}" fill="{fill}" stroke="{{{tone}}}" stroke-width="{w}" stroke-linejoin="round"/>'
def b(s, tone="accent"): return f'<tspan font-weight="700" fill="{{{tone}}}">{s}</tspan>'
def plain(name, h, body, title, desc):
    for mode, tones in TONES.items():
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" aria-labelledby="t d" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif"><title id="t">{title}</title><desc id="d">{desc}</desc><rect width="{W}" height="{h}" fill="{{paper}}"/>{body}</svg>\n'
        svg = re.sub(r"\{(\w+)\}", lambda m: tones[m[1]], svg); ET.fromstring(svg)
        open(f"{H}/../../docs/img/{name}{'-dark' if mode == 'dark' else ''}.svg", "w").write(svg)
    return len(svg)

def grid(x, y, c):
    """the pattern of the example, with cells of c"""
    rows = ("##..#.", ".#.###", "#.##..", ".##..#", "#..##."); o = f'<rect x="{f(x)}" y="{f(y)}" width="{f(6 * c)}" height="{f(5 * c)}" fill="{{tint}}"/>'
    return o + f'<path fill="{{accent}}" d="' + "".join(f"M{f(x + i * c)} {f(y + j * c)}h{f(c)}v{f(c)}h-{f(c)}z" for j, r in enumerate(rows) for i, q in enumerate(r) if q == "#") + '"/>'
def notary_window():
    x0, per, base = 80, 15, 252; X = lambda ms: x0 + per * ms; x1 = X(RECEIPT_MS); mid = (x0 + x1) / 2; top = 82
    o = t(24, 34, "When could this have been filmed?", 23, bold=True) + t(856, 33, f"one notary\u2019s clock, a tick every {TICK_MS} ms", tone="soft", anchor="end")
    o += stroke(f"M{x0} {base}V{top}H{mid - 66}M{mid + 66} {top}H{x1}V{base}", "accent") + t(mid, top + 10, f"{RECEIPT_MS} ms", 30, "accent", True, "middle")
    o += t(x0 + 20, 128, f"After tick {PATTERN_TICK}", 18, bold=True) + lines(x0 + 20, 156, ("Its random value, which", "nobody knew before, goes", "into the pattern."))
    o += t(x1 - 20, 128, "Before the receipt", 18, bold=True, anchor="end") + lines(x1 - 20, 156, (f"Hash {b(HASH)}, made from", "the film, had reached", "the notary by then."), "end")
    # the same pattern, shown and then filmed on a cup
    px, py, c = 338, 134, 10; o += grid(px, py, c) + stroke(f"M{px + 76} 159h28m-8-7 8 7-8 7")
    fx = 456; o += stroke(f"M{fx} 106h124v104H{fx}z") + stroke(f"M{fx} 186H{fx + 124}", "soft", 1.5) + stroke(f"M{fx + 88} 134h9a15 15 0 0 1 0 32h-9", "ink")
    o += stroke(f"M{fx + 18} 120h70v62q0 12-12 12h-46q-12 0-12-12z", "ink", 2, "{paper}") + grid(fx + 23, 128, 10)
    o += t(px + 30, 232, "shown", 15, "soft", anchor="middle") + t(fx + 62, 232, "filmed", 15, "soft", anchor="middle")
    # the ruler, to scale
    o += stroke(f"M24 {base}H856" + "".join(f"M{X(ms)} {base}v{12 if ms % 10 == 0 else 7}" for ms in range(0, 52, TICK_MS)), "soft", 1.5) + stroke(f"M{x0} {base + 12}V{base}H{x1}v12", "accent", 3)
    o += "".join(t(X(ms), base + 32, str(ms), 15, "soft", anchor="middle") for ms in (10, 20, 30, 40)) + t(x0, base + 32, "0 ms", 15, "accent", True, "middle") + t(x1, base + 32, f"{RECEIPT_MS} ms", 15, "accent", True, "middle")
    o += t(mid, base + 68, f"Whoever wants to fake it has only these {RECEIPT_MS} ms to put this pattern into a film.", anchor="middle")
    return base + 88, o, "When could this have been filmed?", f"The random value in tick {PATTERN_TICK}, at zero, goes into the pattern, so the film is later. Hash {HASH}, made from the film, reached the notary at {RECEIPT_MS} ms, so the film is earlier. In between, the same pattern is shown and filmed on a cup."

def message(y, fields, back=False):
    """a message is an arrow, and what is written in it is all it carries"""
    x0, x1, h, tip = 230, 638, 54, 25; o = stroke(f"M{x0 + tip} {y}H{x1}v{h}H{x0 + tip}L{x0} {y + h / 2}z" if back else f"M{x0} {y}H{x1 - tip}L{x1} {y + h / 2}L{x1 - tip} {y + h}H{x0}z", "accent", 2, "{tint}")
    a, z = (x0 + tip, x1) if back else (x0, x1 - tip); w = (z - a) / len(fields)
    return o + "".join((stroke(f"M{f(a + w * i)} {y + 11}v{h - 22}", "accent", 1.5) if i else "") + t(a + w * (i + .5), y + h / 2 + 6, q, 17, anchor="middle") for i, q in enumerate(fields))
def notary_message():
    o = t(24, 35, "Recorder", 23, bold=True) + t(664, 35, "Notary", 23, bold=True)
    y1, y2 = 62, 168; o += t(434, y1 - 12, "signed by the recorder", 15, "soft", anchor="middle") + message(y1, (f"number {b(NUMBER, 'ink')}", f"hash {b(HASH)}"))
    o += t(24, y1 + 10, "The film stays here.", bold=True) + lines(24, y1 + 32, (f"{b(HASH)} is made from it", "and the hash before.")) + lines(664, y1 + 22, ("takes one hash for each", "number in a recording"))
    o += t(434, y2 - 12, "receipt, signed by the notary", 15, "soft", anchor="middle") + message(y2, (f"for {b(HASH)}", f"at {b(f'{RECEIPT_MS} ms', 'ink')}", f"salt {b(SALT, 'ink')}", f"tick {b(HELD - 1, 'ink')}"), True)
    o += lines(24, y2 + 22, ("keeps the receipt", "with the film")) + lines(664, y2 + 22, ("adds a random salt and", "the newest tick, at once"))
    r = 276; m = 446; o += stroke(f"M255 {y2 + 64}v8H638v-8", "accent") + stroke(f"M{m} {y2 + 72}V{r + 22}m-7-8 7 8 7-8", "accent") + t(m + 14, r - 14, "hash of the receipt", 15, "soft")
    o += stroke(f"M24 {r}H{m - 14}M{m + 14} {r}H856", "rule", 1.5) + t(24, r + 34, "Public", 23, bold=True)
    o += t(m - 130, r + 48, NEIGHBORS[0], 20, "soft", anchor="middle") + t(m, r + 48, RECEIPT, 20, "accent", True, "middle") + t(m + 130, r + 48, NEIGHBORS[1], 20, "soft", anchor="middle")
    o += lines(24, r + 60, ("hashes of receipts,", "and the ticks")) + lines(664, r + 30, (f"Without the salt, nobody", f"can tell that {b(RECEIPT)}", f"stands for {b(HASH)}."))
    return r + 90, o, "What crosses the network", f"The recorder signs and sends a number and a hash, {HASH}, and keeps the film. The notary signs a receipt with the hash, the time, a random salt and the newest tick, 41. Of all this, only the hash of that receipt, {RECEIPT}, becomes public, beside the ticks."

def notary_check():
    lw = 382; ys = (150, 200, 256); foot = 270; o = ""
    def tree(x, own):
        a, m, c, j, r = x + 71, x + 191, x + 311, x + 131, x + 209
        o = stroke(f"M{a} {ys[0]}L{j} {ys[1]}M{c} {ys[0]}V{ys[1]}L{r} {ys[2]}") + stroke(f"M{m} {ys[0]}L{j} {ys[1]}L{r} {ys[2]}V{foot}", "accent", 3)
        o += "".join(f'<circle cx="{p}" cy="{q}" r="5" fill="{{accent}}"/>' for p, q in ((m, ys[0]), (j, ys[1]), (r, ys[2]))) + t(m, 134, RECEIPT, 20, "accent", True, "middle")
        for p, n in ((a, NEIGHBORS[0]), (c, NEIGHBORS[1])):
            o += (f'<circle cx="{p}" cy="{ys[0]}" r="5" fill="{{soft}}"/>' + t(p, 134, n, 20, "soft", anchor="middle")) if own else (f'<rect x="{p - 6}" y="{ys[0] - 6}" width="12" height="12" fill="{{soft}}"/>' + t(p, 134, n, 20, "soft", anchor="middle"))
        return o + f'<rect x="{x}" y="{foot}" width="{lw}" height="56" fill="{{tint}}"/>'
    L, R = 24, 474; o += t(L, 34, f"A signed tick every {TICK_MS} ms", 22, bold=True) + t(R, 34, "Anyone can check it offline", 22, bold=True)
    o += lines(L, 64, ("While somebody records, the notary hashes the", "receipts since the last tick down to one hash.")) + lines(R, 64, (f"The film, with the hash before, has to give {b(HASH)},", "and its receipt has to lead to the same last hash."))
    o += tree(L, True) + tree(R, False)
    o += t(L + 18, foot + 34, f"Tick {HELD}, signed", 18, bold=True) + t(L + lw - 18, foot + 36, ROOT, 24, "accent", True, "end") + t(440, foot + 38, "=", 30, "accent", True, "middle") + t(R + 18, foot + 36, ROOT, 24, "accent", True) + t(R + lw - 18, foot + 34, "worked out again", 18, bold=True, anchor="end")
    o += lines(L, foot + 84, (f"The tick also holds the hash of tick {HELD - 1}, other", "notaries\u2019 ticks, public random values and its own.")) + lines(R, foot + 84, ("Receipt, tick and the two gray hashes are in the", "file. The notary\u2019s public key proves its signatures."))
    return foot + 122, o, "How a receipt is checked", f"Left, the notary hashes the receipts since the last tick two at a time down to one hash, {ROOT}, and signs it in tick {HELD}. Right, the same is worked out again from the recording alone and has to give the same hash."
NOTARY = ("notary_window", "notary_message", "notary_check")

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

ALL = "notary-window notary-message notary-check parts examiner-flow projector-setup how-it-works phone-setup".split()
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        fn = n.replace("-", "_")
        if fn in NOTARY: print(n, f"{plain(n, *globals()[fn]()) / 1000:.0f} KB"); continue
        kit._defs.clear(); h, body, title = globals()[fn](); wide = n == "how-it-works"
        print(n, f"{write(n, kit.W if wide else W, h, body, title, 'w' if wide else 's') / 1000:.0f} KB")
