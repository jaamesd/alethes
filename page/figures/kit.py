"""Everything the figures share. No figure draws its own version of any of this. See KIT.md."""
import hashlib, math, os

W, P = 960, 360                                             # units across: wide, phone
INK, STOCK = "#172637", "#f7f3ea"                           # the print's two: ink and paper. In pictures only; diagrams use the variables in style.css
CY, YE, GR, CLEAR = "#1fc4ff", "#ffc61a", "#52be92", "#fffdf5"   # light, and nothing else. green is cyan and yellow together
TINTS = "sky leaf mint lavender lime sand pink sun".split()       # the eight colors of the projected light, as in the protocol; sun is its amber
GRID, PATCH = (32, 28), 4                                   # cells across and down in every projected pattern: pattern() and scene() must show the same ones
R = 3                                                       # the one corner radius
_defs = {}

def f(v): return f"{v:.2f}".rstrip("0").rstrip(".") if v % 1 else str(int(v))
def _def(key, make):
    if key not in _defs: _defs[key] = ""; _defs[key] = make()
    return key
def _stream(seed, n):
    out, i = b"", 0
    while len(out) < n: out += hashlib.sha256(f"{seed}/{i}".encode()).digest(); i += 1
    return out[:n]
def hexof(seed, n=5):
    """n hex digits made from any seed text, for values that need no fixed digits"""
    return hashlib.sha256(seed.encode()).hexdigest()[:n]

# ---- the pattern and its code --------------------------------------------------------------------
def pattern_cells(code, cols=GRID[0], rows=GRID[1]):
    """rows of cells, a color name or None: of any two cells side by side one is lit and one is dark, and every patch of PATCH x PATCH cells has a color. A hash decides both"""
    s = _stream(code + "#", cols * rows); tint = tints(code, cols, rows)
    return [[tint[y // PATCH][x // PATCH] if (s[y * cols + x // 2] & 1) == x % 2 else None for x in range(cols)] for y in range(rows)]
def tints(code, cols=GRID[0], rows=GRID[1]):
    """the colors stay while the dots change: in a94fc~60a62 they are still those of 60a62"""
    code = code.split("~")[-1]
    m, n = -(-cols // PATCH), -(-rows // PATCH); s = _stream(code + "%", m * n); return [[TINTS[s[y * m + x] % 8] for x in range(m)] for y in range(n)]
def _cells(rows, c):                                        # rows of cells as horizontal strokes; short in the file
    d, py, px = "", 0, 0
    for y, row in enumerate(rows):
        x = 0
        while x < len(row):
            if row[x]:
                n = x
                while n < len(row) and row[n]: n += 1
                X, Y = x * c, (y + .5) * c
                d += (f"M{f(X)} {f(Y)}" if not d else f"m{f(X-px)} {f(Y-py)}") + f"h{f((n-x)*c)}"; px, py = n * c, Y; x = n
            else: x += 1
    return d
def _qr(t):                                                 # QR version 1-L, alphanumeric, mask 0
    A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"; t = t.upper(); b = "0010" + f"{len(t):09b}"
    for i in range(0, len(t), 2): b += f"{A.index(t[i])*45+A.index(t[i+1]):011b}" if i + 1 < len(t) else f"{A.index(t[i]):06b}"
    b += "0000"; b += "0" * (-len(b) % 8); D = [int(b[i:i+8], 2) for i in range(0, len(b), 8)]
    while len(D) < 19: D.append((236, 17)[(len(D) - len(b) // 8) % 2])
    ex, lg, v = [0] * 512, [0] * 256, 1
    for i in range(255): ex[i] = ex[i+255] = v; lg[v] = i; v = v * 2 ^ (285 if v > 127 else 0)
    g = [1]
    for i in range(7): g = [(g[j] if j < len(g) else 0) ^ (ex[lg[g[j-1]] + i] if j and g[j-1] else 0) for j in range(len(g) + 1)]
    r = D + [0] * 7
    for i in range(19):
        if r[i]:
            for j in range(8): r[i+j] ^= ex[lg[r[i]] + lg[g[j]]] if j else 0
            r[i] = 0
    s = "".join(f"{c:08b}" for c in D + r[19:]); M = [[None] * 21 for _ in range(21)]
    for oy, ox in ((0, 0), (0, 14), (14, 0)):
        for y in range(-1, 8):
            for x in range(-1, 8):
                if 0 <= oy + y < 21 and 0 <= ox + x < 21: M[oy+y][ox+x] = int(0 <= x < 7 and 0 <= y < 7 and (x in (0, 6) or y in (0, 6) or (2 <= x <= 4 and 2 <= y <= 4)))
    for i in range(8, 13): M[6][i] = M[i][6] = 1 - i % 2
    M[13][8] = 1; F = "111011111000100"                     # level L, mask 0
    for i, c in enumerate(F):
        c = int(c); a = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)][i]; M[a[0]][a[1]] = c
        a = (20 - i, 8) if i < 7 else (8, 13 + i - 7); M[a[0]][a[1]] = c
    k, up, x = 0, True, 20
    while x > 0:
        if x == 6: x -= 1
        for y in (range(20, -1, -1) if up else range(21)):
            for q in (x, x - 1):
                if M[y][q] is None: M[y][q] = int(s[k]) ^ ((y + q) % 2 == 0); k += 1
        up = not up; x -= 2
    return M
def screen(code):
    """the color a screen shows behind its QR code; like the other colors it stays while the code changes"""
    c = [t for t in TINTS if t != "sand"]; return c[_stream(code.split("~")[-1] + "@", 1)[0] % len(c)]
def qr(x, y, s, key, card=True):
    """a real QR code of the text key (letters, digits), s units wide with its margin, top left at x, y, straight on the screen's color; card=False: on what is behind it"""
    c = screen(key) if card else ""; key = key.split("~")[0]; i = "k-q-" + key + (f"-{c}" if c else "")
    def make(): return f'<g id="{i}">' + (f'<rect width="25" height="25" fill="var(--a-{c})"/>' if c else "") + f'<path shape-rendering="crispEdges" transform="translate(2 2)" d="{_cells(_qr(key), 1)}" stroke="#101e2a" fill="none"/></g>'
    _def(i, make); return f'<use href="#{i}" transform="translate({f(x)} {f(y)}) scale({round(s / 25, 4)})"/>'
def cells(key):
    """id of the light itself, a drawing of GRID units, one to a cell; for a scene put it over the print, multiplied. --d: how dark the dark cells are"""
    def make():
        o = "".join(f'<path class="a-{c}" stroke-width="{PATCH}" d="{_cells([[v == c for v in r] for r in tints(key)], PATCH)}"/>' for c in TINTS)
        o += f'<path class="a-off" d="{_cells([[not v for v in r] for r in pattern_cells(key)], 1)}"/>'
        return f'<g id="k-p-{key}" class="a-cells">{o}</g>'
    return _def(f"k-p-{key}", make)
def pattern(x, y, w, key, code=True):
    """what a hash decides, w wide and pattern_h(w) high: the QR code and, beside it, the colored cells; code=False: only the cells, w*.875 high"""
    if not code: return f'<use href="#{cells(key)}" transform="translate({f(x)} {f(y)}) scale({round(w / GRID[0], 4)})" style="--d:.9"/>'
    h = pattern_h(w); q = h * .94
    return qr(x, y + (h - q) / 2, q, key) + pattern(x + w - h / .875, y, h / .875, key, False)
def pattern_h(w): return round(w * .45, 1)

# ---- page level ----------------------------------------------------------------------------------
def svg(body, w, h, label, cls):
    """one figure element; cls is "w" (wide), "n" (phone) or "s" (small picture)"""
    role = "group" if 'class="tip"' in body else "img"
    return f'<svg class="art {cls}" viewBox="0 0 {f(w)} {f(h)}" role="{role}" aria-label="{label}">{body}</svg>'
def defs():
    """the shared drawings, once per page and after all figures are made"""
    return '<svg class="art defs" width="0" height="0" aria-hidden="true"><defs>' + "".join(_defs.values()) + "</defs></svg>"
def at(x, y, body, k=1):
    """moves (and scales) a drawing"""
    return f'<g transform="translate({f(x)} {f(y)}){f" scale({round(k, 4)})" if k != 1 else ""}">{body}</g>'
def text(x, y, s, cls="", a="start"):
    """a label. cls: "" normal, "soft" secondary, "name" semibold, "bad" carmine, "mono" hex and times, "print" on a picture (stays ink in the dark). a: start, middle, end"""
    c = " ".join("a-" + k for k in cls.split())
    return f'<text x="{f(x)}" y="{f(y)}"{f" class={chr(34)}{c}{chr(34)}" if c else ""}{f" text-anchor={chr(34)}{a}{chr(34)}" if a != "start" else ""}>{s}</text>'
def swap(items, T=10, first=0, shift=0):
    """shows the items in turn, each for T/len seconds; without animation items[first] stays. shift delays it by seconds"""
    n = len(items); o = ""
    for k, c in enumerate(items):
        a = ((k + shift * n / T) / n) % 1; z = (a + 1 / n) % 1
        pts = sorted({0: "visible" if a > z and z > 1e-6 or a < 1e-6 else "hidden", round(a, 4): "visible", round(z, 4): "hidden"}.items()) if a > 1e-6 else [(0, "visible"), (round(z, 4), "hidden")]
        if z < 1e-6: pts = [(0, "hidden"), (round(a, 4), "visible")]
        o += f'<g visibility="{"visible" if k == first else "hidden"}"><animate attributeName="visibility" dur="{T}s" repeatCount="indefinite" calcMode="discrete" keyTimes="{";".join(f(t) if t in (0, 1) else f"{t:.4f}" for t, _ in pts)}" values="{";".join(v for _, v in pts)}"/>{c}</g>'
    return o

def during(body, t0, t1, T, still=False):
    """shows body from second t0 to t1 of a loop of T seconds; still=True: also shown without animation"""
    a, z = round(t0 / T, 4), round(t1 / T, 4); pts = ([(0, "hidden")] if a > 0 else []) + [(a, "visible")] + ([(z, "hidden")] if z < 1 else [])
    return f'<g visibility="{"visible" if still else "hidden"}"><animate attributeName="visibility" dur="{T}s" repeatCount="indefinite" calcMode="discrete" keyTimes="{";".join(f(t) if t in (0, 1) else f"{t:.4f}" for t, _ in pts)}" values="{";".join(v for _, v in pts)}"/>{body}</g>'

# ---- data ----------------------------------------------------------------------------------------
def noise(x, y, seed, w=40, h=16):
    """a random value, not hashed: a patch of random cells, left end at x, centred on y. The same seed gives the same patch"""
    n = max(3, round(h / 3.6)); q = h / n; m = max(3, round(w / q)); c = w / m; s = _stream("noise " + seed, m * n)
    d = "".join(f"M{f(a*c)} {f(r*q-h/2)}h{f(k*c)}v{f(q)}h{f(-k*c)}z" for r in range(n) for _, a, k in ((0, i, k) for i, _, k in _spans([v & 1 for v in s[r*m:(r+1)*m]], c)))
    return f'<g class="a-noise" shape-rendering="crispEdges" transform="translate({f(x)} {f(y)})"><path class="a-zero" d="M0 {f(-h/2)}h{f(w)}v{f(h)}h{f(-w)}z"/><path class="a-bar" d="{d}"/></g>'
def wave(x, y, seed, w=54, h=14):
    """a radio signal: a wave of random swings, left end at x, centred on y. The same seed gives the same wave"""
    s = _stream("wave " + seed, 60); d = [(3, 4.5, 6)[v % 3] for v in s[:30]]; n = next(i for i in range(1, 31) if sum(d[:i]) >= w); k = w / sum(d[:n]); p, o = 0, f"M{f(x)} {f(y)}"
    for i in range(n):
        q = d[i] * k; a = h * (.45, .8, 1)[s[30 + i] % 3] / 2 * (1 if i % 2 else -1) * 4 / 3; o += f"C{f(x+p+q*.36)} {f(y+a)} {f(x+p+q*.64)} {f(y+a)} {f(x+p+q)} {f(y)}"; p += q
    return f'<g class="a-line"><path d="{o}"/></g>'
def key(x, y, seed, cls=""):
    """a private key, 46 wide, left end at x, centred on y; the seed cuts its teeth"""
    s = _stream("key " + seed, 4); teeth = "".join(f"M{25 + 7*i} 0v{(4, 7, 10)[v % 3]}" for i, v in enumerate(s[:3]))
    return f'<g class="a-line{" a-" + cls if cls else ""}" transform="translate({f(x)} {f(y-2)})" style="stroke-width:3"><circle cx="8" cy="0" r="6.5"/><path d="M14.500 0H46{teeth}"/></g>'
def runs(x, y, w, seeds, h=14, gap=6):
    """the random values of all sources side by side, w wide, left end at x, centred on y"""
    n = len(seeds); b = (w - gap * (n - 1)) / n
    return "".join(noise(x + i * (b + gap), y, q, b, h) for i, q in enumerate(seeds))
VH, VHS = 34, 28                                            # height of a value; on the phone (small=True)
def vw(h, small=False):
    """width of a value, given its hex"""
    return 9 * len(h) + 17 if small else 11 * len(h) + 17
def value(x, y, h, kind="hash", was=None, small=False, time=None):
    """a value centred on x, y. "hash": solid ink block, the hex cut out of it. "signed": the same block outlined, hex in ink; time="12:00:07.31" goes below it.
    add " bad" for one that doesn't match (carmine); was="4add" what it said before. "blank": never arrived."""
    k = kind.split()[0]; w, t = vw(h, small), VHS if small else VH; c = f"a-v a-{k}" + (" a-wrong" if "bad" in kind else "") + (" a-small" if small else ""); i = .8 if k != "hash" else 0
    o = f'<g class="{c}"><rect class="a-block" x="{f(x-w/2+i)}" y="{f(y-t/2+i)}" width="{f(w-2*i)}" height="{f(t-2*i)}" rx="{R}"/>'
    if k == "blank": return o + "</g>"
    o += f'<text class="a-hex" x="{f(x)}" y="{f(y + (5.5 if small else 6.5))}" text-anchor="middle">{h}</text></g>'
    if time: o += text(x, y + t / 2 + (17 if small else 21), time, "mono soft", "middle")
    if was: o += text(x, y + t / 2 + (17 if small else 21), f'was <tspan class="a-mono">{was}</tspan>', "was", "middle")
    return o
def stream(x, y, w, n, kind="hash", h=20, wrong=None):
    """n hashes ("hash") or signatures ("signed") in a row, a tile each without digits, w wide, top left at x, y. wrong=i: from the i-th on they don't match"""
    c = w / n; g = 2 if c > 9 else 1.4; i = .7 if kind == "signed" else 0; r = min(R, (c - g) / 4)
    tile = lambda k: f'<rect class="a-block" x="{f(x+k*c+g/2+i)}" y="{f(y+i)}" width="{f(c-g-2*i)}" height="{f(h-2*i)}" rx="{f(r)}"/>'; m = n if wrong is None else wrong
    return f'<g class="a-v a-{kind}">{"".join(map(tile, range(m)))}</g>' + (f'<g class="a-v a-{kind} a-wrong">{"".join(map(tile, range(m, n)))}</g>' if m < n else "")
def value_pick(x, y, h, more=True):
    """a hash of which only the first digit is used: that digit stands on its own block, the rest is outlined off to the right"""
    n = len(h); w = 26 + 11 * (n - 1) + 14; l = x - w / 2
    o = f'<g class="a-v a-hash"><rect class="a-block" x="{f(l)}" y="{f(y-VH/2)}" width="24" height="{VH}" rx="{R}"/><text class="a-hex" x="{f(l+12)}" y="{f(y+6.5)}" text-anchor="middle">{h[0]}</text></g>'
    return o + text(l + 30, y + 6.5, h[1:] + ("…" if more else ""), "mono soft")
def bits_of(x, y, rows, ref=None, c=6, h=12, gap=4):
    """given bits (lists of 0 and 1) as rows of bars, c wide each, top left at x, y; bars that differ from ref are carmine. height: len(rows)*(h+gap)-gap"""
    o = ""
    for r, row in enumerate(rows):
        bad = [a != b for a, b in zip(row, ref[r])] if ref else [0] * len(row); t = y + r * (h + gap)
        d = lambda v: "".join(f"M{f(m[1])} 0h{f(m[2]*c)}v{h}h{f(-m[2]*c)}z" for m in _spans(v, c))
        o += at(x, t, f'<path class="a-bar" d="{d([a and not b for a, b in zip(row, bad)])}"/>' + (f'<path class="a-bar a-bad" d="{d([a and b for a, b in zip(row, bad)])}"/><path class="a-bar a-bad" d="{"".join(f"M{f(i*c)} {h/2-1}h{c}v2h-{c}z" for i, (a, b) in enumerate(zip(row, bad)) if b and not a)}"/>' if ref else ""))
    return o
def _spans(v, c):
    o, i = [], 0
    while i < len(v):
        if v[i]:
            n = i
            while n < len(v) and v[n]: n += 1
            o.append((i, i * c, n - i)); i = n
        else: i += 1
    return o

# ---- lines and time ------------------------------------------------------------------------------
def _route(pts):
    d = f"M{f(pts[0][0])} {f(pts[0][1])}"
    for i in range(1, len(pts) - 1):
        (a, b), (x, y), (u, v) = pts[i-1], pts[i], pts[i+1]; q, s = math.hypot(x - a, y - b), math.hypot(u - x, v - y); r = min(R, q / 2, s / 2)
        d += f"L{f(x-(x-a)/q*r)} {f(y-(y-b)/q*r)}Q{f(x)} {f(y)} {f(x+(u-x)/s*r)} {f(y+(v-y)/s*r)}"
    return d + f"L{f(pts[-1][0])} {f(pts[-1][1])}"
def _head(x, y, ux, uy, l=8, w=4): return f'<path class="a-head" d="M{f(x)} {f(y)}L{f(x-ux*l-uy*w)} {f(y-uy*l+ux*w)}L{f(x-ux*l+uy*w)} {f(y-uy*l-ux*w)}z"/>'
def _way(pts): (a, b), (x, y) = pts[-2], pts[-1]; q = math.hypot(x - a, y - b); return x, y, (x - a) / q, (y - b) / q, q
def _cls(heavy, cls): return "a-line" + (" a-heavy" if heavy else "") + "".join(f" a-{c}" for c in cls.split())
def arrow(pts, heavy=False, cls=""):
    """a wire through the points, a filled head at the last one; stop 6 before what it points at. heavy: the figure's one main path. cls: "bad" carmine, "soft", "print" on a picture"""
    x, y, ux, uy, _ = _way(pts); l, w = (11, 5.5) if heavy else (8, 4)
    return f'<g class="{_cls(heavy, cls)}"><path d="{_route(pts[:-1] + [(x - ux * (l - 2), y - uy * (l - 2))])}"/>{_head(x, y, ux, uy, l, w)}</g>'
def line(pts, heavy=False, cls=""):
    """the same wire without a head. cls also "dim" (thin rule) and "dash" (what a camera sees)"""
    return f'<g class="{_cls(heavy, cls)}"><path d="{_route(pts)}"/></g>'
def dot(x, y, cls=""):
    """where a wire branches"""
    return f'<circle class="a-dot{f" a-{cls}" if cls else ""}" cx="{f(x)}" cy="{f(y)}" r="3"/>'
def cross(x, y, s=6, cls="bad"):
    """a carmine cross, 2*s across"""
    return f'<g class="{_cls(False, cls)} a-x"><path d="M{f(x-s)} {f(y-s)}L{f(x+s)} {f(y+s)}M{f(x+s)} {f(y-s)}L{f(x-s)} {f(y+s)}"/></g>'
def broken(pts, where=.5):
    """a link that no longer holds: carmine, a cross in a gap of its last stretch"""
    x, y, ux, uy, q = _way(pts); m = q * (1 - where); cx, cy = x - ux * m, y - uy * m; g = 13
    return (f'<g class="{_cls(False, "bad")} a-x"><path d="{_route(pts[:-1] + [(cx - ux * g, cy - uy * g)])}M{f(cx+ux*g)} {f(cy+uy*g)}L{f(x-ux*6)} {f(y-uy*6)}"/>{_head(x, y, ux, uy)}</g>') + cross(cx, cy)
def stopped(pts, heavy=False, bar=7):
    """a way that ends: a crossbar at the last point, in ink, because nothing contradicts anything"""
    x, y, ux, uy, _ = _way(pts)
    return line(pts, heavy) + f'<g class="{_cls(heavy, "")}"><path d="M{f(x-uy*bar)} {f(y+ux*bar)}L{f(x+uy*bar)} {f(y-ux*bar)}"/></g>'
def hop(pts, y, r=7):
    """a wire whose last stretch runs up or down and hops over a wire at height y with a half circle; end it on a dot() to join another wire"""
    (x, z), up = pts[-1], pts[-1][1] < y; k = r if up else -r
    return f'<g class="a-line"><path d="{_route(pts[:-1] + [(x, y + k)])}A{r} {r} 0 0 {int(up)} {f(x)} {f(y - k)}V{f(z)}"/></g>'
def over(pts):
    """opens the wires already drawn where another one crosses them; draw it just before that one"""
    return f'<path class="a-gap" d="{_route(pts)}"/>'
def timebar(x, y0, y1, tick=16, side=-1):
    """a span of time, an open bracket from y0 to y1 at x; its arms point left (side=-1) or right"""
    return line([(x + side * tick, y0), (x, y0), (x, y1), (x + side * tick, y1)], True)
def timebar_h(x0, x1, y, tick=12, side=-1):
    """the same bracket lying down; side -1: its arms point up"""
    return line([(x0, y + side * tick), (x0, y), (x1, y), (x1, y + side * tick)], True)

# ---- plates and marks ----------------------------------------------------------------------------
def clip(w, h, r=R):
    """id of a clip path for a w x h rectangle with the page's corners"""
    i = f"k-c{f(w)}-{f(h)}-{f(r)}".replace(".", "_"); return _def(i, lambda: f'<clipPath id="{i}"><rect width="{f(w)}" height="{f(h)}" rx="{f(r)}"/></clipPath>')
def outline(x, y, w, h, cls="dim"):
    """a thin rule around what belongs together"""
    return f'<rect class="{_cls(False, cls)}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{R}"/>'
def hatched(x, y, w, h):
    """a plate that shows nothing of what is in it: hatching"""
    _def("k-hat", lambda: '<pattern id="k-hat" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(32)"><path class="a-hat" d="M2.500 -1V6"/></pattern>')
    return f'<rect class="a-hidden" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{R}" fill="url(#k-hat)"/>'
def marks(x, y, w, h, r=5, l=12):
    """corner marks around an exposure, r outside of it"""
    d = ""
    for cx, i in ((x - r, 1), (x + w + r, -1)):
        for cy, j in ((y - r, 1), (y + h + r, -1)): d += f"M{f(cx+i*l)} {f(cy)}H{f(cx+3*i)}q{-3*i} 0 {-3*i} {3*j}v{(l-3)*j}"
    return f'<g class="a-line"><path d="{d}"/></g>'
SH = .875                                                   # height of a scene for its width
def frame(x, y, w, key):
    """a filmed frame: the scene between corner marks (they stand 5 outside, on small ones 4)"""
    return scene(x, y, w, key) + (marks(x, y, w, w * SH) if w > 90 else marks(x, y, w, w * SH, 4, 8))
def yes(x, y, cls="good"):
    """a green tick, 14 across, centred on x, y: only where the text needs a verdict"""
    return f'<g class="{_cls(True, cls)}"><path d="M{f(x-7)} {f(y)}L{f(x-2)} {f(y+5.5)}L{f(x+7)} {f(y-6)}"/></g>'
def no(x, y, s=6):
    """a plain carmine cross"""
    return cross(x, y, s)
def beam(lens, a, b):
    """a projector's light in the air, from the lens to the corners a and b: one flat tint of the light between two thin rays. For a diagram, not inside a picture"""
    p = lambda q: f"{f(q[0])} {f(q[1])}"
    return f'<path class="a-beam" d="M{p(lens)}L{p(a)}L{p(b)}z"/>' + line([a, lens, b], cls="thin")
def view(lens, a, b):
    """what a camera sees: two dashed lines from the lens to the corners a and b"""
    return line([a, lens, b], cls="dash")
def leader(pts, cls=""):
    """a thin rule from a label to the spot it is about, ending in a dot; cls="print" on a picture"""
    return line(pts, cls=("thin " + cls).strip()) + dot(*pts[-1], cls)

# ---- until people.py is there: empty plates of the same size ---------------------------------------
def scene(x, y, w, code): return outline(x, y, w, w * SH, "")
def _box(x, y, way, k, l): return at(x, y, f'<g transform="rotate({dict(r=0, d=90, l=180, u=270)[way]})"><rect class="a-dot" x="{-l}" y="-18" width="{l}" height="36" rx="{R}"/></g>', k)
def projector(x, y, way="r", k=1): return _box(x, y, way, k, 80)
def camera(x, y, way="r", k=1): return _box(x, y, way, k, 70)
if os.path.exists(os.path.dirname(os.path.abspath(__file__)) + "/people.py"): from people import *
