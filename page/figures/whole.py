from kit import *
LABEL = "Four sources of random values: drand, the NIST beacon, blockchains and notaries. They go into a pattern hash, which decides the pattern: colored dots, which a projector throws on the scene and the person in it. A camera films the scene. The hash of the frame goes back to the notaries, who sign it, and the signature goes into a later pattern hash. All of this runs at the same time."
TIPS = {"drand": "A network of independent organizations that together publish a random value every three seconds.",
 "NIST beacon": "The US standards agency NIST publishes a signed random value every minute.",
 "blockchains": "The hash of each new block in Bitcoin, Ethereum, Solana, Arbitrum and Base. Nobody knows it before the block is made.",
 "notaries": "Servers that publish a new random value every few milliseconds. They also sign the hash of every frame."}
N, T = 8, 10
H = ["adb1e"] + [hexof(f"whole {i}") for i in range(1, N)]
FH = [hexof(f"frame of {h}") for h in H]
SG = [hexof(f"signature on {h}") for h in FH]
NEW = {"drand": 3, "NIST beacon": 1, "blockchains": 2, "notaries": N}      # how many new values while the loop runs; drand's real pace is 3 s
back = lambda a, j: [a[(k - j) % N] for k in range(N)]                                # what was there j steps ago

def turn(items, shift=0): return swap(items, T, 0, shift)
def hashes(x, y, a, shift=0, kind="hash", small=False): return turn([value(x, y, h, kind, small=small) for h in a], shift)
def sources(x, y, row, bx, bw, lw, bus, small=False):
    """the four sources from y down, row apart, names at x, values at bx; they meet at bus, halfway down"""
    o = ""; q = 15 if small else 18; ys = [y + i * row for i in range(4)]
    for i, ((t, tip), b) in enumerate(zip(TIPS.items(), ys)):
        o += f'<g class="tip" tabindex="0" role="button" aria-label="{t}: {tip}"><title>{tip}</title><rect class="hit0" x="{x-4}" y="{f(b-row/2+1)}" width="{lw}" height="{row-2}" rx="{R}"/>{text(x, b + q * .35, t)}</g>'
        a = [noise(bx, b, f"bits of {t} {k}", bw, 14 if small else 16) for k in range(NEW[t])]; o += swap(a, T, 0, .4 * i) if len(a) > 1 else a[0]
    y5 = ys[3] + row * 1.32; g = vw("00000", True) / 2; e = bx + bw + 6; mid = (ys[1] + ys[2]) / 2
    o += arrow([(x + 30, ys[3] + q * .35 + 5), (x + 30, y5 - q * .35 - 7)]) + text(x, y5 + q * .35, "signature") + hashes(bx + bw - g, y5, back(SG, 1), 1.1, "signed", True)
    o += line([(e, ys[0]), (bus, ys[0]), (bus, y5), (e, y5)]) + "".join(line([(e, b), (bus, b)]) for b in ys[1:])
    return o + dot(bus, mid)
def wide():
    c, sx, sy, sw = 132, 556, 14, 404; bot = sy + sw * SH; lens = 518; e = 42                          # e: half a hash and a gap
    o = text(26, 42, "random values", "name") + sources(26, 78, 36, 150, 40, 110, 206)
    o += arrow([(206, c), (268 - e, c)]) + hashes(268, c, H) + text(263, c - 29, "pattern hash", "", "middle")
    o += arrow([(268 + e, c), (336, c)]) + turn([pattern(341, c - 34, 78, h, False) for h in H]) + text(380, c - 45, "colored dots", "", "middle")
    o += beam((lens, c), (sx, sy), (sx, bot)) + arrow([(424, c), (lens - 67, c)]) + projector(lens, c) + text(lens - 31, c - 30, "projector", "", "middle")
    o += view((lens, 286), (sx, sy), (sx, bot)) + camera(lens, 286) + text(lens - 32, 254, "camera", "", "middle")
    o += scene(sx, sy, sw, H, T=T)
    fw, fx, hx = 96, 372, 256; v = 286
    o += arrow([(lens - 67, v), (fx + fw / 2 + 10, v)]) + turn([frame(fx - fw / 2, v - fw * SH / 2, fw, h) for h in H])
    o += arrow([(fx - fw / 2 - 10, v), (hx + e, v)]) + hashes(hx, v, FH) + text(hx, v - 29, "frame hash", "", "middle")
    o += arrow([(hx, v + 22), (hx, 344), (6, 344), (6, 186), (22, 186)])
    return bot, o

def phone():
    c, sy = 92, 330; bot = sy + 340 * SH; hx = px = 268
    o = text(20, 27, "random values", "name") + sources(20, 53, 26, 116, 34, 92, 166, True)
    o += arrow([(166, c), (hx - 37, c)]) + hashes(hx, c, H, small=True) + text(hx, c - 23, "pattern hash", "", "middle")
    o += arrow([(hx, c + 20), (hx, 136)]) + turn([pattern(px - 40, 142, 80, h, False) for h in H]) + text(px - 48, 176, "colored", "", "end") + text(px - 48, 194, "dots", "", "end")
    o += beam((px, 296), (20, sy), (360, sy)) + arrow([(px, 217), (px, 231)]) + projector(px, 296, "d", .9) + text(px - 24, 272, "projector", "", "end") + scene(20, sy, 340, H, T=T, lit_from="right")
    fy = bot + 46; fx, gx = 206, 78; v = fy + 43.75
    o += view((310, bot + 24), (20, bot), (360, bot)) + camera(310, bot + 24, "l", .8, tilt=45) + text(333, bot + 93, "camera", "", "middle")
    o += arrow([(312, fy + 18), (fx + 61, fy + 18)]) + turn([scene(fx - 50, fy, 100, h, lit_from="right") + marks(fx - 50, fy, 100, 87.5) for h in H])
    o += arrow([(fx - 61, v), (gx + 37, v)]) + hashes(gx, v, FH, small=True) + text(gx, v - 23, "frame hash", "", "middle") + arrow([(gx - 37, v), (4, v), (4, 131), (16, 131)])
    return fy + 96, o
