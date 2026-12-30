# kit.py, for language D
Start with `from kit import *`, `LABEL`, `wide()` and `phone()` returning `(height, body)`; single pictures: `LABELS` and functions returning a body for `svg(body, 300, 256, label, "s")`. `python3 ../build.py name` renders light and dark; `--t=3.2` a moment of the animation, `--state=0` the other state.

- **Hash**: `value(x, y, "adb1e")`, solid ink block, hex cut out. **Signature**: `value(x, y, "82d4c", "signed", time="12:00:07.31")`, the same block outlined, time below. `"hash bad"`, `"signed bad"` don't match (carmine), `was="4add"` what it said before, `"blank"` never arrived. `small=True` on the phone. Width `vw(hex, small)`, height `VH` or `VHS`.
- **Radio signal**: `wave(x, y, seed)`.
- **Private key**: `key(x, y, seed)`; another seed cuts other teeth. **Many hashes or signatures**: `stream(x, y, w, n, kind)`, a tile each without digits.
- **Random value** that isn't hashed, or a salt: `noise(x, y, seed)`, a patch of random cells, several side by side `runs(x, y, w, seeds)`; given bits `bits_of(x, y, rows, ref)`, differing ones carmine.
- **Pattern**: `pattern(x, y, w, hash)` QR code and dots, `code=False` only the dots: one of every two cells is lit, and larger patches (PATCH) take one of eight colors, as the projector does. `pattern_cells(hash)` gives color names or None, `cells(hash)` the id of a drawing of GRID units, one per cell. Use that grid (GRID) in every scene, so a scene shows the same cells as its pattern. `qr(x, y, s, hash)`.
- **Wires**: `arrow(pts)`, `line(pts)`, `broken(pts)` (cross in a gap, carmine), `stopped(pts)`, `hop(pts, y)` for a wire that crosses another at height y, `dot(x, y)` where wires branch or join, `over(pts)` where a wire crosses a picture’s outline. Second argument True: the one main path. Stop 6 before a block. cls `"print"` for wires, text and dots on a picture: those stay ink in the dark.
- **Light in a diagram**: `beam(lens, corner, corner)`; what a camera sees: `view(lens, corner, corner)`.
- **Time**: `timebar(x, y0, y1)`, `timebar_h(x0, x1, y)`, open brackets of 2.5.
- **Plates**: `frame(x, y, w, hash)` = `scene` between corner marks, height `SH` (.875) of the width. `hatched()` what isn't shown, `outline()` what belongs together, `clip(w, h)`.
- `text` classes: none, `soft`, `name`, `bad`, `mono`, `print`. `swap([...], T)` items in turn, `during()`, `yes`, `no`, `leader(pts, "print")`, `at`.
- Colors in style.css: `--a-ink --a-bg --a-soft --a-rule --a-bad` turn with the color scheme, `--a-print --a-pale --a-clear --a-sky --a-sun --a-leaf` belong to pictures and light and only dim. Color is the pattern's light or carmine for what doesn't match, nothing else.
- **Side of the light**: `scene(..., lit_from="left")` and `room(..., lit_from="left")`: the side the projector stands on; `"right"` throws the shadow to the left. The cells stop at the shadow. `camera(..., tilt=45)` raises its lens; facing left it is mirrored, never upside down.
- **Verdicts**: right is green (`"good"`, `yes(x, y)`), doubtful yellow (`"unsure"`), wrong red (`"bad"`, `no(x, y)`). Never color only one of them.
