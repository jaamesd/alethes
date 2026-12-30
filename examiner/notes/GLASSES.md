# The phone's codes in the glasses

While the phone faces the person, its screen is mirrored in their glasses, one-time codes included. `checks/glasses/check.py` finds
that reflection and asks whether it shows the issued codes at the moment they were on the screen.

    echo '{"dir": ..., "slots": ..., "segments": ...}' | .venv-vitals/bin/python -m checks.glasses.check

**How.** The codes are 4 to 5 camera pixels a module, blurred, slanted and cut off by the rim: no QR reader decodes them
(zxing read 0 in all recordings). But the examiner knows what to look for:

1. The reflection is located with the *average* of 1024 random codes, so the place favours none of them.
2. A look counts only if the three corner squares are there (`CORNERS`); an empty bright screen has none.
3. The issued code of that moment is held against the picture beside 1024 decoys with the same session and count and the
   rest drawn at random, all in eight masks.

Codes count only while the app says they were drawn (`qr_drawn_spans`; that can only take looks away), the last one for its usual time. When one square shows and
could be the upper or the lower code, both are tried and the odds pay for it. A lens outside the picture is no lens.

**The number** is a likelihood ratio whose mean over random codes is one, as in FACELIGHT.md: a film made without knowing
the codes scores S bits or more with a chance of at most 2^-S. A code gives at most 9 bits. From 10 bits it is reported;
below that nothing is said, because most people wear no glasses and a missing reflection is no fault.

| Recording | Looks | Codes read | Bits | The same looks, codes of another time |
|---|---|---|---|---|
| R1, codes of 33 ms | 52 | 20 of 27 (chance 0.03) | 184 | 3.4 |
| R2, codes of 0.8 s | 175 | 3 of 3 | 27 | no look falls on a code |
| R6 | 1 | 1 of 1 | 8.7, not reported | 0.4 |
| R4, R8 | 0 | the reflection is too small or blurred | | |
| R5 | | this mode shows no codes | | |

In R1 the codes fit best 55 ms after they were issued.

**What it does not prove.** Someone who sees the codes in time and renders them into a pair of glasses passes; only the
time limits that. `CORNERS` and `EVEN` were chosen among 20 settings on these same five clips, worth at most 4 bits. One
person, one pair of glasses. The app takes the codes off the screen about 2 s after it decides that there is no mirror;
leaving them on would give this check the whole recording.
