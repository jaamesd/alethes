# Examiner

Checks a recording's signatures with the verifier in [notary](../notary/README.md), looks at the picture itself, and shows
both in a browser. Everything runs on your own machine. It runs on Linux
(x86-64) and on Apple silicon Macs; rebuilding a scene in 3D needs a Mac.

<picture><source media="(prefers-color-scheme: dark)" srcset="../docs/img/examiner-flow-dark.svg"><img src="../docs/img/examiner-flow.svg" alt="A recording goes to server.py. Its signatures, links and times are checked first, then its picture, and both lead to one verdict, which the viewer shows." width="880"></picture>

```bash
./setup.sh                          # one environment for everything; needs uv
ALETHES_NOTARIES=http://127.0.0.1:8777,http://127.0.0.1:8778 .venv/bin/uvicorn server:app --port 8788
.venv/bin/python viewer.py          # http://localhost:8791/viewer
```

The viewer answers only on the machine it runs on, because recordings show faces.

The full 3D scene also needs trainers and models that aren't included ([SCENE3D.md](notes/SCENE3D.md)). Without them
the result has no 3D view.

The page's Matches and Turn views each need one public model beside the code ([MATCHES.md](notes/MATCHES.md), [TURNED.md](notes/TURNED.md)). Without it
the view isn't there; nothing else changes.

| Folder | |
|---|---|
| `checks/` | one folder for each check of a phone's recording; how to add one is [below](#adding-a-check) |
| `shared/` | what the checks, the server and the viewer all use |
| `scene/` | rebuilds the filmed scene in 3D |
| `projector/` | what a projector's light proves, for the projector setup. `stage.py` in it makes a recording's 3D scene for a page with much more care than the examiner does; it needs a few spots pointed out by hand |
| `viewer/` | the page that shows a recording and its results |
| `tests/` | tests of more than one part; a check's own are in its folder. All run with `./test.sh` |
| `tools/` | benchmarks, simulated recordings and attacks, and uploads by hand |
| `notes/` | how each check works and how well, and what was tried and dropped |

## Taking a recording in

`server.py` takes a bundle (per-file PUTs, or one plain tar at
`PUT /v1/bundle/{sid}/bundle.tar`), verifies its structure with the reference
verifier, and examines the picture with `shared/picture.py`.
`shared/fast.py` first brings the manifest into the simpler shape the content checks take.

## Adding a check

A check is a folder in `checks/` and its name in `ORDER` in `checks/__init__.py`. The server needs no change. The folder holds:

- `about.py`, which the server reads, so it imports nothing heavy:

  ```python
  """What it asks, in one line."""
  ENV = ".venv-vitals"          # the environment it runs in; this one if left out


  def jobs(rec):                # {its place in the report: its job}; {} where the recording has nothing for it
      return {"mine": {"film": rec.front}} if rec.front else {}


  def signals(report, lines):   # adds what it found to the lines of the result; see Signals
      lines += (report.get("mine") or {}).get("signals") or []
  ```

  `rec` has `front`, `back` and `films` (paths), `slots` and `segments` (what the signatures prove, and when), `emitters`,
  `actions`, `stretches` (when the camera looked at the face, and when at the mirror), `info` (signed notes of the phone, such as sound) and `span`.
- `check.py`, a program that reads the job as JSON on stdin, with the recording's folder as `dir`, and writes its result as JSON to stdout.
  What it prints to stderr goes to `work/<place in the report>.log`. If it fails or isn't installed, the report says so and the others go on.
- `test_*.py`, tests that run without recordings, because recordings never go into the repository.

Give a new check's lines `"counted": False` until you have measured how often it's wrong. They are shown, but don't change the score. The verdict only looks at the names listed in
`judge()` in `server.py`, so no new check can change it by itself. Write what you measured in `notes/`, also when it didn't work.

## Signals

`report.content.signals` is a list of `{name, result, strength, detail}`.
`result` is `supports`, `contradicts` or `not_enough_evidence`; `strength` is
`{"p_value": x}` against a recording of some other session, or null; `detail`
is one short plain clause, shown to the user as it is; the numbers behind it
are in the evidence sections of the report.

| name | what it compares | contradicts when |
|---|---|---|
| `qr` | codes read off the screen in the mirror, and when | a code of this session that was never issued, or the right codes at a time no single display delay explains |
| `screen_colour` | colour of the screen in the mirror, from the patches the layout names and from the light modules inside each code read | never (not enough evidence at worst) |
| `light_on_face` | tint of the face, or of the scene where no face is seen; only light on a face ties a face to the phone | it jumps at 70% of the issued change times over 14 or more colour periods, and the issued colours explain under 35% of those steps |
| `led` | brightness of the face the back camera films, before and after each change of the LED's level, against the issued levels (`checks/led/check.py`). Where that falls short of ten bits, the older look at the whole picture and the LED's spot in the mirror | never |
| `codes_in_glasses` | the codes reflected in the glasses, against 1024 random ones (`checks/glasses/check.py`, notes/GLASSES.md). Silent without glasses, or when they cannot be read | never |
| `camera_noise` | the sensor's own fixed noise on the face, known from other recordings of the same phone (`checks/noise/check.py`, notes/CAMNOISE.md). Silent when it is too weak to tell. `back_camera_noise` is the same for the back camera | the pattern is due on the face, and less than 0.15 of it is there or a quarter of the face is without it (notes/LIVE-SWAPS.md) |
| `motion` | optical flow against the gyro, without the phone's own screen in the mirror, which does not turn with the room | the picture follows the gyro in no direction better than by luck, and less than 40 % of the phone's own roll is in it, where the same gyro slid out of place shows that this share is known to 0.6. Pan and tilt are left out of the share: how they move a picture hangs on how far away things are |
| `own_reflection` | the reflection check of `shared/rigid.py`, below | the screen is not mirror-reversed, or where it sits does not follow the IMU, or it turns in the picture as the phone rolls |

The phone's clock is not signed. Where it is more than 100 ms from what the
signed start of each stretch of motion says, the signed one is used
(`checks.clocked`).

Not seen, blurred, out of frame, overexposed or too short is never a
contradiction.

## The reflection check

A lens sees itself in a flat mirror along the mirror's normal, wherever the
phone is, and the screen centre a constant few centimetres beside it. So the
place of the reflected screen in the picture gives the mirror's normal in the
phone's axes, to a fraction of a degree. `shared/rigid.py` takes it from there, not
from the screen's slant, and asks three things:

1. **Does it move with the phone?** Carried into the IMU's frame, the normal
   must stay put while the phone turns (spread, gain "follow", p against the
   IMU slid out of alignment; the screen's offset from the lens is re-solved
   in every shift). A screen stamped on the picture, or another phone's
   motion data, fails this: that is a contradiction.
2. **Does it stay upright?** A reflection does not turn in the picture when
   the phone rolls; a display standing in the room turns one for one. Roll of
   4 degrees or more settles it either way: a gain of 0.6 or more is a
   contradiction.
3. **Does the slant follow?** The reflected screen's slant swings twice as
   far as a room display's. This may support a reflection and never speaks
   against one: on phone footage the slant rests on about 1 % of
   foreshortening, which rolling shutter and the lens produce as well.

"Supports" needs 1 and either 2 or 3. A poor fit is not a contradiction.
A mirror-flipped display standing in the room, filmed with a phone that does
not roll, is therefore not caught here: it comes back unconfirmed.

Where the front camera read the screen in too few frames, the back camera can
stand in: a bright spot seen along that same mirror normal while the phone
turns (`rigid_back`). That the spot is the LED is not shown.

## Verdicts

| key | when |
|---|---|
| `rejected` | a structural or timing check failed, `qr` contradicts, or `light_on_face` contradicts while `qr` does not support (only the simpler test of `shared/picture.py` can: where `checks/light/check.py` could read the face, light supports or says nothing) |
| `suspect` | `motion`, `own_reflection`, `solid_face`, `camera_noise` or `back_camera_noise` contradicts |
| `live` | none of the above, `qr`, `screen_colour` or `light_on_face` supports, and the face is tied to the phone: solid by `checks/solid/solid.py`, or lit by this screen beside this phone's own reflection. Notaries that answered, without long gaps |
| `not_enough_evidence` | none of the above: sound structure and nothing against it, but something `live` needs is missing, or some of the camera's noise is missing on the face |
| `timing_only` | the picture was not examined at all |
| `error` | the examination itself failed |

## What is provisional

- **LED.** `led` cannot make a recording live on its own. Read off the face it
  scores 49.4 bits on R1 (26 of 26 changes the right way), 10.7 on
  R2 (6 of 6) and 2.9 on R4 (3 of 3, too few to count). Three
  hundred random schedules reach 3.4 at most. The older look at the whole
  picture has not been tried against a wrong LED.
- **Camera noise and codes in the glasses.** One phone and one person, with the
  limits set on the same recordings. The noise pattern does not show life: a
  mask or a screen filmed by this phone carries it too.
- **Deepfake models.** `checks/detector/check.py` is a hint and enters neither the verdict
  nor the score: it misses more than half of the fakes (notes/DETECTORS.md).
- **Thresholds.** Every threshold in `shared/picture.py` and `shared/rigid.py` was set on the
  virtual phone and five phone recordings, two of which show the two-symbol
  screen in a mirror long enough for the reflection check.
- **Slant.** On those two the slant's gain on the position is 0.80 and 0.84
  (1.0 on the virtual phone, 0.5 for a simulated room display). An unexplained
  mismatch of about 1 % between layout and picture remains on one of them.
- **Timing limits.** Two notaries, window up to 5000 ms, receipts mixed
  into a slot no older than max(1000 ms, two segments). The window bound is the
  verifier's default, not a judgement.

## Tests

`./test.sh` runs them all, `./test.sh test_qr` one. They use made-up recordings, so they need no footage. `tools/e2e.sh`
records with a simulated phone and sends the result through a running examiner; `tools/upload.sh FOLDER` sends any
recording from disk.
