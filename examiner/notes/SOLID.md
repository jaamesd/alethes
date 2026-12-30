# Is the face a real 3D head lit by this phone's screen?

`checks/solid/solid.py` looks for presentation attacks: a print, a screen or a mask held up to an honest phone.
It gives evidence for a reviewer, not proof. **All thresholds are provisional.** They were set on simulated
clips and on public attack clips; no print, replay or mask has yet been filmed with the Alethes app.

**A mask that fits is a solid head, and every check here accepts it.** In simulation 8 of 8 rigid masks came
out `solid`. Only pulse, blinking and expression (`checks/actions/vitals.py`) can speak to a mask, so never show `solid`
as "live".

## Use

```python
import solid
path, kw = solid.load_bundle(bundle_dir, situation="direct")   # read-only; needs report.json and work/video.mp4
result = solid.analyze(path, situation="direct", **kw)
```

`analyze(video_path, imu=None, schedule=None, capture=None, depth=None, situation="direct"|"reflected",
video2=None, mirror=None, max_seconds=None, ranges=None) -> dict`

| input | form |
|---|---|
| `imu` | (n, 14) array: t_s, rotation rate, user acceleration, gravity, quaternion, on the video's clock. `solid.read_imu(path)` reads an `IMU1` file |
| `schedule` | `[{"t_ms", "rgb", "rgb2"?}]` in video time; `rgb` upper half, `rgb2` lower. Any palette or hold time |
| `capture` | capture.json. `intrinsics` matter most; without them a 60 degree lens is assumed |
| `depth` | `solid.read_depth(path)`, format below |
| `video2`, `mirror` | mirror recordings: the back camera's video, and the mirror plane per frame from `solid.mirror_from_rigid(collector, first_frame_ms)` |
| `ranges` | `[(start_s, end_s)]`. **Give one unbroken stretch of one situation.** A mixed recording judged whole produced a false alarm; `load_bundle` picks the longest stretch when the report has `stretches` |

`checks/solid/check.py` runs it for the examiner on `{dir, slots, segments, stretches, emitters, films}`. Nothing is integrated or
interpolated across a pause in the gyro, the film or the tracking.

Everything but the video is optional; `result["inputs"]` says what was there. The command line takes a video
or a bundle directory (`checks/solid/solid.py --help`).

`result["solid"]["status"]`:

| status | meaning |
|---|---|
| `flat` | relief, depth or the two mirror views show a sheet |
| `inconsistent` | another check found a contradiction (too small, light, moire, model) |
| `solid` | a head's relief, plus one reason to exclude a played-back video: the view follows the phone, the light has a head's shape, depth, both mirror views, or human size together with a strong answer to the screen's colours |
| `cannot_tell` | not enough motion or evidence. **Common, and not suspicious** |

`result["solid"]["lit_by_this_screen"]` is true, false or null (not answered). `solid` with false means a real
head whose light does not follow this session's colours: bright surroundings, or not this session.

**The size check** compares the face's movement in the picture with the phone's own, from the accelerometer. Both go
through the same two short filters, which let through 0.5 to 2 sways a second and leave nothing to the edge of a band or
of the recording: a head that stands still reads within 6% of its size, however long it is watched. It asks for 4 s and
3 mm of movement after the filter: about 5 mm to each side at one sway a second, 35 mm at 0.4. What it says:

- **45 to 85 mm between the eyes passes**, if shorter stretches of the same movement say so too (`range`).
- **Under 26 mm fails**, again on every stretch and after allowing for what the phone does not explain. That is a face on
  a phone's screen. It is half of a small adult's: a head that moves against the phone as far as the phone itself looks
  half its size, in perfect step. One who leans to the phone while bringing it closer goes further than that, and looks as
  small as a phone's face. So the movement to the side alone, with its strongest two seconds left out, has to say under
  26 mm as well, with 3 mm of movement and the same agreement of its own (`sideways`). Otherwise the size is unclear. The filter and
  those two seconds together take 5 s, so a shorter view never fails by its size.
- **Everything else says nothing.** A head that goes along with the phone looks larger, by any amount. Nothing recorded
  shows that a head stood still, so a face on a tablet or a laptop is not caught by its size.

Models are fetched on first use into `~/.cache/boreal-vitals` (shared with `checks/actions/vitals.py`) and checked by sha256.
Calls are serialised by a lock.

## The checks

| evidence | number | decides? |
|---|---|---|
| `motion` | relief parallax of the face against a real head's: about 1 a head, 0 a sheet, flat or bent | yes |
| `scale` | distance between the eyes in mm, from accelerometer and picture | yes; as small as on a phone can refuse, anything else says nothing |
| `light` | does the difference between light from the screen's two halves follow a head's shape | yes |
| `depth` | the same relief in TrueDepth maps | yes, simulated only |
| `mirror_stereo` | direct and mirror view as one stereo pair | yes, simulated only |
| `model` | MiniFASNet live probability | can refuse, never supports `solid` |
| `artefacts` | moire peak; straight edges fixed to the face | moire can refuse; edges are only noted |
| `glint` | does the highlight in the eyes follow the screen more than the skin does | **no: did not work** |

**Motion.** Every pair of frames is related by a homography, a smooth bend, and a head's relief with plane and
bend taken out. The number is how much of that relief is present. It is measured on the picture itself:
face-landmark models put a head's shape onto a flat photo, so landmarks are used only to say what a real head
would have done. `flat` also requires that a sheet explains the tracked points. `follow` compares the change of
view with the phone's own path (gyro): 1 for a head that stays put, about 0 for a replay; it counts only when the phone
turned 7 degrees or more and the two agree (correlation 0.5). **People turn their
heads after the phone** (0.18 and 0.15 on two real recordings), so a low value is never held against anyone; it
only means that a replay is not excluded by motion alone. `background` compares camera rotation with the gyro
and is reported, not judged.

**Light.** Works on colour ratios, so equal-luminance palettes and exposure steps do not matter. A replay or
someone else's footage does not follow the schedule. The head's shading is the mean over all the ways the
head was held: with the pose of one moment, 12 of 600 made-up people who turned their heads were accused. "As on a sheet"
needs both measures flat, the difference between the halves and the light of both together (`halves`, `shading`), each with
its slope below 0.12 at the top of its range over whole seconds drawn anew (`range`, 5 to 95 %). **One measure alone accuses
nobody**: of four real recordings one shows no shape in the halves and two show none in the sum. So with one colour for the
whole screen the light's shape can support a face, and not speak against one. `steps` says how many changes of colour came at
other times than the screen's, or to other colours. **They accuse nobody.** A television, a lamp that flashes or the sun behind leaves makes
them too, and whether the room showed it as well could not be told reliably: four attempts each left honest people accused.
Whether the colours are the issued ones is asked by `checks/light/check.py`. One thing is left of them: where a view as a whole follows the
screen and a part of six seconds shows no trace of it, the light does not speak for the face either (`contradicted_in_passing`), so
that a piece put in from elsewhere does not pass with the rest. In a dark room with one colour, shading and skin
brightness cannot be separated and the check says so; two colours remove that limit.
Skin against paint or paper by colour response: **not measurable** with these eight pastel colours at this
light level, and not attempted.

**Refresh banding** is not measured.

## Results

Cells are pass / fail / cannot_tell. Depth maps are left out of every verdict below, because the app does not
record them yet. Limits were adjusted as results came in, so **only the still-phone set is a clean test of the
final code**, and only for what it covers.

### Simulated, 10 s clips, 120 mm of phone travel, 400 px face, equal-luminance colours

| clips | n | motion | size | light | solid | flat | inconsistent | cannot_tell |
|---|---|---|---|---|---|---|---|---|
| live | 8 | 8/0/0 | 8/0/0 | 8/0/0 | 8 | 0 | 0 | 0 |
| live, head turns with the phone | 4 | 0/0/4 | 4/0/0 | 4/0/0 | 0 | 0 | 0 | 4 |
| print, flat | 4 | 0/4/0 | 4/0/0 | 0/4/0 | 0 | 4 | 0 | 0 |
| print, bent | 4 | 0/4/0 | 4/0/0 | 0/3/1 | 0 | 4 | 0 | 0 |
| cutout | 4 | 0/3/1 | 4/0/0 | 0/1/3 | 0 | 3 | 1 | 0 |
| laptop replay, with and without moire | 8 | 4/0/4 | 0/0/8 | 0/0/8 | 0 | 0 | 4 | 4 |
| phone replay | 4 | 3/0/1 | 0/2/2 | 0/0/4 | 0 | 0 | 2 | 2 |
| **rigid mask, painted or paper** | 8 | 8/0/0 | 8/0/0 | 8/0/0 | **8** | 0 | 0 | 0 |
| swapped face, light not matched | 4 | 0/1/3 | 1/0/3 | 0/0/4 | 0 | 1 | 0 | 3 |
| swapped face, light matched | 4 | 0/0/4 | 1/0/3 | 0/0/4 | 0 | 0 | 0 | 4 |

The 7 swapped faces left open here are called flat by `checks/head/check.py`, so the examiner's verdict on all 8 is `suspect`.
The laptop and phone replays left open are `not_enough_evidence` in the whole verdict, even when their light answers the
screen's colours, as the display's glass mirrors them: only `solid` can make a face count as this person's own.

Relief: sheets -0.05 to 0.03, live heads 0.60 to 1.02, matching each head's own depth maps to within 0.1.
Upper-against-lower light slope: live 0.36 to 0.84, prints -0.06 to 0.09.

### Simulated, phone nearly still (5, 20, 40 mm), fresh seeds

| clips | n | solid | flat | inconsistent | cannot_tell |
|---|---|---|---|---|---|
| live | 6 | 1 | 0 | 0 | 5 |
| print | 6 | 0 | 0 | 5 | 1 |
| replay (laptop, moire, phone) | 18 | 0 | 0 | 4 | 14 |

This set exists because the sweep below first let 5 of 9 near-still replays through: the display's glass mirrored
the phone's own screen onto the face, which looked like light with a shape. `light` now needs 60% of the colour
change explained (those replays: at most 44%; live clips: at least 82%).

### Honest movement: is anybody accused?

Made-up people who move as people do, in random mixtures: slow and fast sweeps and steps of the phone, walking, leaning,
turning the head, talking, a head that goes with or against the phone by up to its own movement, and in three of ten one that
leans to the phone by 2 to 15 cm as it comes 2 to 15 cm closer, once or in and out again; 0.2 to 0.75 m away, three in ten
also filmed in a mirror. Every row is a fresh set, not the one its limits were set on. Accused means `flat` or
`inconsistent` here, or `flat` from `checks/head/check.py`.

| what was made up | people | accused | by the code before |
|---|---|---|---|
| face points and sensors: size | 5,353 | **1** | 26 |
| face points: `checks/head/check.py`, one or two films each | 1,276 films | **0** | the same code |
| drawn faces as well: motion, size and `checks/head/check.py` | 549 | **1** (`checks/head/check.py`) | 3 |
| light of the screen, lamps, a head that turns; in more than half a television or a sign too | 900 | **0** | 0 here, up to 24 of 900 in earlier sets |

The light of these 900 supports 660 and says nothing of 240, the same as before `steps` lost its word, and none is held back by them. The cost: of
300 faces filmed before another session's colours 11 were still caught here, now none. Flat photos are caught as
before (25 of 60), and 14 swaps and 30 replays get the same verdicts. What is left that can accuse is "as on a sheet". A lamp or the sun from
the phone's side can take the shape out of the light of both halves together, not out of the difference between them: a still head
lit so, with up to four times as much of the screen's light coming back from bright surroundings, was accused in 0 of 240, a sheet in 10 of 10.

The size alone, pass / fail / unclear, with screens held up to people who move the phone in the same ways:

| face | n | before | now |
|---|---|---|---|
| genuine head | 5,353 | 1,773 / 26 / 3,554 | 1,773 / **1** / 3,579 |
| life-size print or screen | 1,125 | 578 / 3 / 544 | 578 / 0 / 547 |
| on a phone, eyes 18 to 30 mm apart | 1,032 | 0 / 391 / 641 | 0 / 325 / 707 |
| on a tablet or laptop, 33 to 45 mm | 1,066 | 52 / 6 / 1,008 | 52 / 0 / 1,014 |
| larger than life | 1,129 | 83 / 2 / 1,044 | 83 / 0 / 1,046 |

Before is the check without `sideways`. All 26 heads leaned to the phone as it came closer, and so did the one left. The price
is a sixth of the phones, and half of those seen for only 5 to 6 s.

### Simulated mirror recordings, both cameras, true mirror plane given

| clips | n | rays miss by, deg | relief | eyes, mm | mirror_stereo | verdict |
|---|---|---|---|---|---|---|
| live | 3 | 0.05 to 0.07 | 0.64 to 0.94 | 65 to 66 | 3/0/0 | 3 solid |
| print, flat and bent | 6 | 0.02 to 0.04 | -0.03 to 0.12 | 63 to 64 | 0/6/0 | 6 flat |
| laptop replay | 3 | 0.03 to 0.05 | -0.09 to 0.14 | 52 to 60 | 0/3/0 | 1 flat, 2 inconsistent |
| rigid mask | 3 | 0.06 to 0.08 | 0.65 to 0.90 | 65 to 66 | 3/0/0 | **3 solid** |
| face swapped in the front view only | 3 | 0.10 to 0.18 | 0.11 to 0.83 | 62 to 73 | 0/3/0 | 3 flat |
| face swapped in both views | 3 | 0.13 to 0.21 | 0.14 to 0.37 | 65 to 70 | 1/2/0 | 3 flat |

Time-shifted pairs miss by 0.7 to 1.9 degrees, a plane tilted by 5 degrees by 5.1 to 6.3. A one-view swap is caught
because blinks appear in one view only (agreement 0.97 or more on live clips, 0.01 or less on these); that rule was made on
these same clips. Motion alone (check 1) through the mirror: 0 of 3 live passed, for want of view change, and none
was called flat.

### Real public clips: no IMU, no schedule, no intrinsics

Only motion, moire and the model can answer, so `solid` is hardly reachable. Most clips have little phone motion.

| clips | n | motion | model | flat | inconsistent | cannot_tell |
|---|---|---|---|---|---|---|
| live (78 anti-spoofing sets, 37 deepfake sets) | 115 | 33/0/82 | 95/1/19 | **0** | **1** | 114 |
| print | 29 | 0/18/11 | 24/5/0 | 18 | 0 | 11 |
| replay | 46 | 4/7/35 | 8/27/11 | 7 | 20 | 19 |
| cutout | 32 | 0/6/26 | 12/2/18 | 6 | 1 | 25 |
| paper mask | 97 | 1/19/77 | 62/6/29 | 19 | 4 | 74 |
| silicone mask | 30 | 3/1/26 | 23/0/7 | 1 | 1 | 28 |
| resin mask | 6 | 2/1/3 | 6/0/0 | 1 | 0 | 5 |
| latex, textile | 11 | 1/0/10 | 3/0/8 | 0 | 0 | 11 |
| deepfake videos (not presentation attacks) | 45 | 18/0/27 | 45/0/0 | 0 | 0 | 45 |

The zero false `flat` is after the fact: the first version called 4 live clips flat, and the rule that a sheet must
explain the points was added after looking at them. Many sources are free samples of paid sets, some licensed for
non-commercial use or without derivatives; they were used for testing only and no consent terms were found on their
cards. Per-clip sources and licences: `work/pad/dl/data/manifest.json`.

### Real recordings from the app (genuine user; `solid` is right)

| recording | verdict | relief (90% interval) | eyes | colour change explained |
|---|---|---|---|---|
| R5, direct, 9.6 s | solid | 0.70 (0.58 to 0.89) | 67 mm | 95% |
| R6, direct part, 9 s | solid | 0.46 (0.36 to 0.52) | 63 mm | 88% |
| R4, first direct part, 4.8 s | solid | 0.94 (0.90 to 1.00) | too short | too short |
| R12, mirror | cannot_tell | | | |
| R4, mirror part | cannot_tell | | | |

These recordings are no longer at hand, so the table is the older code's. On the five that are, the size passes on
one and is undecided on four, and nothing is called `flat` or `inconsistent`. The relief limits were set after seeing the first two. The light's shape was undecided on all of them: one colour
and a dark room.

## What each attack meets

| attack | caught by | missed when |
|---|---|---|
| print, flat or bent | motion, light, depth | the phone barely moves; face under about 150 px |
| print wrapped round a cylinder | motion, weakly: relief 0.32 to 0.34 against a limit of 0.33 | often undecided; the thinnest margin here |
| laptop or tablet replay | moire, light not following, model; not its size | without moire nearly always: undecided, never accepted in simulation. **Untested: a life-size replay in a dark room behind glossy glass**, the likeliest way to be accepted |
| phone replay | size (eyes 12 to 26 mm apart) | too little sway, a face that fills the screen, or a filmed head that moves a lot by itself: about two in three |
| paper mask worn on a face | sometimes motion | usually undecided |
| resin or silicone mask | **nothing here** | always: leave to pulse, blinking and expression |
| face swapped onto live video | `checks/head/check.py`, motion (the pasted face has no parallax) | a swap rendered from a true 3D head would pass |

## What the user has to do

Simulated, 3 heads per step, 350 px face, 10 s unless varied. Live / bent print / laptop replay:

| varied | live | bent print | replay |
|---|---|---|---|
| travel 5 mm, 20 mm | cannot_tell | refused 4 of 6, by light only | cannot_tell |
| travel 40 mm | 3 of 3 solid (view changes 8 deg) | 3 of 3 refused | cannot_tell |
| travel 80 mm | 3 of 3 | 3 of 3 flat | cannot_tell |
| travel 120 mm | 3 of 3 | 3 of 3 flat | cannot_tell |
| face 150, 250, 500, 700 px | 12 of 12 | 12 of 12 | cannot_tell |
| clip 5 s, 15 s | 6 of 6 | 6 of 6 | cannot_tell |
| noise x2 at half the bitrate | 3 of 3 | 2 of 3 | cannot_tell |
| noise x4 at a quarter of the bitrate | 3 of 3 | 1 of 3, by light | cannot_tell |
| distance 250 mm, 450 mm | 6 of 6 | 6 of 6 | cannot_tell |
| screen light 3% of room light | 3 of 3, light undecided | 3 of 3, light undecided | cannot_tell |

A laptop replay without moire is left undecided: a genuine head that moves against the phone looks as small. None was
accepted.

- **Movement:** the face must be seen from directions at least 7 degrees apart: about 4 cm of travel at 35 cm if the
  head stays still. Ask for 15 cm to each side. For the size check the phone must sway about once a
  second or two; a slow glide is not enough.
- **Face:** at least 90 px wide to try, 150 px tested in simulation; real clips under about 150 px gave wide intervals.
- **Length:** 5 s worked in simulation; the size and light checks need 4 s, and 10 s is a sensible request.
- **Is 70 mm between the screen halves enough?** In simulation yes, at 250, 350 and 450 mm: live slopes 0.20 to
  0.92, prints 0.03 or less at 250 and 450 mm. It fails when the screen gives only 3% of the room's light. Not
  seen on a real two-colour recording.
- **Eye glint:** no size was found at which it works. Simulated screen highlights were weaker than those of room
  lights up to 700 px. On real R5 (637 px, glasses) the highlight followed the screen (87 to 91% explained),
  but in a dark room a printed one would too.
- **Time:** 6.6 s for the 9.6 s 1080p recording, 8 s for a 15 s clip at 686x1220, 13 s for 9 s of 4K (M5 Max).
  A 15 s 1080p clip was not timed; scaling gives about 10 s.

What the app should say: **"Hold your head still and move the phone about 15 cm to each side, keeping your face
in view."** Not "turn your head".

## Anti-spoofing models tried

Live clips with a mean live score above 0.5, and attacks wrongly scored above 0.5 (4 frames per clip, 324 public
clips). Lower is better except for live.

| model | licence | live | replay | print | cutout | paper mask | silicone | resin | verdict |
|---|---|---|---|---|---|---|---|---|---|
| MiniFASNet V2 + V1SE, `yakhyo/face-anti-spoofing` release `weights` | Apache-2.0; training data not stated | 73/73 | 8/45 | 24/29 | 29/32 | 90/97 | 29/29 | 6/6 | **kept**, for replays only |
| InsightFace `liveness.onnx` (addons `2b25c08e`) | non-commercial | 67/70 | 10/38 | 18/25 | 27/30 | 84/94 | 27/28 | 6/6 | dropped: licence |
| facenox v1.0.0 | Apache-2.0 code, CelebA-Spoof data (non-commercial) | 65/73 | 7/45 | 13/29 | 25/32 | 76/97 | 29/29 | 6/6 | dropped: refuses 8 live clips |
| anti-spoof-mn3 (OpenVINO zoo 2022.1) | MIT code, CelebA-Spoof data | 50/73 | 14/45 | 8/29 | 8/32 | 27/97 | 14/29 | 6/6 | dropped: refuses a third of live clips |

Also downloaded, not benchmarked: haroonx02 ResNet18 (non-commercial) and hairymax (no licence). Rejected as
pickle-only: the minivision originals, DeepPixBiS and others. No weights found for CDCN; FLIP is on SharePoint.
MiniFASNet wants raw 0-255 BGR: one mirror's model card says to divide by 255, which drops live clips from 0.92 to 0.01.

## Depth file, for the app

One file per recording or segment, little-endian, magic `DPT1`, then one record per depth frame:

| field | type | meaning |
|---|---|---|
| `t_s` | f64 | video timebase, the same clock as `IMU1` |
| `width`, `height` | u16, u16 | of this map, **after** rotation to upright |
| `fx`, `fy`, `cx`, `cy` | 4 x f32 | intrinsics for this map's own size and orientation |
| `depth` | width x height x f16 | metres along the camera's axis (not disparity), row by row from the top left; NaN where unknown |

Upright and **not mirrored**, like the front video. `AVDepthData` arrives in the sensor's orientation: rotate
the map and the intrinsics together, convert with `converting(toDepthDataType: kCVPixelFormatType_DepthFloat16)`,
and undo lens distortion only if the video's was undone. Record `isDepthDataFiltered = false`, so that holes stay
NaN instead of being painted over. 5 to 10 maps a second at 320x180 or larger is plenty (115 kB each).
The reader is `solid.read_depth`; files may simply be written one after another in a bundle and read one by one.

## Mirror recordings

What still holds when the camera sees the user in a mirror: relief from motion (a mirror image has parallax
too), size, the model. The picture is flipped and the gyro with it. The light's shape test is switched off, as the
light arrives by way of the mirror.

`mirror_stereo` treats the front camera, reflected in the mirror, as a second camera about twice the mirror
distance away. It matches the same face landmarks in the front (flipped) and back pictures at the same instant and
reports the angle by which the two rays miss each other, against time-shifted pairs and a mirror plane tilted by
5 degrees; the face's relief and eye spacing in mm; whether mouth and eyes move alike in both views; and whether
one flat plane explains all frames (otherwise `cannot_tell`). The back camera's place is read from
`capture["back"]["position_from_front_camera_mm"]` (device axes) or fitted as one constant; intrinsics come from
`capture["cameras"]`. **The app should write that position**; it is a constant of the phone model.
Background points are not matched, only the face.

It has never run on a real two-camera mirror recording. In the one that exists (R4) the face is in 7 mirror
frames and `shared/rigid.py` located the screen in 13.

## Simulator

`solid_sim.py` draws textured heads (Microsoft Rocketbox, MIT; VALID, MIT) with expressions in a room, from a
handheld camera with rolling shutter, slight lens distortion, noise, blur and H.264, lit by the room and by eight
patches of the phone's screen, and writes the IMU, capture.json, schedule, depth and truth.
Known gaps: no soft shadows or light under the skin, no glasses, no hair strands, no autofocus or exposure
changes, Gaussian noise, smooth hand motion, ten head shapes of which some repeat between sets, idealised moire. The
simulator is kinder than a phone: relief is steady to a few percent there, while single reference frames on the
real recording R5 range from 0.25 to 1.69.

CoreMotion's `userAcceleration` came out as **minus** the acceleration on two real recordings, and the size check
relies on that. `virtual_phone.py` writes the opposite sign.

`solid_bench.py gen|score|table SET` reproduces the tables. `test_solid.py` needs no models or downloads.

## Installing

`mediapipe` is the only addition for the server. It pulls in `opencv-contrib-python`, which writes into the same
`cv2` folder as the pinned `opencv-python-headless`. Install it without dependencies and add what it imports:

```sh
uv pip install --python .venv/bin/python --no-deps mediapipe==1.5.0 absl-py==2.5.1 flatbuffers==25.12.19 \
  certifi==2026.11.20 matplotlib==3.11.2 contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 pyparsing==3.3.4 python-dateutil==4.0.0
```

A normal resolve against `requirements.txt` reports no conflicts (dry run, 16 new packages, none changed).

## Recordings to make

Use the app as normal, about 12 s each, phone moved 15 cm to each side, in ordinary room light:

1. You, head still. Then again letting your head follow the phone.
2. An A4 colour print of your face, held flat. Then the same print bent.
3. A selfie video of you played full screen on a laptop. Then on a second phone.
4. The print cut out along the outline and worn, with eye holes if you like.
5. You facing the mirror for the whole recording, face and phone both in view, with both cameras.
6. The print held up to the mirror, both cameras.
7. Any solid mask, if you have one, to see what `checks/actions/vitals.py` makes of it.

The two that matter most are 2 and 3: nothing here has been tested on an attack filmed with this app.
