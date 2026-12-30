# Ready-made systems against the hand-built 3D scene

Asked: can existing systems replace what `scene/` does by hand? Everything below was run on an M5 Max on two recordings
(R1 and R2), unless it says "not run". Measured 23 December 2026.

**Since 26 December** the room is Brush's and the person is carried by nodes: last section. What follows is how it stood on the 23rd.

**In short:** no ready-made system makes the whole scene as well. Three parts can go to ready-made ones: the room to **Brush**
(clearly better on one recording, not yet on the other), the first path to **COLMAP's global mapper** (since taken back: last section), the drawing in the browser to
**Spark**. The person, the mirror and the joint path adjustment stay: nothing found is as good, or nothing exists.

| Part | Now | Verdict | Why |
| --- | --- | --- | --- |
| Whole moving scene | `scene/` | keep | From the side every ready-made one breaks the head. Shape of Motion comes closest |
| Room | half of `fit.py`, and its cleaning | **replace with Brush**, once the outlines are solved (below) | +3.6 dB on R1, -1.3 dB on R2 |
| Person | other half of `fit.py`, head model | keep | 2 to 3 dB better from the side than all others |
| First path | COLMAP, incremental | **kept**; the global mapper only as a way out | It ties pictures less well: last section |
| Path in metres, mirror, gyro | `tie.py` | keep | nothing ready-made does it; COLMAP alone is 2.5 to 3 times further off the gyro |
| Depth | Depth Anything 3 | keep | already ready-made; only a non-commercial one is better |
| Drawing in the browser | `viewer/scene.js` | **can be replaced with Spark** | same picture, moving parts work; Safari and iPhone not tried |

## How they were compared

One scorer for all, `out/ready/common.py`: the frames, masks and kept-out pictures of `scene/fit.py`, the person and the room apart.
At a kept-out picture each method may correct the camera a little and the light, as `fit.py` allows itself. Methods that make one
piece per pixel were drawn at their own size and enlarged. The hand-built scene goes through the same scorer as exported, so its
numbers differ from those in SCENE3D.md.

Kept-out pictures lie on the phone's path and flatter methods that only paste nearby frames. So there is a second number, **head from
the side**: the head at one moment, seen from where another kept-out picture saw it, about 30 degrees round, against that real picture.
It has only 4 to 8 pairs a recording and uses the hand-built head poses. All were also looked at from 0.5, 1.2, -0.6 and -1.2 rad.

## The whole scene

PSNR in dB, higher is better.

| Method | R1 person / room | side | R2 person / room | side | From the side, by eye |
| --- | --- | --- | --- | --- | --- |
| Hand-built | **26.6** / 24.1 | **21.4** | 27.6 / 26.5 | **23.6** | whole head up to 1.2 rad; room smeared, with holes |
| MoVieS, 1 s windows | 25.3 / **28.6** | 19.1 | **27.9** / **26.9** | 21.7 | sharp face at 0.5; a skin from hair to ceiling, flat head at 1.2 |
| MoVieS, 4 s windows | 24.1 / 26.1 | 18.6 | not run | | more room, more doubling |
| NeoVerse, reconstructor only | 26.4 / 25.8 | 18.9 | 26.6 / 23.2 | 20.4 | nose collapses, two lights pasted on one face |
| Brush room with the hand-built person | **26.6** / 27.7 | as hand-built | 26.0 / 25.2 | as hand-built | the best picture on R1 |

Shape of Motion takes one camera, so it is compared on the back camera of R1 alone:

| Back camera only | Person | Room | Side, the same 4 pairs |
| --- | --- | --- | --- |
| Hand-built | **26.3** | 23.5 | **23.5** |
| Shape of Motion | 25.4 | **27.4** | 20.2 |
| MoVieS, 1 s windows | 23.0 | 26.5 | 20.8 |
| NeoVerse | 24.9 | 23.2 | 20.4 |

It gives a clean room and a usable person up to 0.6 rad; at 1.2 rad hair and face are double and loose bits float. It took about
25 minutes. If the hand-built person ever has to go, this is what to take. None of these four makes up what was not filmed.

MoVieS and NeoVerse see one second at a time, so what the head looked like five seconds later never helps. The hand-built one ties
the whole recording to one turning head. That is the difference from the side.

## The room

Trained on the same pictures, masks and path; the hand-built person put in afterwards. Shared scorer, person / room.

**Read this table with care: it is unfair to the hand-built room.** The fit moves each camera a little while it makes the room (3 to 8 mm,
0.1 to 0.4 degrees), and the shared scorer puts that room to the pictures from the places before that. Scored by the fit's own
scorer, which lets every room find its cameras, back / front camera on the same kept-out frames:

| Room | R1 | R2 |
| --- | --- | --- |
| Hand-built | **26.0 / 34.0** | **27.7 / 32.3** |
| Brush, cameras as `tie.py` leaves them | 24.3 / 31.2 | 23.7 / 31.0 |
| Brush, cameras as the fit leaves them | 24.7 / 31.7 | 24.8 / 31.2 |
| Hand-built, its gaps filled from Brush (**in use**) | 26.4 / 34.0 | 27.2 / 32.6 |

By eye Brush shows what the hand-built room leaves empty (a dresser, the floor, a door frame) and adds haze where nothing was filmed.
So only pieces are taken from it that cover a gap in the pictures and that two depth measurements confirm: 17,249 of 115,472 in R1,
397 of 99,144 in R2. Taking its room whole, with a depth rule for every piece, tore holes in ceiling and blinds: depth is poor there.

The table as first measured:

| Room | R1 | R2 | Training |
| --- | --- | --- | --- |
| Hand-built, as exported | 26.6 / 24.1 | 27.6 / 26.5 | about 25 min, person included |
| Hand-built, before the export cleans it | 27.1 / 25.5 | 27.6 / 25.6 | |
| Brush, direct pictures | 26.1 / **29.2** | 25.4 / **27.3** | 1.5 to 4 min |
| The same, only pieces that two depths confirm | 26.6 / 28.3 | 25.4 / 26.1 | |
| The same, and 20 pixels away from the person's outline | 26.6 / 27.7 | 26.0 / 25.2 | |
| Brush, mirror pictures too | 26.1 / 28.5 | none used there | fog in front of the person |
| mlx3D, with masks, light and depth | room alone 23.3 | stopped | 26 min; fog nearly everywhere |

- On R1 the difference is plain by eye: furniture and floor are sharp where the hand-built room is a smear or a hole.
- On R2 scraps of the person stay in Brush's room where the outline misses clothing or hair, and hide the person. Better
  outlines, or fitting the person in front of the finished room, may cure that; neither was tried.
- Brush needs the start points from `scale.py`: with only the 900 matched points the room alone falls from 28.3 to 14.9. It does not
  need the brightness correction (28.3 with, 27.9 without).
- Brush spreads faint pieces over gaps. For evidence, keep only what at least two depth measurements confirm (`out/ready/clean.py`).
  All cleaning rules of `fit.py` together, applied afterwards, cost 11 dB.

## The path and the depth

First number R1, second R2.

| Path | Pictures placed | Off the gyro, median degrees | Matched points miss by, pixels |
| --- | --- | --- | --- |
| Hand-built adjustment (`tie.py`) | 238 of 238; 267 of 267 | 0.5; 0.3 | 1.1; 1.4 |
| COLMAP incremental, alone | 215; 242 | 1.5; 0.8 | 1.1; 1.5 |
| COLMAP global, alone | 224; 251 | 1.7; 0.9 | 1.4; 2.0 |
| Pi3X (**non-commercial**), every sixth picture | | 0.8; 0.7 | 10.2; 6.8 |
| LingBot-Map (Apache), every sixth | | 1.1; 1.3 | 10.1; 13.2 |
| MapAnything (Apache), every sixth | | 3.1; 2.2 | 20.4; 34.2 |

- `tie.py` uses the motion sensor, so the gyro column favours it. It is also the only one in true metres that knows the mirror.
- **Global mapper as its start (taken back, see the last section):** 85 s instead of 531, and 56 instead of 914, on a busy machine. After `tie.py` the path is 5 mm
  (median) from the present one on R1. On R2 it is 29 mm away and fits about equally well: that recording does not fix
  the path better than that.
- **COLMAP's rigs do not help.** At no instant do both cameras film directly (0 of 250, 0 of 270); one always faces the mirror.

| Depth, off the matched points | One scale for all pictures | A scale per picture |
| --- | --- | --- |
| Depth Anything 3 (in use), all pictures | 8 %; 17 % | 5.6 %; 6.2 % |
| Pi3X (**non-commercial**) | 6 %; 5 % | 5.0 %; 4.4 % |
| LingBot-Map | 9 %; 11 % | 5.6 %; 8.2 % |
| MapAnything | 36 %; 11 % | 17 %; 5.9 % |

Pi3X's depth came out in metres within 4 %. It would be worth having if its licence allowed.

## The viewer

Spark 2.4.0 draws `scene.bin` with about 25 lines of our own: turning head, shapes, the arm, one-sided pieces. It matches the
reference drawing at 33 and 41 dB and plays at 60 pictures a second in Chrome, without a window, on an M3 Pro. It takes over sorting,
projecting and blending. Not carried over: the phone, its light on the face, the dim blur behind holes. It adds about 1 MB, compressed;
`scene.js` is 12 kB.

## What exists

Checked at the source on 23 December 2026: licence files, model cards, and the Hugging Face interface for gates. "NC" is
non-commercial. "Makes up" says whether a method shows what nobody filmed; those are not usable as evidence.

### A whole moving scene from video

| System | Code / weights | Weights public | Without CUDA | Makes up |
| --- | --- | --- | --- | --- |
| MoVieS (Mar 2026) | MIT / MIT, **but built on VGGT-1B, which is NC** | yes, 4.2 GB | **run here** | no |
| NeoVerse, its reconstructor (May 2026) | Apache / Apache, **but tuned from Tencent WorldMirror, whose terms exclude the EU, UK and South Korea** | yes, 6 GB | **run here** | no; its second half, a video generator, **yes** |
| Shape of Motion | MIT, fitted per recording | none needed | **run here**, with TAPIR (Apache) | no |
| MoSca, MotionScale, WorldTree | MIT for their own code | none needed | several CUDA renderers, nvdiffrast, pytorch3d or cuML | no |
| 4DGT | **NC / NC** | yes, 14.5 GB | flash-attention and NVIDIA Apex | no |
| T4GS, formerly C4G | MIT with NC parts / **NC** | yes, 4 GB | own CUDA renderer; 2048 pieces at 224 x 224 | no |
| NoPo4D | MIT / MIT | yes, 2.1 GB | portable, but wants several fixed cameras at once | no |
| GAMMA (Dec 2026) | MIT with an NC renderer | **not yet** | refuses other devices | no |
| 4DAnything | MIT / SAM licence | needs SAM 3D Objects and VGGT-Omega, **both gated** | spconv, pytorch3d, xformers | **yes**: the unseen side of one object |
| StreamSplat, GUSH3R, RiGS | **no licence found** | partly | own CUDA renderers | no |
| ReCamMaster, TrajectoryCrafter, GEN3C, Vista4D | mixed | yes | 28 GB and more on CUDA | **yes**: video generators |
| BTimer, CAT4D, D4RT | - | **no** | - | - |

### Camera path and depth

| System | Code / weights | Without CUDA | Remark |
| --- | --- | --- | --- |
| COLMAP 4.2.1, with GLOMAP's global mapper and rigs | BSD | **run here** | in use already, with the slower mapper |
| Depth Anything 3 Small, Base, Metric, Mono | Apache / Apache | in use | Large 1.1: the card says Apache, the project page NC |
| MapAnything, Apache weights | Apache / Apache | **run here** | takes lens and path, gives metres |
| LingBot-Map v1 | Apache / Apache | **run here** | v2 is NC |
| Pi3X | BSD / **NC** | **run here**, for comparison only | |
| Basalt | BSD | ready binary | one camera with motion sensor; no mirror, no second camera |
| VGGT-Omega, LoopMap | **NC, gated** | portable | terms are the user's to accept |
| ViPE | Apache, loads **NC** depth models | setup stops without CUDA; 17 CUDA files | |
| MegaSaM, DROID-SLAM, DPVO, MASt3R-SLAM | mixed; MASt3R **NC** | lietorch and CUDA bundle adjustment | |
| VGGT-1B, DUSt3R, MASt3R, CUT3R | **NC** | portable | |
| ARKit | Apple | only live, on the phone | does not take existing films |

### Mirrors

Nothing usable. MirR3R (Dec 2026) fits best, its code is "coming soon". Reflect3r works frame by frame and contains NC code.
Gaussian Splatting in Mirrors has no licence, MirrorGaussian and Mirror-3DGS no published code. Reflecting Reality and
MirrorVerse **make reflections up**. No structure-from-motion tool knows flat mirrors.

### The person

None is openly licensed, ungated, free of CUDA and free of made-up parts at once.

- Need FLAME or SMPL-X, behind a registration: ELITE, GaussianAvatar(s), SplattingAvatar, FlashAvatar, MonoGaussianAvatar,
  RGBAvatar, GAGAvatar, LAM, LHM, ExAvatar, HUGS, CAP4D, UIKA, FATE.
- Of these ELITE, GAGAvatar, LAM, LHM, IDOL, PERSONA, CAP4D and UIKA also **make up** the unseen parts.
- SAM 3D Body is gated. Pippo, Avat3r and Vid2Avatar-Pro have no public weights.
- MHR (Apache, ungated) is a body skeleton alone; what would set its pose is SAM 3D Body.

### Gaussian trainers on Apple GPUs

| Trainer | Licence | Masks | Brightness per picture | Depth | Moving parts |
| --- | --- | --- | --- | --- | --- |
| Brush 0.3.0 | Apache | yes | no | no | no |
| mlx3D 0.4.0 | MIT | yes | yes | yes | no |
| metal-gauss 0.4.0 | MIT | no | yes | no | through PyTorch: in use |
| mpsplat, metalsplat | Apache, MIT | partly | partly | partly | through PyTorch |
| msplat | Apache | no | no | no | no |
| OpenSplat | AGPL | yes | no | no | no; needs Xcode |
| spirula-studio | GPL | yes | yes | partly | no |

### Viewers

Spark 2.4.0 (MIT, WebGL2), PlayCanvas 2.25.0 (MIT) and Gaussian-Splat-Lite 2.0 (Apache) are active and run a program of one's own
for every Gaussian, so moving and one-sided ones are possible. Babylon.js can with more work. GaussianSplats3D is
unmaintained and points to Spark; gsplat.js and antimatter15/splat have nothing for movement.

## Not run, and what stops it

| System | What stops it | Would an NVIDIA GPU do? |
| --- | --- | --- |
| MoSca, MotionScale | several CUDA renderers and clustering inside the fit; a rewrite here | yes |
| 4DGT | flash-attention, Apex; **non-commercial** | yes, within its licence |
| T4GS | own CUDA renderer; **non-commercial** | yes, within its licence |
| ViPE, MegaSaM, MASt3R-SLAM | CUDA bundle adjustment | yes; the depth models or weights they load are **non-commercial** |
| GAMMA, MirR3R | weights or code not published yet | no: look again later |
| 4DAnything, VGGT-Omega, LoopMap, SAM 3D Body | terms the user has to accept | only after that |
| FLAME and SMPL-X avatars | registration by the user, and many make up unseen parts | only after that |
| Pi3X with the known path | over the 14 GB limit set for this work | not needed |

Renting one means sending the recordings to someone else's machine. That is the user's decision. A PC of one's own with an NVIDIA
card would do as well.

## Limits

- Two recordings of one person in one room, one run each. Two runs of the hand-built scene alone differ by up to 1 dB.
- The side test is small, and its head poses come from the hand-built scene.
- Shape of Motion got every second picture, at 360 x 640, and 4000 steps. With more it might gain.
- MoVieS and NeoVerse are labelled MIT and Apache but come from models with narrower licences. Settle that before shipping either.
- The survey tables come from reading licences, model cards and source; only what is marked "run here" was tried.

The programs are in `out/ready/`, a copy that runs in `work/ready/py/`, the pictures in `out/ready/run/`. The pictures show the
recordings and stay out of the repository.

## Camera path: COLMAP one by one or all at once

The global mapper (GLOMAP, now inside COLMAP) looked ten times faster, but only because the matching before it took every core while the other
ran on one or two. With the same three threads it is 1 to 1.5 minutes quicker over the whole step. Judged by the phone's gyro, which neither has seen:

| | R2: views that agree | points followed | R1: views that agree | points followed |
| --- | --- | --- | --- | --- |
| One by one (**in use**) | **222 of 242** | **30,491** | **193 of 215** | **31,554** |
| All at once, then triangulated | 222 of 251 | 20,912 | 194 of 223 | 21,232 |
| The same, carried on by the incremental mapper | 213 of 251 | 13,241 | 195 of 221 | 23,336 |

Whole scenes from the all-at-once path: R2's room fell from 32.3 to 25.4 dB (front) and 27.7 to 25.2 (back). It stays as the way out
when one by one places under 60% of the pictures.

## The room as the mirror shows it

Room pieces seen only in the mirror came out as floating blobs, even where the room confirms the mirror's place. With the room made from what
was filmed directly, and the mirror showing only the person, held-out dB, back / front camera:

| | R4: person | room | R1: person | room |
| --- | --- | --- | --- | --- |
| Mirror paints the room too | 29.6 / 29.8 | 27.2 / 30.2 | 29.5 / 32.1 | 26.9 / 34.9 |
| Mirror shows only the person | 29.5 / 30.8 | 26.7 / 30.9 | 30.0 / 32.7 | 27.2 / 34.9 |

In R1 a patch of wall stays empty this way.

Tried again once one solve held room, wall and mirror together (next section). The blobs are gone, the loss is not. R1, held out, front / back camera:

| | person | room | reflected person |
| --- | --- | --- | --- |
| Mirror shows only the person | 32.96 / 29.94 | 34.81 / 26.93 | 30.40 / 26.79 |
| Mirror paints the room too | 32.28 / 29.65 | 32.02 / 25.98 | 29.90 / 21.34 |
| Mirror paints only what is empty and two depths confirm (**in use**) | 32.92 / 29.95 | 34.83 / 27.21 | 30.44 / 26.66 |

The last one closes the empty patch.

## The wall the mirror hangs on

Same wall reconstruction (`wallpath`, COLMAP on the mirror-side pictures, about 1 px), brought into the room in different ways. Median pixels of a
1280-high picture, front / back camera, between where the wall's points are seen and where the room's own path of the phone puts them:

| | R1 | R2 | R4 | R6 |
| --- | --- | --- | --- | --- |
| Best single scale, turn and shift | 13 / 62 | 28 / 233 | 154 / 4 | 3.0 |
| One solve for room, reflections, codes and wall (**in use**) | 0.75 / 0.55 | 0.94 / 0.86 | 0.90 / 0.74 | 1.18 |
| What that costs the room, reflections, codes | 0.04, 0.03, 0.00 | 0.08, 0.06, 0.66 | 0.02, 0.01, see below | 0.00, 0.03, 0.55 |

- The share of things followed on the mirror's side that agree with where the mirror was put (5 % is needed before the reflection may show the person)
  rose from 0.14 to 0.55, 0.00 to 0.37, 0.15 to 0.37 and 0.00 to 0.33.
- **Moving the phone to where the wall's own reconstruction has it** looked right from the front camera (0 to 6 px of 360) and was wrong: the
  codes in the glass, whose size is known, fit the room's path at 0.6 to 1.8 px and the wall's at 3.6 to 25, and in R2 the gyro contradicts 15
  of the wall's pictures by 89 degrees.
- In R4 only two pictures show a readable code, 12 marks. They miss by 10 px after the one solve. That few are not allowed a veto.
- One focal length for each camera put the back lens up to 2 cm in front of the front one, in a phone 8 mm thick. The lens had zoomed as it focused on
  the wall 20 cm away. With a factor of its own for the pictures of the wall the solve asks for +0.8 to +1.3 % in R1 and R2, about what
  2.7 mm over 20 to 30 cm gives, and the lenses come to lie nearer to where they are in the phone. Left alone, those pictures are off by up to 4 pixels at the edge.
- The door the mirror hangs on did not move between the two cameras' looks at it: the wall by each camera alone fits no better.

## What hangs before the glass

Nothing of it is drawn since 28 December ("Nothing cut out of the glass", below).

| | Outcome |
| --- | --- |
| SAM 2.1 on the blended wall, prompted by points measured in front of it | Right in two recordings, no prompts in the other two |
| SAM 2.1 prompted where the wall's texture keeps still | Wrong: where the phone hardly moved, reflections keep still too |
| Grounding DINO with "a jacket hanging" on the original pictures | Wrong: calls the mirror's frame a jacket; no score above 0.45 |
| Learned depth of every picture, scaled so that the wall is where it is (in use until then) | Right in all four: cloth is nearer than the wall, reflections are farther |

The outline of the person takes in the dark jacket beside their reflection, which is why nothing built on that outline could tell the two apart.

**A surface of its own for it** (`out/glass/cloth.py`: a height over the wall from all pictures' learned distances, its own outline and colour), instead of
laying it flat on the wall. On every fifth picture, kept out, median distance of the outline from the one learned depth gives, px of 360, and overlap:

| | R1 | R4 | R2 | R6 |
| --- | --- | --- | --- | --- |
| Flat on the wall (in use until then) | 35, 0.55 | 24, 0.70 | 62, 0.29 | 55, 0.23 |
| A surface of its own | 28, 0.42 | 25, 0.58 | 92, 0.21 | 99, 0.12 |

Looked at, the learned outline is what is off: it takes the dark reflected body for the jacket. Where the jacket's edge can be seen, the flat one follows it.
Its colour comes only from pictures whose depth had it in front at that very spot; blended with the wall it caught the screen's glare.

**One camera, and a face only the glass shows.** With no moment filmed both ways to check against, eleven reflections that agreed among themselves to 2.4 cm were
let place the head (R8). The head came nearer to the filmed marks (41 to 23 px of 360), but the kept-out pictures got worse (33.32 to 32.77 dB, room 29.97 to 29.60), the
head doubled and the screen's glare went into the person. Not used: with one camera such moments are carried over, and drawn only where they stood still.

## The same room twice

COLMAP on several threads does not repeat itself, and where it begins decides much. Views of R2 turned as the motion sensor says, to 3 degrees, of 267:

| | Agree |
| --- | --- |
| One attempt on three threads, as it was | 239 in one build; 224 in the next, whose wall was then refused as it did not fit |
| One thread, first picture pair by seeds 0 to 3 | 229, 231, 240, 220; each repeats itself exactly |
| Four side by side, one thread each, the motion sensor picks (**in use**, `attempts.py`) | 238, and the whole step gives the same path to 0.0 mm when run again |

The wall is harder: of twenty attempts at R4 under four sets of rules, thirteen landed (115 to 122 of 168 agree with the motion sensor, 6 to 8 mm from
where the room's own solve has the phone) and seven did not (13 to 91, 9 to 44 mm). In a build that began with the lens's focal length for far things, 2.4 % off at
the wall, all four failed. It now begins with the focal length the first solve found for near things, and with eight attempts.

For that, pictures are numbered by name (features are stored as threads finish) and the check of each matched pair has a fixed seed. It takes about two minutes longer.

## The camera in quick turns

| | Hidden stretch of R2, 16.8 to 17.8 s, mm off, median / 90 % |
| --- | --- |
| The room behind the phone alone | 24.2 / 36.1 |
| Matching to firmly placed pictures, each match then holding the next | 1.7 / 15.4, but a wrong match can prove itself |
| Only firmly placed ones hold, new points followed between | 2.2 / 35.7: in the quickest pictures the mirror's room outvoted the wall |
| The same, wall and room told apart by which goes further along (**in use**), once | 1.7 / 19.5 |
| Twice, the second time from the better places (**in use**) | 1.8 / 6.2 |

## Again, with the mirror as more cameras (26 December 2026)

On R14, whose mirror fills the picture. The old fit threw away all 256 pictures of the mirror's side there, so whichever camera faced the glass showed black.

**The room.** The same 345 pictures without person, phone and wall, brought to one light, and one scorer for all (`out/lab/roomscore.py`, 51 kept-out frames). PSNR in dB:

| | Pieces | All | Front direct / mirror | Back direct / mirror | |
| --- | --- | --- | --- | --- | --- |
| **Brush** main, `f0c682c` (**in use**) | 194,000 | **35.3** | 36.7 / 36.4 | 34.7 / 33.4 | about a minute on an idle machine |
| Spirula Studio, `1bf5d87` | 389,000 | 35.0 | 36.2 / 35.8 | 34.5 / 33.5 | several minutes |
| My own trainer on metal-gauss | 350,000 | 34.4 | 35.3 / 35.8 | 34.6 / 32.4 | |

Brush given a folder with both a COLMAP and a Nerfstudio description made fog (20.6). With COLMAP alone it is the best. Spirula's web viewer listens on every network
interface unless told `--disable-viewer 1`; it did so for about a minute and a half before this was noticed, and nothing in its log shows a visitor.

**The person.** Kept-out frames, person alone, dB. The last column is what decided:

| | Front direct / mirror | Back direct / mirror | From the side, by eye |
| --- | --- | --- | --- |
| Old fit, mirror confirmed | 33.1 / 28.5 | 29.9 / 24.0 | good head; chest and arms of loose flakes. Other masks: not to be compared by number |
| Nodes, depth as learned | 29.9 / 25.6 | 27.3 / 25.1 | the best numbers of the four, and a torso in shreds |
| The same, its depth's spread punished | 26.5 / 24.9 | 24.8 / 25.1 | a loose sheet across the neck |
| Nodes after `stand.py` | 29.3 / 26.0 | 26.6 / 24.8 | one body; needles beyond about 60 degrees |
| The same, small discs held across the line of sight | 29.2 / 25.8 | 26.2 / 24.7 | sharper hand, specks and holes in chest and hair |
| Between the two (**in use**) | 29.2 / 25.9 | 26.3 / 24.8 | one body to about 50 degrees either side; the arm that holds the phone is a smear |

**A second recording, R3: here the older fit wins.** A dim room, skin lit pink by the screen, the phone 24 cm from the face. The nodes got 27.1 dB on the person
from the main camera and 21.1 from its worst viewpoint, under the bar of 22; the older fit, with the lenses held in place, got 30.1. By eye too: the nodes' face is streaked from
the room's viewpoint, the older one clean. So the older fit stays, and the bar chooses. It takes the worst of the four viewpoints for the nodes.

What `stand.py` cures: pictures differ on where the torso is by 12 cm (68 % width, median over 3 cm cells), 7.6 cm once each is scaled to the face, 4.0 cm after it.

**Not run.** MotionScale (`40aea6e`): needs 2D tracks and many hours for two cameras.

## A skeleton for the arms (26 December 2026)

**Multi-HMR 2** (`f066532`, NAVER, non-commercial; body model Anny, Apache-2.0). On R3 it found the person in 416 of 417 pictures, the arm that holds the phone and the hand
on the belly included, in pictures that are nearly black. 87 s for all of them on the M5 Max. Fused over the recording, joints lie 0.7 cm (median) from where the mirror
pictures have them. On a made-up skeleton the arms come back to 6 mm.

| R3, person, kept-out frames, dB | Front direct / mirror | Back direct / mirror | By eye |
| --- | --- | --- | --- |
| Nodes without a skeleton | 31.4 / 27.2 | 27.1 / 21.1 | streaked face, no arms |
| Skeleton, learned depth | 31.0 / 27.5 | 27.4 / 20.4 | whole chest, still no arms |
| and the skeleton's depth, the phone as a lamp | 30.3 / 27.8 | 28.2 / 19.8 | both arms; fewer streaks |
| and pieces flat along the skin | 30.5 / 27.8 | 28.0 / 20.0 | clean chest, mouth still smeared |
| and 400 nodes more on the face | 30.7 / 27.9 | 28.2 / 20.3 | the same |

The numbers hardly move: kept-out frames lie on the phone's path and see little of the arms. The back camera's mirror pictures (5 kept out) look into the LED's glare.

**The room there.** Brush had 63 % of its pieces hanging far in front of what depth measured, my own trainer 40 %; filtering them out leaves holes in the walls. The older fit's
room, with its own cleaning, is whole (27.4 dB), so it is used under the new person.

**The face there.** Rigid nodes smear the mouth: a smile comes out as a red blot. 400 more nodes on the face gave 0.1 to 0.3 dB and the same blot. The older fit's head, with
its own shapes for mouth and eyes, opens it, so `join` puts that head on the new body.

## The reviewer's list (27 December 2026)

A second model reviewed the code and set tests. Numbers are from R10 (12 s, 315 pictures) unless said.

**Which part of a picture is what**, on 12 pictures of the mirror:

| | Chair kept out of the person | Hands | Time a picture |
| --- | --- | --- | --- |
| Mask R-CNN + SAM 2.1 (before) | never: it is in all 12 outlines | not told apart | 0.3 s |
| Mask R-CNN's own class "chair" | 4 of 12, the mirror's frame taken for a bed in 5 | | |
| **Sapiens 2, 0.8 B** (Meta, own licence) | all 7 of the back camera; for the front one the chair is a shirt | left and right, and fingers from phone | 1.2 s |
| **Grounding DINO** (Apache-2.0) + SAM 2.1 | the front camera's 4 that show it | | 0.5 s |

SAM 3 would take the name of a thing, but its weights need a sign-in.

**Hands.** Multi-HMR 2 puts them 5 to 10 cm off. MediaPipe finds the free hand (77 of 154 pictures) and never the one round the phone. RTMW (`rtmw-dw-x-l`, 133 points) finds both; a few
pictures are wild and are outvoted. Its hands keep their place on the phone within 0.5 to 2.4 cm, which also says which hand holds it: the nearest wrist had said the wrong one three times in four.

**Where the lenses are.** With 20 000 points of the wall in the solve, a 0.2 mm prior on the distance between the lenses was overrun by 9 mm (28.5 instead of 19.5 down the phone).
Held at 0.01 mm nothing fits worse (room 0.80 px, reflections 1.10 to 1.08, codes 0.48 to 0.47) and the outline of the phone lies on the phone. Every picture of the back camera had been 9 mm off.

**Depth with the cameras known**, off half of the measured points, scaled by the other half:

| | Direct | Through the mirror | 315 pictures |
| --- | --- | --- | --- |
| Depth Anything 3, as in use | 5.6 % | 6.8 % | 32 s |
| told where the cameras are | 4.9 % (7.0 % with no scale at all) | 6.7 % | 48 s |
| Pi3X, told where the cameras are and their lenses | 4.5 % | 6.5 % | 174 s |

No gain that would show. The poses do not explain the loose room either: with stored or refined ones the same share hangs in front (0.436, 0.584, 0.680 in three fits).

**The room.** By the area it covers, 28 to 92 % of what the new fit's room shows in direct pictures hangs in front of what was measured. In five recordings of five the older room was used. So the
new fit makes the person only: 190 s instead of about 540, with the same or better person.

**Smudges on belly and arms.** Not from the colour taken over from 200 neighbours (within 6 cm only: no difference), and without it there are blotches of colour. They were pieces filmed only in the dark.
Never darker than 0.75 of what the well-lit pictures had there: hand in the mirror 18.5 to 20.6 dB, person 17.1 to 17.8. At 0.9 the direct pictures lose 0.6.

**Fewer pairs for COLMAP.** The gyroscope rules out 0 to 1 % of the pairs of direct pictures (more than 65 degrees apart): the phone faces roughly one way.

**Hair by MatAnyone 2** (non-commercial). On the pictures it is plainly better: single strands, no ceiling between them, 23 s for both cameras. In the finished scene of R7 it changed nothing
by more than 0.1 dB and next to nothing by eye: the pieces are 2 to 5 mm, wider than a strand. Not kept.

**A hand that was only guessed at** (R7: the phone goes from the right hand to the left halfway). Where the chair hid a hand, the pictures said "nothing here" at its guessed place and erased
it for the whole recording: 1 visible piece of 156. Now what is below the elbow may be there in one way of holding the phone and not in another, a hand that no picture shows in one is not
drawn in it, and what lies on the skeleton is no stray. Through the viewer: hand in the back camera's mirror 15.4 to 24.8 dB, the person there 17.5 to 20.8. Hands take the hue of the face: they had
been yellow from the screen.

**How bright you are in the glass** (27 December, found by scoring with one gain for the whole picture where before each part had its own). The front camera's mirror drew the person two to four times too bright:
against a lit room they are nearly a silhouette. The brightness had a floor of 0.35, "so that something is left to see", and the darker shadows the fit had measured were not drawn. Without the floor and with them,
through the viewer, one gain for the picture: hand 16.1 to 22.6 dB, person 14.8 to 18.1; exactly as drawn 12.4 to 20.7 and 9.6 to 16.0. No shift at all, or one gain for everything, are worse.

**An orange shirt gone brown, seen from the side.** What only the front camera's mirror shows is filmed darker, and turned into the rear camera's colours by a map fitted on places both filmed: 13,000 of pale wall, 300 of the
person. The shirt is (0.67, 0.35, 0.15) to the rear camera; the map made (0.60, 0.40, 0.28) of the front one's. On places kept out of the fit, median error of the shirt, in a dark recording and in one of like exposure:

| | shirt | rest of the person | room |
|---|---|---|---|
| every place alike, as it was | 0.143, 0.132 | 0.120, 0.141 | 0.018, 0.024 |
| one gain for each colour | 0.069, 0.102 | 0.123, 0.117 | 0.038, 0.027 |
| the same in linear light | 0.070, 0.100 | 0.119, 0.117 | 0.034, 0.027 |
| a common colour counts less (**in use**) | 0.077, 0.067 | 0.105, 0.099 | 0.025, 0.031 |

The room's loss does not show: `fit.py` makes the room. The scores through the pictures kept out move by 0.2 dB at most, either way: no picture was taken from the side. By eye the shirt is one orange with gains or with the way
in use, most evenly with the latter. Gains in linear light were not tried in the fit.

**Each camera's own exposure** (R3). Colours were matched to the rear camera, so the front camera's direct view came out far too bright. The scene now carries each camera's own gains, used when looking through it: person there
11.4 to 22.3 dB as drawn, room 11.2 to 20.3.

**Fewer rounds for the older fit** (it makes only the room and the head now): 0.6 of them. On R7 no part of the drawn scene differs by more than 0.13 dB, on R3 by more than 0.25 but for one that got better.

**The new body's own light for each camera** (R7), fitted from the light its own fit found in every training picture, three gains and a shift: 0.1 to 0.2 dB better in the back camera's cells, 1.8 and 3.6 dB worse as drawn in the front
camera's mirror. Skin is nearly of one colour, so a gain and a shift cannot be told apart. The body takes the head's exposure instead.

**The hand that comes and goes** (R3: from the left hand to the right 8.7 s in, 27 pictures of the second). It was missing from the back camera's mirror for two reasons. One way of holding was taken to last from one turning of the
phone to the next, with one hand; it now ends too where the phone changes hands. And the fit faded the hand while it was out of sight: the pull that makes unneeded pieces vanish, and the one that keeps a piece alike in all ways of holding, both
worked in the 93 % of pictures that never show it. They now act only where a piece may be seen. Pieces of that hand after the fit: 1 before, 3,873 after. Through the viewer, back mirror: hand 15.3 to 18.6 dB, person 16.5 to 17.7; every other
view within 0.2. On R7, whose hand was there already, nothing moved by more than 0.3.

**The chair, followed** (R9: a black arm lay across the phone in the back mirror). Asked for in each picture alone, the chair was missed in some, or half of it, and one picture is enough to grow a piece of it in the
air. SAM 2.1's video model now follows it both ways from the three pictures that show most of it. On R11 it adds a third to the chair's area, mostly the jacket over its back, and takes nothing away. Where no chair is in view it wanders onto
the mirror's frame or a wall; both lie outside the glass, where pictures of the mirror teach nothing anyway.

**The floor in the glass** (a bathroom, 10 s, 29 December 2026). In the mirror's view a black hole stood behind the person, though the pictures showed floor, toilet and door there and depth had them. Brush had never put a piece there: it starts from the points of the
direct pictures and grows outward, and nothing on the floor had been tracked. With points to start from where three pictures of the glass measured something (5219 beside 210,000), pieces taken for gaps went from 336 to 4574. Through the viewer, dB over the lower
body and what is round it, four moments: 14.2, 14.5, 14.1, 17.4 before, 25.3, 21.9, 22.1, 21.3 after; direct views within 0.1 over the whole picture.

**Fingers** (the same clip). Two raised fingers came out as a stump. The skeleton had them right in every picture; the outline did not: closing its gaps up to 41 px webbed them. SAM 2.1 asked again round each hand, prompted by the 21 joints, helped in some pictures and
speckled others, 43 s; keeping the outline to the parts Sapiens names costs nothing and is right in all. 400 more nodes on the hands alone changed the kept-out score by less than half a dB.
The two fingers were then apart but short and dark at the tips. With hands counting five times they are as long as filmed: through the viewer the pictures with the hand up gained 0.3 to 1.4 dB, the person's kept-out score lost 0.2 to 0.6 in three views and gained 0.1 in one.

**The turn to the mirror** (the same clip). For 0.9 s the front camera's 3D was black: the phone swept past a plain wall, under 12 points were followed, and all those pictures were left out though they are sharp. The motion sensor carries the phone's place across so short a gap (pictures laid on one another by it agree to 0.98). They now teach the room (`passing`), but only
where learned depth puts the surface well before the mirror's plane (`before_glass`), which let in neither glass nor frame. Kept-out pictures of the turn: 20 to 29 dB, from nothing; all others within 0.6 dB. The window, the shower and the side wall are there, and the room goes on all round: 72,000 pieces more from brush, 1.3 MB.

**The end of that turn.** Three flaws were left. (1) A lens showed either the room or, once it faced the mirror squarely, the reflection, never both, so the glass coming into view stayed black. Without a known wall the glass is now drawn as far as the lenses saw of its plane (`pane` in `scene.js`), behind whatever wall was filmed. The mirror's frame itself is not modelled and shows as a soft grey strip.
(2) The person came 0.25 s late: only placed pictures counted as sightings. Every outline now counts (`outlined` in `frame.py`). (3) The free view opened from the worse side, since pieces that only fill gaps counted as filmed room. Cells of the view now count from five small pieces on (`better`): the good side on six scenes of six, where counting any piece missed one.

**What nobody filmed, again.** At full size the soft grey was still a dark patch on a bright wall behind the person: it had less than half the room's light, and its colour came from a thin black rail beside it. It now takes the colour of a wider surrounding and nearly all its light, so the wall goes on softly. Better on three rooms, a dark one among them; what was filmed looks the same.

**Pictures of the viewer taken too early.** In a hidden window the pieces are sorted up to a second late, and until then stand in the last view's order: a wall seems to cover the person and the face looks torn from the side. Draw several times over a second before judging a view.

**A toilet for a chair.** Counting every "toilet" found anywhere, and dropping all chairs where those are more, failed in a dark room: a person and a phone were called one in 127 pictures of 282, and the real chair went. Only the same place under both names counts now.

**What stands before the mirror.** The office chair was cut out of the glass and painted flat on the wall, where it cannot be: it stands half a metre before it and moves across the wall with every step of the phone. In R9 that left a
black arm lying over the phone. Only what is within 12 cm of the glass is drawn on it now. With the whole glass as glass, back camera's mirror, through the viewer: R9 person 16.1 to 16.8 dB, R11 person 18.7 to 19.0 and hand 18.9 to
19.2; R10 the same; R7 and R3 0.1 to 0.2 lower in the front camera's, so these two keep the picture they had.

**The ceiling round the head** (R3). In some pictures learned depth takes the bare ceiling round a head for part of it: 3 % of the room in the middle picture, 17 % in the worst tenth. The room then grew a layer close to the camera, the first
cleaning took it away, and what was left was a hole. Whether that happened hung on millimetres in the cameras' places: never with one solve, every time with two others. Learned depth of the room under 1.6 times the person's distance now counts as
not measured. Rear room, over the same 17 pictures: 23.5 to 25.0 dB before, 26.3 to 26.9 after; with the solve that never had the hole 26.9 before and 26.8 to 27.0 after.

**The camera's movement while a picture is exposed** (after Gaussian Splatting on the Move, Seiskari et al.). There is plenty of it. From gyro, path and exposure, for a wall 2.5 m off, 88 % of the 2324 pictures of five recordings move by more than 1 px and
73 % by more than 2, half of them by more than 4.2. The rear camera's exposure is not recorded; 1/60 s fits its pictures better than half that. The prediction is right: a scene fitted the usual way, drawn as the mean of three to five poses along the
exposure, comes 0.6 to 1.0 dB nearer to kept-out pictures of the room that moved by more than 5 px. But fitting that way gained nothing clear of the
scatter between seeds. Kept-out pictures that moved under 2 px, usual fit to this one: R3 person 30.4 to 30.6 and, with another seed, 29.9 to 30.1, room 26.9 to 26.9 and 26.8 to 26.9 (five pictures); R9 person 30.4 to 30.6, room 31.5 to 31.6 (six and five),
where another seed of the usual fit gives 30.3 and 31.1. So perhaps 0.2 dB on a sharp face, where two seeds differ by up to 0.5. Over all pictures no camera's person or room gains more than 0.3 dB, the rear room of R9 loses 0.4, and the fit takes about twice as long.
Blurred pictures already count as little as a tenth of a sharp one, which may be why.

**The light on the person at kept-out instants** (R3, R9). It was never fitted there and went out as zero, so the light flickered at every eighth picture. It now comes from the pictures around it. As drawn in the viewer, at just those instants, on R3:
person in the rear camera 0.3 to 0.4 dB better, in the front camera's mirror 0.3 to 0.5 worse and the hand there 0.7 to 0.8 worse; R9 within 0.3. Fading it out more than 0.2 s from a direct
picture won back 0.1 dB at most, and was left out.

**How much of the body's light each kind of view takes** (R3, R7). At the kept-out instants of R3 the front camera's mirror comes out better with no light on the body at all: person 17.0 dB as drawn instead of 16.7, hand 15.5 instead of 14.8. So each kind of
view got a share of the light, from none to all, found on training pictures from the body's mean colour, as filmed and as drawn. For that mirror it found "all". The viewer agrees: on two other sets of as many instants, which did teach, the person there is 0.2 and 0.3 dB better with
the light, the hand 0.5 better and 0.1 worse. The loss is one of those few pictures, not of the mirror. On R7 the share left the light out of the front camera's views: person seen directly
0.3 dB better at kept-out instants and the same at the others, the hand in the mirror (five pictures) 0.1 to 0.6 better, the person there within 0.1. Too little, and not the same on both. Left out: all of the light goes to every view.

**A bilateral grid for each training picture** (Wang et al., Bilateral Guided Radiance Field Processing, Apache-2.0; R3, the room alone, as `net.py` fits it, and then Brush on the pictures with the grid's change taken off). The grids were to take up the phone's local tone mapping, so that the
room need not hang loose pieces in the air for it. They do not. Kept-out direct pictures with one gain each, and the share of the drawn room that hangs in front of measured depth:

| | training pictures | kept out | with an affine colour fit | hangs, own fit | hangs, by Brush |
| --- | --- | --- | --- | --- | --- |
| no grids, two seeds | 26.0, 25.9 | 25.8, 25.5 | 26.9, 26.5 | 0.40, 0.42 | 0.50, 0.48 |
| grids at the published rate | 27.7 | 25.4 | 26.3 | 0.43 | 0.50 |
| grids seven times as quick | 29.4 | 22.4 | 23.1 | 0.40 | 0.51 |
| the same, held to change nothing on average | 29.2 | 24.6 | 25.5 | 0.49 | 0.53 |

The more the grids may do, the better the training pictures and the worse the others. By eye the ceiling loses its shading to them: it is bare and always at the top of the picture, so nothing tells the room's own shading from the phone's. Brush's room scores the same way: 25.8 and 25.7 without, 25.5, 22.9 and 24.9 with.
One seed with grids, one recording. Whatever makes the loose pieces, this does not cure it. The room that is drawn now has 0.12 of them, scored the same way.

**The room held to the measured depth** (`room.py`; R3, R7, R9). Why a third of `net.py`'s room hung in the air: its depth loss was cut off at 0.4 of the inverse depth, just where a piece begins to count as hanging, so those pieces felt nothing.
Now the ratio of the depths pulls however far off a piece is, what hangs in front is a loss of its own, and loose pieces are set down again on measured surface while the fit goes on. Loss alone: 0.13 hangs, but 19.5 dB beside the path; with the setting down 0.02 and 22.0. Pictures
through the mirror bring fog before the lens at any weight, so only direct ones teach. "Beside" is a kept-out picture carried by its depth to a place 0.3 to 0.4 m off. The room of `fit.py` (with the rim still in it) against this one, both as packed for the viewer and with the person fitted before it:

| | hangs | kept out, direct, one gain | beside the path | viewer, rear direct | viewer, front direct |
| --- | --- | --- | --- | --- | --- |
| R3 | 0.11 / 0.01 | 26.2 / 27.4 | 22.9 / 25.0 | 24.9 / 24.7 | 21.4 / 21.3 |
| R9 | 0.00 / 0.00 | 27.2 / 28.1 | 23.1 / 25.4 | 22.1 / 22.2 | 25.4 / 26.2 |
| R7 | 0.00 / 0.00 | 28.5 / 29.1 | 26.5 / 26.6 | 27.1 / 26.1 | 24.9 / 24.8 |

The person is within 0.5 dB everywhere. By eye R9 loses a streak that hung before the blinds, and R3 most of its blotches; in R7, whose room was good already, the walls turn bumpy. It is in use. The viewer scores in the table are from before the next two paragraphs.

**Stains on plain walls** (R10: dark and yellowish spots and white specks on ceiling and wall, 1.4 dB lost in front; "scuffed" in R3, "bumpy" in R7). In the fit's renderer the same packed scene had none. The viewer sorted by nearness into 65536 steps that reach up to the lens, so 3 m away all
within 17 mm counted as equally far, and it did not sort again for turns under 0.01. The older room's faint layers (typical opacity 0.08) forgive that; solid flat pieces on one wall do not: whichever comes last gives the colour. Sorted exactly (two counts, 1.6 ms for 1.2), through the viewer, room direct front / rear: older room 27.4 / 25.4 to 27.7 / 25.4,
new one 26.0 / 25.4 to 27.4 / 25.9. An order half a degree out of date costs 0.01. **Not the cause**, each tried alone: blending in half floats instead of 8 bits (0.1 dB), the fading of pieces seen from behind, the leaving out of slivers, holes (0.02 % of the plain parts are open), rounding in the scene file (0.03 dB).
Pieces that are not pushed to solid at the end stain a little more (0.35 for 0.34 % of the brightness, the film 0.32) and are 0.7 dB worse beside the path, so they stay solid.

**The colours of a finished room in `fit.py`** went on learning at full rate: half of them moved by 0.06, one in ten by over 0.26, most of all where a piece hardly shows. R10 through the viewer, room direct front / rear: as it was 27.4 / 25.9; kept still, with the front camera's colours handed over from `room.py`, 26.7 / 23.6, because a
scene has one colour for each piece and the viewer makes the other camera's of it by a gain; the same rate, fading, 27.4 / 26.5; only the front camera's part free 27.4 / 26.6; a tenth of the rate, fading (**in use**) 27.3 / 27.1.

**All five made anew with this** (28 December, viewer with the exact order, one gain; scene of 27 December / now):

| | room front direct | room rear direct | person front / rear direct |
| --- | --- | --- | --- |
| R3 | 20.9 / 23.8 | 25.0 / 24.6 | 20.9 / 20.8, 23.4 / 23.8 |
| R9 | 25.5 / 29.6 | 22.0 / 22.5 | 26.0 / 26.4, 21.7 / 21.5 |
| R10 | 27.7 / 27.3 | 25.4 / 27.0 | 21.7 / 21.4, 24.4 / 23.5 |
| R7 | 25.1 / 27.6 | 26.6 / 26.5 | 27.6 / 27.2, 23.7 / 23.5 |
| R11 | 25.3 / 26.9 | 30.6 / 30.4 | 24.9 / 25.0, 24.6 / 24.9 |

What the rear camera loses in R3 is tone, dark things a little too dark: its colours are made from the front one's by a gain.

**Nothing cut out of the glass**, once more (28 December, the right solves, viewer, rear camera's mirror): R7 hand 20.0 to 20.7 and person 19.3 to 19.8, R9 hand 15.0 to 15.9 and person 17.5 to 17.9, R10 and R3 the same, nothing anywhere more than 0.1 worse. In R9 a scrap of the chair is measured at 7 cm, the rest of it at 13, and so
a black arm lay over the phone again. R11 has nothing to cut out. So **nothing is cut out any more**, and what found the pieces and their colours is gone from `wallside.py`. What it costs: a jacket that hangs before the mirror is missing when the wall is seen from elsewhere in the room.

**The edge of the glass** (R11 made anew: 3 cm too low at the top, a dark band under the frame, rear mirror room 15.0 dB instead of 18.2). `wallside.py` went only by reflections in the wall's own reconstruction, 149 there and thousands elsewhere. The one solve knew 10700 more, 13 % of them above that edge. They count too now: the edge lies at the frame, and in the other four recordings
nothing moves by more than 2 mm.

**The rim of shrunk pictures** (`frame.py`). `film.py` shrinks the rear camera's pictures by the lens's zoom, 6 to 11 % in R3, and repeats the last pixel around them. That rim was learned from as if filmed, and scored: without it the same room of R3 scores 26.2 dB instead of 23.3. With it left out of the
older fit, R3 gains 0.8 dB beside the path and hangs less (0.11 to 0.08), and nothing else moves by more than 0.4; R7 stays the same within 0.4.

**The viewer's score of the rear camera** was blind to the room until now: `seen.py` held pictures with the zoom taken out against a drawing with the zoom in it. Rear room of R3 18.1 dB before, 24.9 now, person 21.5 and 23.9. Earlier numbers for that camera here and in SCENE3D.md are only good for comparing with each other.

**The mirror of R7 made anew** came out 5 dB worse than in the scene of 27 December, with the old room and the new alike: the jacket before the glass was drawn over the person. `wallside.py` was not to blame: on the older solve today's gives what it gave then (0.264 of the wall's picture is glass), and so do the two versions before.
The new solve was wrong. The phone stood still through the first rear pictures, but the wall's own reconstruction had 32 of them up to 7 cm further along the wall: they show little of it but the frame, whose ornament repeats. The joint solve followed (LED nine in ten within 13.9 px instead of 2.2), and the cut-out, right for the other pictures, lay beside the thing in these.
Now `tie.py` leaves out what the reconstruction saw in a picture that it has over 3 cm, and over 4 times the usual, from where the room and its reflections have it, if those tell well (40 points). That is 32 pictures of 152 there, one each in R3 and R9, none in R10, where the room hardly tells.
Rear camera through the glass, on the same pictures, scene of 27 December / now: room 18.0 / 17.9 dB, person 19.3 / 19.5, hand 20.2 / 20.4. **Nothing cut out at all** (the glass whole): on the right solve person 0.2 better in the rear camera and 0.1 worse in the front one, the rest the same; on the wrong one it hid the fault. It went a day later, see there.
**The same ornament a quarter turn off** (R10 made anew). It runs along the frame's top and down its side alike, and `wallpath` matched the one with the other: 54 of 162 pictures came out 89 degrees off, and which of the eight attempts escaped that was luck (161 pictures right in one of eight on 27 December, 105 in the best now). The glass came out too large, the cut-out misshapen:
rear camera through the glass person 14.8 dB instead of 17.6, hand 16.6 instead of 19.8. Now matches whose features are turned over 40 degrees otherwise than the motion sensor says are taken out before (`upright` in `attempts.py`; 1 to 4 % of them). Pictures turned rightly, best and worst of eight attempts: R10 105 and 99 before, 165 and 162 now;
R9 196 and 195, 195 and 193; R3 now 163 and 159. In R7 the best has 74 pictures instead of 139, but the 32 that slid are no longer among them; the joint solve fits as well (LED nine in ten within 2.2 px). Not seen through the viewer with it yet: the scores of R7 above are from before this filter.

## The rig

**Distances smoothed along followed points** (28 December 2026; Stereo4D's track optimisation, Jin et al., CVPR 2025, CC0). Points on what moves were followed by TAPNext++ in the left pictures, three slots averaged so that the pattern goes grey. Their
distances from S2M2 were then smoothed along the ray with the paper's three loss terms, solved exactly instead of with Adam, and carried to their surroundings of the same surface. It was to replace the median over three moments in `projector/room.py`.
Truth is the simulator's own depth: `R13`, and two films of 6 s at 17 ms a slot, drawn without the encoder, of a person who leans in by 20 cm while an arm crosses. Weights were chosen on the first film only. Millimetres, median / 90th percentile:

| | first film: error | jitter | second film: error | jitter | arm alone, error, first / second |
| --- | --- | --- | --- | --- | --- |
| median over three moments (in use until the filter below) | 5.4 / 26 | 5.0 / 25 | 5.3 / 24 | 5.7 / 30 | 6.2 / 13.4 |
| followed points, best weights for jitter | 4.8 / 19 | 4.1 / 20 | 4.9 / 24 | 4.4 / 27 | 4.8 / 7.7 |
| followed points, published weights | not split | not split | 14.1 / 52 | 6.3 / 42 | 19.0 / 20.0 |
| no median and no points | 4.3 / 17 | 4.8 / 21 | 4.4 / 16 | 5.4 / 23 | 3.6 / 4.9 |

Error and jitter are of the spots told as moving, the same ones in every row; jitter is the change of the error from one moment to the next. The bar was a third off the error or the jitter. Following gives 8 to 11 % off the error and 18 to 23 % off the jitter.
On the arm alone it takes off more, but leaving the median out takes off more still, without any points: what helps there is losing the median, which spoils a narrow thing that is quick. Moving edges lie within 5 ms of the truth and
about 3 kept spots off it either way. In `R13` nothing changes: only 0.7 % of the spots are told as moving, so 10 points are followed, and the person is told to 24.5 mm. Following took 17 to 75 s on a busy machine. Left out.
Not a clean win for leaving the median out either: over the whole person, slow parts included, the worst tenth of the jitter goes from 36 to 64 mm and from 53 to 74. And the simulator's pictures are cleaner than the real cameras', where smoothing may be worth more.
The empty rooms were not run: what counts as moving is settled before this step.

**Distances from a network that sees the whole film** (28 December 2026; Stereo Any Video, Jing et al., ICCV 2025, code Apache-2.0, weights `StereoAnyVideo_MIX.pth`). It matches 20 moments at a time. Here it gave the distances of what moves and
S2M2 those of what stands still; same films, spots and measures as above, `projector/room.py` of 28 December, 20 rounds as published. Millimetres, median / 90th percentile:

| | first film: error | jitter | second film: error | jitter | arm alone, error, first / second |
| --- | --- | --- | --- | --- | --- |
| S2M2, median over three moments (in use until the filter below) | 5.4 / 26 | 5.0 / 25 | 5.3 / 24 | 5.7 / 30 | 6.2 / 13.4 |
| the network, where S2M2 is sure | 7.9 / 31 | 2.9 / 16 | 12.7 / 36 | 2.8 / 20 | 4.8 / 10.4 |
| the network, where both cameras' answers agree | 7.3 / 35 | 2.8 / 18 | 13.4 / 42 | 2.9 / 19 | 5.4 / 6.8 |

The jitter falls by 42 and 51 %, but the error grows by 46 and 140 %: steady, and steadily wrong. On the smooth parts of the person it reads 2.5 and 2.9 pixels of disparity too far, S2M2 0.04 and 0.1. The port is not the reason: known shifts of
7 to 70 pixels and a ball before a wall come out right to 0.1 pixel. Why these pictures mislead it was not looked into. Fewer rounds and `R13` were not tried, as it lost at 20. Left out.
It would have been too slow as well: about five minutes for a film of 544 by 320 and both cameras; at the real rig's 544 by 992 about 5 s a moment for one camera, so five and a half minutes before the published overlap.
It runs without CUDA: 3D filters that are one wide are done as 2D ones, four times as fast on Apple's chips. The weights cannot be loaded with `weights_only=True`, because a training schedule is stored with them; the numbers were copied out by a reader that runs nothing.
Port and reader: `out/rigbg/stereoanyvideo`; the films: `out/rigbg/truth`.

**An edge-keeping filter in time instead of the median** (28 December 2026; after RealSense's temporal filter, librealsense, Apache 2.0: a distance within two pixels of disparity of the one before is mixed with it, 0.4 of the new, any other starts anew). Same films
and measures. Averaged over a run forwards and one backwards, the arm's error falls from 6.2 to 4.0 mm and from 13.4 to 4.9, and the jitter over the whole person stays within a tenth in the median (6.2 to 6.5, 7.3 to 8.0). But its worst tenth goes from
36 to 56 mm and from 53 to 69, as it does with no filter at all, and that was the bar. Forwards only helps the arm less (4.5 and 5.3) and jitters more (7.1 and 8.6). Left out. The worst jumps are not the filter's: 85 and 79 % of them come where a spot
changes between being told as moving and as standing. Leaving those out, the worst tenth is 15 and 18 mm with the filter and 17 and 21 with the median, which hides some of the change by telling the old place for longer.

**The same filter, with gaps in the movement closed** (28 December 2026): **kept**, as `followed()` in `out/rigbg/edges/room.py`. A spot that moves in the moments before and after now moves in between too, at the last distance that was sure; before, one unsure moment threw it back
to where it usually is. It also comes to rest a moment later. Now against before: the arm's error 6.2 to 4.1 mm and 13.4 to 5.4, the median jitter of the whole person 6.2 to 6.5 and 7.3 to 8.0, its worst tenth 35.9 to 36.1 and 52.5 to 30.2, the error of the
whole person 7.8 to 6.3 and 7.2 to 6.1. The price: in the first film the arm's outline lies 3.6 kept spots off instead of 3.2. Closing gaps of two moments or four fattens the arm more and takes its error in the second film over the 5.5 mm that were allowed. Letting the distance pass from the
standing to the moving one between 0.8 and 1.6 px changes nothing that matters: the bad leaps are of more than 36 mm, and that line is worth about 7.

**Next, once there is a real recording of a moving person:** motion between the saved moments. The viewer draws the nearer of two moments, which keeps 92 % of a crossing arm in the pictures between them; moving its points along OpenCV's DIS flow kept 97 % in an experiment of a reviewer's with made-up shapes. It needs motion in the scene file, a second layer behind what moves and care where an arm moves further than its own width. Simpler, and 97 % in the same experiment: how far each spot lies inside or outside what is near at the two moments, that distance blended, and the edge where it changes sign (shape-based interpolation, as in MITK); it needs new triangles for every picture, and the nearer moment where the two outlines do not overlap. Where an arm moves further than its width, aligning the two outlines first (centre, axes, size; after Lee and Lin, feature-guided shape-based interpolation) kept 97 to 98 % intersection over union in the reviewer's simulated arms at 15 seconds, against 71 for the nearer moment; it needs the arm told apart from the body.

**Also for then:** `projector/room.py` averages three pictures for each camera alone, and their mean times can lie a few milliseconds apart, which a moving arm turns into depth. Bringing both cameras to the same three times before averaging (after Albarelli and others, phase-based spatio-temporal interpolation) took a reviewer's made-up arm from 5.0 and 5.3 mm of error to 1.1 and 1.6, with the cameras 4 ms apart; S2M2 and the thrown pattern were not part of that experiment.

**The arm that holds the phone, from the side** (29 December 2026): **kept**. In a clip in which one hand holds the phone throughout, `net` took that hand for never seen, as fewer than 15 of its 21 points scored, though it had been followed on the phone in 140 pictures.
Its pieces were hidden, grew denser against that, and gathered at the wrist: 16 to 28 thousand of 200 thousand, a pale oval before the chest. The arm ended in nothing and, filmed only in shade, looked like dirt on the shirt. Now the hand is there. Kept-out pictures, before and after:
| | back, direct | front, direct | front, in the glass |
|---|---|---|---|
| held by one hand throughout | 19.35 / 19.21 | 24.37 / 24.25 | 25.04 / 25.29 |
| hands changed (the rule changes nothing here) | 21.06 / 21.08 | 23.20 / 23.19 | 23.27 / 23.32 |

Two trainings of the same thing differ by as much. The gain is in what no picture scores: the view from the side, judged by eye at six moments. Four of nine clips had lost the holding hand in some way of holding the phone.

## Pieces no camera saw

Judged by eye on the same two clips, since no filmed picture shows these flaws.

- An orange and blue smudge on the neck, not in the film, was made of the body's own pieces. Joining head and body higher or lower only traded it for a gap at the collar.
- Recolouring pieces by how many pixels they coloured in all washed out the shirt: small pieces colour few pixels even in full view. Measured against each piece's size, the smudge goes from 0.03 and the rest stays; 0.08 is in use, 10 to 18 of 100 pieces.
- Fading the old head later when seen from the side, as the body does, changed next to nothing.
- The new person's head alone has a worse face than the old one. All of it behind the old head doubles the mouth and puts pale specks into the hair. What is left after the two rules in `join.backing`, some 6,000 pieces, closes the hair and leaves the face alone. The back of the head stays a guess.
- After a jump to another view or moment, the viewer drew one picture in the old order, in blotches. It now keeps the last picture until the new order is there: about 60 ms on an M-series laptop, and no picture is missed while playing.

## A mirror that ended too soon

In one clip the ceiling had a pale band with a hard upper edge. The film's ceiling grows brighter all the way up. The mirror was taken to end 17 cm up, where the last followed point lay, though pictures looked through it up to 28 cm; what they showed there was thrown away.

`grown` widens the glass by depth, but only where the phone's own reflection is found at about the right distance. How many times too far it is found, in the front camera's pictures:

| mirror | 5 % | half | 95 % |
|---|---|---|---|
| demo clip, frame filmed only in passing | 1.3 | 1.5 | 1.6 |
| this clip, frame filmed only in passing | 1.6 | 1.9 | 2.1 |
| gilt frame, which learned depth takes for a part of the room | 1.7 | 3.4 | 6.7 |

The limit was 1.8 and is now 2.4. The first and third mirror come out as before. In the second the glass reaches 29 cm, gaps are filled by 17,300 pieces instead of 12,500, and the band is gone. Pictures kept out of the fit score within 0.2 dB on average; the one that lost most was taken while the phone was being put down.

A cyan smudge by the door was in no picture: at the edge of what all of them show, Brush had made up a colour. A piece that fills a gap may now not have a tint found nowhere in the filmed room.

The lower shirt in that clip looks dark, and is: from chest to waist the film falls to half, the scene to 0.6. It is blurred because a finger lay over the back camera's lens, so only the darker mirror pictures show it.

## A frame filmed only in passing

As the phone turned to the mirror, the film showed bare wall, a wooden frame, then the room in the glass; the scene showed a grey smear. No picture of the turn can be placed by what it shows, `wallside` found 47 points on the wall where it needs 120, and the glass was taken to end 7 cm inside its edge.

Laid on the mirror's plane by the motion sensor alone, the pictures of the turn agree with each other to about a centimetre. Learned depth falls all at once at the edge of the glass, from four times the plane's distance to twice or less, and that line stays where it is from picture to picture. `rim.py` takes it for the edge when three pictures agree within 1.5 cm. It found three edges in the demo clip and one in the longer clip, each on the inner side of the wood. It is not tried where points on the frame were followed, as in the clip with the gilt one.

Learned depth puts a frame round a deep room too far off, up to 3.5 times. So within 6 cm of an edge what is filmed is laid on the plane whatever depth says, and farther out where depth puts it there. Before, the wall beside the mirror hung 10 to 30 cm in front of it.

The viewer cut away all that lies within 31 cm of a mirror without a known wall, the new frame too. Where an edge is known it no longer does for the phone's own cameras, and the glass ends sharply there.

With this Brush made two huge pieces of pure black, the larger about half a metre by 80 cm, low by the floor, where the film is a dim brown. A gap piece wider than 8 cm must now be within 0.2 of the brightness filmed where it lies: 13 of 37 such pieces went in the demo clip, 3 of 36 in the other. Brush differs from run to run: in the next it was 2 of 41 and 6 of 52.

## A mirror drawn too dark

Seen through the front camera the room in the mirror of the demo clip was far darker than in the film, with ragged brown clouds on the ceiling. How bright the glass was filmed had been measured only where a wall was found round it. Without one the viewer took the camera's light from before and after the mirror, when it filmed something else. It is now measured for every mirror, its tint too. Mean red, green and blue of the top quarter of the picture:

| | film | before | now |
|---|---|---|---|
| demo clip, 4.5 s | 165 151 134 | 168 144 120 | 169 156 135 |
| demo clip, 7.5 s | 160 145 129 | 119 101 83 | 157 144 126 |
| demo clip, 9 s | 150 136 120 | 100 85 68 | 148 136 119 |
| longer clip, 9 s | 84 66 43 | 79 58 33 | 98 75 46 |

The longer clip, filmed at half the light, was a little too dark and is now a little too bright.

The clouds were where ceiling filmed directly meets ceiling seen only in the glass. Between the two the room was thin, and a few loose pieces behind it, up to 20 levels too dark, made the place count as filled. What the mirror shows now also counts as empty where the room drawn there is off by more than 0.05 over some 12 pixels, a picture's exposure aside.

Tried and left out: also removing the pieces that were off. The ceiling looked the same, and single kept-out pictures of the directly filmed room lost up to 5 dB. Using the same rule on direct pictures brought nothing.

## Loose hair and a grey hairline, from the side

Of the 6,661 pieces of the new head put behind the old one, about half were thinner than 0.1 mm, and the viewer drew them as black specks; 659 hung more than 8 mm from the rest, as tufts beside the head. Both kinds are left out. The grey patch along the hairline is ceiling caught between the strands of the old head, there among skin and not hair, so the viewer's rule for bright pieces in hair missed it. In full profile the hair is still streaky.

## A shower smeared grey while the phone turns

In the demo clip the front camera first sees the shower in the glass while the phone still turns, at 3.8 to 4.1 s. Those pictures were followed too little to be placed by the room, so none of them taught it, and the viewer showed a grey smear where the film shows a glass door.

The motion sensor had placed three of them well all the same. Matched against the first picture the room does place, 0.05 to 0.13 s later, they stood 4.4 to 5.0 pixels off, in pictures 720 wide. Now a picture filmed in passing also teaches the room in the glass if

- it is no blurrier than the blurriest firmly placed picture within 0.35 s,
- at least 30 matches with one of those agree with each other, and
- in the middle they lie less than 6 pixels from where the motion sensor puts them.

The door, its handle and the light through it are there now. In the longer clip no picture passed, so nothing changed. The kept-out scores stayed within what they vary from run to run.

Matching pictures from the fastest part of the turn, at 50 to 100 degrees a second and smeared, gave 6 to 14 matches and nothing to go by.

## A line across the hand in the glass

One of these builds had a piece of room 43 cm by 5 cm and paper-thin, with its middle at the mirror's frame, where nothing was wrong with it, and its end out in the room past the phone: a fine line across the reflected fingers. Whether a piece hangs where the person or the phone was had been asked of its middle alone. When gaps are filled it is now asked along the whole of a piece longer than 5 cm.

A failed filling had left all of Brush's room in the scene, gaps or not. It now leaves the room as it was before.

## Skin left floating beside the body

A hand resting on the hip left some of its skin on the shirt and the upper arm. When the hand went, that stayed as pink patches beside the waist and under the elbow, seen from the side at any height.

Joining head and body now poses the pieces at nine moments of each way of holding the phone and hides, for that way only:

- patches less than 10 cm across that hang more than 8 mm from the rest in most of those moments, and
- small piles with hardly anything else within 2.5 cm. The one under the elbow was 21 discs on top of each other, tied to the arm by a few wisps, so the first rule alone kept it.

It hides 64 to 163 of the demo clip's pieces and up to 367 of the longer one's. The filmed views look the same.

Tried and left out: calling two pieces apart at 8 mm instead of 12. It found the pile, and also took holes out of the shirt and most of a torn forearm.

From far below, the free hand covers the face and the sleeve comes apart, so the viewer now stops at 11 degrees below instead of 23.

## A grey board behind the person, and a brown disc at the wrist

The wall behind the person is filmed by neither camera. The viewer filled it with a blur of the room at 88% of its light, and beside a pale wall that looked like a grey board with a straight edge. It now has all of the light and takes its colour from a little further round.

Tried and left out: giving the nearest wall more weight. Dark things at the edge, such as a towel, then ran into the gap.

The palm of the free hand was hardly filmed. Such pieces take the colour of the filmed ones next to them, and here those lay in deep shade: a brown disc below the thumb. Hardly filmed skin of a hand is now at least as light as the middle of its filmed part, and large pieces go 60% of the way. Shadow between fingers is made of small pieces and stays. The filmed views look the same; at 80%, with a lighter target, the back of the hand turned blotchy in them.

Two dark shapes in the shower that came with the pictures filmed in passing are no fault: they are the door's handle and a towel.

## Light patches in a dark room

In a recording made in the dark, the view from the front camera had light grey patches with hard edges where nothing was filmed. The viewer had left those places partly clear, and the light page behind it shone through. What is not filmed is now always covered, by the blur of the room alone.

## Arms that were not there from the side

The free hand hung in front of the chest, and the arm with the phone was a row of flakes. Two causes. The skeleton had the free arm's depth from guesses: the body model
puts an arm that leaves the picture on the picture's rim, and says so with full confidence. Those points are now left out, the hands in the pictures filmed directly are used as well, and the
measured depth of palm and wrist weighs more. The free palm went from 17 cm off both cameras' measurement to 1.2 cm in one clip. Joints in the glass are 0.4 cm further off for it. And only one side of the
forearm was ever filmed; the other is filled in now.

Tried and left: placing the hand by two fixed points (19 cm off); holding the arm more tightly to the measured depth (no gain); a weak pull (no visible effect); averaging the
colours beside a gap (beige and pink patches, from the wall behind the outermost pieces); the nearest filmed colour (bare skin where the sleeve is).
Where a tenth of each arm was filmed (the other clips have a quarter to a half), 7 cm left a stump at the shoulder and a hand in the air; now a gap between two filmed places is closed.
Shading the filled skin by the way it faces was no better: filmed patches of 5 cm, hidden and told from the rest, came out 8.7, 10.8, 17.3 and 15.1 of 255 off without it and 9.4, 11.0, 17.2 and 14.8 with it.
Still wrong: an arm that no camera sees for a while is a guess, and large filled places have one flat tone.

**Hair in flecks.** From beside the head was strands with the wall between them. The same filling now closes hair and neck, from the pieces of the head that is fitted by itself, brought to the skeleton's rest. Told from the
body's pieces alone the neck took the shirt's orange. The face is left out from the brows down: the skeleton's lay 3 cm before the filmed one in one clip, and put a dark band over the eyes. In the clip with
the least filmed skin a dark patch stays at the jaw, seen from the left.

**What is missing, each way of holding by itself.** Whether skin was filmed used to be asked of all pieces at once, so skin seen in one hold alone left a hole in the other: 10 % of it closed on a made-up arm, all of it now.

**Hands on the rim of shrunk pictures.** Points were left out within 12 px of the picture's edge, but the filmed part ends up to 58 px further in. `views.py` now keeps how far each place is from that edge, curved as undistorting makes it. In the clip with the most, 127 of 159
pictures had points of an arm or hand between the two. They no longer count in telling which hand holds the phone and where either.
Scores stay within 0.9 dB, mostly within 0.2, up as often as down; the holding hand keeps its place on the phone within 1.9 cm in the dim room, before 2.6.

**Filled skin past the box.** Places are stored within a box round what was filmed, and filled skin beyond it was thrown away: up to 28 % of a head's and neck's, by up to 7 cm, a gap behind the neck. The box now holds the whole skeleton.

**A camera without a record of its glass.** Where the older fit could not tell how bright one camera's glass is, nothing else measured it either. Told by drawing, the rear camera's in the dim room went from 17.9 to 21.3 dB for the
room, 18.5 to 20.1 for the hand and 16.5 to 17.6 for the person. The head there is left as it is: with the body's light the person fell to 17.4.

**A sleeve as wide behind as in front.** Circles through what was filmed of an arm, 2 cm at a time, to lay the missing skin on. On a made-up sleeve the outline was off by 2 px and not 10. On filmed arms, with 50 degrees of them hidden and
held against what was filled in, it was no better: typically 3.9 mm off against 3.1 in one clip, 2.8 against 3.3 in another, and the worst tenth 9.9 and 12.1 against 9.0 and 9.7. Dropped.

**Filled hair carried by the skeleton.** As the phone was lowered at the end of R3 the skeleton's head turned less than the fitted one, and the hair filled in behind it hung beside the face as a loop. No score showed it: the phone's cameras do not see what is filled in. It goes by the nearest solid piece of the fitted head now.

## A reflection half as bright as filmed

The page drew the room in the glass dark and hazy in one clip. Neither the light nor the glass was at fault: about 215 pieces beside the camera, far outside its picture, were smeared across all of it, up to
12000 px wide. The renderer used in training flattens such a piece as if it stood at the picture's edge, and drops those wider than the picture. The page did neither, and now does both.

| dB as drawn, frames kept out | before | same rule as in training | and light from the film |
|---|---|---|---|
| dim room, front camera, room in the glass | 12.8 | 18.7 | 20.0 |
| dim room, front camera, person in the glass | 17.3 | 16.0 | 19.3 |
| dim room, front camera, room direct | 17.3 | 23.7 | 23.7 |
| dim room, rear camera, room in the glass | 16.8 | 17.9 | 17.9 |
| bright room, front camera, room in the glass | 21.3 | 21.9 | 23.8 |
| second clip there, front camera, room in the glass | 23.4 | 23.5 | 23.8 |
| second clip there, rear camera, room in the glass | 26.2 | 26.4 | 27.3 |

The person got darker by accident before: the smear lay over them too. Their light had been measured on the head alone; the body, which the phone shades, now has its own.

Light with a free shift cost the bright room 0.8 dB, because the page clips dark pieces one by one; the shift is held near nothing.

## A whole person, instead of patches

From the front the person looked right, and from the side torn: gaps, flecks of hair, stumps for hands. What no picture shows cannot be fitted, and filling it in from beside left flat skin. `pick`, `person`, `drawface`,
`facemarks` and `dress` now start the body from a whole person that LHM++ makes of up to 15 pictures of the clip, and `net.py` fits that one to the film.

| dB, frames kept out, person, one clip | rear, direct | rear, in the glass | front, direct | front, in the glass | drawn |
|---|---|---|---|---|---|
| from the pictures alone | 21.2 | 24.2 | 23.2 | 22.9 | 0.97 |
| whole person, pieces free, 6000 steps | 21.2 | 24.3 | 23.0 | 23.8 | 0.97 |
| whole person, pieces held, 2500 steps | 21.7 | 22.9 | 23.1 | 22.6 | 0.98 |

- **The scores do not see it.** They are of the phone's own cameras. Each kept-out frame gets 50 steps on its own camera and light first. The free pieces score best and fray when seen from the side, so they are held: 4 mm, 6 on the head.
- **Skin on the shirt.** Pieces of the shirt behind an arm that lay a little off took its colour. The body keeps near its learned colour now, once that has the film's light: over patches of 12 cm, and one light for each whole hand. Over 3 cm fingers came out in the colour of what they were held before. A colour may be 0.12 lighter or darker than learned but only a fifth of that off in hue: at 0.07 in each of red, green and blue a quarter of the pieces near the wrist had turned the shirt's orange.
- **Dropped on the way to the page.** `netexport.py` left out what no picture had been taken towards, which is what the learned person is for, and moved fingers by up to 5 cm onto the phone. Neither is done to a whole person.
- **Cutting a piece in four** drew it 33 to 76 % off what it was, depending on how solid. Wider parts with less in each are 16 to 23 % off for all but the most solid.
- **A bare chest** gets no learned person: no model makes up an unclothed body, and the pictures alone make it, as before. Nor does one that cannot be told. Told by the colour of face and chest: 0.05 to 0.08 apart when bare, 0.20 to 0.48 in a shirt, limit 0.13, which every camera has to meet that got a tenth or more of the light the other got from it: one that saw a green shirt in deep shade had it 0.06 from the face. The model that names body parts is no help, it calls nine bare chests in ten clothed. What `join.py` closes on a trunk, bare or not, are gaps up to 7 cm from filmed skin, in the colours beside them. Learned head and arms on a filmed trunk covered 0.81 of the person, where 0.98 is usual.

## A shirt taken for a finger on the lens

A plain shirt has a flat inside and a rim that stays, as a finger on the lens has, and up to 18 % of the picture was thrown away. A finger is never sharp. How sharp the rim is beside the broad change of light over it: 1.1 to 1.3 for
three fingers, 2.4 for a drawn one, 3.3 and more for two shirts, 3.4 for a hard edge; limit 2.8. Measured on the rim as found, to a cell of 8 pixels, the same edge passed or not by where it lay: 0.6 or 2.6. It is taken at its sharpest within 4 of those quarter cells now.

## A mirror 7 cm away

A phone held still for five seconds before a mirror that fills the rear picture: the front camera has the face, the rear one its image, no code is ever in view and no point of the room is seen both ways. Nothing told how far the
glass is, and the solve put it at 6.5 cm; the room then had no pieces and the head's fit ended in no number. Two things tell it now.

- **The face** (`byface.py`): half way between it and its image stands the glass. On six clips where the codes or the room tell the distance it is off by 0.3, 0.8, 0.9, 1.5, 1.9 and 3.3 cm. In that one it says 18. It is given a tenth of the distance as leeway, so the codes outweigh it, and it confirms a mirror when the image lies within 12 % of its place: 2 to 8 % where the solve was right, 21 % where it was wrong.
- **The light beside the lens** has a fixed place on the phone. Let free, it came out at 17 to 18 mm across in three clips, and at 8 in this one, since light and glass can be moved together. It is held now, and the focal length kept nearer to what the phone tells.

That clip has its glass at 17 cm. The others kept theirs, with the same errors in pixels.

## Fingers before the screen they are behind

The codes on the screen say which parts of the holding hand it hides, and the skeleton was told so, but gently, and only where a clear picture showed the hand. In one clip half of the joints over the phone lay before the screen,
by up to 37 mm. Six times as strong and at all times, none do: 0.7 mm off at the middle and 3.1 at the worst tenth. The other joints are 0.1 cm further off in the pictures for it, the arms 0.2.

A learned finger is thicker than the 8 mm the skeleton allows for, so with every joint behind the screen up to 5 mm of fingertip still came through it. On the way to the page such pieces go back to the phone's surface, where a real
fingertip flattens too: 261 of 222,000 pieces, by 5.9 mm mostly. Counted are the instants at which a piece is over the phone, in every way of holding it, and after a move it is looked at again: on the page it goes with the nodes nearest to its new place. A hidden point now counts as behind only where a picture could have told: with the parts of the hand named, and away from the glare of the LED.

**Pieces cut in four: the head's once, instead of all of them and the head's twice.** 22.85 and 21.29 dB against 22.82 and 21.35, 127,000 pieces instead of 302,000, a file of 4.6 MB instead of 7.3, and the fit takes less than half the time. From the side the cheek is a
little coarser, the nose a little clearer, shirt and arms the same.

**A black watch as a brown patch.** What keeps skin from taking the shirt's colour held it also from going dark. Darker keeps the hue, so 0.6 is allowed instead of 0.12: 22.85 to 23.89 dB in the glass, and a watch where the patch was. Dark fingertips
came with it, like painted nails: what is dark at a finger's edge is the phone or the gap behind it. The hands keep 0.12, the wrist does not: the tips are clean, 23.89 to 23.69 and 24.00 to 24.24 dB, and the watch is still black.

**A frayed face from the side.** Both cameras look at a face from the front. Cheeks, nose and temples are filmed at a slant, and there the fit had every freedom: it smeared, darkened and frayed them, and no kept-out picture told, as those look from the front too.
How much of a piece was seen counts by how squarely now: from 0 at 60 degrees off to whole at 32. (First 70 to 46: it left dark spots at the temples.) Seen little so, a piece keeps to within 2 mm of the learned form and near its colour, and is taught as if not filmed. The front stays as sharp, the cheeks are clean and
the shirt loses its dark specks. In kept-out pictures it is from 0.1 dB better to 0.3 worse, over three recordings. A limit on colour alone (0.15 or 0.3) left the spots and the frayed nose. Counting only squareness, without teaching, helped half as much. Colours that stand alone among
their neighbours, painted over in the learned person, changed nothing to be seen.
Over a quarter of the body's points belong to no face and had no way out of the body, so a fifth to a third of the pieces counted as never seen squarely. They take the nearest skin's now: right, and hardly to be seen.
Holding a piece by its best single view as well, against many poor views adding up, changed nothing to be seen, for form alone or for colour too. The learned person wears no glasses and no watch, and both are thin and
mostly seen at a slant: the lesson painted them over. Round the eyes and on the forearms every view counts in full. Letting the forearm darken freely was not enough.

**Teal on a back never filmed, left as it is.** The unfilmed takes the change of colour of what was filmed nearest to it, and a rim lit by the screen's colours tints a patch of the back. Only pieces filmed squarely as the source: the hair went green.
Brightness from nearby and hue from the whole garment: teal became pink, and the hair good. Neither was kept.

**A finger on the lens, the check left as it is.** The sharpness of a rim is told less surely the weaker its contrast. A smaller constant made that even, and at once put a soft fingertip (3.13) beside a weak hard edge (3.09). As it is they stand at 2.59 and 2.70.
A weak edge that keeps its place in every picture of a hand-held film was not met in any recording.

**Less 3D instead of more.** Seen from further round than about 15 degrees, every scene so far shows guesses: both cameras film from the front. The page now opens with the film itself given depth
(SHARP, TURNED.md), 13 degrees to either side, and keeps the full scene as Around. On the three recordings looked at, faces and hands were clearly sharper there than in Around. It takes minutes and no training. What both cameras saw together is
shown as points on the real films (MATCHES.md), with the reflected camera placed by the phone's own codes.
