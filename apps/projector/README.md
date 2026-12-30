# The projector setup: two cameras beside a projector

Point it at anything: a room, an object, a document on a table, people. The projector throws a new pattern on the scene at nearly every refresh, 60 times a second, worked out from the notaries' newest signatures. Two cameras, one on each side, film it. Hashes, signatures and notaries are the same as in the phone setup; a rig recording is protocol mode 3 (docs/PROTOCOL.md, "Projected field").

<picture><source media="(prefers-color-scheme: dark)" srcset="../../docs/img/projector-setup-dark.svg"><img src="../../docs/img/projector-setup.svg" alt="From above: a projector with a camera on either side, all aimed at a scene 1 to 2 m away and connected to a Mac." width="880"></picture>

## Setting up

1. Lens caps off. Cameras on either side of the projector, screwed down, both aimed at the scene, best 1 to 2 m away: dots are read where lenses and projector are sharp, colours far beyond. Each camera on its own USB port of the Mac.
2. Projector as a second display: 1920 × 1080, 60 Hz, extended, not mirrored. Turn off its automatic keystone and autofocus: they may move the picture while you record.
3. `apps/projector/build.sh`, then open `apps/projector/build/Alethes Projector.app` and allow the cameras.
4. **Focus**: sharpen the projector, then turn each lens (zoom first, then focus) until its number is highest, and tighten the lock screws. If left and right are the wrong way round, **Swap**. Left is left as seen from behind the projector.
5. That is all. Nothing is measured beforehand: which way up each camera is is told by the projector's own light, the light is set while recording, and where everything stands is worked out from the recording.

**Record** (or space) starts at once, whatever is in view, and stops; after 15 s it stops by itself. Recordings are kept in `~/Movies/Boreal Rig` and go to the examiner by themselves.

The Mac may be locked: `open "rig/build/Alethes Projector.app" --args --record 10 --stay` then records ten seconds. The app wakes the projector and puts its window, on that display alone, in front of the lock screen (`OverLock.swift`). Nothing is unlocked. macOS has no public way to do this, so a later version may stop it; the app then records nothing and says so.

The light flickers quickly. Do not use it near anyone with photosensitive epilepsy, and do not look into the lens.

## Where the rig stands, from the recording itself

Nobody measures the rig. Every pair of cells flickers after a code of its own, known from the signatures. What one camera pixel did over a few seconds therefore names the pair that lit it (`examiner/projector/online.py`).

- Pixels that follow a pair's code give thousands of points seen by projector and both cameras. `calibrate.solve()` turns them into the places, directions and lenses of all three.
- Plain picture matches between the two averaged pictures (SIFT) hold the rest of the room, which the pattern does not reach. The fit tries all its starts again once the whole room is in it: started from the first rough rig, which had seen a jacket only, it pulled a wall from 5.3 lens distances to about 2.
- On far, blurred walls no single pixel says enough. There the whole recording is added up along the line on which each pair's light can show.
- The delay comes out as well, for every dot by itself: the projector draws its picture and the cameras read theirs in stripes over many milliseconds, so one frame holds parts of two patterns.
- What moves agrees with no code and is left out. The room, or a chair, has to stay in view. When too little stands still, or a camera's picture is almost black, the examiner says it cannot tell.
- Whoever moves for the whole recording leaves little that stands still. So the codes are also looked for in pieces of 2.5 s, and a spot counts when both cameras have it in the same piece. 150 shared spots are enough to begin with.
- A face is judged only where the projector's picture covers 60 % of it, by a rig that is known well, in two cameras that both follow the pattern. Light that ends at the chin of somebody who stands says nothing about the face.
- It never holds its own poor rig against a recording. Good fits end within 0.05 of a cell and a few millimetres of where they began; beyond 0.08 or 25 mm the cameras' disagreement proves nothing. "The pattern was not found" is said only when no pixels follow the codes at one and the same delay, stretch after stretch.
- It gives a faker nothing new. A measurement came from the recorder's side too and was never proof of anything; what is judged is whether the bits of patterns that were not used for a surface come out right on it.

## What the examiner checks

| Check | How | What fails it |
|---|---|---|
| The pattern | A surface is found from the slots around a slot; on it, each of 16,200 spots of that slot is right or wrong. Guessing gets half. | A replay, an old recording, one camera replaced |
| One scene | Each camera alone measures the scene against the projector. Both must find the same one. | Pictures edited without the right geometry |
| The light reaches the scene | Colour patches as wide as sixteen dots change every 200 ms. Every place in either picture is held against them (`tints.py`), and must follow one better than any does by chance. | A replay |
| Nothing is missing | Where the light is found all around a place, it must be found there too, unless the room in 3D says that something throws a shadow on it (`tints.holes`). Asked only where the distance of what surrounds the place is known; when that could not be worked out, the check stays open. | A screen, or anything pasted over the picture, down to between 6 by 10 and 8 by 12 % of it |
| No gap in the dots | Where dots are sharp all around a place, that place must have them too (`tints.gap`). Up to 0.012 in real rooms, from bare shiny floor and dark corners; 0.037 with a face pasted over, 0.16 with a screen; the limit is 0.02. | A part that was smoothed, generated or painted over, even with the right colours |
| Real depth | Where the two cameras see each patch gives its distance. The dots do the same, finer, for what is sharp. The scene must differ from any smooth sheet, flat or bent. | A picture of a scene that fills the view |

The verdict rests on these and on the signatures. The viewer's **Confidence** view colours each camera's picture over stretches of about 5 s, so it does not vouch for each single picture. Green is lit as issued. Yellow is not lit, as in a shadow or on something black. Red is missing light that nothing explains, in a stretch with enough of it. The verdict takes the middle over all stretches, so red in one alone does not count against a recording: one honest recording has it. Darkened is whatever is unlit up to the picture's edge, mostly what lies beside the projector's picture; the cameras stand on either side of the projector, so that part differs between them.

On a real recording with still pieces pasted into both films, those of 20 by 30, 10 by 15 and 6 by 10 % of the picture count as missing light; one of 4 by 7 % is seen in the Confidence view only. In the simulated scene 8 by 12 % is found and 6 by 10 % is not. Honest rooms leave smaller holes, where a shelf stands before a bright curtain for one.

A place that is over four times brighter at one time than at another within a stretch does not count: a moving head shows hair and the wall behind it there by turns, which looked like missing light in three honest recordings. Of 18 test copies with stills and moving pictures pasted into both films, 10 by 15 and 6 by 10 % of the picture, 16 count as missing light. A small moving picture on a jumper is no longer noticed. A head covered by its own film played backwards never was by this check; whether another one notices has not been tried.

What that leaves open: a piece that is lit again with the right colours in time is found only where the dots are sharp around it. A pasted piece that touches the edge of the projector's picture counts as the edge, one that touches a shadow as part of the shadow, and one darker than a quarter of the usual brightness as something black. Somebody who moves all the time leaves holes too, and then the examiner cannot tell. A wall is as flat as a picture of one, so a scene that is flat never counts as fully confirmed. A monitor, a window or something black in the scene swallows light just as a pasted piece does; the examiner says so and accuses nobody. A picture held up in a real room is a real recording of a picture.

The colours are followed in stretches of about 5 s, and a place is held only against the patches that lie on its own line of sight, which the rig's geometry gives. For somebody who moved all the time that raised what could be followed from 12 to 37 % of the picture; replays stay at 1 %.

On real recordings of a room, 45 to 53 % of the picture followed the colours, the wall and a chair among it; the dots alone had proven one jacket, because the rest was out of focus. A replay: none.

## When somebody is in the picture

Extras, shown and never counted. A poster on the wall has a flat face, and the room it hangs in is as real as any.

| Check | How | What fails it |
|---|---|---|
| Light on the face | The pattern must be on the detected face as on the room. | A display, a face pasted in |
| A solid face | The face must differ from any flat or bent sheet by more than 3.5 mm. | A photo, flat or bent |
| Detectors, head, skin, pulse | See below | |

The dots are fine and fade out of focus, on a real face too: in a daylight recording with the projector focused on the knees, none was left on the face. So a face without dots counts as one that takes no light only if the colour patches miss it as well, or if the dots can be read on the chest right below it (`tints.on_face`, `under`). The patches cover 56 to 97 % of real faces and at most 21 % of a pasted one; a smoothed face keeps the colours and is told by the chest.

It does not prove who somebody is, and a good mask has a head's shape. Someone who can redraw both cameras' pictures with the right light on a full 3D model, within the time the signatures leave, is stopped by nothing here but that time.

## Files

`apps/projector/` the Mac app. `examiner/projector/` the pattern, calibration, examination and a simulated rig. `examiner/projected.py` what the server and the viewer do differently for mode 3.

Without the hardware: `examiner/projector/sim_maps.py` draws a scene, `AlethesProjector --simulate MAPS --out DIR` records it through the real notaries, `examiner/projector/test_attacks.py WORK` examines a person, a knock and six attacks (`RIG_KNOCK=1`: all of them on a rig that was knocked after it was measured); it needs `examiner/projector/models`. `test_tints.py` and `test_face.py` take a second and need nothing. `AlethesProjector --check` tests the drawing, `AlethesProjector --list` shows cameras and displays.

## What the first real rig taught (ELP-USB4KCAM30H, EXTRAVIS projector, 27 December 2026)

- The cameras' 60 is 60.00024 frames a second. Asking for exactly 60 throws inside AVFoundation and leaves the app broken until something touches it.
- Their manual exposure is mode 4, not 1: mode 1 is accepted and ignored. Exposure counts in 4 microseconds; frames stretch once it is longer than a frame.
- Uncompressed 1080p does not reach 60. The compressed formats do.
- A stream sometimes starts damaged and stays so until it is stopped. The app counts frames all the time and starts such a camera again.
- Cameras may stand level or on their sides: the projector's light tells which way is up.
- Light reaches a camera frame about 100 ms after its pattern was chosen. The proven time includes it.
- Folds and shine agree with any pattern in about one place in eight, so a slot is judged against the spread of the wrong ones, not against zero.
- Measuring needs no ruler. The app says 25 cm whatever the truth; the examiner takes the real size from the face, whose box is 18 cm tall on an adult. So nobody can make a picture look deeper by claiming a wider rig.
- `--probe FOLDER` tests a rig: light, exposure, delay and a picture of each view. `--check-window` sweeps a pointer over the window.

### Why a measurement needs to see far, and a hint

Two cameras side by side can trade how wide they see and where they point for depth. The first measurement used only what was in focus, a jacket. It was right to 0.07 pixel there and put the wall behind it 27 times as far away instead of three times.

- `calibrate.py` also uses the wide stripes wherever the narrow ones blur, so walls and furniture count.
- Even then, rooms of very different depth fit to within 0.003 pixel. `guess.py` asks MoGe-2 how deep the unlit picture looks and how wide the lens saw it. That decides between them and is held loosely; the pattern does the rest. Three measurements then agree to about 3 % on the zoom, with the wall 3.2 to 3.6 times as far as the jacket.
- One recording can still settle on lenses whose middles are 250 pixels off, with the room at less than half its depth, and its dots fit as well (two of six did). So the examiner remembers what the last recordings by the same two cameras said of their lenses (`work/lenses.json`, `projected.Lenses`) and holds them. Three recordings of one room then put its far wall at 4.16, 4.17 and 4.22 m, where two of them had said 2.7 and 3.4; the scale comes from a face. Lenses that turn out not to be these are dropped. A new pair of cameras has no such help in its first recording.
- Checked by what the fit was not told: the wall comes out flat to 3 mm, and meets the floor at 86.5 degrees. Depths far behind the subject are therefore good to several per cent, not better.
- `RIG_GUESS=0` turns the hint off, for simulated pictures.

### The whole scene in 3D

`room.py` matches the two cameras with S2M2, a stereo model, on the measured geometry. On the jacket it differs from the projector's own measurement by 0.36 % (median). Where only one camera sees something, its distance is the model's estimate. What stands still is matched on the whole recording averaged, where patterns and noise cancel out. Matched moment by moment, a bare wall sways by several per cent with each new pattern. So a new distance is believed only near a place whose brightness or colour the thrown pattern does not explain: there something moved. In two empty rooms 17 and 30 % of the spots shifted between two moments before that rule, none after. A thing that moves without looking any different, such as a plain sheet pushed back, would be shown standing still. Pieces of surface that the two cameras mostly cannot confirm, such as a dim plain ceiling, are left out. No check rests on any of this; it is for looking at.

The models are in `examiner/projector/models`: S2M2 (code and `CH192NTR2.pth`) and MoGe-2 (code and `moge-2-vitl.pt`), both needed wherever recordings are examined. Both are for non-commercial research.

### Mount the cameras level

The ELP's pictures are 16:9 in every mode; its 640 × 480 is a cut-out of the same picture, not a taller one. Mounted on their sides, both cameras together see about 38 to 49 % of the projector's picture; level, 81 to 86 % (computed for the lenses as zoomed on 27 December, 0.8 to 2 m away). The app and the page take either. After turning a camera, press **Measure**: it finds which way is up.

### Where the time goes, and what was cut

`--lab FOLDER` (with `--only ways`, `own`, `projector` or `camera`) times slow flashes.

| | |
|---|---|
| The Mac's own screen, seen by the cameras | about 87 ms after it was asked for, so most of the delay is inside the cameras |
| The projector, sent on time | about 105 ms |
| The same through macOS's synchronised display | 121 to 140 ms: it holds each picture for a refresh or more |

- Pictures are therefore sent unsynchronised, and chosen 1 ms before the refresh they are for. Each is drawn as soon as it is worked out, on a queue of its own.
- Sent at every refresh, macOS queues pictures and never catches up: 16 to 47 ms. The app sends one only when the last has appeared, and otherwise skips a refresh, about one in five. Then a picture appears about 2 ms after it is sent.
- A new pattern comes every 17 ms instead of 33 or 50. Projector and cameras draw and read in stripes, so one frame holds parts of two patterns. The examiner knows each dot's own delay and reads every part against the pattern it shows.
- Each dot is compared with how its place usually looks, and part of the frame before is taken off, one number for a camera. On test clips that took bits read right from about 80 % to 93 %. Without it 17 ms was refused.
- Exposure is 8 ms instead of 16. It does not shorten the delay, but fewer dots mix two patterns.
- Frames go to the encoder before they are turned upright; the file says how to turn them. The encoder's plain mode at a high pace takes 5.4 ms against 6.7.
- **A projector that has just woken is slow, and stays slow.** Mine showed each picture 135 to 140 ms after it was asked for, two refreshes later than it can, for as long as we waited. The cameras saw the Mac's own screen as early as ever, so it was the projector. Starting its signal again, another refresh rate and back, brought it to 120 and then to 100 to 108 ms, once at the first try and once at the eighth. From there no restart ever slowed it again (18 of 18). The app measures the delay when it opens, and before a recording only if the projector has slept, from the coded pattern itself: it swaps neighbouring dots in one half of the picture and then in the other, which makes nothing brighter or darker and also tells which way up the cameras are (`Signal.swift`). It restarts the signal only after the projector has slept, twice at most: each restart leaves the room dark for about five seconds. Once a white picture with rings and corner marks, which looks like the projector's own focus test, appeared soon after one, in the middle of a recording.
- After a second of sleep the projector once stayed dark for good while the Mac took it for awake. The app notices that no camera sees its light. When the Mac is locked it sends the displays to sleep and wakes them.
- The camera's format makes no difference worth having, 640 × 480 to 1440p, compressed or not. A lower delay needs another camera. These stop at 60 frames a second, and their eight settings of the maker's own are not documented.
- Changing the projector's signal while the cameras run damages their streams.
- Proven time, typically: 192 and 212 ms at first, then 143 ms, now 121 to 130 ms: about 2 for display, 100 to 110 from there to the camera's frame, 13 to encode and hash, 1 to sign. The same room took 162 ms while the projector was slow and 128 and 130 ms once its signal had been started again.

## What else is asked about the person

`projected.person()` gives both films to the checks a phone's recording gets: the deepfake detectors, the head's shape from its movement, blinks and pulse, the skin. The lens is the one the examiner worked out. None of them was calibrated for a face in the projector's light, so they are shown and no verdict rests on them. The detectors get the films as they are: on the first recording of a person, averaging the pattern away raised the best one's score from 0.83 to 0.95, where its limit is 0.88, because it smears whoever moves.

Which way up a camera is mounted is told by the projector's light, when the app opens and before every recording. Faces no longer turn anything: one odd sighting once laid both cameras on their side.

## Running the examiner

A recording takes a few minutes and up to about 21 GB. `projected.watched()` starts an examination again when it was killed or used no processor time for three minutes. `shape.let_go()` hands back what PyTorch keeps for nobody, and `shape.MOST` caps the distances tried along a ray: a normal rig asks for about 200, one that was still guessed badly asked for thousands and reached 48 GB.
