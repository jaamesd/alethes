# The scene in 3D

`scene3d.py` rebuilds what was filmed: the room, which stands still, and the person, who moves in it, over the whole
recording and from both cameras. The viewer shows it from a place in the room, with the phone drawn where it was.
It is for looking at; no finding rests on it.

What was not filmed of the room is left out and shows as empty. The person is made whole: what no camera saw of them
is a learned model's guess, and the page says so. Without that model's person only skin and hair beside what was
filmed (step 9) are filled in, which only views from beside show. Elsewhere learned models only say how deep and which
way a filmed surface lies, and every colour comes from the recording. Where the examination calls the face flat, none
of the head models are used, so a photo stays flat here too.

## How

Programs in `scene/`, run in this order by `scene3d.py`. Each reads the files of the ones before. After step 5 there are two ways to go on.
**Both cameras as one rig** (below) comes first, then the older fit, steps 6 to 8, and the two are joined. The older fit is the whole scene where the examination
called the face flat, or the rig's scene fails, comes back under 17 dB on kept-out frames or draws less than 70 % of the person in them. Where the older fit fails, the rig's scene is shown alone.

### Both cameras as one rig

The phone has a camera on each side, so in front of a mirror nearly every instant shows the person twice: directly, and in the glass.

1. **`parts`** says what each point of the person in the mirror is. Sapiens 2 (Meta 2026) tells hands, hair, face and clothes apart, 1.2 s a picture. Grounding DINO and
   SAM 2 find the chair they sit in, and SAM 2's video model follows it, with what hangs on it, to the pictures in which it was not found: every outline of a person took it in, and the body came out black. Asked for a chair alone, Grounding DINO takes a toilet for one. So where it finds a chair it is asked for both,
   and what then goes by the other name in the same place belongs to the room. **`views`** makes every picture an ordinary camera in the real
   room. A picture of the mirror is turned over and its camera put behind the glass. What is nearer than the glass, the chair, the phone and the LED's glare teach
   nothing; fingers on the phone do. Gaps in an outline are closed, for hair and cloth it missed. That also webs spread fingers, so where Sapiens names nearly all of the person
   the outline keeps to its parts, and only strands of hair may lie outside them.
   **`room`** then makes the room alone, from the pictures that show it directly, and `fit` below puts the person before it. Every piece is held to the measured depth: the drawn
   depth is pulled to it by its ratio, however far off it is, the points matched across pictures counting apart; what hangs in front of it is a loss; and every 400 steps the pieces that
   several pictures measured something behind, that no two measured, or that stand between phone and head are set down again on measured surface, where the pictures come out worst.
   A picture's depth counts as far as the others agree with it. Pieces end solid, so what shows of a wall hangs on their order: the viewer sorts them exactly (`sorter` in `viewer/scene.js`). A finger over part of a lens is found by `film.py` (`on_lens` in `frame.py`) and no step learns from what it covers. Pictures of a quick turn, too plain to place, come in by the motion sensor when fixes lie within 1.6 s round them (`passing` in `frame.py`). When it fails, or with `ALETHES_HELD_ROOM=0`, `fit` makes the room as before. What it gained and where it did not: TRIED-3D.md.
2. **`stand`** finds where the body stands. A learned depth has the head up to 15 cm from its tracked place, each picture differently. Each gets one factor from
   the face, then all are laid onto each other, the body going rigidly from the shoulders down.
3. **`bodies`** asks Multi-HMR 2 (NAVER 2026, non-commercial) for the body in every picture, 0.2 s each. Its hands are 5 to 10 cm off, so **`hands`** has RTMW (OpenMMLab,
   Apache-2.0) mark arms and all 21 points of each hand, 0.15 s a picture. **`bodyfit`** makes one skeleton of them for the whole recording: joints
   where the pictures have them, eyes on the tracked eyes. The hand that holds the phone is the one whose points stay where they are on it, over all pictures, until the phone
   changes hands (`changed_hands`); its fingers are kept on the side of the phone they are seen on, at most 45 mm off it. Wild points are
   outvoted, and every joint of its fingers keeps one place on the phone. **`lay`** draws that body into every picture: below the
   neck the depth is the skeleton's (the learned one was 8.6 cm off there, median, in R3), and only skin that two pictures show is kept. The model says how the
   body bends, never what it looks like. Without `.venv-body` the body goes as one piece from the shoulders down.
   **A whole person to start from** (`pick`, `person`, `drawface`, `facemarks`, `dress`). `pick` chooses up to 15 pictures by itself: sharp, unlike each other, with everything but the person cut away, and the head
   too where the phone hides much of it. LHM++ (Alibaba, code Apache-2.0, weights non-commercial) makes a whole person from them. `dress` lays that person on the skeleton at rest, limb by limb and finger by finger, and turns, sizes and draws its
   head to the 468 face marks measured in the film. **What no picture shows, the back and the far sides mostly, is then this model's guess**, no longer a flat fill. Nothing is made up below the lowest skin that was filmed, nor below the hips. Where
   the chest was filmed bare, or cannot be told, there is no learned person. A face the examination found flat gets none of this. If a step fails, or without `.venv-person`, the body is made from the pictures alone, as before.
4. **`net`** fits the person as Gaussians carried by 1700 nodes, 400 of them on the face and 400 on the hands, each with its own path and held to its neighbours, drawn with metal-gauss
   (MIT). They start where the skeleton takes them, or as the whole person above, whose pieces may then move 4 mm (6 on the head) and take on a little other colour; from random sides a copy of that person
   as it came holds what the cameras never see. Hands count five times in the pictures
   (`hands_in`): one is a hundredth of a picture, and at the weight of its size its fingers run together. The cameras' colours are matched on places both filmed, a common colour counting less for each place than a rare one. The phone lights the person as a lamp in their hand
   would, by slant and distance. Only the person is fitted, before the pictures as they are: a room of its own hung loose in all five recordings.
   A hand that no picture of a way of holding shows is not drawn in it (`hands_shown`). The one followed on the phone always counts as seen: most of its fingertips are behind the phone and never score. What is hidden may not
   grow dense, or it shows after all. An arm held out is often filmed only in its own shade, in the glass. `netexport` gives such nodes a gain (`nodes.fill`) that brings bare skin to three quarters of the face's brightness, and the viewer
   uses it in the view from the side alone; the cameras' own views stay as filmed. From the side a body's pieces also fade later than the room's, as long as the view is not from behind.
5. **`netexport`** writes the files. Below the neck a piece takes its hue from the well-lit pictures, and is never darker than 0.75 of what they had there: a near-black
   one was only filmed in the dark. That hue is an average over neighbours that are alike in colour, or a neck takes on the shirt's; pieces fitted in good light stay as they are,
   with the folds of the cloth. The older fit runs beside it, and **`join`** makes one scene of both: the older fit's room and head, whose mouth and eyes open, on the new
   body, which has arms; the bones of the nearest skin say which piece is which. Only where the older fit has nothing to show does `net` make a room too, with **Brush**
   (Apache-2.0), and `glassmap` a flat mirror.
   A piece that hardly coloured any picture, under the skin or behind a limb, has whatever colour the training left it: `net` counts how many pixels each
   piece coloured (`shown`), and below 0.08 a picture for each square millimetre it takes the colour of the seen pieces next to it. From the side one looks
   between the strands of the older head, so the new one's hair and ears stand behind it there (`person.back`, last among the head's pieces): only what lies under the older
   head or beside it, and nothing paler than its surroundings. The two phone views do not draw them.

`seen.py` scores the scene as the viewer draws it, at instants whose colours no step learned (`split.py`: every eighth, for both cameras and every step). Nothing is fitted to such a
picture but one gain per colour. The viewer zooms with the lens; for the score that is left out, as the pictures have it taken out. Both are brightened as the real one needs, or a dark picture would score well with nothing drawn.

A mirror is believed when points filmed both directly and in the glass give its plane (`bothways`): 60 points and 300 looks, the plane from one half missing the
other half by under 2.5 px. Before, only what was followed on the wall beside it counted, so a mirror that fills the picture was thrown away with all it showed.

### The steps

1. **Pictures** (`film`, `marks`). The sharpest instant of every fifteenth of a second from both cameras, face marks,
   and rotation and gravity from the motion sensor. The face finder knows upright faces only: where it finds none, `marks` turns the picture upright by
   gravity and looks again.
   `codes` finds the corners of the phone's own QR codes in the mirror and the LED's spot, where there are any.
2. **Who is where** (`people`). SAM 2.1 (Apache-2.0) and Mask R-CNN (torchvision, BSD) outline people and phones.
3. **Where the phone was** (`path`, `tie`). Four attempts run side by side, each on one thread so that it repeats itself, and the motion sensor picks (`attempts`). COLMAP matches the room over both cameras' direct views, one picture
   after another; only if that places under 60% of them, all at once. Views in the
   mirror are flipped and placed against the same room. One adjustment then ties pictures, reflections, gyro and
   accelerometer together, in metres, with both lenses and the mirror's plane. The codes' size on the screen is known, so
   they and the LED fix how far the mirror is and where the screen sits beside the cameras. The adjustment also finds how
   long each camera takes to read a picture line by line, and allows for the up to 7 ms between the two cameras' pictures.
   Where the back lens sits from the front one is held to what this phone model has (15 mm across, 19.5 down, 8 behind). In a large dim room (R3) the
   pictures alone put it 46 and 43 mm off, fitting no better, and the person came out 3 cm beside where the glass shows them. Other models: found by the solve.
4. **Where the head was** (`head`, `track`). From the face marks. Where the face is partly out of the picture, hair and
   ear are followed from good frames whose depth is known. A pose more than 75 degrees from most of those within 1.5 s
   is dropped: marks drawn on a chin give a head upside down. A face over 22 % of the picture's height is the person
   filmed directly, even before a wall that nothing else shows; a reflection is never that large.
   Where only the glass shows the face, `head` finds it through the mirror, if the mirror is confirmed: marks renamed for a face the other way
   round, those behind the known phone left out. That is 3 to 5 cm off, against direct views of the same moment, so the head is carried over between the
   direct views and moved only by what goes beyond that error. Tried on direct views hidden for 2.4 s (R1, median / nine in ten): carried over alone
   9 / 58 degrees off, the glass alone 8 / 16, both 8 / 12; R2 5 / 9, 15 / 29, 5 / 9. `carry` keeps these moments when later steps find the path anew.
   Where the phone hides the face in the glass too, but parts of the person are in it, they stand in one place before and after, and the outline does
   not contradict it, they are still drawn there (`stays`); found so five times or more between two direct views, they are drawn all the while. Nothing is
   learned from those moments.
5. **Surfaces** (`depth`, `scale`, `headmodel`, `shape`, `refine`, `relief`). Depth Anything 3 (Apache-2.0) for the room,
   brought to metres by matched points, by a line per frame, or by a plain factor where fewer than 30 points were
   found or the line would set a nearest or farthest distance for the whole room. A frame that is still more than 15 % off
   has no say in the room. For the head, ICT-FaceKit (MIT) is fitted to the marks for pose and expression, and DAViD
   (Microsoft, MIT) gives each frame's surface direction and soft outline, hair included. Added up, those are
   each frame's own depth.
   `reflected` outlines the person in the mirror, prompted by where the geometry says they must appear.
   **The wall.** A still room in a still mirror is a still scene behind the wall, so `wallpath` runs COLMAP on the pictures of the mirror's side as they
   are, the person masked. `tiewall` then repeats the adjustment with the wall's points as things seen directly and the points behind it
   as things seen in the mirror, and keeps the answer only if the room, the reflections and the codes fit as well as before. Each step of the adjustment
   solves for the points one by one given the phone's path, then for the path (`stepped` in `tie.py`): the same answer in a sixth of the time. The mirror's frame has the same ornament along its top and
   down its side: matches turned otherwise than the motion sensor says are taken out first (`upright` in `attempts.py`). A picture that shows little but the
   frame can slide along its ornament, which repeats: where the room knows its place well and `wallpath` has it over 3 cm elsewhere, what it saw on the wall is left out (`slipped` in `tie.py`). A lens zooms in by about
   1 % when it focuses on the near wall. Newer recordings say so frame by frame (`focal` in capture.json) and `film` evens the pictures; for older ones
   the adjustment finds one factor per camera and `even` evens them, the outlines and the parts of the person with them.
   Where neither a code nor a point seen both ways tells how far the glass is, the face does: it stands half way between the face and its image (`byface.py`).
   A picture that is made smaller so has a rim that was never filmed, its last pixel repeated: about 27 px at the sides and 48 at top and bottom of 720 x 1280 for the rear camera of R3. It teaches nothing, neither the room nor the wall's own picture (`frame.py`). `wallside` finds
   the wall's plane and the glass's edges, blends one picture of the wall at 0.8 mm a pixel, and takes for glass whatever a reflection was seen through, by its own points and by those of the adjustment. Pictures from quick turns, which the wall's reconstruction leaves out, are laid by the solve; one placed only by the other camera must first
   agree with wall already known. Where no frame was tracked (under 30 points) and at least half the pictures, and no fewer than 8, put the phone's reflection at about the right depth (under 2.4 times too far), the glass reaches as far as pictures have something well behind its plane
   (`grown` in `scale.py`). An edge that three pictures swept across is measured (`rim.py`); the frame and wall past it are laid on the mirror's plane, also from pictures only the motion sensor places. Those teach the room in the glass too, where matches with a firmly placed picture beside them confirm their place (`glance.py`). Learned depth alone is not enough: it puts a gilt frame as far off as the room in the glass. Nothing is cut out of the glass, whatever hangs or stands before it:
   how far out it is cannot be told well, and laid flat on the wall it came to lie over the person. So a jacket on the mirror is missing when the wall is seen from elsewhere in the room.
6. **Fit** (`fit`). With a room of its own, or before the one of `room`, whose pieces then stay where they are while their colours settle, slowly, with this fit's light. Two sets of Gaussians drawn with metal-gauss (MIT), 30 looks at each picture (8000 to 14000 steps), both cameras together, each with
   its own colour offset and its own light in every frame. The person turns with head and shoulders and has up to 24
   small movements: up to 10 of the face from the head model, 14 free ones for hair and cloth. The free ones are held back from
   imitating the head's own turning.
7. **Cleaning.** The room of `room` only has its gaps filled, as below. In one of `fit`'s own, pieces go when they hang in front of a measured surface, stand alone, or sit between a camera and
   the person it filmed. A piece with nothing behind it stays, unless most frames that measured the place contradict it. Pale pieces between strands of hair are made
   see-through.
   Then the gaps are filled (`fill` in `fit.py`, `brush.py`): Brush (Apache-2.0) makes the same room from the direct pictures, the glass turned over, and the
   cameras as the fit left them. It grows outward from its first points, so what only the mirror showed gets points of its own where three pictures measured something (`glimpsed`). Its pieces are taken only where something was filmed, the room is empty (or, as the mirror shows it, clearly of another brightness than was filmed), and two depth
   measurements confirm them. TRIED-3D.md has why its room is not used whole. Without the program the gaps stay.
8. **Export** (`export`). 30 samples a second. The room is kept at one brightness: how bright it came out in a frame is
   the camera's exposure, which is taken off the person too, so what stays is the light that fell on them. Every eighth frame is kept out of the fit for the score, so its movement and
   light come from the frames around it. Seen through one of the phone's own cameras the glass is as bright as it was filmed: the room by a factor and a shift from its points filmed both ways (one factor alone is 25 to 60 % further off), the person by the light found in the fit, each with its tint. This holds for every mirror, with a wall found round it or not. Loose pieces near the phone's path and apart from the body go, and odd colours
   in the hair take the tone around them.
9. **Joining** (`join`). Two things are made last, from the finished scene. Skin and hair that no picture showed are filled in (`healed`) within 7 cm of skin that was filmed, along an arm between any two places that were, and all round the head, for each way the phone is held, but never on the face: it lies on the
   skeleton's skin, takes the middle colour of the same limb at the same height, and is drawn only when one looks from beside, never through the phone's cameras. On the head it moves with the head's own fit (`on_head`): by the skeleton it was left hanging beside the face wherever the two turned differently. And
   the light in the glass of the room, and of the body, is told by drawing each through it and holding that against the film (`inglass.py`), in place of the export's guess from its points.

Frames whose depth is tied to the room paint the room. So do frames in which at least eight room points place the camera
though the learned depth did not fit: they give colour, not depth. Learned depth also takes the bare ceiling round a head for part of it, so what it puts
less than 1.6 times as far as the person counts as not measured (`beyond` in `fit.py`). The others count for the person alone. Where matched points
are missing for a moment but the face is seen, the head is taken to have stood still and the phone is placed by it, for up to
three seconds.

The mirror's side paints the room only where no picture showed it directly and two measured depths confirm it: let in everywhere it costs the
direct views 1 to 3 dB (TRIED-3D.md). While it teaches the person, the room is not touched. It helps to find the phone's path, and shows the person
where at least 5 % of the things followed there agree with where the mirror was put. That share says that the path is right, not the mirror; room points
filmed both ways do: the plane found from half of them misses the other half by about 1.2 px, and is within 1 cm of the solve's (`out/glass/mirrorcheck.py`).

The same 5 % decide whether the reflection counts as a second view of the person: while one camera films them directly, the
other sees them from the mirror's side. It gives the chest and the hand that holds the phone. The hand is built as one
surface fixed to the phone and shown only while it was seen; the upper arm is left out, because nothing filmed says how it
bends. The viewer draws the codes the phone really showed at each moment, and its LED.

If a part for the head fails or is missing (`.venv-david`, the ICT files), the scene is made without it. If anything
else fails, or held-out frames come back under 22 dB, the older method in `scene3d.py` makes the best ten seconds of
one camera instead.

`server.py` starts it after the verdict and holds it still while any recording is examined. Each finished program is
kept, so it goes on from there after a stop.

## The files

`scene.json` describes `scene.bin`: room records (20 bytes), then person records (20 + 3 x `shapes`). With `nodes` a person record is 20 bytes too, and the nodes' paths follow:
per sample and node a turn (4 x int16) and a place (3 x int16, from `low` to `high`). The page carries each piece by its four nearest nodes. Byte 17 of a record
says how much of it is there in each stretch between two turnings of the phone, two bits each (`hold` names the stretch per sample). Lengths are in face
widths; `unit_m` is one in metres. The last two bytes of a record are the direction it was filmed from (octahedral,
1 to 255; 0, 0 is not known), when `facing` is true: a surface filmed from one side is not shown from the other.
`person_seen` and `phone_known` say for each sample whether a picture shows the person, directly or in the glass, and whether the pictures
hold the phone's place. After the last such picture the phone stays where it was. `down` is gravity, `mirror` the
mirror's plane, `cameras` the lenses. `wall` places `wall.jpg` in the room by its corner and two sides; `wallmask.png` says where it was filmed (red) and
where it is glass (green). `eyes` has each camera's place over time. With `joint` all of it comes from one adjustment.

The viewer draws the glass as a working mirror: the scene once more, from the viewer's place reflected in the mirror's plane. It can look from the room, or
from either camera, where two thin lines mark what that camera's picture takes in.

## Numbers

Frames the fit never saw, from the camera that filmed the person longest. Only pose and light are found, then the exported
scene is compared with the video, PSNR in dB. "Before" is the older method on the same frames; it was fitted to frames right
beside them, which favours it. Head depth is nose to ear over face width.

| Recording | Person before, now | Room before, now | Head depth before, now | Person shown before, now |
| --- | --- | --- | --- | --- |
| R1, two cameras, much movement | 28.5, 29.1 | 27.3, 24.8 | 0.85, 0.95 | 9.5 s, 14.5 s |
| R2, two cameras, dim | 28.6, 31.5 | 28.7, 26.9 | 0.46, 0.85 | 9.5 s, 16.3 s |
| R5, front camera only | 30.3, 33.2 | 29.3, 28.2 | 0.28, 0.82 | 9.5 s, 9.6 s |
| R6, front camera only | 30.1, 32.0 | 27.8, 24.5 | 1.29, 0.61 | 7.8 s, 10.5 s |
| R4, two cameras, 7 frames compared | 33.5, 30.9 | 31.9, 30.3 | 0.69, 0.76 | 3.8 s, 7.5 s |
| R8, front camera, 8 frames compared | 33.0, 33.4 | 30.0, 29.3 | 0.40, 0.73 | 4.1 s, 5.7 s |

The room scores lower in all six. The last depth rules remove a false ceiling that hung into the starting view, but
they also remove real things: in R6 and R5 part of the desk and monitors behind the person is now a hole. With
the rules before them those two rooms scored 28.4 and 30.7, the person 31.8 and 33.2.
The scores were taken before the brightness step in 8; only R2 was scored again after it (31.4 and 26.9).
R1, R4 and R8 were made shortly before the last changes to the depth rules, which leave more of a room
empty. Made again with them, R1 gives 28.2 and 23.1.

R12 has no scene: nobody is close to a camera for two seconds.

What single parts are worth, in dB on frames the fit never saw (person, room). Rows compare only with the scene they name:

| Change | Person | Room |
| --- | --- | --- |
| Movement at kept-out frames taken from their neighbours, not left as it was (R2) | +6.3 | +2.3 |
| Loose room pieces dropped everywhere, not only near the phone's path (R2) | 0 | -10 |
| Depth term that also pulls on errors above 50 %, and no protection for contradicted pieces (R2) | +1.7 | +7.7 |
| Front camera at a tenth of its weight (R1, room of the back / front camera) | | -0.1 / -4.4 |
| Pale hair at the outline painted dark, instead of half see-through (R1) | -1.9 | 0 |
| Odd hair colours toned down (R5) | -0.6 | 0 |
| 16 free movements instead of 6 (R2, back / front camera) | +1.0 / +1.3 | |

### The mirror, the codes and the LED

8000 steps each, frames the fit never saw, PSNR in dB for the back / front camera. The sets of frames differ by a few between
the columns where the phone's path was found anew, so differences under about 0.5 dB mean nothing.

| Recording | Person before | Person now | Room before | Room now | Mirror used | From the side |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | 29.1 / 31.3 | 29.5 / 32.3 | 25.9 / 34.8 | 26.0 / 34.0 | yes, 14 % agree | better: hand on the phone, fuller shoulders |
| R2 | 29.8 / 32.8 | 30.1 / 32.8 | 25.5 / 29.4 | 27.7 / 32.3 | no | better: windows, hair and cloth sharper |
| R2, mirror used all the same | | 29.1 / 31.6 | | 25.5 / 31.2 | forced | worse than without |
| R6 | - / 32.7 | - / 32.5 | - / 28.4 | - / 29.3 | no | windows more complete |
| R6, mirror used all the same | | - / 32.6 | | - / 29.2 | forced, but gave nothing usable | the same |
| R4 | 29.1 / 30.4 | 30.5 / 30.4 | 26.6 / 29.9 | 26.4 / 30.6 | yes, 10 % agree | cleaner head, blobs below |
| R5, no mirror | - / 35.0 | - / 34.4 | - / 31.9 | - / 31.4 | - | more flecks: the scene from before stays |
| R8 | - / 32.8 | - / 33.0 | - / 28.4 | - / 29.2 | no | sharper, more of the wall, a small gap left in it |

How well the codes and the LED fit once all is adjusted, median pixels:

| | R1 | R2 | R6 | R4 | R8 |
| --- | --- | --- | --- | --- | --- |
| Codes | 0.56 | 1.9 (worst tenth 11) | 0.82 | 1.0, only 12 marks | 0.40 |
| LED | 1.2 | 1.0 | one camera | 1.8 | one camera |

What was tried on the way and dropped:

| Tried | Why not |
| --- | --- |
| The whole arm from the mirror | A streaky sleeve that floats beside the body: nothing filmed ties how it bends |
| Each picture's own guess of the hand's depth | Streaks from the side; the middle of what at least six pictures say is used instead |
| Emptying the air between camera, glass and person by learned depth | Tore a hole in the ceiling; now done only by exact positions |
| Painting the room from a mirror that only the codes place | Room of R2 7 dB worse on its front camera, at half length |
| Only frames with fitted depth painting the room | Left a strip of wall empty in R8 that 6 to 27 frames had seen. No difference in R6 (32.4, 29.5) |

A scene is judged by eye from the viewer's starting view and from the sides as well: held-out frames lie on the phone's
own path and say little about either.

## Other methods

| Method | Outcome |
| --- | --- |
| Depth Anything 3 stitched onto a cylinder | Replaced: smooth, no room, 20.0 dB |
| AnySplat (MIT), 16 frames in 6 s | Run, its colours without view dependence. Assumes nothing moves, so the person is double: 19.0 dB person, 16.5 room, against 27.8 and 27.3 on the same crops |
| SHARP (Apple) | Not run: the weights' licence is for research only and forbids product use |
| Depth Anything 3 Giant, with its own Gaussians | Not run: non-commercial weights |
| LAM, GAGAvatar, other FLAME heads | Not run: they fill in a head from a prior, so they show what was not filmed; FLAME has its own licence |
| RiGS | Not run: closest in idea, but published without a licence |
| MoSca, Shape of Motion | Not run: MIT, but slower general methods written for CUDA; the head's rigid pose is a stronger constraint here |
| SAM 3 | Not used: gated behind an account |
| MoVieS, NeoVerse, Shape of Motion, Brush, mlx3D, MapAnything, Pi3X, LingBot-Map | Run and measured: TRIED-3D.md. Only Brush is used, for gaps |
| metalsplat (MIT), msplat | Not used: metal-gauss was quickest for its quality in its author's own benchmark, and gives gradients for moving parts |

### Where the camera is in a quick turn

At 20 cm from the wall a centimetre is a tenth of the picture. The wall's own reconstruction leaves quick turns out, and then only the back camera's view of the
far room says where the phone is. The codes in the glass cannot help: sliding along a mirror does not change them. `wallmore.py` lays each such picture flat on
the wall and matches it to pictures that are firmly placed; where nobody else filmed that part of the wall it follows new points through the gap. The solve then
runs again. Hiding a known stretch of wall from the front camera (`hide=` of `tie.py`) and solving, millimetres off the full solve, median / 90 % / worst:

| stretch | without | with |
|---|---|---|
| R4, 7.8 to 8.8 s | 13.4 / 20.0 / 22.5 | 2.6 / 5.3 / 7.9 |
| R2, 16.8 to 17.8 s | 24.2 / 36.1 / 39.6 | 1.8 / 6.2 / 31.1 |
| R2, 12.1 to 12.9 s | 5.1 / 20.3 / 21.0 | 0.6 / 0.9 / 1.0 |
| R1, 9.6 to 10.6 s | 2.0 / 4.0 / 4.3 | 0.3 / 0.6 / 0.9 |

The wall points themselves were made with the hidden pictures in, so this flatters a little. `fit.py` no longer moves the cameras where they film the wall: it had
moved them 2 to 4 mm to please the room's picture. `wallcheck.py ... shown` and `viewcheck.py` measure the finished page through its own cameras.

### Through the phone's front camera

`against.html` (kept in `out/glass/pages/`, put it in `viewer/try/` to use it) draws the finished scene as the front camera had it and compares it with the video itself. After one solve,
upright faces, walls laid in turns, reflected brightness and the screen's measured place:

- The codes in the glass are 1.8 to 5.0 px of 1280 (median) from where they were filmed (`codeerr.py`). With a fixed place for the screen and no perspective it was 2.5 to 13.8.
- The head is 1.4 to 2.8 px of 360 (median) from the filmed marks in direct views, 3.5 to 7.3 in the glass (`headcheck.py`); 41 in R8, whose one camera loses the room there.
- Brightness on a coarse grid is within 6 to 18 of 255 (median) at ten moments of R2; before, up to 65 in the quick turn, where the wall was missing.
- The mirror found from half of the room points filmed both ways misses the other half by 0.8 to 1.3 px (`mirrorcheck.py`).

The chest and arms are seen almost only in the glass. They are made of fewer and larger pieces, and the filter for loose specks links pieces as far as they are large;
with a fixed 2 cm it threw the whole shirt away.

### Setting up the whole person

Optional; 10 GB of disk and about 11 GB of memory while it runs, half a minute for a recording. The parts of LHM++ written for Nvidia cards have stand-ins in `scene/lhm`, so it runs on Apple's GPU or the CPU.

1. Clone <https://github.com/aigc3d/LHM-plusplus> at `906b5d9` to `third_party/LHM-plusplus`.
2. Into its `pretrained_models`: the files of `3DAIGC/LHMPP-Prior` from Hugging Face, and in `Damo_XR_Lab/LHMPP-700M-PixelShuffle` the `config.json` and `model.safetensors` of the model of that name from ModelScope.
   The body models among them (SMPL-X, FLAME) have their own non-commercial licences.
3. `uv venv --python 3.12 examiner/.venv-person`, then into it `torch torchvision numpy==1.26.4 transformers==4.46.3 diffusers==0.32.0 accelerate safetensors timm einops omegaconf jaxtyping kornia loguru lpips plyfile roma scikit-image scipy
   smplx trimesh addict opencv-python-headless imageio imageio-ffmpeg`, and PyTorch3D built from source at `3556b4c`.

## Limits

- **What was not filmed is a guess**: with the whole person, a model's idea of such a person; without it, a fill in the colours beside it. A recording that only ever saw the face from the front has
  streaks and gaps on the cheeks and hair from about 45 degrees on.
  With a person in the scene the viewer turns only 20 degrees past where the phone, or its place in the glass, saw them from
  (`reach` in `viewer/scene.js`), and from about 11 degrees below to 34 above.
- **Holes behind the head** where nothing filmed the wall. The viewer fills them with a soft blur of the room around them,
  as light as the wall; in the scene file only the filled skin and hair are made up. It also hides bright pieces among the hair from the side.
- **Neck and shoulders** are loose from the side: plain cloth and skin give nothing to follow.
- **Softer than the video**, glasses most of all. Reflections in the lenses are painted on.
- **A light streak on the crown** where the ceiling shines through hair.
- **Moments with less than about half a face** in a dark picture are left out; the person fades for them.
- **A phone held still** shows no depth. Then there is only the older, shorter scene, or none.
- About 25 minutes for a 13-second recording and 30 for 17 seconds, on an M5 Max that does nothing else. Measured again with whole arms, filled skin and the faster `tie`: 29 min 40 s for 17 seconds, from nothing, with a few small jobs beside it: no faster than before. Independent steps run side by side (`BESIDE` and the rig in `scene3d.py`). Measured before `room` came in, for which `fit` waits: 2 minutes on a free machine for R3, 4 to 14 beside other builds.
- Six recordings of one person in one room have been measured. Two runs of the same recording differ by up to 1 dB.

Better footage: move the phone slowly in an arc around the face, keep the whole head and some furniture in frame, and
turn the phone far enough that the sides of the head are seen too.

**How it is scored.** Every eighth instant, of both cameras, is kept out: no step may learn colour or light from it (`scene/split.py`): not the loss, the start colours, what fills gaps, the wall's picture, the light over time, nor how much a sharp picture counts.
Where things are may be learned from every picture: matches, depth, outlines, the places of cameras and head, the glass. That is how such scenes are usually scored, and the scene is there to be looked at.
So the score says how well the scene draws pictures whose colours it never saw, from places found with their help. The older method in `scene3d.py` is scored the same way. A picture that shows
fewer than 2000 pixels of the person, or that is the only one of its kind, is not scored, and with fewer than three scored pictures of the person no scene is shown. `seen.py`
draws those instants with the viewer's own code through both lenses and compares them with the film, with one gain a picture and with none. A gain for each part of the picture hides mistakes in brightness: it hid a person drawn
three times too bright.

`node test_order.mjs` checks the viewer's order. `test_rim.py` checks on made-up pictures what counts as the edge of a mirror, `test_glance.py` whether a picture filmed in passing stands where the motion sensor says. `test_room.py` checks on a made-up wall what counts as loose, as agreed on and as filmed. `test_wallside.py` also checks that all of the glass is glass, whatever hangs before it, and which pictures count as slid and which matches as turned wrongly. `test_scene_split.py` and `test_wallside.py` give the kept-out pictures other colours and look for a difference in what was learned. `test_scene3d.py` fits a made-up room and person whose places are known, and checks the order of the programs, both ways
out, going on after a stop, and that a long pause does not end a program.
