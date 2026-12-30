# Turn

The page's Turn view (`checks/turned`): the real film of the camera that saw the person directly, seen from up to 13 degrees to either side. It is not part of
the verdict or the score.

**Why.** The full 3D scene (SCENE3D.md) can be walked around, but both cameras film from the front, so what it shows from further round is largely guessed, and
hands and faces are soft. This view gives up the walk and keeps the film.

**Method.** SHARP (`apple/ml-sharp@aed6527`, Apple's research licence) gives each picture its depth as 1.2 million small coloured shapes; ten pictures a second.
Each picture is measured on its own and turned about its own middle depth, so that a wrong scale does not show. metal-gauss draws it from 15 places on an arc, side by side in one film (`work/turned.mp4`, 2700x2880), and the page shows one of the fifteen. A browser therefore only plays a film.

The whole picture is redrawn by the model: close to the film where the camera saw, but not the film. What was hidden behind the person is its guess. Beyond the picture's rim
nothing was filmed: the rim fades to dark.

**Measured** on R1 to R3 of MATCHES.md: 111 s for 45 pictures and 279 s for 106, while other work ran beside it. The model runs at half precision: 2.0 s instead of 4.8 s a picture, depth
differs by 0.03 % in the middle and 0.31 % at the 99th percentile, the drawn picture by 0.23 of 255 levels. It holds about 17 GB of graphics memory, so it waits and stands
still like the full scene while a recording is examined.

Change between successive pictures that motion does not explain, twenty pictures of R1, in levels of 255: 1.7 in the film itself, 2.1 seen from in front, 3.5 and 2.3 turned
by 15 degrees, a little more than the view goes, to either side. It is mostly in the guessed wall behind the person.

**Limits.** At 45 degrees the back of the head and the neck tear, which is why it stops at 13. Pointed at the mirror, it puts the phone's picture on the person's
face; so at each moment the camera that the examination found facing the person is used, and none where only the mirror was filmed. Only upright films.

**To set up:** clone to `third_party/ml-sharp` with the published weights beside it as `weights.pt`; `timm` and `plyfile` in `.venv-scene`. Needs a Mac with Apple
silicon. Without it the page has no Turn view.
