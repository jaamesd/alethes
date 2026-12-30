# Matches

The page's Matches view (`checks/matches`): points both cameras seem to see at one instant, and whether they lie where the phone's two cameras can both see them. It is
not part of the verdict or the score.

**Idea.** In a mirror recording one camera sees the person and the other sees the mirror. A mirror image turned over is what a second camera behind the glass
would film. So the two pictures of one instant are a stereo pair. The phone's codes are in the mirror picture, and their size and their place beside both lenses are
known: they tell where the mirror stands, and with it where that second camera is, without looking at the person or the room.

**Points.** RoMa v2 (`Parskatt/RoMaV2@95c9968`, MIT, weights v2.0.1; features from `facebookresearch/dinov3@adc25445`, DINOv3 licence) proposes them, ten
instants a second, pictures at most 20 ms apart. They are learned guesses and can be wrong alike in one region. One per 16-pixel cell is kept, so that a shirt counts for less.
Half of them serve for fitting and the other half is shown. Both halves come from the same two pictures, so the second is no independent witness.

**Judged by the codes** (`place.py`), where at least ten instants show them. The mirror's direction and distance, three numbers per instant, come from the codes alone. The back
lens stands a little askew to the front one; that one small turn is found from half the points of the whole recording and may be at most 4 degrees. Where a pattern was just
changing, the mirror is taken from the instants before and after, at most 0.4 s apart; else nothing is shown. Green: within 6 pixels of a 720-pixel-wide picture, by the first-order
(Sampson) distance over both pictures. Only an iPhone 16's measures are known.

**Judged by the points themselves**, elsewhere: one camera movement (`cv2.USAC_MAGSAC`) for each instant, green within 3 pixels. This proves much less: another place of the camera
explains a person who slid by 6 cm, and wrong instants often fit.

**Measured by the codes.** Share of points that fit, middle instant of up to twelve in each recording (worst to best). "Later": the back camera's picture taken that much
later, the lens's turn found from those same wrong pairs, as it would be for a recording made up that way.

| | same instant | 0.1 s | 0.3 s | 0.7 s | 2 s |
|---|---|---|---|---|---|
| R1 | 92 % (86 to 98) | 94 | 88 | 78 | 67 (0 to 97) |
| R4 | 78 % (61 to 98) | 44 | 44 | 37 | 23 (1 to 44) |
| R5 | 95 % (86 to 100) | 82 | 66 | 31 | 17 (0 to 57) |
| R6 | 96 % (79 to 100) | 56 | 38 | 42 | 10 (0 to 57) |
| R7 | 93 % (80 to 100) | 47 | 25 | 15 | no turn within 4 degrees |
| R8 | 92 % (61 to 99) | 65 | 21 | 12 | 12 (0 to 51) |

In R1 the person stood almost still, and then a wrong instant looks right. The turn of the back lens came out alike in all six, 1.0 to 1.6 and 1.7 to 2.7 degrees about two axes and under 0.4
about the third; found from the other five recordings only, the middle error at the same instant was 1.1 to 3.2 pixels, and 6.8 in R5, where the phone was 15 cm from the glass. It is
one phone: another has its own, and the turn may also hide small errors in the lens or the measures of the phone. In the made-up test, with the turn known, a person 6 cm further to the side is 25 pixels off, 6 cm up 15. Movement along the line of sight between the cameras barely shows (about 1 pixel).

**The view itself**, all instants:

| | judged by | instants with matches | fit, median instant | fit, worst | time |
|---|---|---|---|---|---|
| R1 | codes | 80 of 93 | 100 % | 82 % | 71 s |
| R2 | codes | 61 of 74 | 98 % | 14 % | 63 s |
| R3 | points | 45 of 45 | 100 % | 94 % | 16 s |

Two at a time for R1 and R2. R3 was filmed with the back camera to the mirror, where no code is seen.

**What it cannot tell.** A face replaced in both films with its shape and movement kept is not expected to show; that was not tested. The limits were chosen on these recordings, all of
one phone and one person. That is why the view is only to look at.

**Tried and left out:** the camera movement fitted to the room alone and asked of the person. Few points of the wall were matched, and at the right instant only 0 to 19 % of the person's points
fitted in the median of three recordings.

**To set up:** clone the matcher to `third_party/RoMaV2`, its weights beside it as `weights.pt`, and dinov3 at the commit above as `third_party/RoMaV2/dinov3`.
Without it the page has no Matches view. The check fetches nothing by itself.
