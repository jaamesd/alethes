# The camera's own noise

Every pixel of a sensor answers light a little more or less than its neighbours, always in the same way. That pattern lies
in every film a camera makes, fixed to the sensor and not to the scene. `checks/noise/check.py` learns it from *other* recordings by
the same phone and looks for it in this one: over the whole picture, and on the face alone. A face made or filmed
elsewhere and put into the picture does not carry it.

    echo '{"dir": ...}' | .venv-vitals/bin/python -m checks.noise.check

**How.** The noise of a frame is taken out in the wavelet domain (Mihcak et al. 1999, as in the published PRNU toolboxes;
the fast version here finds as much of the pattern as theirs). Weighted by light and summed over a recording it estimates
the pattern. Rows, columns and codec blocks are flattened. The match is counted in spreads of chance, less the match with
the surroundings, because a sensor's noise fits at one pixel only while a picture's edges also fit beside it. Shifted
copies of the pattern show what chance reaches. A recording
too weak to match this one by itself still counts if it matches those that do (`same_camera`). Fingerprints are kept in `work/fingerprints`, 33 MB for a 4K recording, 8 for 1080p, 4 for 720p.

Times are those at which the pictures were taken, and nothing is pooled across a pause of the camera. The face is compared with the rest of the picture within 2 s of
it; whose camera it is, over the whole film. A flat or black pattern is no fingerprint, and does not take the place of a good one.

It survives the phone's compression (HEVC 17 to 47 Mbit/s, H.264 6 Mbit/s) because stabilisation is off.

| Recording | On the face | Chance reaches | Beside it | Match on the face / beside it |
|---|---|---|---|---|
| R1 | 29 | 2.3 | 155 | 0.77 |
| R2 | 71 | 1.6 | 304 | 0.74 |
| R5, 1080p H.264 | 29 | 3.0 | 65 | 0.77 |
| R6 | 83 | 1.9 | 215 | 1.14 |
| R4 | 56 | 1.7 | 211 | 1.06 |
| R8 | 75 | 1.4 | 255 | 1.13 |
| R12, not used while building it | 25 | 2.4 | 139 | 1.32 |

**Controls**

| | |
|---|---|
| Any two of the 4K recordings, whole picture | 45 to 124 spreads, always at zero shift |
| Back camera against front camera, same recording | at most 5 where the same camera has 30 to 180; the best fit at any other shift is 8 |
| Same film moved by 23 x 37 pixels and encoded again | nothing at zero shift (0.3 to 0.5 a frame, chance 1), so it is not the codec |
| A generated-size face pasted over the real one, six recordings | -0.3 to 2.9 on the face, 34 to 273 beside it, share 0.03 or less |
| The same films only encoded again, face untouched | 9 to 51 on the face, share 0.47 to 1.19 |

## Found against due

How strongly a place matches depends on what is in the picture: less gets through where it is dark, textured, moving or burnt
out. A map of the match alone therefore shows brightness, and a dark real face looks like a missing one. So every place is
held against what is due there.

- **Due** follows from seven looks of a 60-pixel cell (brightness, texture, its quietest part, smoothness, clipping, movement
  over 0.1 s, slope), after the correlation predictor of Chen, Fridrich, Goljan and Lukas (2008). Its 36 weights are in
  `checks/noise/due.json`, learnt from the seven real recordings. One factor for each recording is learnt beside the face.
- **Places** are 4 x 5 patches on the face that move with the head, and blocks of 4 x 4 cells beside it.
- **Found**: at least 4 spreads, and 0.45 of what is due. **Missing**: at least 8 spreads are due and less than 0.15 of them
  came. **Cannot tell**: everything else, and nothing is drawn there.
- A place that cannot tell is given 4 s in place of 2, then is found together with undecided neighbours, two by two. Only
  undecided ones, or a small part that was put in would hide among real skin. The whole face together never says found: allowed
  to, it passed 45 % of a mouth pasted into R5.
- A group is missing only if all of it is. Pooling just the undecided ones made real faces look bare, because what is left over
  is the weakest.
- Beside the face nothing is called missing: it was tried and does not work well enough, see "Changes beside the face".

Mean over the recordings of the area and time in view, in %, the predictor always trained without the recording under test:

| | Found | Missing | Cannot tell |
|---|---|---|---|
| Real faces, seven recordings | 84.9 | **0.2** wrong | 14.9 |
| Re-encoded, six | 75.1 | **0.0** wrong | 24.9 |
| Pasted faces, six | **0.1** wrong | 93.8 | 6.1 |
| Another moment's face by the same camera, six; moments wholly swapped | **0.0** wrong | 91.6 | 8.4 |
| Only the mouth pasted, seven: the pasted half | **0.2** wrong | 55.6 | 44.2 |
| the face's own upper half | 56.4 | **0.0** wrong | 43.6 |

All of the 0.2 % on real faces is in R5 (1.6 %), the one 1080p H.264 recording, about which the others teach little; with
it among the examples, as in use, none is left. The limits were set on the first three rows. The swapped and mouth clips were
made afterwards; they led to the pooling rules above, not to other limits. All of it is one phone and one person.

The finished job on the same clips, six recordings of each kind. Here every patch counts alike, also those of the small face in
the mirror, so more of them cannot tell; and the predictor has seen the real recordings.

| | Found | Missing | Cannot tell | Verdict |
|---|---|---|---|---|
| Real | 72.2 | **0.0** wrong | 27.8 | 6 carry the pattern |
| Re-encoded | 54.3 | **0.0** wrong | 45.7 | 5 carry it, 1 too weak to tell |
| Pasted face | **0.2** wrong | 83.0 | 16.8 | 6 called out |
| Pasted mouth: the pasted half | **0.0** wrong | 49.7 | 50.3 | 5 called out, 1 too weak to tell |
| the face's own upper half | 35.4 | **0.0** wrong | 64.6 | |

The mouth in R5 is the one that stays unseen: at 1080p and compressed twice, no patch of it can decide.

## Changes beside the face

Tried on 28 December 2026 on both films of five recordings (13 to 26 s each), encoded once more at their own bit rate. In each film 33 squares
stayed in one place throughout, either covered with the picture beside them or made anew (blurred, with fresh noise). What is due was
learnt for the whole picture, from the other four recordings. Found means that over 40 % of a square is called missing. The best of
the eight limits tried, picked after seeing the results:

| Side of the square, share of the picture's width | Back: covered | made anew | Front: covered | made anew |
|---|---|---|---|---|
| 1/3 | 9 of 10 | 3 of 10 | 3 of 10 | 2 of 10 |
| 2/9 | 6 of 15 | 4 of 15 | 3 of 15 | 1 of 15 |
| 1/6 | 3 of 20 | 3 of 20 | 3 of 20 | 1 of 20 |
| 1/9 | 8 of 30 | 1 of 30 | 4 of 30 | 2 of 30 |
| Untouched films wrongly marked | 0 of 5 | | 1 of 5, 16 % of its picture | |

So a thing taken out of the room, or put into it, while filming is mostly not seen by this. No limit tried was free of false marks in
the front films. Changes after filming are another matter: the hashes find every one.

## What the codec did

The codec takes noise away in two steps: it quantises coarsely, and its loop filters smooth what is left across the edges of blocks. Both can be read from the film, and both are
used, an idea of Altinisik, Tasdemir and Sencar (arXiv 2008.08138). Nothing of their code or tables is in here.

- **Before the loop filters.** Learning and looking both use the picture as it was before them. `checks/noise/blocks/build.sh` builds FFmpeg 8.0.1's HEVC decoder with a small patch, `checks/noise/blocks/hevc.patch`,
  into `../third_party/hevc-blocks/blocks` (or `ALETHES_BLOCKS`); it tells for every picture each block's quantiser and what the filters took from each pixel. It agrees with the authors'
  patched FFmpeg 3.0 in every block and pixel of the three films compared. Nothing is kept on disk; it is read as the film is decoded, and costs about a quarter more time (front films of 12 and 17 s: 60 to 74 s and 82 to 102) and no more than 0.85 GB.
- **Weighed by the quantiser.** A block's noise counts by its quantiser q as 0.05 + 0.95 / (1 + exp((q - 21) / 3)): 1 at 16, 0.53 at 22, 0.11 at 30. That is what is best by our own films: for each quantiser, the share of the
  camera's pattern that survives over the noise around it, from both cameras in five recordings, each against a pattern learnt without it. With weights fitted to the other four, a film's pattern stands out
  by 5 to 8 % more spreads in front than with the table of the authors, which was used until 28 December 2026, and by 0 to 2 % at the back; moved aside it gives 1.5 spreads at most. Weighed noise only ever *finds*. What is due, what is missing, the strengths and the verdict are measured without weights, because whoever makes a film chooses its quantisers: with "due" weighed
  too, a pasted face encoded coarsely on purpose fell from 99 to 63 % missing in one of five films.
- **Table and curve on whole films**, area x time of the face found, %, mean of five films, table then curve: real face 79.9 and 80.1 in front, 83.1 and 83.5 at the back; encoded again 56.7 and 55.3, 58.1
  and 59.3; a smoothed face with fresh noise put in 18.5 and 18.8, 4.5 and 5.4; the same encoded coarsely 5.3 and 5.7, 2.5 and 1.8. What is missing stays the same, since it is not weighed.
- **Each camera has its own predictor** of what is due, `checks/noise/due.json` in front and `checks/noise/due_back.json` at the back, learnt from five back films. The one learnt in front does not fit the back camera; that is
  why so much of a real face there counted as missing.
- **Another codec, or no tool:** the film is taken as decoded, as before, and `made_from` in the result has no `"undone"`.

**Fingerprints.** A pattern learnt from before the filters is kept as `<recording>.undone.npz` beside `<recording>.npz`, each with an `.ok` of its own. A recording vouches with the first if it has it, else with
the second, whichever way the film in question can be read; the two may be mixed. The old one stays, because older reports name it. `python -m checks.noise.check relearn RECORDING-FOLDER...` learns the first for recordings that vouch already
and whose films are still those of their reports.

Measured on five recordings (R3, R7, R11, R10, R9; HEVC, front 1080p at 12 Mbit/s, back 720p at 6.4). The films of the tables above are no longer kept. Every film is judged against references learnt
without it, and at the back with a predictor learnt from the other four; the one in use has learnt from all five. Fakes are encoded again as HEVC at the film's own rate. Area x time in %, found / missing, mean of the films:

| | Front: weighed | **and before the filters** | Back: front's predictor | its own | **and before the filters** |
|---|---|---|---|---|---|
| Real face | 76.4 / 0.0 | **79.9 / 0.0** | 38.6 / 13.9 | 73.0 / 0.6 | **82.6 / 0.6** |
| Re-encoded | 47.0 / 0.0 | **56.7 / 0.0** | 36.7 / 7.5 | 45.9 / 0.2 | **57.0 / 0.5** |
| Beside the face, real | 44.1 | **47.3** | 52.6 | 67.0 | **72.8** |
| Pasted face | 1.7 / 80.7 | **1.6 / 80.1** | 0.0 / 98.7 | 0.0 / 97.5 | **0.1 / 97.4** |
| Pasted face, encoded coarsely on purpose | 0.7 / 73.4 | **0.8 / 75.3** | 0.6 / 98.7 | 0.6 / 94.0 | **0.8 / 95.6** |
| Another moment's face, 3 and 4 films | 5.5 / 33.3 | **5.4 / 38.4** | 2.2 / 97.8 | 2.9 / 97.1 | **3.0 / 97.0** |
| Pasted mouth, three kinds: the pasted half | 0.9 / 31.6 | **1.1 / 36.2** | 0.5 / 88.1 | 0.5 / 51.2 | **0.7 / 66.8** |
| the face's own upper half | 31.2 / 2.9 | **39.9 / 1.3** | 17.7 / 34.9 | 22.5 / 2.2 | **40.7 / 0.2** |
| Films of other phones, 4 and 3 with a face | 12.7 / 70.2 | **13.3 / 69.8** | 16.8 / 83.2 | 16.4 / 83.6 | **14.3 / 85.7** |
| Six patterns slid aside, real face | 1.7 / 77.5 | **1.8 / 81.0** | 0.1 / 99.6 | 0.5 / 95.8 | **0.3 / 98.0** |

"Missing" on a pasted mouth looks lower at the back than with the front's predictor; that one called most of the real skin around it missing as well. What comes of it, front with the last column's method, back likewise:

| | Front | Back, front's predictor | Back, its own | **Back, and before the filters** |
|---|---|---|---|---|
| Real faces that carry the pattern | 5 of 5 | 0 | 5 | **5 of 5** |
| Re-encoded ones | 4 of 5, 1 too weak | 2 | 5 | **5 of 5** |
| Pasted, coarse and other moments' faces called out | 12 of 15, **1 passed**, 2 too weak | 14 | 14 | **14 of 15**, 1 too weak |
| Pasted mouths called out | 11 of 15, **1 passed**, 3 too weak | 15 | 12 | **15 of 15** |

In front nothing passes or fails that did not before the filters were undone. "Called out" is silence at the back, which only ever confirms.

**The back camera confirms only a face that has 0.55 of what is due as a whole.** Missing patches alone are a thin rule there: in the finished job, where the marks on the face are found anew in the fake, the faintest kind of mouth in R9 had 0.3 % missing in place of 6.8, and passed. The whole face tells
them apart: real and re-encoded faces bring 0.63 to 0.97 of what is due, all fakes 0.47 at most. The limit was set after seeing this one pass. In front it would not help, where real faces bring 0.69 and more and mouths up to 0.72.

**The limits** were left where the front films had put them, and they hold at the back. There, one real face fails if a place counts as missing below 0.25 of what is due in place of 0.15; from 0.10 to 0.20, with 6 in place of 8 spreads due, and with 3 or 5 in place of 4 to be found, all 35 films
(5 real, 5 re-encoded, 25 pasted faces and mouths) are still judged right. With 10 spreads due one mouth passes. The most that is missing on a real face is 3.0 % at the back (R3, 24 cm away and partly blown out) and nothing in front; 5 % counts.

**Tried and left out**

- *How wide chance really spreads.* Pictures 1/60 s apart share some of their noise, so a slid pattern's match on the front face spreads 1.0 to 1.5 times as wide as counted, 2.2 times in R7, where 8 % of the face is "found" with a slid pattern. Measured in each film and
  taken into account, that falls to 0.1 %, but the real face found falls from 76 to 65 % and the pasted one missing from 78 to 66 %; raising only the bar for "found" costs the same 12 points. At the back it is 0.9 to 1.3 and nothing is gained. No finding rests on it: none of the slid patterns ever carried a face.
- *Weighing while the pattern is learnt:* 1 point in front, 3.5 at the back. *Skipped blocks at nothing, kept coefficients as weights:* nothing over the quantiser alone. *Quantiser and coefficients as further looks in the predictor:* 71.0 to 72.5 in front, 68.4 to 61.1 at the back, and the forger could set them.
- Only references learnt from before the filters, without the older ones: 66.1 in front, where 8 of 12 are older, and 85.1 at the back. In front the gain will grow as newer recordings replace them.

## What it says

**What it says.** `supports` from 10 spreads on the face, twice what chance reaches, and at least a fifth of the match beside
it. Two findings come before that, and neither supports: the whole face has less than 0.15 of what is due (of at least 15
spreads), or 5 % of the face is missing (real faces reach 1.6 % at worst). Before, a face with only the mouth pasted passed as this
camera's own, and two of six pasted faces were left unjudged. It stays silent where it cannot tell, which costs no point.

Since 28 December 2026 it may also object, because live face swaps passed everything else (`LIVE-SWAPS.md`): less than 0.15 of what is
due on the whole face, or a quarter of the face without it, contradicts and makes the recording suspect. The finding that 5 % is missing, and at the back
less than 0.55 of what is due, keep it from being called live.

**The back camera** is checked the same way against its own earlier films, with its own predictor. Until 28 December 2026 it only confirmed or said nothing; now it objects as the front does, and where the whole has less than 0.55 of what is due it says so. With the front's predictor a
real face 24 cm away and partly blown out (R3) had 22 % "missing", and none of the five recordings above was confirmed; now all five are.

**Which recordings vouch.** Only those the examiner accepted: live, or this phone's code seen in the mirror and nothing against it (`.ok` beside the pattern). Before, any
recording was a reference as soon as it arrived, so two fakes could vouch for each other. A second copy of the same film does not count either: two real recordings by
one phone correlate by 0.08 at most, a copy by far more than the limit of 0.25.

**What it does not prove.** That the face is alive: a mask, a photo or a screen filmed by this phone carries the noise too.
Someone with several of the phone's films can learn the pattern and paint it onto a fake. The first recording by a phone
has nothing to be compared with. All recordings so far are by one phone, so the wrong camera tested here is that phone's
back camera; a second phone of the same model has not been tried.

**Tried and dropped.** Noise level against brightness, face against background: on real footage the two curves already
differ as much as on fakes, because the phone smooths skin and walls differently. How much the noise repeats from frame to
frame: 0.06 to 0.16 on real faces, 0.03 to 0.13 on fakes. Other denoisers: TRIED-SIGNALS.md.

**The Confidence view.** `checks/noise/confidence.py` makes ten maps a second for both cameras, 90 places across: *noise found* (green), *unclear* (yellow) and
*noise missing* (red, on the face only). It is only to look at, and nothing is judged from it. A place is found from 0.45 of what is due over 4.3 s, and missing only where even
0.6 of what is due would have shown. The rule used before for "missing", all of what is due, called up to 22 % of a real face missing. Whole face, % of its area found / missing,
means over the film; the last column is the most that was missing at one moment:

| | Front | Back | Most missing at once |
|---|---|---|---|
| Real, six recordings | 62 to 99 / 0 to 2 | 68 to 100 / 0 to 1 | 12 |
| inswapper, the same six | 7 to 49 / 0 to 35 | 1 to 19 / 4 to 69 | 100 |
| SimSwap, the same six | 3 to 56 / 3 to 47 | 5 to 20 / 3 to 58 | 91 |
| HyperSwap, the same six | 42 to 74 / 0 to 4 | 33 to 63 / 0 to 9 | 54 |

A face made by inswapper or SimSwap is red in most of these films, though not in all: in one, the front camera hardly shows any red. **HyperSwap stays mostly green or yellow**, as it lets some of the
noise through; `check.py` weighs the whole face at the back and calls nine of ten of them not live (`LIVE-SWAPS.md`). So green says that the camera's noise is there, not that the face is real.
The thresholds were chosen on these films. It takes about a minute, after the verdict.

**On the page.** `checks/noise/grain.py` stores, four times a second, the picture the examiner measured, that same picture's noise, and how sure it is at every point that the
noise is this camera's. The page draws the noise as fine specks over the picture: green where it is this camera's, grey where it cannot be told, and solid red where it
is due on the face and missing. The map takes the smallest of five windows that can decide (multi-scale fusion after Korus and Huang 2017) and adds up 4.3 seconds
carried along with the head. It is measured as the report was: same references, the same light, found by weighed noise and missing by unweighed. The verdict still rests on the patches above, which are
stricter: on real faces the map shows more as found, on pasted mouths more as missing. Under the pointer it shows both enlarged, and how well the spot matches the pattern in
place and slid up to 12 pixels aside.
