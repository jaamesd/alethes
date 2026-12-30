# Does the face move like living skin?

`checks/skin/check.py` holds the head still and looks at what still moves. A photo, a still on a screen and a
rigid mask leave only tracking noise; lips, cheeks and chin move when the person does something with them.

    echo '{"dir": "<bundle>"}' | .venv-soft/bin/python -m checks.skin.check

The job may name the films to look at: `"films": {"front": path, "back": path or null}`; without that it takes `work/video.mp4` and
`work/video2.mp4`. Without `capture.json`, or one that has no lens, it answers `unavailable`: a guessed lens makes movement of its own. One signal, in the form of
`report.content.signals`:

| `living_skin` | when |
| --- | --- |
| supports | mouth, cheeks or chin move by at least 0.28% of the face's width and 1.6 times the noise (root mean square), in pictures of that part of the face that add up to 2 s or more, in runs of 0.7 s or more |
| not_enough_evidence | anything else, usually a face that held still |
| contradicts | never |

**A still face is not a failed check.** Leave the signal out of the score unless it supports; counting it as
unconfirmed would punish people for not grimacing. Asking for a word or a smile would make it apply.

`cameras` has the numbers per camera, `regions` in it each part's own `rms`, `limit` and `seconds`. `series` has `mouth`, `cheeks` and `chin` per frame, `null` where
nothing was measured; with `"clock": "capture"` its times are seconds from the front camera's first picture, for both cameras. 7 to 25 s per recording on the M5 Max.
Tests: `.venv-soft/bin/python test_softface.py`, no footage needed.

`.venv-soft`: torch, torchvision, einops, numpy, opencv-python-headless, mediapipe, huggingface_hub, and
`recurrentgemma[torch]` from google-deepmind. Code in `../third_party/tapnet` (commit ceedd60), weights in
`~/.cache/boreal-soft/tapnextpp_ckpt.pt`, sha256 `cb96a434...eff6da`.

## Method

1. Frames with a whole face, 15 a second, turned to one size and tilt.
2. In every unbroken stretch of 0.7 s or more, a grid of about 330 points on face and throat is followed
   by TAPNext++ from the sharpest frontal frame, forwards and backwards. It knows nothing about faces,
   so it cannot put a head's shape or a smile where there is none.
3. The best rigid head is fitted to the points of nose, forehead and cheeks, then the best flat sheet.
   Motion counts only if neither explains it. (With the head alone, a tilted photo once looked alive:
   a sheet's tilt is ambiguous and the fit settled on the wrong one.)
4. Smoothed over 0.09 s; per region the part its points do together. Blurred frames and frames turned
   more than 25 degrees are left out.

Stretches are never joined: across a gap the tracker takes hold again slightly off, which looks like a
sudden smile.

## Results

Every real clip was also turned into rigid twins with the same head motion, light, blur, noise and
compression: a **mask** (one still of the face on its triangulated shape, worn over the real, living head),
a mask with **eye holes**, and a **photo** (one still on a sheet). The twins were put back into full HEVC
recordings and went through everything an upload does. Largest of mouth, cheeks and chin, in percent of the
face's width:

| | values | passes as skin |
| --- | --- | --- |
| 24 rigid twins | 0.05 to 0.20, median 0.12 | none |
| real, the person talked, smiled or laughed | 0.35, 0.54, 0.67 (blurred: noise 0.50), 4.8 | 3 of 4 |
| real, the face held still | 0.14, 0.23 | none |
| real, face never close enough (R12) | none | not judged |

Rigid masks with a screen's reflection sliding in their glasses (12 clips) stay at 0.05 to 0.12.

The limit of 0.28 was set with all of these in view, after an earlier 0.20 had let one twin through. It is not
a held-out result.

## What was considered

Licence of the weights, not only of the code. "Tried" means run on the recordings and their rigid twins.

| | what for | licence | size | updated | verdict |
| --- | --- | --- | --- | --- | --- |
| **TAPNext++** (google-deepmind/tapnet) | dense point tracks | Apache-2.0, weights too | 2.5 GB file, ViT-B | 2026-11 | **kept.** 256 px: 77 ms a frame for 300 points on the M5 Max GPU. The 512 px weights take 317 ms, too slow here |
| RAFT large, AllTracker, DIS optical flow | dense motion | BSD-3, MIT, Apache-2.0 | 21, 66, 0 MB | 2026-05 | tried, **dropped**: they lose the chin when something covers it and call that skin; numbers in TRIED-SIGNALS.md |
| CoTracker3 (facebookresearch) | dense point tracks | CC BY-NC 4.0 | 0.1 GB | 2026-03 | not tried: non-commercial, and TAPNext++ does the job |
| yakhyo/gaze-estimation, ResNet-50 (L2CS design) | gaze | MIT code; trained on Gaze360, which is for research | 95 MB | 2026-12 | tried, **dropped**: its answer turns with the head as much for a rigid mask as for the living face |
| UniGaze (ut-vision) | gaze | ModelGo NC-RAI 2.0 | 0.35 to 2.5 GB | 2026-03 | not tried: non-commercial, and the test above is one that any appearance model faces |
| L2CS-Net | gaze | MIT | 95 MB | 2024-02 | same design as the one tried |
| MediaPipe iris and face points | gaze, lids, mouth, brows | Apache-2.0 | 4 MB | current | tried, **dropped** as a measure: it carries a head's habits, so rigid masks and living faces overlap. Still used to find the face and name the regions |
| OpenFace 3.0 (CMU) | action units, gaze | academic, non-commercial | | 2025-06 | not tried: licence |
| LibreFace (ihp-lab) | action units | not stated in the repository | | 2026-06 | not tried: licence unclear |
| Py-Feat 2 | action units | MIT code; weights have separate, partly unresolved terms | | 2026-12 | not tried: names expressions, which a mask test does not need |
| SMIRK, VHAP | 3D face model fitted per frame | code MIT / CC BY-NC-SA; both need the FLAME head model, which has its own licence | | 2024-05, 2026-08 | not tried: licence, and a face model explains away what is to be measured |
| MiniFASNet (Silent-Face) | photo and screen attacks | Apache-2.0 | 2 MB | 2026-10 | already in `checks/solid/solid.py`; no published result on 3D masks |
| ChaLearn 3D mask challenge code | 3D masks | none stated, no weights released | | 2021 | not usable |

No open model with released weights for 3D masks was found.

## What did not work

- **Eyes and lids.** The best measure, the upper lid against the lower, gave 0.16 to 0.29 for living eyes and
  0.02 to 0.045 for rigid ones, also with painted reflections in glasses. It is still not used, for two
  reasons found on real footage. Living lids move in bursts: some 2 s windows of a living eye show 0.026,
  within the rigid range, so stillness proves nothing. And this person wears glasses in every recording, with
  the phone's screen, codes included, reflected right over the lids: measured from six different frames, one
  clip gave 0.04 to 0.21. Whether that is lid or reflection cannot be told. `{"lids": true}` still
  measures it, unjudged, for footage without glasses.
- **All motion around the eyes**: living 0.16 to 0.88, masks at most 0.06, until the masks were given
  glasses. A sliding reflection then scored 0.47 to 0.87.
- **Do the eyes stay on the phone while the head turns?** The idea is right, the geometry is not kind:
  eyes that follow the camera look exactly like eyes set deeper in the head. From face points a rigid mask
  scored 0.13 to 0.79 where a living face scored 0.28 to 0.64 (1 would be perfect following, 0 none). The gaze
  network turned with the head for both.
- **Lid opening, mouth opening, smile width and brow height from face points**, with the head's pose taken
  out: living 1.65 to 2.65, rigid 0.33 to 2.27 for the lids. Overlap.
- **The throat** moves a lot under a living face, and just as much under a mask worn by a living person.

## What this cannot show

- One person, always with glasses, one phone, eight clips. The fakes are rendered onto the real footage; no
  real mask, print or replay has been filmed yet.
- A soft mask (silicone, or make-up) moves with the face under it. Not tested, and likely to pass.
- **A video of a living face moves too.** This says nothing against a replay; agreement with the screen's
  colours, the codes and the motion sensor has to.
