# Signals tried on the real recordings

What was tried for signs of life and camera noise, what it measured against its control, and whether it is shown.
Six recordings, all by one iPhone 16, one person: `R1 R2 R5 R6 R4 R8`, 10 to 23 s,
the face in view for 9.6 s at most. In every table the columns follow that order unless a table says otherwise.
Lab scripts: `out/signals/` (local) and `work/signals/` (where the recordings are).

**Twins** are controls made from the recordings: *mask* is a rigid head textured from one frame and moved like the real
one, *photo* a flat still, *holes/glint* a mask with live eyes or painted reflections, *pasted* a generated-size face put
over the real one, *re-encoded* the same film compressed again.

| Signal | Outcome |
|---|---|
| The camera's own noise pattern on the face | **shown**, `checks/noise/check.py`, CAMNOISE.md |
| The phone's one-time codes in the glasses | **shown**, `checks/glasses/check.py`, GLASSES.md |
| Skin that moves as no rigid head does | already shown, `checks/skin/check.py`; other trackers compared below |
| Pulse in the colour of the skin | **dropped**, cannot be read here |
| Heartbeat or breathing as motion | **dropped**, far below the noise |
| Gaze, eyes steady in the world | **dropped**, does not tell a living face from a mask |
| Change of expression | **not shown**, beats the twins but no threshold holds across recordings |
| Colour of the glints on eyes and glasses | real, but weaker than the skin row in every recording |
| Noise against brightness, noise repeating between frames | **dropped**, real faces differ as much as fakes |
| Blinks | no longer shown: weak in either direction (VITALS.md) |

## Camera noise

Pattern found on the face, in spreads of chance; chance reaches at most 3.

| | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|
| Real | 29 | 71 | 29 | 83 | 56 | 75 |
| Re-encoded | 9 | 41 | 16 | 50 | 41 | 51 |
| Pasted | 0.1 | 2.9 | -0.3 | 1.7 | 1.1 | 1.2 |

Ways of taking the noise out of a frame: pattern on the face, every 20th frame, higher is better. Five recordings; R5 is
filmed in another size and has no equal to be compared with here.

| Denoiser | Licence | R1 | R2 | R6 | R4 | R8 | Mean, face / beside it | ms a frame |
|---|---|---|---|---|---|---|---|---|
| Wavelet, db4, 4 levels, sigma 5 (`polimi-ispl/prnu-python`, after the Binghamton code) | MIT | 11.9 | 20.2 | 25.0 | 16.2 | 18.3 | 18.3 / 47.8 | 1088 |
| **Same filter, fast version, sigma 5** | ours | 11.4 | 19.1 | 24.0 | 15.6 | 18.4 | 17.7 / 47.6 | 397 |
| **sigma 8** | ours | 10.5 | 19.3 | 22.9 | 18.5 | 18.5 | 17.9 / 51.4 | 279 |
| sigma 3 | ours | 9.8 | 15.2 | 20.9 | 11.9 | 15.9 | 14.8 / 39.5 | |
| sigma 12 | ours | 9.2 | 17.6 | 19.9 | 18.7 | 17.3 | 16.5 / 51.6 | |
| FFDNet, sigma 5 (`cszn/KAIR`) | MIT | 13.3 | 21.2 | 24.2 | 15.3 | 18.5 | 18.5 / 45.3 | 1063, GPU |
| FFDNet, sigma 3 | MIT | 11.0 | 15.7 | 20.0 | 11.8 | 15.4 | 14.8 / 33.9 | |
| DRUNet (`cszn/KAIR`) | MIT | 13.4 | 20.8 | 25.8 | 14.8 | 19.3 | 18.8 / 46.2 | 6903, GPU |
| Non-local means (OpenCV) | Apache-2.0 | 10.0 | 16.5 | 20.5 | 13.0 | 14.3 | 14.9 / 42.2 | 489 |
| First filter used here (local variance) | ours | 3.6 | 8.4 | 10.7 | 9.2 | 8.4 | 8.0 / 31.8 | 262 |
| DnCNN blind (`cszn/KAIR`) | MIT | 2.0 | 5.4 | 4.9 | 3.5 | 5.1 | 4.2 / 13.7 | 2531, GPU |

In use: the fast version with sigma 7, chosen between the two bold rows and not measured in this table by itself. FFDNet and
DRUNet are ahead on the face by about one spread and behind beside it, for 3 to 25 times the time and a GPU.

Showing where the pattern is. The match alone is dark on real dark or moving skin, so it was replaced by the match over what is
due (CAMNOISE.md). Predictors compared, trained without the recording under test; patches with 5 spreads or more due, 4 s:

| Due predicted from | Lowest 1 % of real patches get | Highest 1 % of pasted ones get | Real below that |
|---|---|---|---|
| Brightness only | 0.19 | 0.28 | 4.2 % |
| Four looks as published (Chen, Fridrich et al. 2008) | 0.29 | 0.35 | 2.2 % |
| Seven looks, face cells counting 20 times, **kept** | 0.40 | 0.32 | 0.7 % |
| The same and the noise's own strength | 0.40 | 0.33 | 0.6 %, but a paste lowers its own due: fewer pasted patches can decide (24 % against 27 %) |

How finely it can be mapped. The first 4.3 s of R1, front camera: as filmed, only encoded again, the face remade at 384 pixels with noise of its own, and only
its lower half. Share of the face called missing, %; the pattern was learnt from the other recordings alone:

| | Real | Encoded again | Face remade | Mouth remade: there / rest of the face |
|---|---|---|---|---|
| Patches, 4 x 5 | 0.0 | 12.2 | 61 | 32 / 0 |
| Sliding window, 40 pixels wide (Chen et al. 2008) | 8.9 | 20 | 51 | 29 / 25 |
| Sliding window, 96 | 1.7 | 14 | 55 | 11 / 17 |
| Guided filter (Chierchia et al. 2014) | 38 | 43 | 50 | 48 / 46 |
| Neighbours must agree, by total variation, best of six strengths | 0.1 | 0.0 | 81 | 0 / 0 |
| **Several scales, smallest that can tell** (Korus and Huang 2017), as first built | 0.9 | 7.7 | 75 | 27 / 3 |
| the same in `checks/noise/grain.py`, small gaps left out | 0.1 | 5.7 | 67 | 17 / 2 |

One recording, one person, one kind of fake.

Finding a pasted region without knowing the camera:

| Method | Licence | Result |
|---|---|---|
| Splicebuster (re-implementation in `CodeRafay/Forensic-Image-Analysis-Toolkit`) | BSD-3 | flags the pasted face in 0 of 48 frames, and the untouched face in 0 of 48: dropped |
| TruFor with Noiseprint++ (`grip-unina`) | informational and nonprofit use only; run for research, not in the examiner | flags the glasses' reflections, and in many frames the whole real face: 0.16 to 0.92 within 4 s, more when the face is darker than the room (rank correlation -0.66, 42 frames; shading only the face: 0.41 to 0.90). Remade face 0.94; with only the mouth remade it flags the whole face, 0.93 |
| IML-ViT, TruFor protocol (`SunnyHaze/IML-ViT`) | MIT | flags the screen's reflection in the glasses, the phone in the mirror and coloured things in the room; real face 0.16, remade 0.31, mouth remade 0.21 |
| Mesorch (`scu-zjz/Mesorch`) | MIT | flags the reflection in the glasses and the phone in the mirror; the same on the real and the remade face (0.02 and 0.01, whole frame) |
| SparseViT (`scu-zjz/SparseViT`) | CC-BY-4.0 | nearly silent on the front camera, flags the phone in the mirror; remade face 0.01 |
| PSCC-Net (`proteus1991/PSCC-Net`) | MIT | did not start here; not measured |
| DiffusionPrint | none stated | not run |

The four that ran, over videos: the square about the face, the median over a clip's frames of the mean score on the face. 107 public clips (52 real, 55 fake: swaps, lip
sync, wholly generated); 0.5 is chance. The last column is the first 4.4 s of four of the phone's own recordings, front camera.

| | Telling fake from real, public clips (95 % interval) | Fakes caught at 5 % false alarms | Own recordings: real / face remade |
|---|---|---|---|
| TruFor | 0.52 (0.41 to 0.63) | 4 % | 0.34 / 0.67, 0.26 / 0.51, 0.72 / 0.75, 0.61 / 0.79 |
| IML-ViT | 0.44 (0.33 to 0.56) | 2 % | 0.10 / 0.10, 0.13 / 0.14, 0.07 / 0.18, 0.26 / 0.57 |
| Mesorch | 0.52 (0.41 to 0.63) | 7 % | 0.01 / 0.03, 0.01 / 0.02, 0.01 / 0.02, 0.02 / 0.11 |
| SparseViT | 0.48 (0.38 to 0.60) | 4 % | all under 0.02 |

Only the 23 fakes with a face or mouth replaced in a real film: TruFor 0.60 (0.45 to 0.73), IML-ViT 0.46, Mesorch 0.62 (0.48 to 0.77), SparseViT 0.55. TruFor puts 88 % of
the real public clips over 0.5.

Again on the whole picture, three pictures a clip, and also by how closely the flagged area fits the face, since on single swaps the outline looks convincing:

| | Mean score on the face, all 55 fakes | Outline fits the face, all 55 | the same, 23 with a face or mouth replaced |
|---|---|---|---|
| TruFor | 0.46 (0.34 to 0.56) | 0.59 (0.47 to 0.69) | 0.59 (0.43 to 0.74) |
| IML-ViT | 0.46 (0.35 to 0.56) | 0.49 (0.38 to 0.60) | 0.52 (0.37 to 0.67) |
| Mesorch | 0.45 (0.34 to 0.57) | 0.54 (0.43 to 0.65) | 0.63 (0.49 to 0.78) |
| SparseViT | 0.41 (0.31 to 0.52) | 0.42 (0.32 to 0.53) | 0.50 (0.36 to 0.64) |

They outline real faces just as well: Mesorch's fit is 0.67 to 0.84 on three of four phone swaps, 0.00 on the fourth, and 0.85 on one of the real films they were made from.

Noise level against brightness (photon transfer curve): in R2 the real face has 0.62 of the expected noise and the
background 0.95, a gap as wide as on the fakes; the phone smooths skin and walls differently. Repeat of the noise from one
frame to the next: 0.06 to 0.16 on real faces, 0.03 to 0.13 on fakes.

## Codes and colour in the reflections

| | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|
| Codes in the glasses, bits | 184 | 27 | no codes shown | 8.7, below the limit of 10 | not legible | not legible |
| Same looks, codes of another time | 3.4 | none | | 0.4 | | |
| `zxing-cpp` (Apache-2.0), codes decoded | 0 | 0 | | 0 | 0 | 0 |
| Issued colour in the skin, bits (row already shown) | 82 | 25 | 57 | 46 | 17 | 8 |
| in the glint on the eye | 19 | 13 | 44 | 29 | 4 | 4 |
| in the glasses | 55 | 19 | 49 | 45 | 9 | 4 |
| on the wall behind (control) | 0 | 0 | 0 | 0 | 0 | 0 |

## Pulse

A pulse changes skin by about 0.3 %. The flashing screen changes it by many times that. After the issued colours are
regressed out in linear light, 2 to 7 % is left over. Test: a pulse of known rate is painted into the real footage, and
the method must name it within 5 beats a minute; guessing gets about 10 %.

| Painted pulse found, % | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|
| Strength 0.5 % | 10 | 13 | 0 | 3 | 20 | 13 |
| 1 % | 10 | 63 | 0 | 13 | 23 | 40 |
| 2 %, about seven times life | 23 | 97 | 3 | 33 | 23 | 63 |

Classical: green, CHROM, POS, ICA, PBV, LGI, OMIT, each with and without the light regressed out: 0 to 25 % at 0.3 to 0.5 %,
and films without any pulse give peaks as strong. `pyVHR` (GPL-3.0) holds the same methods and was not installed.

Learned models, all on the same clips. *Reference* is 16 clips of seated people in steady light with a contact sensor: it
shows that the model was run correctly.

| Family | Source | Reference, of 16 | Painted 0.5 to 1 %, light regressed out |
|---|---|---|---|
| FactorizePhys, 22 checkpoints | PhysiologicAILab, rPPG-Toolbox | 6 to 13 | 3 to 20 % |
| EfficientPhys, 6 | rPPG-Toolbox | 2 to 6 | 3 to 17 % |
| PhysNet, 5 | rPPG-Toolbox | 0 to 8 | 7 to 13 % |
| BigSmall, 3 | rPPG-Toolbox | 5 to 6 | 0 to 10 % |
| DeepPhys, 5; TS-CAN, 5 | rPPG-Toolbox | 0 to 5 | 0 to 13 % |
| PhysFormer, 3; RhythmFormer, 2 | rPPG-Toolbox | 0 to 5 | 3 to 13 % |
| MA-rPPG, 3 | own repository | 1 to 5 | 7 to 20 % |

The 13 networks of `open-rppg` that ran. Most give no answer below 8 s of film, so only clips they answered are counted.

| Network | Reference, of 16 | Painted 1 %, light regressed out | Painted 2 % |
|---|---|---|---|
| ME-chunk rlap / pure | **15** / 8 | 1 / 2 of 15 | 2 / 2 of 15 |
| FacePhys rlap | 13 | 4 of 30 | 4 of 30 |
| ME-flow rlap / pure | 11 / 8 | 4 / 4 of 30 | 6 / 5 of 30 |
| PhysNet rlap / pure | 10 / 11 | 1 / 2 of 20 | 3 / 2 of 20 |
| TS-CAN rlap / pure | 8 / 7 | 1 / 3 of 15 | 7 / 4 of 15 |
| RhythmMamba rlap / pure | 4 / 7 | 2 / 2 of 15 | 2 / 2 of 15 |
| EfficientPhys rlap / pure | 4 / 4 | 4 / 3 of 15 | 4 / 2 of 15 |

The best network reads 15 of 16 people in steady light and 1 of 15 here: the footage is the limit, not the model.

Licences: rPPG-Toolbox and FactorizePhys under a responsible-AI licence, open-rppg without a clear licence for its weights.
All were run for measurement only. In 33 to 76 % of the networks of the first table the real film gives the same rate as a still photo under
the same flashes: they read the screen.

Not run: iBVPNet (an operation missing on this GPU), PhysMamba (the toolbox's needs CUDA;
open-rppg's passed 6 GB and was stopped after about 20 minutes on four cores), PhysFormer from open-rppg (over 6 GB; the toolbox's
was run), 5 thermal FactorizePhys
checkpoints (need a thermal camera), VitalLens (a cloud service: private footage does not leave these machines).

**What would make it work:** 15 s or more of steady light with the face in view.

## Heartbeat and breathing as motion

| | Size |
|---|---|
| Head movement from a heartbeat | 0.1 to 0.3 mm |
| Noise of the head against the room | 0.53 to 19.9 mm |
| Phone's shake / a heartbeat in the hand | 0.03 to 0.21 g / about 0.005 g |

Planted beats are found at chance (0 to 25 %) in all six recordings. Breathing was not
measured by itself: at a usual 12 to 18 breaths a minute the longest view of the face, 9.6 s, holds two or three. Motion magnification (STB-VMM, Axial-MM, Deep-Motion-Mag, Fast-MM; MIT) was not run: on handheld
film it enlarges the shake with the signal and adds no information.

## Gaze

Test: does the answer hold still in the world for a living face, and turn with the head for a rigid mask? Only on
recordings with twins for that camera (R8 and R4 front, R2 and R1 back).

| Model | Licence | Result |
|---|---|---|
| UniGaze ViT-B | non-commercial, measured only | does not separate |
| ETH-XGaze ResNet-18 (`ptgaze`) | MIT | does not separate |
| L2CS Gaze360 | MIT | does not separate |
| `yakhyo/gaze-estimation` ResNet-50 | MIT | does not separate (SOFTFACE.md) |

Even agreement between models is lower on the living face than on the mask (R2: 0.20 to 0.47 against 0.49 to 0.70).
Not run: Gaze-LLE (finds what a person in a scene looks at, another question), RT-GENE and OpenFace (non-commercial),
3DGazeNet (repository not found where it was published).

## Skin beyond rigid motion

Leftover movement of mouth, cheeks or chin once the head is held still, in % of the face's width, by `checks/skin/check.py` with
only the tracker exchanged. The check speaks from 0.28 and 1.6 times the noise.

| Tracker | Licence | | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|---|---|
| **TAPNext++**, in use | Apache-2.0 | living | 0.08 | 0.21 | **0.37** | 0.68, noisy | **4.43** | **0.31** |
| | | highest of mask and photo | 0.05 | 0.09 | 0.10 | 0.10 | 0.08 | 0.10 |
| RAFT large (torchvision) | BSD-3 | living | **0.66** | 0.19 | **0.56** | **0.94** | 0.52, noisy | 0.25 |
| | | highest of mask and photo | 0.05 | 0.06 | 0.07 | 0.10 | 0.11 | 0.07 |
| AllTracker | MIT | living | **0.79** | **0.50** | **0.45** | **1.21** | **4.51** | **2.59** |
| | | highest of mask and photo | 0.08 | 0.11 | 0.20 | 0.23 | 0.22 | 0.17 |
| DIS optical flow (OpenCV) | Apache-2.0 | living | 0.33, noisy | 0.26 | **0.49** | **1.65** | **4.75** | **0.37** |
| | | highest of mask and photo | 0.10 | 0.16 | **0.29** | 0.20 | **0.32** | 0.26 |

Bold: the check would say "moves like skin". **TAPNext++ stays.** The others say it more often, but for the wrong reason:

- R1: while the face is near (0 to 4.5 s) RAFT reads 0.09 and AllTracker 0.11, like TAPNext++. Their high totals come from
  the later stretches, where the face is small in the mirror and the phone passes in front of the chin.
- R8: AllTracker's 2.59 is one stretch in which the chin "moves" 6.2 %; RAFT sees 0.15 there. It lost the chin.
- RAFT misses the laugh in R4. AllTracker's masks come twice as close to the limit. DIS passes two twins as skin.

Not run: CoTracker3 (CC BY-NC), SEA-RAFT and MEMFOF (BSD-3, successors of RAFT with the same weakness: they match pairs of
frames and do not know when a point is covered), LocoTrack (Apache-2.0, older than TAPNext++), MFT (non-commercial).

## Change of expression

EmotiEffNet-B0 (`sb-ai-lab/EmotiEffLib`, Apache-2.0): how much its answer changes once the head's pose is regressed out,
with colour and brightness removed so the flashes cannot speak.

| | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|
| Living | 0.45 | 0.59 | 1.77 | 1.24 | 0.83 | 0.80 |
| Highest of its five twins | 0.23 | 0.33 | 0.52 | 0.70 | 0.48 | 0.52 |
| Ratio | 1.95 | 1.79 | 3.38 | 1.76 | 1.73 | 1.55 |
| Ratio with the glasses covered | 1.67 | 1.54 | 2.94 | 1.84 | 1.79 | 1.21 |
| Ratio with the mouth covered | 2.43 | 1.70 | 1.33 | 0.96 | 1.37 | 1.10 |

It beats the twins in all six, but a mask in one recording (0.70) changes more than the living face in another (0.45), so
no fixed limit works. Measuring each film against its own twin would need film of real masks under these flashes to know
what a mask scores, because a twin is cleaner than any film. Without that it is not shown.

Action units, OpenGraphAU ResNet-50 (`lingjivoo/OpenGraphAU`, Apache-2.0), same test, change of its 41 outputs times 100:

| | R1 | R2 | R5 | R6 | R4 | R8 |
|---|---|---|---|---|---|---|
| Living | 6.41 | 5.38 | 5.82 | 5.29 | 5.50 | 6.37 |
| Highest of its five twins | 2.76 | 3.63 | 3.56 | 4.29 | 3.90 | 4.70 |
| Ratio | 2.33 | 1.48 | 1.63 | 1.23 | 1.41 | 1.36 |
| Ratio with the glasses covered | 2.71 | 1.59 | 1.54 | 1.35 | 1.43 | 1.28 |
| Ratio with the mouth covered | 2.04 | 1.18 | 1.14 | 1.05 | 1.20 | 1.18 |

Here every living face is above every twin, but by 5.29 to 4.70, and with the glasses covered by 4.30 to 4.23. That is no
margin to judge a stranger by. Not shown, for the same reason as above. **It is the best candidate if film of real masks
under these flashes becomes available.**

Not run: ME-GraphAU (MIT; the same network trained on fewer action units), LibreFace and OpenFace 3.0 (licence),
Py-Feat (separate terms for its weights), SMIRK (needs the FLAME head, own licence). They name the same movements.
