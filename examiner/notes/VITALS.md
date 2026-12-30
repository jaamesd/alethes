# Signs of life: pulse, blinking, non-rigid face motion

`checks/actions/vitals.py` measures three things in a selfie-style video and reports them as evidence for a human reviewer. It is not a verdict.

The viewer no longer shows blinks or pulse: neither beats its control on the real recordings (TRIED-SIGNALS.md).

```python
import vitals
result = vitals.analyze_video(path, schedule=None, max_seconds=None)   # JSON-serialisable dict
```

```
.venv-vitals/bin/python -m checks.actions.vitals video.mp4 [--schedule slots.json] [--max-seconds 30]
```

## What the measurements are worth (2026-12-22)

| signal | what it can show | what it cannot |
|---|---|---|
| Pulse | When it says `found`, it was right on real physiology (0 wrong in 172 reference windows of 15 and 30 s; 1 wrong among 615 windows of the length sweep) and never fired on a print, cutout, paper, resin or silicone mask (0/45 clips of 10 s or more). | A missing pulse means nothing. It was never found on a phone clip of a live person (0/37 real sample clips, 0/16 live anti-spoofing clips of 10 s or more). During Alethes's colour flashing it is not recoverable at all. |
| Blink | Detected blinks were real in 20 of 20 I looked at. A print, cutout or resin mask gave 0 blinks in 67 clips. | Absence is weak: 18 of 32 live people with measurable eyes did not blink in clips of mostly 5 to 9 s. Silicone masks with eye holes blink (7/9). The miss rate was not audited. |
| Non-rigid motion | "Articulating" (lips opening and closing at speech rate) was seen in 32/35 talking real people and 0/194 physical attacks (print, cutout, paper, resin, silicone). | "Frozen" does not separate a silent live person (23/53 frozen) from a print (17/29). Screen replays and deepfakes articulate like live people. |

Consequences for the protocol:

- A pulse reading needs a window the current recording does not have: 12 s or more of uninterrupted face (15 to 30 s is better), phone held still, **screen colour constant**. See "Colour flashing".
- Expression is only evidence if the subject is asked to speak. Then a rigid mask or photo cannot follow.
- These signals do not separate deepfakes from real video on the 82-clip set (pulse AUC 0.48, motion 0.72).

## Components

| part | choice | version / revision | licence |
|---|---|---|---|
| Face landmarks, blendshapes, head pose | MediaPipe Face Landmarker (478 points, 52 blendshapes, 4x4 pose matrix), image mode on a crop | pip `mediapipe==1.5.0`; model `face_landmarker.task` float16/1 from `storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/`, sha256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` (the bucket has no revisions, so the hash is the pin; checked at load) | Apache-2.0 (package; the model is published under the same terms according to its model card, which I did not re-read) |
| Face detector | OpenCV YuNet, loaded as `checks/detector/check.py` does | HF `opencv/face_detection_yunet` @ `3cc26e7f1014a5ee5d74a42acee58bafc9d0a310`, `face_detection_yunet_2023mar.onnx` | as recorded in DETECTORS.md |
| Pulse | POS (Wang et al. 2017) as the estimate; CHROM (de Haan and Jeanne 2013) and green-only reported beside it | implemented in `checks/actions/vitals.py`, numpy only | project code |
| Decoding | `cv2.VideoCapture` (FFmpeg backend), real frame timestamps, auto-rotation | `opencv-python-headless==5.1.0.95` (already pinned) | |

Both model files are tflite/onnx: no pickle, no remote code. The landmarker is downloaded on first use to `~/.cache/boreal-vitals/` (`ALETHES_VITALS_CACHE` overrides; `ALETHES_FACE_LANDMARKER` points at a local copy for hosts without network).

### Tried and dropped

| candidate | outcome |
|---|---|
| `yarppg` | Not on PyPI (GitHub only, v1.0, MIT). Depends on mediapipe and opencv-contrib. Its algorithm is the POS/CHROM family implemented here. |
| `pyVHR` | PyPI 2.0 is a stale stub with no declared dependencies; the repository is GPL-3.0. Not installed. |
| `rPPG-Toolbox` | A research repository, not a package; checkpoints are PyTorch pickles. Its model families were tried through `open-rppg`. |
| `open-rppg` 0.1.1 | Installs (needs `setuptools<81`). Used as a baseline only: weights ship inside the wheel "under the terms of the original papers" with no licence, one loader unpickles its state, and it pulls jax, keras, onnxruntime and `opencv-python` (a second `cv2`). On the first 30 s of 7 MCD clips: FacePhys within 3 bpm 6/7 (MAE 1.1), PhysNet 5/7 (4.3), TS-CAN 4/7 (9.2), POS here 6/7 (8.6, one outlier). Seven windows cannot rank them. |
| `neurokit2`, `heartpy` | Not needed: the estimate is a spectral peak, no beat-to-beat analysis. |
| MediaPipe video mode / tracking across frames | Image mode on a crop cut from full-resolution pixels is faster and keeps small faces (4K mirror mode) at full detail. |
| Background as illumination reference | Makes real pulse worse (MCD right windows 97 to 88 of 123) and produced false `found` in the flash test. Available as `correction="background"`, off by default. |

## How it works

1. **Extraction** (`extract_traces`, the only slow step). Frames are read with their real timestamps (variable frame rate is kept; more than 30 fps is decimated by an integer). YuNet finds the largest face; the landmarker runs on a square crop taken from source pixels; the next frame's crop follows the landmarks, with a YuNet re-check every 15 frames. Per frame: 478 landmarks, 52 blendshapes, yaw/pitch/roll, and mean colour of forehead, both cheeks, neck (skin-coloured pixels below the chin) and the background outside the head-and-torso column. The result is a `Traces` object (`save`/`load` as npz).
2. **Segments**. Face stretches shorter than 1 s are dropped (they were the phone's own screen in a mirror). Pulse and motion use the longest continuous stretch; blinks use all stretches.
3. **Pulse**. Region colours are resampled to 30 Hz, optionally corrected for known screen light, projected with POS, band-passed 0.65 to 4 Hz. Reported: peak bpm, de Haan SNR, peak dominance (peak over the strongest unrelated peak), agreement of the three face regions, stability over sub-windows, the same analysis on the background, and whether head motion has the same rhythm.
   `found` needs all of: SNR ≥ −2 dB, dominance ≥ 6 dB, at least 2 of 3 regions within 6 bpm, at least 75% of sub-windows agreeing, peak ≥ 45 bpm, background not carrying the peak, no head-motion signal at the peak, head speed ≤ 1.5 eye-distances/s, and (with a schedule) the removed screen light not more than 6 dB above the peak.
   With a schedule, each palette colour gets its own fitted response (plus a 0.3 s lagged copy, a distance term from face size, and the torch level if given); samples inside colour transitions are bridged. A schedule whose colours do not repeat (more than 10 distinct, or fewer than two slots per colour) falls back to a linear model in gamma-2.2 light. `correction=` on `estimate_pulse` selects `none`, `schedule`, `schedule-linear`, `background` or `schedule+background`.
   `not_found` needs dominance < 3 dB with none of the excuses. Everything else is `cannot_tell` with reasons (`too_short`, `face_too_small`, `too_dark`, `too_much_motion`, `heavy_compression`, `face_not_tracked`, `background_carries_same_periodicity`, `peak_coincides_with_head_motion`, `peak_at_band_edge`, `screen_light_dominates`, `weak_or_uncorroborated_periodicity`).
4. **Blink**. Mean of `eyeBlinkLeft/Right` against a running baseline: onset when it rises 0.25 above baseline and passes 0.35; both eyes must close; longer than 600 ms is a "long closure", not a blink. A closure counts only with the head within 35° yaw and 25° pitch and turning less than 10° in the surrounding 0.6 s. Eye-aspect-ratio from the landmarks is reported per event as a cross-check.
5. **Non-rigid motion**. Landmarks are aligned to a neutral frame with a 3D similarity fitted on points that expression barely moves; what remains, as a percentage of the inter-ocular distance (IOD), is split into mouth, brows, eyelids, jaw. Leakage from head pose is regressed out. The decision uses the lip-to-lip distance in the 1 to 6 Hz band, which no rigid alignment error can fake:
   `articulating` ≥ 2.0% IOD; `frozen` when lip opening < 0.5%, mouth < 1.0% and brows < 0.7%; `some_motion` in between; `jitter` when the mouth moves but its spectrum is flat (no temporal smoothness).
6. **Summary**. `signs_found` = pulse found, or articulating and a blink. `none_found` = frozen and no blink over at least 10 s of face. Otherwise `inconclusive`. A missing pulse is never counted against.

## Output

```
version            "vitals-2"
video              width, height, rotation, nominal_fps, decimation, bitrate_kbps
quality            duration_s, frames, fps, variable_frame_rate, face_coverage, tracked_seconds, longest_segment_s,
                   face_segments, analysed_segment_s [start, end], bits_per_pixel, face_width_px, iod_px, skin_luma,
                   head_speed_iod_per_s, yaw_abs_p95, pitch_abs_p95
pulse              status found|not_found|cannot_tell, reasons[], bpm, snr_db, dominance_db, confidence 0..1, method,
                   methods{pos,chrom,green: bpm,snr_db,dominance_db},
                   regions{forehead,cheek_l,cheek_r,neck: bpm,snr_db,dominance_db,snr_at_face_bpm_db,pixels;
                           neck also skin_fraction, found, face_snr_at_neck_bpm_db},
                   agreement{regions_agreeing,of,mean_abs_corr},
                   control{available,bpm,snr_db,snr_at_face_bpm_db,abs_corr_with_face,carries_face_peak},
                   stability{windows,agreeing}, motion{head_speed_iod_per_s,peak_coincides_with[]},
                   illumination{schedule_used,background_used,mode,model,lag_ms,r2_schedule_only,r2{region},
                                torch_used,removed_light_vs_peak_db},
                   flags[]  ("neck_pulse_without_face_pulse")
blink              status found|not_found|cannot_tell, reasons[], count, rate_per_min, observed_seconds,
                   events[{t_s,duration_ms,peak,ear_drop}], long_closures, rejected_off_pose, mean_duration_ms,
                   ear_confirmed, eye_openness_range
motion             status articulating|some_motion|frozen|jitter|cannot_tell, reasons[], frozen_face, articulating, jitter,
                   mouth_open_fast_pct_iod, mouth_open_range_pct_iod, mouth_pct_iod, brows_pct_iod, eyelids_pct_iod,
                   jaw_pct_iod, fast_band_pct_iod{}, noise_ratio{}, blendshape_activity{mouth,brows}
life               status signs_found|none_found|inconclusive, reasons["for: …","against: …","unknown: …"],
                   flags[]  (frozen_face, eyes_move_face_frozen, jittering_face, neck_pulse_without_face_pulse)
timing             extract_s, analyze_s
```

## Wiring into a server

One call, blocking, a few seconds: run it off the event loop.

```python
schedule = [{"t_ms": slot["t_ms"] - t_start_ms, "rgb": slot["rgb"], "torch_level": slot.get("torch_level", 0.0)}
            for slot in report["structural"]["slots"]]
result = vitals.analyze_video(video_path, schedule)
```

- `t_ms` must be **video time**: milliseconds from the first video frame. The slots in a bundle carry epoch milliseconds, so subtract the epoch time of frame 0 (the first commit's `t_start_ms`, as `signals.py` does). On the two real recordings with a long face stretch the fitted screen-to-camera lag was 50 and 67 ms, so that origin is right to within a frame or two. The lag is searched from −100 to +500 ms.
- `rgb` is the slot's colour as sent to the screen. `torch_level` is optional.
- Extraction is serialised by a lock (one landmarker per process). For throughput use processes.
- `vitals.extract_traces`, `analyze_traces`, `pos`, `schedule_light`, `face_segments`, `slice_frames` are stable entry points for the viewer.

### Dependencies to add to `.venv`

`requirements.txt`, installed with `--no-deps`:

```
uv pip install --no-deps --python .venv/bin/python -r requirements.txt
```

mediapipe 1.5.0, absl-py 2.5.1, flatbuffers 25.12.19, certifi 2026.11.20, matplotlib 3.11.2 (imported by mediapipe at import time) with contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, kiwisolver 1.5.1, pyparsing 3.3.4, python-dateutil 4.0.0, tzdata 2026.6.

- Dry run against `.venv` (not applied): 12 packages added, none changed or removed; torch 2.16.0, numpy 2.5.5 and opencv-python-headless 5.1.0.95 stay.
- **Hazard**: without `--no-deps` the resolver adds `opencv-contrib-python==5.1.0.95` and `sounddevice`. The resolver reports no conflict, but opencv-contrib installs a second `cv2` directory over the pinned headless one. Neither package is used by the Face Landmarker.
- `uv pip check` then reports mediapipe's two undeclared-as-installed requirements (opencv-contrib-python, sounddevice). That is expected.
- Verified in a scratch replica (`work/vitals/venv-check`: `requirements.txt` plus the file above): `vitals`, `detectors`, torch and cv2 import together and `test_vitals.py` passes 12/12.

## Runtime

M5 Max, one process at nice 15 while the machine was at load 12 to 14.

| clip | frames | time |
|---|---|---|
| 15 s 1080p H.264 16 Mbps, 24 fps | 360 | 3.0 s (3.7 s on the first call, with model load) |
| 15 s 4K portrait HEVC 24 Mbps with a rotation tag, 24 fps | 360 | 6.6 s |
| Real recording, 1080x1920 H.264, 9.6 s, 30 fps | 287 | 7.0 to 7.7 s |
| Real recordings, 2160x3840 HEVC, 11.0 / 12.5 / 23.1 s, 30 fps | 332 / 377 / 693 | 12 / 10.5 to 13 / 34 to 36 s |

The synthetic clips meet the 10 s budget. The real mirror-mode recordings do not: 1.0 to 1.5 s per second of video. They are 30 fps, software-decoded 4K HEVC, and when the face is lost the detector runs on every frame. Analysis after extraction is 0.1 s. Hardware decoding was not tried.

## Evaluation

Synthetic clips are described by a spec dict (`vitals_bench.render`): `src`, `seconds`, `start`, `still` (repeat one frame), `attack` (photo, bent_photo, replay, mask, mask_eyes), `pulse_bpm`, `pulse_amp`, `screen` (flash strength) with `schedule`, `auto_exposure`, `motion` (handheld level), `brightness`, `scale`, `canvas` (place the scaled clip in a larger frame), `noise`, `bpp` (bits per pixel), `codec`, `seed`, `keep`. Rendered videos are deleted after extraction; traces are cached in `work/vitals/synth`.

All tables are produced by `vitals_bench.py` (`samples`, `gt`, `inject`, `flash`, `limits`, `attacks`, `pad`, `runtime`; `prepare` renders the synthetic clips). JSON results are in `work/vitals/bench/`. The benchmark caps itself at 3 single-threaded workers at nice 15.

### Reference data

| set | what | source |
|---|---|---|
| MCD-rPPG | 16 webcam clips of 8 seated people (640x480 MPEG-4, face about 75 px wide, about 180 s), 100 Hz contact PPG synchronised per frame | HF dataset `kyegorov/mcd_rppg` @ `bf59b3cd1414c2a510d83c3125f16bb87d469ebb`, CC-BY-4.0, not gated |
| VitalLens sample | 1 clip with reference PPG | `Rouast-Labs/vitallens-python` @ `8dd7bfa75e735cd693ebed513fa8ad830aa90928`, MIT |
| Samples | 82 clips: 37 real, 45 fake | `work/samples` |
| Presentation attacks | 329 clips: 78 live, 29 print, 32 cutout, 97 paper mask, 6 resin mask, 30 silicone mask, 46 screen replay, 11 other | `work/pad/dl/data` (collected by the solidity module) |
| Real Alethes recordings | 4 bundles | `work/bundles` |

Not obtainable without a form or account: UBFC-rPPG (quota exceeded on the official share), PURE, COHFACE, VIPL, MMPD and the rest. LGI-PPGI's link is dead.

### Pulse against a contact reference

Windows with a usable reference (reference PPG SNR ≥ 3 dB).

| window | method | windows | within 3 bpm | median error | `found` | found and right | found but wrong |
|---|---|---|---|---|---|---|---|
| 15 s | POS | 123 | 78.9% | 0.8 bpm | 30.9% | 30.9% | 0% |
| 15 s | CHROM | 123 | 42.3% | 7.4 bpm | 5.7% | 4.9% | 0.8% |
| 30 s | POS | 49 | 91.8% | 0.2 bpm | 38.8% | 38.8% | 0% |
| 30 s | CHROM | 49 | 65.3% | 0.5 bpm | 6.1% | 6.1% | 0% |
| 11.7 s (VitalLens) | POS | 1 | 74.9 vs 75.6 bpm | | found | | |

Recording length (same clips, POS):

| length | windows | within 3 bpm | `found` | found but wrong |
|---|---|---|---|---|
| 5 s | 90 | 25.6% | 0% | 0% |
| 8 s | 90 | 46.7% | 0% | 0% |
| 10 s | 90 | 60.0% | 2.2% | 0% |
| 12 s | 90 | 72.2% | 34.4% | 1.1% |
| 15 s | 90 | 76.7% | 30.0% | 0% |
| 20 s | 85 | 77.6% | 30.6% | 0% |
| 30 s | 80 | 86.2% | 36.2% | 0% |

Thresholds were chosen on these positives and on 59 negatives (print, paper, cutout and resin clips of 10 s or more, and MCD windows with a wrong estimate): the rule above gave 0 false `found` there. The same data served to set and to score the rule, so the 0% is optimistic.

### Injected pulse (signal chain only)

A known waveform (0.5% of skin colour, mostly green, skin-masked, spatially smooth) is added to a face video, which is then re-encoded with H.264. **This validates decoding, region tracking and spectral estimation. It says nothing about physiology**: real pulse is weaker and less uniform. "Still" carriers are one frame repeated (no pulse of their own); "live" carriers keep their own motion and pulse. One candidate carrier was excluded because the injector's skin-colour mask covered ≤ 1% of that face, so nothing was injected.

| carrier | pulse | bitrate (1080p30 equivalent) | within 3 bpm | found and right | found but wrong |
|---|---|---|---|---|---|
| still | none | 16 to 1 Mbps | | | 0/15 |
| still | 0.5% at 54/72/96 bpm | 16 / 8 / 4 / 2 Mbps | 9/9 each | 9/9, 8/9, 9/9, 9/9 | 0 |
| still | 0.5% | 1 Mbps | 7/9 | 5/9 | 0 |
| still | 0.25% at 72 bpm | 16 / 4 Mbps | 2/2, 2/2 | 2/2, 2/2 | 0 |
| still | 1% at 72 bpm | 16 / 4 Mbps | 2/2, 2/2 | 1/2, 1/2 | 0 |
| live (talking) | none | 16 to 1 Mbps | | | 0/15 |
| live (talking) | 0.5% at 72 bpm | 16 / 8 Mbps | 3/3, 3/3 | 1/3, 1/3 | 0 |
| live (talking) | 0.5% at 72 bpm | 4 / 2 / 1 Mbps | 1/3 each | 1/3, 1/3, 0/3 | 0 |

Face size (still carrier, 0.5% at 72 bpm):

| frame | face width | result |
|---|---|---|
| H.264, constant bits per pixel | 374, 276, 187, 138 px | right and `found` (4/4) |
| | 93 px | right (72.9), `cannot_tell` |
| | 68 px and below | gated `face_too_small`; estimate right in 2 of 5 |
| 4K portrait HEVC 24 Mbps, slight handheld motion | 312, 208 px | right (71.4) and `found` |
| | 156 px | right (71.4), `cannot_tell` |
| 4K portrait HEVC 24 Mbps, no motion | 312, 208, 156 px | right (71.2, 71.2, 70.5); `cannot_tell` because the synthetic background is a blurred copy of the face and carries the pulse too |

Sweeps of size, bitrate, brightness and motion on re-rendered MCD clips (real pulse) used only 4 clips and are not usable: the unmodified row itself read 0/4 right, the 0.75x row 3/4. They are in `limits.json` and should be ignored for pulse. Blink counts in the same sweep are informative: 17 at full size, 12 at a 19 px face, 7 at 14 px; 17 at 0.26 bits/pixel, 6 at 0.032, 2 at 0.016.

### Colour flashing

Synthetic stress: the schedule's colours (400 to 1000 ms slots) multiply the scene in linear light, strongest on the face, with what the examiner does not know: 30 to 120 ms latency, ±12 ms jitter per slot, smoothstep fades of 40 to 100 ms, display gamma 2.4, simulated auto-exposure and white balance, optional handheld motion, noise, H.264. Strength 3%, 8%, 20% of scene brightness (skin modulation up to about 2.5% rms). 15 s clips.

Without flashing the same clips read: injected pulse 18/18 within 3 bpm (15/18 `found`); real MCD pulse 10/18.

| pulse | correction | clips | within 3 bpm | found and right | found but wrong | false `found` on clips with no pulse |
|---|---|---|---|---|---|---|
| injected 0.5% | none | 72 | 0 | 0 | 0 | 0/24 |
| injected 0.5% | schedule (default) | 72 | 16 | 0 | 0 | 0/24 |
| injected 0.5% | schedule, screen-light guard off | 72 | 16 | 3 | 2 | 1/24 |
| injected 0.5% | schedule, linear-light model | 72 | 13 | 0 | 0 | 0/24 |
| injected 0.5% | background | 72 | 5 | 0 | 0 | 0/24 |
| injected 0.5% | schedule + background | 72 | 19 | 0 | 0 | 0/24 |
| real (MCD) | none | 54 | 0 | 0 | 0 | |
| real (MCD) | schedule (default) | 54 | 12 | 0 | 0 | |
| real (MCD) | schedule, linear-light model | 54 | 13 | 0 | 0 | |
| real (MCD) | background | 54 | 8 | 0 | 0 | |
| real (MCD) | schedule + background | 54 | 14 | 1 | 0 | |

By strength, schedule correction, injected pulse: 3% 4/18, 8% 10/36, 20% 2/18.

Reading:

- Uncorrected, flashing destroys the estimate (0 of 126) but never produces a false `found`: the background control and the agreement rules hold.
- Regressing the schedule out brings the right rate from 0% to about 22%. That is far from usable, and without a guard the `found` it produces is wrong as often as right (3 right, 2 wrong, 1 on a clip with no pulse).
- The guard (`screen_light_dominates`: the removed light is more than 6 dB above the remaining peak at its frequency) therefore turns every such case into `cannot_tell`. With a schedule and visible flashing the module will not say `found`.
- Two regression models were compared: one free response per palette colour (default; needs no gamma or colour-mixing model) and linear in gamma-2.2 light. No measurable difference on synthetic data; the palette model fits the real recordings better (R² 0.85 to 0.94 against 0.81 to 0.93).

**The real recordings are much harder than the stress test.** In `R5` (mode 1, 9.6 s) skin colour swings 38 to 63% peak to peak with the screen, 12 to 20% rms: about seven times the strongest synthetic level, and far above a pulse (typically a few tenths of a percent; not measured here). The schedule fit explains 85 to 94% of it at 67 ms lag, which leaves a residue more than ten times a pulse. Uncorrected, face and background both peak at 44.6 bpm (the flashing; flagged as background-carried). The linear model left a 53 bpm peak in all three face regions; the palette model left none (peaks at 109, 122, 167 bpm). So that 53 bpm was regression residue, not a heartbeat.

**Conclusion: pulse is not recoverable while the screen flashes, at any length, face size or motion level tested.** What would make it recoverable is a quiet window in the protocol: constant screen colour for 12 to 15 s or more with the face framed and the phone still. Not tested: longer slots, or slot timing moved out of the 0.65 to 3 Hz band.

### The four real recordings

Schedule from the report's slots minus the first commit's `t_start_ms`, torch level included.

| recording | video | face | pulse | blink | motion | life |
|---|---|---|---|---|---|---|
| R5 | 1080x1920, 9.6 s | 636 px, tracked throughout | cannot_tell: 9.6 s < 10 s; screen light 18 dB above the peak | none in 9.6 s | some_motion (lips 1.1%) | inconclusive |
| R12 | 2160x3840, 12.5 s | 467 px, longest stretch 2.7 s, moving 5.3 IOD/s | cannot_tell: too short | cannot_tell: 2.7 s of face | cannot_tell | inconclusive |
| R6 | 2160x3840, 23.1 s | 1344 px, tracked 10.2 s, longest stretch 7.9 s | cannot_tell: too short | none in 10.2 s | some_motion (lips 1.6%) | inconclusive |
| R4 | 2160x3840, 11.0 s | 961 px, tracked 5.3 s, longest stretch 3.9 s | cannot_tell: too short | none in 5.3 s | articulating (lips 3.2%) | inconclusive |

- In the mirror recordings the face is in view at the start and end; in between the camera sees the mirror with the phone in front of the face. No stretch reaches 10 s.
- I looked at the strongest eyelid closures in R5 and R6: motion blur and screen reflections in the glasses, no clear blink. The subject may simply not have blinked, or blur hid it.
- In R6 the landmarker accepted the phone's QR screen as a face for 0.8 s. Stretches under 1 s are now dropped; a longer false face would not be.
- The bundles' `video.mp4` declare a container duration of about 2600 s; bitrate is now taken from file size and real timestamps (0.098 bits/pixel).

### Live person versus presentation attack

Synthetic attacks built from 8 real talking clips, each passed through the same simulated camera (handheld motion, noise, 8 Mbps H.264). "photo": one frame moved and tilted by hand. "bent_photo": the same on a flexing cylinder. "replay": the video re-shown with gamma change, blur, moiré and banding. "mask": the face texture of one frame rigidly following the real head in 3D. "mask_eyes": the same with the live eyes showing through holes.

| attack | n | signs_found / none_found / inconclusive | blink found | motion | flags |
|---|---|---|---|---|---|
| live | 8 | 7 / 0 / 1 | 8 | articulating 7, some 1 | neck_pulse_without_face_pulse ×1 (false) |
| photo | 8 | 0 / 3 / 5 | 0 | frozen 6, some 2 | frozen_face ×6 |
| bent photo | 8 | 0 / 3 / 5 | 0 | frozen 3, some 5 | frozen_face ×3 |
| mask | 8 | 0 / 4 / 4 | 0 | frozen 6, some 2 | frozen_face ×6 |
| mask with live eyes | 8 | 0 / 1 / 7 | 3 | frozen 5, some 3 | frozen_face ×5, eyes_move_face_frozen ×2 |
| replay | 8 | 7 / 0 / 1 | 8 | articulating 7, some 1 | none |

Lip opening at 1 to 6 Hz separates live from photo, bent photo and both masks with AUC 1.00 here (live median 4.2% IOD, attacks at most 0.8%). Against replay it is 0.53 [0.23 to 0.81]: a replay carries the original's blinks and speech. That attack belongs to the solidity module.

Mask with a pulse on the skin around it (1% injected on all skin, three carriers): the bare face reads `found` at 72 bpm in 3/3; with a mask the face is not `found` in 6/6. The neck region still carried the pulse and raised `neck_pulse_without_face_pulse` in 2 of 6 (one carrier); on the other two carriers the neck signal was too weak (collar, beard). The flag also fired with no mask present on 1 of 8 live clips here, 1 of 46 real replays and 1 of 45 deepfakes. It is a hint, with a false-alarm rate I cannot bound from this. Ears are not measured.

Real attacks (public anti-spoofing sets; most clips are 5 to 9 s, live subjects are silent and many turn or zoom on instruction):

| label | n | signs_found / none_found / inconclusive | pulse found | blink found / not / cannot tell | motion: articulating / some / frozen / cannot tell |
|---|---|---|---|---|---|
| live | 78 | 1 / 2 / 75 | 0 | 14 / 18 / 46 | 2 / 28 / 23 / 25 |
| print | 29 | 0 / 3 / 26 | 0 | 0 / 13 / 16 | 0 / 12 / 17 / 0 |
| cutout | 32 | 0 / 4 / 28 | 0 | 0 / 6 / 26 | 0 / 6 / 5 / 21 |
| paper mask | 97 | 0 / 0 / 97 | 0 | 4 / 20 / 73 | 0 / 27 / 31 / 39 |
| resin mask | 6 | 0 / 1 / 5 | 0 | 0 / 6 / 0 | 0 / 1 / 5 / 0 |
| silicone mask | 30 | 0 / 0 / 30 | 0 | 7 / 2 / 21 | 0 / 9 / 9 / 12 |
| screen replay | 46 | 0 / 6 / 40 | 0 | 9 / 8 / 29 | 2 / 25 / 6 / 13 |

AUC, live higher, bootstrap over source folders:

| attack | blink count | lip opening 1 to 6 Hz | eyelid motion | pulse peak dominance |
|---|---|---|---|---|
| print | 0.60 [0.54 to 0.69] | 0.66 [0.46 to 0.94] | 0.72 [0.48 to 0.97] | 0.40 [0.25 to 0.59] |
| cutout | 0.62 [0.55 to 0.70] | 0.61 [0.44 to 0.95] | 0.57 [0.39 to 0.94] | 0.66 [0.37 to 0.80] |
| paper mask | 0.57 [0.47 to 0.67] | 0.56 [0.36 to 0.76] | 0.66 [0.50 to 0.80] | 0.52 [0.37 to 0.67] |
| resin mask | 0.62 [0.55 to 0.69] | 0.55 [0.34 to 0.74] | 0.83 [0.70 to 0.93] | 0.28 [0.06 to 0.53] |
| silicone mask | 0.46 [0.30 to 0.59] | 0.44 [0.32 to 0.60] | 0.45 [0.28 to 0.67] | 0.61 [0.44 to 0.77] |
| screen replay | 0.49 [0.38 to 0.64] | 0.36 [0.22 to 0.58] | 0.32 [0.15 to 0.67] | 0.63 [0.51 to 0.76] |
| all attacks | 0.55 [0.47 to 0.64] | 0.52 [0.39 to 0.64] | 0.57 [0.44 to 0.70] | 0.53 [0.42 to 0.66] |

Reading: on recordings where the live person is passive and silent, these signals separate live from attack weakly or not at all. The best cells are eyelid motion against resin masks (0.83) and prints (0.72, interval reaching 0.48); over all attacks every score is between 0.52 and 0.57. The synthetic result shows what changes when the person talks. Blink false positives matter more than the AUC shows: with the pose gate, print, cutout and resin gave 0 blinks in 67 clips; without it a tilted print gave 4/29 (I looked at two: glasses on tilting paper). Paper-mask blinks (4/97) were not inspected; such masks often have eye holes.

`none_found` on live people: 2 of 78 (2 of the 16 live clips of 10 s or more). A silent person who does not blink for 10 s gets it.

### Real versus deepfake (82 clips)

| score (higher = real) | all fakes (37 vs 45) | face swaps (23) | generated talking heads (22) |
|---|---|---|---|
| pulse SNR | 0.48 [0.34 to 0.64] | 0.43 [0.29 to 0.64] | 0.53 [0.36 to 0.70] |
| pulse peak dominance | 0.43 [0.31 to 0.56] | 0.47 [0.31 to 0.62] | 0.39 [0.23 to 0.55] |
| blink rate | 0.57 [0.44 to 0.69] | 0.51 [0.35 to 0.70] | 0.63 [0.45 to 0.78] |
| lip opening 1 to 6 Hz | 0.63 [0.47 to 0.77] | 0.59 [0.38 to 0.76] | 0.67 [0.51 to 0.82] |
| mouth motion | 0.72 [0.60 to 0.82] | 0.68 [0.51 to 0.81] | 0.76 [0.63 to 0.88] |
| brow motion | 0.72 [0.60 to 0.85] | 0.64 [0.46 to 0.84] | 0.82 [0.68 to 0.92] |
| eyelid motion | 0.70 [0.57 to 0.82] | 0.60 [0.43 to 0.80] | 0.80 [0.65 to 0.92] |

AUC with a bootstrap over source identities. Pulse was `found` in 0 of 37 real and 1 of 45 fake clips (a Hallo2 clip at 93 bpm). `signs_found`: 27 of 37 real, 23 of 45 fake.

Answer: pulse does not separate real from fake on this set at all. Motion amplitudes separate weakly (0.70 to 0.72), mostly against generated talking heads, which move less. That difference is confounded with source: the real and fake clips come from different datasets, framings and codecs, and no paired analysis was done. Blinks are preserved by swaps and present in most generators. None of this is a deepfake detector.

Per category: the two mirror selfies from Commons could not be measured (phone in front of the face, several reflections); CelebV-HQ clips are 3.5 to 7.6 s, too short for pulse and mostly for blinks.

## Requirements for a reading

| signal | minimum | basis |
|---|---|---|
| Pulse | 12 s of uninterrupted face (gate is 10 s; `found` is rare below 12); 15 to 30 s preferred | MCD length table |
| | face ≥ 70 px wide (gate); `found` seen from about 140 px in ordinary frames and about 200 px in 4K HEVC at 24 Mbps | injection only |
| | bitrate ≥ 2 Mbps at 1080p30 (0.03 bits/pixel gate) | injection only |
| | head speed ≤ 1.5 IOD/s, skin luma ≥ 40, 12 fps or more | gates; motion and darkness limits not established on real pulse |
| | no screen flashing | flash test and real recordings |
| Blink | eyes ≥ 40 px apart, 15 fps, 5 s of face, head near frontal | gates; contact sheets |
| Motion | face ≥ 60 px, 3 s of face | gates |

For mirror mode (face 150 to 300 px in a 4K frame): resolution is enough for blinks and motion; for pulse the injected test reads the right rate at 156 to 312 px but only calls it `found` at 208 px and above. The binding limit in the real mirror recordings is not size but that the face is visible for under 8 s at a time while the phone moves at 2 to 5 IOD/s.

## Tests

`test_vitals.py` (plain script, 19 s, 12/12 passing in `.venv-vitals` and in the replica): injected pulse recovered within 3 bpm at 54/72/96 bpm from traces and from rendered H.264 video; noise is not a pulse; short clip is `cannot_tell`; a three-colour 400 ms screen cycle is reported as a 50 bpm pulse without the schedule and not with it; schedule regression keeps a real 84 bpm pulse (both light models); flicker shared with the background is not a pulse; blinks counted; rigid head is frozen and a talking one is not; summary logic; a looped still gives `none_found`; variable frame rate timestamps and rotation metadata are honoured.

## Not verified

- Pulse on a real Alethes recording: none has a usable window, and none has a reference.
- Pulse on phone video of any kind with a reference: MCD is a seated webcam set. Every pulse limit for size, bitrate, 4K HEVC and motion comes from injection, which tests the signal chain only.
- The `found` rule on independent data: thresholds were set and scored on the same clips.
- The real app's fade shape, latency stability, exposure and white-balance behaviour. Two recordings gave lags of 50 and 67 ms; the rest is assumed.
- Blink miss rate. Blinks behind glasses with screen reflections (the case in all four recordings).
- Dark skin, heavy make-up, beards over the cheek regions, face coverings: not sampled deliberately. One talking-head carrier with warm lighting defeated the injector's skin mask, which says nothing about the estimator.
- `jitter` status: never triggered on any clip; untested beyond its unit logic.
- Neck flag: two synthetic positives, three firings without a mask. Ears not implemented.
- The landmarker model's licence text (taken from its model card as Apache-2.0).
- Hardware video decoding; runtime on an idle machine.
- More than one face in frame: the largest is taken.
