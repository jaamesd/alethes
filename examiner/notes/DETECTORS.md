# Deepfake detectors

Hints only: no detector, nor all of them together, decides a verdict. `server.judge` and `shared/score.py` do not read them.
Every model is public, so a forger can test against it. The light the phone issues has to carry the argument.

Every model that was tried, with its numbers and why it was dropped: [TRIED-DETECTORS.md](TRIED-DETECTORS.md).

## In use since 2026-12-23

| name | what it adds | weights (pinned revision) | licence | reads |
|---|---|---|---|---|
| `gend_pe` | swaps, lip-sync, animated stills; most of the weight | `yermandy/GenD_PE_L@4fd5a38c`, safetensors, 1.3 GB | MIT | aligned face |
| `guard_base_face` | generated video; keeps genuine recordings down | `Tamarillo/ai-image-forensics-guard-base@afe0850b`, safetensors, 1.3 GB | Apache-2.0 | aligned face |
| `swinv2_aidet_face` | generated video | `haywoodsloan/ai-image-detector-deploy@4ae18226`, safetensors, 745 MB | Apache-2.0 | aligned face |
| `commfor_frame` | generated video, animated stills | `OwensLab/commfor-model-384@6076002b`, safetensors, 83 MB | MIT | middle of the frame |

`gend_pe` replaces `gend_clip_l14`, which stays available by name. The face finder is OpenCV's YuNet
(`opencv/face_detection_yunet@3cc26e7f`, MIT), largest face, aligned as GenD was trained. All weights are safetensors loaded
strictly into locally declared or stock architectures; no code from the repositories runs.

## Where a picture was edited (placeholder)

`checks/detector/tamper.py` draws, four times a second, where a public detector thinks each camera's picture was edited (`tamper`, and `tamper2` for the back). The page shows it under "Detector". It runs after the
verdict, and neither the verdict nor the score reads it. In use: SparseViT (Su et al. 2024, `scu-zjz/SparseViT@af10bfc4`, CC-BY-4.0, the authors' code; their weights kept as
plain tensors, sha256 `c113d816…`). It was chosen for staying quiet on this app's real recordings, **not for finding fakes**: on 107 public clips it is no better than chance
([TRIED-SIGNALS.md](TRIED-SIGNALS.md)). Another one takes a class with `name`, `licence` and `map(picture)`, named in `USED` or `ALETHES_TAMPER`.

## What it is worth

Measured on public clips, each judged by weights and a limit that were set without its person or source: 114 genuine and 101 faked clips, and 82 of
them again in simulated light and compression like the app's. **That is a small sample**, hence the intervals.

| clips | AUC [95%] | swap | lip-sync | still brought to life | generated | genuine marked | fakes marked |
|---|---|---|---|---|---|---|---|
| unaltered | 0.89 [0.85, 0.93] | 0.96 | 0.93 | 0.92 | 0.85 | 2/114 | 44/101 |
| like this app (`app`) | 0.92 [0.85, 0.98] | 0.97 | 0.95 | 0.89 | 0.89 | 0/43 (up to 8%) | 15/39 |
| coloured light only | 0.96 [0.92, 0.99] | 0.98 | 0.95 | 0.93 | 0.98 | 0/44 | 23/38 |
| low light only | 0.91 [0.85, 0.97] | 0.95 | 0.92 | 0.87 | 0.93 | 0/38 | 10/34 |

Which four to use was decided on all clips, which flatters the table a little. Leaving out the source for that decision too, over 20 finalists (the strongest, and those a first screening picked),
gives AUC 0.89 [0.85, 0.93] unaltered and 0.91 [0.84, 0.97] like this app, with 2/114 and 1/43 genuine and 40/101 and 14/39 fakes marked. A first screening of
64 variants on unaltered clips gave 0.88 [0.84, 0.93]: more models do not help further. The automatic choice from the full field takes PROBE in place of `commfor_frame`. That
was overruled: the gain (0.90 against 0.89) is within chance, its weights have no stated licence, and one of this app's genuine recordings then lies above the limit.

Before, with the three old detectors and a fixed limit each, the same clips gave 10/114 and 6/43 genuine marked, 60/101 and 27/39 fakes
marked. Ranking improved from AUC 0.858 to 0.908 over all four rows (difference 0.05 [0.01, 0.09]); on `app` alone the gain is within chance
(0.02 [-0.04, 0.08]). The new limit is much stricter, so fewer genuine clips are marked **and fewer fakes**.

- **This app's recordings.** All seven genuine ones, of one person, are below the limit; the highest reaches 0.79 of a limit of 0.92. They were
  never fitted, but the limit was lowered from 5% to 2% of genuine clips after one of them lay above it, so this is no independent proof.
  `gend_pe` alone still puts that one above its own limit: go by the combined figure.
- **Slight local changes mostly pass.** Of 28 copies of those recordings with the person's own face blended back in, softened, re-encoded by an image
  model or given the mouth of another moment, all score above their own control, and only 3 pass the limit.
- **Small and blurred faces are not judged** (`judged: false`): under 130 px wide as filmed, or sharpness under 3.5. In harsh conditions the mix marks
  most genuine ones (42 of 49 clips shrunk as if seen through a mirror). Both bounds were read off the same clips, which flatters the table a little. Faces through a mirror fall here.
- **Hard compression** (five to ten times the app's) brings AUC down to 0.79 and marks 5 of 25 genuine clips. The app does not make such
  files, but a recording that reached us through a messenger would be judged wrongly.
- **Coloured light is not what misleads them.** Dividing out the issued colour, or the tint measured on the face, changed neither AUC nor false alarms beyond
  chance, so neither is done.
- **Nothing looks at movement.** FTCN, LipForensics and DFD-FCG do; they were tried and not chosen.

## Output

`score_video` returns for every detector `model`, `label`, `fake_prob`, `limit`, `per_frame`, `at` (position in the clip, 0 to 1), `above_genuine`, and once for all
of them `combined` with the same fields and `judged`, `above_limit`, `says`, `worth`. `fake_prob` and `per_frame` are calibrated: what the score would mean if genuine and fake were
equally common. They are **not** the models' own probabilities any more, so limits written elsewhere (0.85, 0.18, 0.54) no longer apply: read `limit`. `limit` is what one
genuine clip in fifty passed. `fake_prob` comes from the mean over the frames of the raw score, not from the mean of `per_frame`. A detector that fails has `error`
instead, and then there is no combined figure. Without a face nothing is scored.

The calibration is `checks/detector/detectors.json`. To make it again: `fetch_samples.py`, `fetch_models.py`, `bench_clips.py conditions|own|cache|moving`,
`bench_models.sh`, then `bench.py --choose --of gend_pe,commfor_frame,swinv2_face,guard_base_face`, which writes `work/detect/choice_raw.json`.

## Setup and use

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m checks.detector.check clip.mp4                    # first run downloads 3.4 GB to ~/.cache/huggingface
HF_HUB_OFFLINE=1 .venv/bin/python -m checks.detector.check clip.mp4   # afterwards; no network needed
.venv/bin/python test_detectors.py                        # no weights or footage needed
```

A 4K recording takes about 7 GB with all four loaded. On the busy M5 Max the four models took 4 to 8 s for 32 frames, decoding 3 to 23 s,
and loading them once about 30 s. `unload()` frees them. Inference is serialised by a lock; `ALETHES_DEVICE=cpu` forces the CPU.
Only mp4/mov/mkv/webm files are accepted (magic-byte check), because FFmpeg will otherwise open text files and URLs.

---

# Earlier benchmark (2026-12-22, 82 clips)

Kept for the record. It describes the three detectors in use until 2026-12-23 and their own, uncalibrated scores. The limits and the advice
on thresholds in it are out of date.

## Sanity benchmark

`fetch_samples.py` downloads 82 clips (37 real, 45 fake) into `work/samples/`; `bench.py` scores them
through `score_video` at 32 frames.

- Real (37): FF++ originals, one DFD actor clip, one DFDC clip (all from the `polimi-ispl/icpr2020dfdc`
  GitHub test data), UADFV originals (inside DF40), 11 Celeb-DF v2 originals, CelebV-HQ and
  TalkingHead-1KH clips, five cuts of public-domain selfie videos and two cuts of a phone-in-mirror video
  from Wikimedia Commons.
- Fake, swap group (23): FF++ Deepfakes / Face2Face / FaceSwap / NeuralTextures, DFD, DFDC, and from
  `ohjoonhee/DF40-Fake-Videos`: DeepFaceLab (on UADFV), InSwapper, SimSwap, Wav2Lip (on Celeb-DF).
- Fake, generated group (22; talking head from a still or avatar): `luchaoqi/TalkingHeadBench`
  (LivePortrait, AniPortrait, Hallo, Hallo2, EmoPortrait, Hallo3, MAGI-1) and DF40 SadTalker, HeyGen.

22 of the swap fakes have the real clip they were made from in the set (the DF40 pairings were checked by
first-frame similarity). The generated fakes have no real counterpart.

Caveats: small; labels are taken from directory names; FF++ clips (marked `*`) are training-distribution
for GenD and `videomae_ffc23`; several clips share a source video or identity (nine fakes and four reals
are Celeb-DF `id0`), so intervals are bootstrapped over source clusters; only the two mirror cuts resemble
a Alethes capture, and none contain a challenge pattern. Several sources are community re-uploads on the
Hub; in particular the Celeb-DF originals come from an unofficial mirror
(`gonnerthetooner/deepfake_video_data`) of a dataset whose official release is behind a request form.
They are used only as real controls and can be dropped by emptying `CELEB_REAL` in `fetch_samples.py`.

### Results

AUC is the probability that a fake clip outscores a real clip. Held-out excludes FF++ clips (33 real vs
41 fake; 19 swap, 22 generated). Brackets are 95% cluster-bootstrap intervals. "Pairs" is how often a
swap fake outscores its own source clip.

| detector | verdict | AUC held-out | AUC swap | AUC generated | pairs | mean real / fake | max real | fakes ≥ 0.5 | reals ≥ 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| `gend_clip_l14` | **keep**: best single detector; the only one that separates swaps | 0.83 [0.73, 0.90] | 0.92 [0.83, 0.98] | 0.75 [0.62, 0.86] | 21/22 | 0.28 / 0.66 | 0.85 | 31/45 | 8/37 |
| `commfor_frame` | **keep**: no real above 0.18; catches diffusion animators GenD misses | 0.74 [0.64, 0.86] | 0.65 [0.49, 0.76] | 0.82 [0.66, 0.96] | 14/22 | 0.01 / 0.17 | 0.18 | 5/45 | 0/37 |
| `swinv2_aidet_face` | **keep, marginal**: at chance overall and on swaps; kept for generated faces only (7/22 ≥ 0.5 vs 1/37 reals) | 0.61 [0.49, 0.78] | 0.46 [0.34, 0.65] | 0.75 [0.59, 0.89] | 16/22 | 0.03 / 0.19 | 0.54 | 8/45 | 1/37 |
| `commfor_face` | drop: same weights on face crops; redundant, higher real max | 0.74 [0.64, 0.86] | 0.66 | 0.81 | 17/22 | 0.02 / 0.17 | 0.44 | 5/45 | 0/37 |
| `commfor_ctx` | drop: same weights on a face-centred square; identical here because faces are centred | 0.74 [0.64, 0.86] | 0.65 | 0.82 | 12/22 | 0.02 / 0.17 | 0.18 | 5/45 | 0/37 |
| `swinv2_aidet_frame` | drop: same weights on full frames; reals reach 1.00 | 0.66 [0.55, 0.78] | 0.56 | 0.75 | 15/22 | 0.10 / 0.27 | 1.00 | 11/45 | 3/37 |
| `videomae_ffc23` (`Vansh180/VideoMae-ffc23-deepfake-detector`, MIT) | drop: weak; misses in-distribution FF++ FaceSwap (0.13), reals reach 0.93 | 0.61 [0.49, 0.72] | 0.64 | 0.59 | 14/22 | 0.30 / 0.43 | 0.93 | 18/45 | 8/37 |
| `siglip_ateeqq_face` (`Ateeqq/ai-vs-human-image-detector`, Apache-2.0) | drop: saturated, 24/37 reals ≥ 0.5 | 0.64 [0.53, 0.78] | 0.60 | 0.68 | 13/22 | 0.67 / 0.79 | 1.00 | 38/45 | 24/37 |
| `siglip_ateeqq_frame` | drop: chance | 0.45 [0.32, 0.56] | 0.55 | 0.36 | 9/22 | 0.91 / 0.90 | 1.00 | 41/45 | 34/37 |
| `vit_prithiv_v2` (`prithivMLmods/Deep-Fake-Detector-v2-Model`, Apache-2.0) | drop: chance | 0.58 [0.46, 0.70] | 0.65 | 0.52 | 12/22 | 0.55 / 0.58 | 0.80 | 28/45 | 25/37 |
| `vit_dima806` (`dima806/deepfake_vs_real_image_detection`, Apache-2.0) | drop: below chance | 0.40 [0.29, 0.51] | 0.39 | 0.41 | 10/22 | 0.42 / 0.35 | 1.00 | 18/45 | 15/37 |
| `videomae_large_dfdc` (`shylhy/videomae-large-finetuned-deepfake-subset`, CC-BY-NC-4.0) | drop: chance | 0.48 [0.35, 0.60] | 0.57 | 0.40 | 11/22 | 0.10 / 0.12 | 0.95 | 3/45 | 3/37 |

No temporal model survived. Two VideoMAE fine-tunes were tried and neither is usable; the other video
models found on the Hub were gated, needed custom code, or were undocumented fine-tunes of the same kind.

GenD on matched pairs: the fake outscores its source in all 18 held-out pairs (mean margin 0.46 over the
22), but absolute scores overlap. Real Celeb-DF clips score 0.13-0.77 and their fakes 0.31-0.98, so a
per-clip threshold on GenD alone either misses swaps or flags real people.

Combining the kept three (thresholds fitted on this same set, so optimistic):
- `gend ≥ 0.86 or commfor_frame ≥ 0.19 or swinv2 ≥ 0.55` flags 33/45 fakes and 0/37 reals. GenD alone
  gives 20, Community Forensics adds 10, SwinV2 adds 3 (DFDC, Hallo3, MAGI-1).
- `0.6 / 0.2 / 0.6` flags 36/45 fakes and 3/37 reals (a Celeb-DF original, a CelebV-HQ clip, the Commons
  phone selfie).
- Missed at both settings: FF++ NeuralTextures, one SimSwap, one Wav2Lip, one Hallo3, one MAGI-1, one
  SadTalker, two HeyGen.
- As a single ranking score, `max` of the three gives held-out AUC 0.91 (swap 0.94, generated 0.89)
  against 0.83 for GenD alone.

### Per-sample scores

Columns are the detector names shortened (`cf` = commfor, `swin` = swinv2_aidet, `sig` = siglip_ateeqq,
`vmae` = videomae). `faces` is frames with a face / frames sampled.

| group | category | clip | faces | gend | cf_face | cf_frame | cf_ctx | swin_face | swin_frame | sig_face | sig_frame | dima806 | prithiv | vmae_ff | vmae_dfdc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | ffpp_youtube * | 004.mp4 | 32/32 | 0.39 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.24 | 1.00 | 0.70 | 0.50 | 0.55 | 0.06 |
| real | ffpp_youtube * | 519.mp4 | 32/32 | 0.09 | 0.03 | 0.02 | 0.03 | 0.00 | 0.00 | 0.96 | 1.00 | 0.81 | 0.58 | 0.28 | 0.08 |
| real | ffpp_youtube * | 634.mp4 | 32/32 | 0.16 | 0.01 | 0.05 | 0.08 | 0.10 | 0.01 | 1.00 | 1.00 | 0.12 | 0.55 | 0.18 | 0.02 |
| real | ffpp_youtube * | 750.mp4 | 32/32 | 0.13 | 0.03 | 0.03 | 0.04 | 0.10 | 0.06 | 1.00 | 1.00 | 0.14 | 0.62 | 0.20 | 0.03 |
| real | dfd_actors | 24__outside_talking_still_la | 32/32 | 0.29 | 0.00 | 0.00 | 0.00 | 0.02 | 0.54 | 0.08 | 0.98 | 0.39 | 0.60 | 0.35 | 0.51 |
| real | dfdc | lynaeydofd.mp4 | 32/32 | 0.21 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.38 | 1.00 | 0.35 | 0.79 | 0.12 | 0.10 |
| swap | ffpp_Deepfakes * | 519_515.mp4 | 32/32 | 0.98 | 0.04 | 0.02 | 0.02 | 0.00 | 0.00 | 0.72 | 1.00 | 1.00 | 0.15 | 0.94 | 0.12 |
| swap | ffpp_Face2Face * | 750_743.mp4 | 32/32 | 0.99 | 0.02 | 0.01 | 0.02 | 0.10 | 0.05 | 1.00 | 1.00 | 0.15 | 0.59 | 0.81 | 0.01 |
| swap | ffpp_FaceSwap * | 634_660.mp4 | 32/32 | 0.99 | 0.06 | 0.23 | 0.30 | 0.11 | 0.01 | 0.78 | 1.00 | 0.67 | 0.45 | 0.13 | 0.42 |
| swap | ffpp_NeuralTextures * | 004_982.mp4 | 32/32 | 0.38 | 0.05 | 0.00 | 0.00 | 0.00 | 0.13 | 0.90 | 1.00 | 0.29 | 0.73 | 0.75 | 0.07 |
| swap | dfd | 24_23__outside_talking_still | 32/32 | 0.89 | 0.01 | 0.00 | 0.00 | 0.02 | 0.65 | 0.10 | 0.99 | 0.70 | 0.45 | 0.37 | 0.46 |
| swap | dfdc | mqzvfufzoq.mp4 | 32/32 | 0.28 | 0.00 | 0.00 | 0.00 | 0.81 | 0.99 | 0.99 | 1.00 | 0.84 | 0.65 | 0.09 | 0.04 |
| real | celebvhq | QCZKgJt6o_0.mp4 | 32/32 | 0.64 | 0.44 | 0.18 | 0.18 | 0.01 | 0.01 | 0.47 | 1.00 | 0.94 | 0.47 | 0.36 | 0.00 |
| real | celebvhq | 1eKufUP5XQ_3.mp4 | 32/32 | 0.42 | 0.00 | 0.02 | 0.02 | 0.01 | 0.09 | 0.36 | 1.00 | 0.86 | 0.17 | 0.27 | 0.02 |
| real | celebvhq | 2KG4lLGEl0_2.mp4 | 32/32 | 0.40 | 0.00 | 0.00 | 0.00 | 0.01 | 0.30 | 0.02 | 0.51 | 0.38 | 0.80 | 0.40 | 0.00 |
| real | celebvhq | 2KGPYEFnsU_11.mp4 | 32/32 | 0.16 | 0.04 | 0.00 | 0.00 | 0.54 | 0.99 | 0.79 | 1.00 | 0.58 | 0.34 | 0.06 | 0.05 |
| real | celebvhq | 3Bl8i34Z7Q_0.mp4 | 32/32 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.81 | 0.86 | 0.22 | 0.34 | 0.11 | 0.01 |
| real | th1kh | 3y6Vjr45I34_0004_S288_E1254_ | 32/32 | 0.09 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 1.00 | 1.00 | 0.95 | 0.34 | 0.03 | 0.00 |
| real | th1kh | 5crEV5DbRyc_0009_S209_E1152_ | 23/32 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.87 | 1.00 | 0.59 | 0.37 | 0.03 | 0.00 |
| real | th1kh | 85UEFVcmIjI_0014_S628_E1162_ | 32/32 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.19 | 0.26 | 0.19 | 0.73 | 0.28 | 0.58 |
| real | th1kh | A2800grpOzU_0002_S813_E1407_ | 32/32 | 0.05 | 0.01 | 0.00 | 0.00 | 0.08 | 0.38 | 1.00 | 1.00 | 0.50 | 0.46 | 0.02 | 0.00 |
| real | th1kh | EGGsK7po68c_0007_S1_E1024_L7 | 32/32 | 0.07 | 0.00 | 0.00 | 0.00 | 0.04 | 0.08 | 0.88 | 1.00 | 0.60 | 0.27 | 0.05 | 0.00 |
| generated | thb_LivePortrait | 00198--H_c_crxV9O8_0--LivePo | 32/32 | 0.92 | 0.21 | 0.40 | 0.40 | 0.50 | 0.21 | 1.00 | 1.00 | 0.11 | 0.78 | 0.30 | 0.00 |
| generated | thb_LivePortrait | 00462--OMGBYSEJ4CU_5--LivePo | 32/32 | 0.52 | 0.31 | 0.34 | 0.34 | 0.00 | 0.00 | 0.32 | 0.18 | 0.81 | 0.47 | 0.59 | 0.96 |
| generated | thb_AniPortraitAudio | 00683--xqtbz-pVp2g_1--AniPor | 32/32 | 0.28 | 0.88 | 0.85 | 0.85 | 0.00 | 0.00 | 0.94 | 0.82 | 0.04 | 0.29 | 0.16 | 0.00 |
| generated | thb_AniPortraitAudio | 01045--eSHy8q1MP00_2--AniPor | 32/32 | 0.14 | 0.29 | 0.20 | 0.20 | 0.02 | 0.02 | 0.93 | 0.85 | 0.99 | 0.16 | 0.74 | 0.00 |
| generated | thb_AniPortraitVideo | 00703--7tiy3Q705w8_12--AniPo | 32/32 | 0.86 | 0.78 | 0.80 | 0.80 | 0.85 | 0.98 | 1.00 | 0.97 | 0.52 | 0.27 | 0.04 | 0.00 |
| generated | thb_AniPortraitVideo | 00865--kLWS8Kn4XKg_0--AniPor | 32/32 | 0.79 | 1.00 | 1.00 | 1.00 | 0.59 | 0.93 | 1.00 | 1.00 | 1.00 | 0.14 | 0.34 | 0.00 |
| generated | thb_Hallo | 00023--7lHr2ZNlULA_4--Hallo. | 32/32 | 0.10 | 0.96 | 0.92 | 0.92 | 0.13 | 0.03 | 1.00 | 1.00 | 0.85 | 0.65 | 0.16 | 0.00 |
| generated | thb_Hallo | 00698--DF2ou1RxM6I_0--Hallo. | 32/32 | 0.22 | 0.99 | 0.89 | 0.89 | 1.00 | 1.00 | 0.99 | 1.00 | 0.20 | 0.36 | 0.68 | 0.00 |
| generated | thb_Hallo2 | 00558--UEjGEXAndzY_19--Hallo | 32/32 | 0.47 | 0.35 | 0.37 | 0.37 | 0.99 | 0.99 | 0.95 | 0.99 | 0.00 | 0.72 | 0.41 | 0.00 |
| generated | thb_Hallo2 | 00677--xyh6G8sAoyg_56--Hallo | 32/32 | 0.59 | 0.39 | 0.45 | 0.45 | 0.92 | 0.05 | 1.00 | 1.00 | 0.00 | 0.79 | 0.25 | 0.07 |
| generated | thb_EmoPortrait | 00029--MUvcpjeUFpU_15--EmoPo | 32/32 | 0.52 | 0.18 | 0.38 | 0.38 | 0.03 | 0.01 | 0.99 | 1.00 | 0.19 | 0.40 | 0.03 | 0.04 |
| generated | thb_EmoPortrait | 00096--d82LKPNesE8_104--EmoP | 32/32 | 0.94 | 0.06 | 0.01 | 0.01 | 0.01 | 0.00 | 0.27 | 0.10 | 0.88 | 0.27 | 0.13 | 0.92 |
| generated | thb_Hallo3 | 09592-HraqSpgcdgM_3.mp4 | 32/32 | 0.19 | 0.12 | 0.11 | 0.11 | 0.84 | 0.90 | 0.97 | 1.00 | 0.08 | 0.55 | 0.12 | 0.00 |
| generated | thb_Hallo3 | 20409-xK-_tIjjIY4_34.mp4 | 32/32 | 0.55 | 0.05 | 0.05 | 0.05 | 0.04 | 0.06 | 1.00 | 1.00 | 0.54 | 0.50 | 0.02 | 0.00 |
| generated | thb_MAGI-1 | 00667.mp4 | 32/32 | 0.41 | 0.00 | 0.00 | 0.00 | 0.27 | 0.36 | 0.56 | 0.35 | 0.03 | 0.48 | 0.06 | 0.00 |
| generated | thb_MAGI-1 | 00677.mp4 | 32/32 | 0.25 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.78 | 0.64 | 0.00 |
| real | uadfv | 0000.mp4 | 32/32 | 0.19 | 0.01 | 0.07 | 0.03 | 0.00 | 0.00 | 1.00 | 1.00 | 0.08 | 0.64 | 0.34 | 0.03 |
| real | uadfv | 0001.mp4 | 32/32 | 0.06 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 1.00 | 1.00 | 0.06 | 0.69 | 0.28 | 0.18 |
| real | uadfv | 0002.mp4 | 32/32 | 0.17 | 0.01 | 0.00 | 0.00 | 0.01 | 0.01 | 0.78 | 0.86 | 0.38 | 0.57 | 0.02 | 0.00 |
| swap | df40_deepfacelab | 0000_0001.mp4 | 32/32 | 0.91 | 0.01 | 0.02 | 0.02 | 0.00 | 0.00 | 0.92 | 0.77 | 0.00 | 0.83 | 0.32 | 0.85 |
| swap | df40_deepfacelab | 0000_0002.mp4 | 32/32 | 0.63 | 0.02 | 0.02 | 0.02 | 0.00 | 0.00 | 0.89 | 0.75 | 0.01 | 0.82 | 0.32 | 0.00 |
| swap | df40_deepfacelab | 0001_0000.mp4 | 32/32 | 0.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.86 | 0.99 | 0.61 | 0.69 | 0.55 | 0.17 |
| swap | df40_inswap | id0_id16_0004.mp4 | 32/32 | 0.67 | 0.03 | 0.00 | 0.00 | 0.01 | 0.00 | 0.89 | 1.00 | 0.65 | 0.66 | 0.69 | 0.00 |
| swap | df40_inswap | id0_id16_0007.mp4 | 32/32 | 0.70 | 0.03 | 0.23 | 0.13 | 0.01 | 0.00 | 0.53 | 0.90 | 0.33 | 0.77 | 0.84 | 0.02 |
| swap | df40_inswap | id0_id17_0000.mp4 | 32/32 | 0.94 | 0.02 | 0.01 | 0.02 | 0.00 | 0.00 | 0.85 | 0.97 | 0.01 | 0.82 | 0.50 | 0.11 |
| swap | df40_simswap | id0_id16_0003.mp4 | 32/32 | 0.98 | 0.02 | 0.00 | 0.00 | 0.00 | 0.06 | 0.98 | 1.00 | 0.74 | 0.29 | 0.14 | 0.20 |
| swap | df40_simswap | id0_id16_0004.mp4 | 32/32 | 0.90 | 0.05 | 0.01 | 0.03 | 0.01 | 0.00 | 0.78 | 1.00 | 0.51 | 0.49 | 0.46 | 0.00 |
| swap | df40_wav2lip | id0_0000_0snNB1yS3IE_50025.m | 32/32 | 0.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.84 | 1.00 | 0.02 | 0.70 | 0.26 | 0.04 |
| swap | df40_wav2lip | id0_0000_1YO1FmVAPrA_50009.m | 32/32 | 0.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.86 | 1.00 | 0.03 | 0.70 | 0.23 | 0.04 |
| swap | df40_inswap | id10_id11_0001.mp4 | 30/32 | 0.66 | 0.19 | 0.02 | 0.03 | 0.01 | 1.00 | 1.00 | 1.00 | 0.00 | 0.72 | 0.92 | 0.08 |
| swap | df40_inswap | id12_id10_0001.mp4 | 32/32 | 0.96 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.96 | 1.00 | 0.04 | 0.69 | 0.58 | 0.03 |
| swap | df40_inswap | id17_id0_0000.mp4 | 32/32 | 0.98 | 0.05 | 0.01 | 0.03 | 0.01 | 0.01 | 0.07 | 1.00 | 0.01 | 0.81 | 0.92 | 0.03 |
| swap | df40_simswap | id11_id10_0001.mp4 | 32/32 | 0.40 | 0.00 | 0.01 | 0.01 | 0.00 | 0.02 | 0.90 | 1.00 | 0.14 | 0.52 | 0.56 | 0.01 |
| swap | df40_simswap | id13_id10_0001.mp4 | 32/32 | 0.93 | 0.15 | 0.00 | 0.00 | 0.03 | 0.06 | 1.00 | 1.00 | 0.11 | 0.62 | 0.53 | 0.01 |
| swap | df40_wav2lip | id16_0000_4BwSMSCFdu0_50004. | 32/32 | 0.63 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.28 | 1.00 | 0.66 | 0.49 | 0.05 | 0.05 |
| swap | df40_wav2lip | id19_0000_3phTundagzQ_50011. | 32/32 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.99 | 1.00 | 0.85 | 0.48 | 0.09 | 0.01 |
| generated | df40_sadtalker | id0_0ZhL7P7w3as_50001_0001.m | 32/32 | 0.54 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.00 | 1.00 | 0.50 | 0.68 | 0.46 | 0.10 |
| generated | df40_sadtalker | id0_0snNB1yS3IE_50025_0000.m | 32/32 | 0.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 1.00 | 0.01 | 0.80 | 0.50 | 0.11 |
| generated | df40_heygen | 1.mp4 | 32/32 | 0.90 | 0.05 | 0.12 | 0.12 | 0.02 | 0.03 | 0.67 | 1.00 | 0.33 | 0.83 | 0.78 | 0.03 |
| generated | df40_heygen | 10.mp4 | 32/32 | 0.92 | 0.09 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.03 | 0.84 | 0.46 | 0.07 |
| generated | df40_heygen | 11.mp4 | 32/32 | 0.37 | 0.05 | 0.08 | 0.04 | 0.01 | 0.29 | 1.00 | 0.00 | 0.27 | 0.56 | 0.68 | 0.09 |
| generated | df40_heygen | 12.mp4 | 32/32 | 0.42 | 0.00 | 0.01 | 0.00 | 0.01 | 1.00 | 0.91 | 1.00 | 0.12 | 0.73 | 0.69 | 0.27 |
| real | celebdf_real | id0_0000.mp4 | 32/32 | 0.77 | 0.01 | 0.01 | 0.02 | 0.00 | 0.01 | 0.84 | 1.00 | 0.03 | 0.70 | 0.30 | 0.09 |
| real | celebdf_real | id0_0003.mp4 | 32/32 | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.82 | 1.00 | 0.39 | 0.52 | 0.09 | 0.19 |
| real | celebdf_real | id0_0004.mp4 | 32/32 | 0.24 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.85 | 1.00 | 0.65 | 0.56 | 0.10 | 0.00 |
| real | celebdf_real | id0_0007.mp4 | 32/32 | 0.53 | 0.01 | 0.10 | 0.08 | 0.01 | 0.01 | 0.87 | 1.00 | 0.11 | 0.79 | 0.58 | 0.02 |
| real | celebdf_real | id10_0001.mp4 | 31/32 | 0.58 | 0.08 | 0.01 | 0.01 | 0.01 | 1.00 | 0.92 | 1.00 | 0.03 | 0.67 | 0.93 | 0.05 |
| real | celebdf_real | id11_0001.mp4 | 32/32 | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.41 | 1.00 | 0.10 | 0.62 | 0.37 | 0.03 |
| real | celebdf_real | id12_0001.mp4 | 32/32 | 0.55 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.84 | 1.00 | 0.21 | 0.63 | 0.55 | 0.02 |
| real | celebdf_real | id13_0001.mp4 | 32/32 | 0.38 | 0.08 | 0.00 | 0.00 | 0.03 | 0.06 | 1.00 | 1.00 | 0.07 | 0.58 | 0.74 | 0.01 |
| real | celebdf_real | id16_0000.mp4 | 32/32 | 0.32 | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 | 0.05 | 1.00 | 0.86 | 0.34 | 0.03 | 0.12 |
| real | celebdf_real | id17_0000.mp4 | 32/32 | 0.23 | 0.01 | 0.00 | 0.01 | 0.01 | 0.01 | 0.10 | 1.00 | 0.13 | 0.77 | 0.75 | 0.03 |
| real | celebdf_real | id19_0000.mp4 | 32/32 | 0.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.51 | 1.00 | 0.94 | 0.28 | 0.16 | 0.01 |
| real | commons_selfie | Our_Voices_Selfie_Videos__Ch | 32/32 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.95 | 1.00 | 0.38 | 0.64 | 0.06 | 0.00 |
| real | commons_selfie | Our_Voices_Selfie_Videos__Ch | 32/32 | 0.09 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 1.00 | 1.00 | 0.07 | 0.77 | 0.31 | 0.00 |
| real | commons_selfie | VOA_OurVoices_Selfie_Videos_ | 32/32 | 0.37 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.97 | 1.00 | 0.72 | 0.29 | 0.37 | 0.01 |
| real | commons_selfie | VOA_OurVoices_Selfie_Videos_ | 32/32 | 0.24 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.34 | 1.00 | 0.00 | 0.78 | 0.37 | 0.08 |
| real | commons_selfie | President_Biden_records_a_se | 32/32 | 0.85 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.82 | 1.00 | 1.00 | 0.08 | 0.58 | 0.95 |
| real | commons_mirror | Man_in_hotel_bathroom_with_m | 31/32 | 0.53 | 0.04 | 0.00 | 0.00 | 0.01 | 0.06 | 0.45 | 0.03 | 0.67 | 0.70 | 0.44 | 0.27 |
| real | commons_mirror | Man_in_hotel_bathroom_with_m | 31/32 | 0.50 | 0.05 | 0.01 | 0.01 | 0.01 | 0.00 | 0.25 | 0.07 | 0.27 | 0.65 | 0.60 | 0.13 |

### Capture conditions (`stress.py`)

8 real and 6 fake held-out clips, each re-encoded with one perturbation; cells are mean score on reals /
mean on fakes, and in brackets the mean absolute change per clip against the plain re-encode.

| variant | faces found | gend_clip_l14 real / fake (mean abs Δ) | commfor_frame real / fake (mean abs Δ) | swinv2_aidet_face real / fake (mean abs Δ) |
|---|---|---|---|---|
| reencode | 448/448 | 0.15 / 0.77 (0.00) | 0.00 / 0.30 (0.00) | 0.01 / 0.24 (0.00) |
| hflip | 448/448 | 0.19 / 0.75 (0.04) | 0.01 / 0.32 (0.01) | 0.01 / 0.28 (0.02) |
| colour_cast | 447/448 | 0.20 / 0.71 (0.05) | 0.00 / 0.08 (0.10) | 0.07 / 0.17 (0.07) |
| low_light | 448/448 | 0.20 / 0.55 (0.14) | 0.00 / 0.00 (0.13) | 0.00 / 0.00 (0.11) |
| crf36 | 448/448 | 0.11 / 0.63 (0.08) | 0.00 / 0.03 (0.12) | 0.00 / 0.01 (0.10) |
| upside_down | 418/448 | 0.45 / 0.80 (0.25) | 0.00 / 0.31 (0.00) | 0.02 / 0.29 (0.03) |
| cv2_mp4v | 448/448 | 0.12 / 0.74 (0.05) | 0.00 / 0.23 (0.03) | 0.01 / 0.22 (0.01) |
| rotmeta90 | 448/448 | 0.17 / 0.76 (0.02) | 0.01 / 0.31 (0.00) | 0.01 / 0.24 (0.00) |
| rotmeta270 | 448/448 | 0.17 / 0.76 (0.02) | 0.00 / 0.31 (0.00) | 0.01 / 0.24 (0.00) |

- `colour_cast`: whole-frame red/green/blue tint cycling every 0.5 s, harsher than screen light on a face.
- `low_light`: darkened with temporal noise. `crf36`: heavy x264 compression.
- `cv2_mp4v`: `cv2.VideoWriter` mp4v at default quality, as `server.py` joins segments.
- `rotmeta*`: pixels stored sideways with display-matrix metadata; OpenCV applies it, scores are unchanged.
- `upside_down`: what happens if orientation is wrong.

### Timing

M5 Max, MPS, warm, 32 frames, kept set, over the 82 clips: median 1.29 s per video, max 1.67 s.

| stage | median s | max s |
|---|---|---|
| decode | 0.03 | 0.31 |
| face detection (YuNet, CPU) | 0.18 | 0.29 |
| `gend_clip_l14` | 0.47 | 0.54 |
| `commfor_frame` | 0.18 | 0.32 |
| `swinv2_aidet_face` | 0.43 | 0.49 |

Model load is about 5-8 s for GenD and under 1 s each for the others. CPU fallback on one 500p clip:
9.7 + 2.3 + 9.6 s for the three detectors, same scores to 1e-6. All 12 candidates together: median 3.0 s.

## Known weaknesses

- **Thresholds are not transferable.** GenD scores 8 of 37 real clips at 0.5 or above: the Commons phone
  selfie 0.85 (cut and uncut original alike), Celeb-DF originals up to 0.77, one CelebV-HQ clip 0.64,
  both mirror cuts about 0.5. Pick thresholds from real Alethes captures, per detector.
- **Generated video is the weak spot.** GenD gives 0.75 AUC there and misses half the HeyGen and both MAGI-1
  clips; Community Forensics scores HeyGen, SadTalker and MAGI-1 at 0.12 or below.
- **The AI-image detectors need clean pixels.** Low light with noise or heavy compression takes
  `commfor_frame` and `swinv2_aidet_face` to 0.00-0.03 on fakes they otherwise flag, and the colour cast
  takes `commfor_frame` from 0.30 to 0.08. A dim room lit by the challenge screen is exactly that
  condition. GenD holds up better (0.77 to 0.55-0.71).
- **Face swaps are invisible to the AI-image detectors** (scores about zero, by design).
- **`commfor_frame` sees only the centre square** of the frame (the model's own preprocessing): 87% of
  the height and 49% of the width of a 16:9 frame, about 43% of its area. In a mirror capture the face
  may sit outside it. `commfor_ctx` (same weights, square centred on the face) is available via
  `detectors=[...]`; it scored the same on this centred-face set.
- **No temporal analysis.** Scores are per frame; `fake_prob` is a mean, so a swap present in a minority of
  frames is diluted. `per_frame` is returned for a stricter rule.
- **Mirror selfies.** In the one real phone-in-mirror video the phone hides part of the face; YuNet still
  returns a face in 31/32 frames, but they are small partial crops (about 145 px) and GenD sits at 0.5.
  Only the largest face is scored.
- **Orientation.** Rotation metadata is honoured, but upside-down frames lift GenD on reals from 0.15 to
  0.45, so a file with wrong or stripped rotation shifts scores.
- **Sanity-set size.** 82 clips; the intervals above are wide and the set is mostly broadcast-style faces.

## Verified by running vs taken from model cards

Verified on an M5 Max (MPS):
- `requirements.txt` installs into a fresh Python 3.12 venv and the CLI runs from it offline.
- All 12 candidates (8 checkpoints) load from safetensors with no missing or mismatched keys and run on
  MPS; the kept three also run on CPU.
- The local GenD re-declaration matches the upstream `GenD` class to 5e-6 in probability on the 32 crops
  shipped in the GenD repo, with identical preprocessed pixels. The upstream class was run once for this
  comparison, in a throwaway venv with its pinned torch 2.8.0 / transformers 4.56.2; it is not used at
  runtime. Index 1 is "fake": FF++ fake crops score 0.96-0.99, real crops 0.09-0.66.
- Community Forensics orientation: its five DALL-E 2 test images score 0.79-1.00 (SwinV2 flags four of
  the five).
- Every number in the benchmark, stress and timing sections.

Not verified, taken from cards or papers: training data for each model; GenD's reported video-level AUROC
(Celeb-DF v2 96.0, DFD 97.0, DFDC 87.1, same 32-frame mean protocol); the SwinV2 card's 98.1% validation
accuracy; license declarations.

Considered and not benchmarked: `KoreaPeter/ms-eff-gcvit-deepfake-*` (gated, custom code);
`yermandy/GenD_PE_L` and `GenD_DINOv3_L` (their Hub modeling file depends on repo-internal modules, so an
exact port could not be validated); DeepfakeBench, Effort and similar research checkpoints (pickle `.pth`
outside the Hub); `buildborderless/CommunityForensics-DeepfakeDet-ViT` (a repack of the Community
Forensics weights; the official weights and official preprocessing are used instead).
