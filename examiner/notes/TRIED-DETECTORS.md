# Detectors that were tried

Written by `bench_doc.py` from the measured scores. What is in use and why is in [DETECTORS.md](DETECTORS.md).

**The sample is small.** 138 genuine public clips of 117 people or sources (52 filmed by phone or webcam) and 137 fakes: 24 swap, 12 lipsync, 51 still, 50 t2v. AUC is the chance that a fake scores above a genuine clip: 0.5 is a coin toss. Brackets are 95% intervals over sources. False alarms count genuine clips above the limit that 5% of the genuine clips of *other* sources pass, so about 5% is expected in the first table.

The conditions are simulated on 107 of these clips. `app` has coloured light on the face, sensor noise and the app's own bit rate; `light` and `dark` have one of these each. `hevc`, `phone` and `mirror` compress five to ten times harder than the app does, or shrink the face, and are stress tests.

## In use before

| model | what it is | licence | AUC, all fakes | swap | lip-sync | still brought to life | generated | false alarms | fakes caught | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| [commfor_frame](https://huggingface.co/OwensLab/commfor-model-384) | Community Forensics ViT-S, middle of the frame | MIT | 0.79 [0.73, 0.85] | 0.73 | 0.53 | 0.81 | 0.86 | 9/138 (7%, 3-12) | 49/137 (36%, 28-44) | **in use** |
| [gend_clip](https://huggingface.co/yermandy/GenD_CLIP_L_14) | GenD on CLIP L/14 | MIT | 0.73 [0.66, 0.79] | 0.91 | 0.88 | 0.81 | 0.53 | 7/138 (5%, 2-10) | 43/137 (31%, 24-40) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [swinv2_face](https://huggingface.co/haywoodsloan/ai-image-detector-deploy) | SwinV2, face crop | Apache-2.0 | 0.61 [0.54, 0.70] | 0.43 | 0.55 | 0.57 | 0.76 | 8/138 (6%, 3-11) | 41/137 (30%, 23-38) | **in use** |

## Face forgery, frame by frame

| model | what it is | licence | AUC, all fakes | swap | lip-sync | still brought to life | generated | false alarms | fakes caught | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| [gend_pe](https://huggingface.co/yermandy/GenD_PE_L) | GenD on Perception Encoder L/14 | MIT | 0.82 [0.76, 0.87] | 0.93 | 0.94 | 0.90 | 0.66 | 8/138 (6%, 3-11) | 65/137 (47%, 39-56) | **in use** |
| [yermandy_clip](https://huggingface.co/yermandy/deepfake-detection) | GenD's predecessor, CLIP L/14 | MIT | 0.73 [0.66, 0.79] | 0.94 | 0.90 | 0.80 | 0.51 | 7/138 (5%, 2-10) | 50/137 (36%, 29-45) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [hoopit_clip336](https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_336_FF) | the same at 336 px | MIT | 0.71 [0.64, 0.78] | 0.91 | 0.94 | 0.81 | 0.46 | 8/138 (6%, 3-11) | 38/137 (28%, 21-36) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [gend_dinov3](https://huggingface.co/yermandy/GenD_DINOv3_L) | GenD on DINOv3 L/16 | MIT, DINOv3 terms | 0.71 [0.64, 0.77] | 0.92 | 0.87 | 0.76 | 0.51 | 7/138 (5%, 2-10) | 32/137 (23%, 17-31) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_recce](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench RECCE, reconstruction | CC BY-NC 4.0 | 0.70 [0.63, 0.77] | 0.83 | 0.71 | 0.68 | 0.67 | 7/138 (5%, 2-10) | 21/137 (15%, 10-22) | dropped: works, adds nothing reliable to the mix |
| [hoopit_clip14](https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF) | another team's GenD, CLIP L/14 | MIT | 0.70 [0.63, 0.78] | 0.89 | 0.90 | 0.76 | 0.51 | 9/138 (7%, 3-12) | 45/137 (33%, 26-41) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_xception](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench Xception | CC BY-NC 4.0 | 0.70 [0.64, 0.77] | 0.83 | 0.67 | 0.68 | 0.67 | 8/138 (6%, 3-11) | 31/137 (23%, 16-30) | dropped: works, adds nothing reliable to the mix |
| [hoopit_dinov3](https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_DINOv3_L_FF) | the same on DINOv3 | MIT, DINOv3 terms | 0.69 [0.62, 0.76] | 0.92 | 0.86 | 0.75 | 0.49 | 6/138 (4%, 2-9) | 37/137 (27%, 20-35) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_f3net](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench F3Net, frequency | CC BY-NC 4.0 | 0.68 [0.61, 0.75] | 0.81 | 0.74 | 0.65 | 0.64 | 8/138 (6%, 3-11) | 21/137 (15%, 10-22) | dropped: works, adds nothing reliable to the mix |
| [moeffd](https://huggingface.co/luobo91/MoE-FFD) | ViT-B with expert adapters | MIT | 0.68 [0.62, 0.74] | 0.70 | 0.73 | 0.71 | 0.63 | 9/138 (7%, 3-12) | 27/137 (20%, 14-27) | dropped: works, adds nothing reliable to the mix |
| [dicome](https://huggingface.co/kxl0825/DiCoME) | CLIP L/14 with LoRA, evidence heads | CC BY-NC 4.0 | 0.68 [0.60, 0.75] | 0.92 | 0.89 | 0.70 | 0.49 | 9/138 (7%, 3-12) | 38/137 (28%, 21-36) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [fsvfm_l](https://huggingface.co/Wolowolo/fsfm-3c) | FS-VFM ViT-L | CC BY-NC 4.0 | 0.67 [0.60, 0.74] | 0.83 | 0.68 | 0.79 | 0.47 | 8/138 (6%, 3-11) | 32/137 (23%, 17-31) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_ucf](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench UCF | CC BY-NC 4.0 | 0.67 [0.60, 0.73] | 0.81 | 0.72 | 0.64 | 0.62 | 8/138 (6%, 3-11) | 14/137 (10%, 6-16) | dropped: works, adds nothing reliable to the mix |
| [dfb_core](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench CORE | CC BY-NC 4.0 | 0.66 [0.59, 0.74] | 0.84 | 0.70 | 0.63 | 0.61 | 9/138 (7%, 3-12) | 25/137 (18%, 13-26) | dropped: works, adds nothing reliable to the mix |
| [dfb_srm](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench SRM, noise residual | CC BY-NC 4.0 | 0.66 [0.60, 0.73] | 0.78 | 0.74 | 0.63 | 0.61 | 8/138 (6%, 3-11) | 17/137 (12%, 8-19) | dropped: works, adds nothing reliable to the mix |
| [genconvit_ed](https://huggingface.co/Deressa/GenConViT) | ConvNeXt and Swin, autoencoder branch | CC BY-NC 4.0 | 0.66 [0.59, 0.72] | 0.77 | 0.63 | 0.66 | 0.61 | 7/138 (5%, 2-10) | 26/137 (19%, 13-26) | dropped: works, adds nothing reliable to the mix |
| [forada](https://github.com/OUC-VAS/ForensicsAdapter) | Forensics Adapter on CLIP L/14 | CC BY-NC 4.0 | 0.65 [0.58, 0.73] | 0.89 | 0.90 | 0.64 | 0.49 | 8/138 (6%, 3-11) | 35/137 (26%, 19-33) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_spsl](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench SPSL, phase spectrum | CC BY-NC 4.0 | 0.65 [0.58, 0.71] | 0.79 | 0.64 | 0.65 | 0.57 | 8/138 (6%, 3-11) | 12/137 (9%, 5-15) | dropped: works, adds nothing reliable to the mix |
| [sbi_c23](https://github.com/mapooon/SelfBlendedImages) | Self-Blended Images, EfficientNet-B4, c23 | research only | 0.64 [0.57, 0.71] | 0.82 | 0.80 | 0.60 | 0.56 | 7/138 (5%, 2-10) | 17/137 (12%, 8-19) | dropped: works, adds nothing reliable to the mix |
| [vlaforge](https://github.com/mala-lab/VLAForge) | CLIP L/14 with text prompts | MIT code, weights not stated | 0.64 [0.56, 0.71] | 0.88 | 0.85 | 0.72 | 0.39 | 9/138 (7%, 3-12) | 36/137 (26%, 20-34) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfdc_b7_111](https://github.com/selimsef/dfdc_deepfake_challenge) | DFDC winner, EfficientNet-B7, seed 111 | MIT | 0.63 [0.56, 0.69] | 0.71 | 0.64 | 0.63 | 0.59 | 8/138 (6%, 3-11) | 20/137 (15%, 10-21) | dropped: works, adds nothing reliable to the mix |
| [prodet](https://github.com/beautyremain/ProDet) | ProDet, EfficientNet-B4 | not stated | 0.63 [0.56, 0.70] | 0.64 | 0.69 | 0.59 | 0.64 | 7/138 (5%, 2-10) | 24/137 (18%, 12-25) | dropped: works, adds nothing reliable to the mix |
| [sbi_raw](https://github.com/mapooon/SelfBlendedImages) | the same trained on raw video | research only | 0.63 [0.56, 0.69] | 0.82 | 0.82 | 0.58 | 0.54 | 8/138 (6%, 3-11) | 20/137 (15%, 10-21) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfb_effnb4](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench EfficientNet-B4 | CC BY-NC 4.0 | 0.62 [0.55, 0.69] | 0.71 | 0.75 | 0.63 | 0.55 | 8/138 (6%, 3-11) | 14/137 (10%, 6-16) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfdc_b7_555](https://github.com/selimsef/dfdc_deepfake_challenge) | DFDC winner, EfficientNet-B7, seed 555 | MIT | 0.61 [0.54, 0.68] | 0.69 | 0.65 | 0.63 | 0.55 | 8/138 (6%, 3-11) | 21/137 (15%, 10-22) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [fsvfm_b](https://huggingface.co/Wolowolo/fsfm-3c) | FS-VFM ViT-B, pretrained on faces | CC BY-NC 4.0 | 0.60 [0.52, 0.68] | 0.80 | 0.68 | 0.68 | 0.41 | 7/138 (5%, 2-10) | 24/137 (18%, 12-25) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [dfdc_b7_888](https://github.com/selimsef/dfdc_deepfake_challenge) | DFDC winner, EfficientNet-B7, seed 888 | MIT | 0.60 [0.53, 0.66] | 0.70 | 0.61 | 0.60 | 0.55 | 9/138 (7%, 3-12) | 21/137 (15%, 10-22) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [fakeformer](https://huggingface.co/10Ring/FakeFormer) | FakeFormer ViT-B, blended patches | academic only | 0.60 [0.53, 0.67] | 0.67 | 0.62 | 0.57 | 0.58 | 9/138 (7%, 3-12) | 15/137 (11%, 7-17) | dropped: works, adds nothing reliable to the mix |
| [polimi_ffpp](https://github.com/polimi-ispl/icpr2020dfdc) | the same, FF++ | GPL-3.0 | 0.58 [0.50, 0.65] | 0.77 | 0.76 | 0.59 | 0.43 | 10/138 (7%, 4-13) | 15/137 (11%, 7-17) | dropped: not reliably better than chance here |
| [polimi_dfdc](https://github.com/polimi-ispl/icpr2020dfdc) | EfficientNet-B4 with attention, DFDC | GPL-3.0 | 0.57 [0.50, 0.64] | 0.68 | 0.71 | 0.54 | 0.52 | 8/138 (6%, 3-11) | 18/137 (13%, 8-20) | dropped: not reliably better than chance here |
| [dfb_cnnaug](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1) | DeepfakeBench CNN-Aug, ResNet-34 | CC BY-NC 4.0 | 0.49 [0.42, 0.57] | 0.75 | 0.49 | 0.53 | 0.33 | 7/138 (5%, 2-10) | 9/137 (7%, 3-12) | dropped: not reliably better than chance here |
| [ntire_convnext_b](https://huggingface.co/CristianLazoQuispe/RobustDeepfakeCVPR26-models) | NTIRE 2026 entry, ConvNeXt-B | MIT | 0.45 [0.38, 0.53] | 0.37 | 0.76 | 0.42 | 0.46 | 10/138 (7%, 4-13) | 4/137 (3%, 1-7) | dropped: not reliably better than chance here |
| [ntire_convnext_s](https://huggingface.co/CristianLazoQuispe/RobustDeepfakeCVPR26-models) | ConvNeXt-S | MIT | 0.44 [0.36, 0.53] | 0.29 | 0.65 | 0.41 | 0.50 | 8/138 (6%, 3-11) | 5/137 (4%, 2-8) | dropped: not reliably better than chance here |
| [ntire_deit3](https://huggingface.co/CristianLazoQuispe/RobustDeepfakeCVPR26-models) | DeiT3-S | MIT | 0.42 [0.35, 0.50] | 0.36 | 0.72 | 0.36 | 0.45 | 7/138 (5%, 2-10) | 5/137 (4%, 2-8) | dropped: not reliably better than chance here |
| [ntire_convnext_l](https://huggingface.co/CristianLazoQuispe/RobustDeepfakeCVPR26-models) | ConvNeXt-L | MIT | 0.41 [0.34, 0.49] | 0.36 | 0.74 | 0.35 | 0.43 | 7/138 (5%, 2-10) | 4/137 (3%, 1-7) | dropped: not reliably better than chance here |

## AI-made pictures and video, frame by frame

| model | what it is | licence | AUC, all fakes | swap | lip-sync | still brought to life | generated | false alarms | fakes caught | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| [vina_face](https://huggingface.co/mgiant/VINA_checkpoints) | VINA, face crop | not stated, DINOv3 terms | 0.83 [0.78, 0.88] | 0.87 | 0.73 | 0.85 | 0.81 | 7/138 (5%, 2-10) | 57/137 (42%, 34-50) | dropped: works, adds nothing reliable to the mix |
| [waverep_g4](https://github.com/grip-unina/WaveRep-SyntheticVideoDetection) | WaveRep G4, 504 px as filmed | GRIP, nonprofit only | 0.82 [0.77, 0.87] | 0.76 | 0.67 | 0.86 | 0.83 | 11/138 (8%, 5-14) | 53/137 (39%, 31-47) | dropped: works, adds nothing reliable to the mix |
| [davdet_mvad](https://huggingface.co/JielunPeng/DAV-Det) | DAV-Det's picture branch, trained on MVAD | MIT code, weights not stated | 0.82 [0.76, 0.87] | 0.87 | 0.61 | 0.78 | 0.88 | 9/138 (7%, 3-12) | 54/137 (39%, 32-48) | dropped: works, adds nothing reliable to the mix |
| [omniaid](https://huggingface.co/Yunncheng/OmniAID) | OmniAID, mixture of experts, takes 7 GB | MIT | 0.80 [0.75, 0.86] | 0.73 | 0.66 | 0.84 | 0.83 | 8/138 (6%, 3-11) | 41/137 (30%, 23-38) | dropped: works, adds nothing reliable to the mix |
| [vina](https://huggingface.co/mgiant/VINA_checkpoints) | VINA, 504 px as filmed | not stated, DINOv3 terms | 0.77 [0.72, 0.83] | 0.74 | 0.78 | 0.78 | 0.79 | 8/138 (6%, 3-11) | 48/137 (35%, 28-43) | dropped: works, adds nothing reliable to the mix |
| [probe](https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection) | PROBE, DINOv2-L | not stated | 0.77 [0.71, 0.83] | 0.86 | 0.74 | 0.77 | 0.73 | 7/138 (5%, 2-10) | 43/137 (31%, 24-40) | dropped by hand: the automatic choice takes it for `commfor_frame`, but the gain is within chance, no licence is stated and one of this app's genuine recordings then lies above the limit |
| [guard_base_face](https://huggingface.co/Tamarillo/ai-image-forensics-guard-base) | SigLIP2-L, face crop | Apache-2.0 | 0.77 [0.70, 0.82] | 0.86 | 0.55 | 0.79 | 0.76 | 8/138 (6%, 3-11) | 34/137 (25%, 18-33) | **in use** |
| [cf_face](https://huggingface.co/OwensLab/commfor-model-384) | Community Forensics, face crop | MIT | 0.76 [0.70, 0.81] | 0.80 | 0.51 | 0.76 | 0.80 | 9/138 (7%, 3-12) | 48/137 (35%, 28-43) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [cf_lowq](https://huggingface.co/Thermostatic/community-forensics-low-quality-detector-2026-08) | retrained for poor copies, middle | MIT | 0.75 [0.69, 0.81] | 0.72 | 0.62 | 0.69 | 0.87 | 9/138 (7%, 3-12) | 44/137 (32%, 25-40) | dropped: works, adds nothing reliable to the mix |
| [cure](https://huggingface.co/mannicui0/CuRe) | CuRe, Perception Encoder L with LoRA | Apache-2.0 | 0.75 [0.66, 0.83] | 0.51 | 0.76 | 0.85 | 0.75 | 8/138 (6%, 3-11) | 49/137 (36%, 28-44) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [cf_frontier](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08) | retrained on 2026 generators, middle | MIT | 0.74 [0.67, 0.80] | 0.71 | 0.57 | 0.65 | 0.88 | 10/138 (7%, 4-13) | 44/137 (32%, 25-40) | dropped: works, adds nothing reliable to the mix |
| [bfree](https://github.com/grip-unina/B-Free) | B-Free, 504 px as filmed | GRIP, nonprofit only | 0.73 [0.67, 0.79] | 0.72 | 0.82 | 0.78 | 0.66 | 8/138 (6%, 3-11) | 35/137 (26%, 19-33) | dropped: works, adds nothing reliable to the mix |
| [cf_lowq_face](https://huggingface.co/Thermostatic/community-forensics-low-quality-detector-2026-08) | face crop | MIT | 0.73 [0.66, 0.79] | 0.72 | 0.59 | 0.63 | 0.87 | 11/138 (8%, 5-14) | 44/137 (32%, 25-40) | dropped: works, adds nothing reliable to the mix |
| [cf_frontier_face](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08) | face crop | MIT | 0.72 [0.66, 0.78] | 0.66 | 0.59 | 0.61 | 0.89 | 10/138 (7%, 4-13) | 39/137 (28%, 22-37) | dropped: works, adds nothing reliable to the mix |
| [guard_base_native](https://huggingface.co/Tamarillo/ai-image-forensics-guard-base) | 504 px as filmed | Apache-2.0 | 0.71 [0.64, 0.78] | 0.45 | 0.78 | 0.73 | 0.80 | 8/138 (6%, 3-11) | 36/137 (26%, 20-34) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [detectra](https://huggingface.co/TensorFold/detectra-v1) | another retraining, middle | MIT | 0.71 [0.64, 0.77] | 0.73 | 0.56 | 0.68 | 0.75 | 6/138 (4%, 2-9) | 29/137 (21%, 15-29) | dropped: works, adds nothing reliable to the mix |
| [dda](https://huggingface.co/Junwei-Xi/Dual-Data-Alignment) | DDA, DINOv2-L | Apache-2.0 | 0.71 [0.64, 0.77] | 0.77 | 0.62 | 0.61 | 0.80 | 7/138 (5%, 2-10) | 33/137 (24%, 18-32) | dropped: works, adds nothing reliable to the mix |
| [detectra_face](https://huggingface.co/TensorFold/detectra-v1) | face crop | MIT | 0.70 [0.63, 0.76] | 0.69 | 0.64 | 0.68 | 0.74 | 8/138 (6%, 3-11) | 32/137 (23%, 17-31) | dropped: works, adds nothing reliable to the mix |
| [openfake_face](https://huggingface.co/bendavidsteel/openfake-swinv2-base) | OpenFake's SwinV2, face crop | CC BY-NC 4.0 | 0.67 [0.59, 0.73] | 0.63 | 0.65 | 0.57 | 0.78 | 8/138 (6%, 3-11) | 20/137 (15%, 10-21) | dropped: works, adds nothing reliable to the mix |
| [smogy_face](https://huggingface.co/Smogy/SMOGY-Ai-images-detector) | Swin, face crop | CC BY-NC 4.0 | 0.66 [0.58, 0.72] | 0.74 | 0.52 | 0.64 | 0.67 | 9/138 (7%, 3-12) | 22/137 (16%, 11-23) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [davdet_fakeav](https://huggingface.co/JielunPeng/DAV-Det) | the same, trained on FakeAVCeleb | MIT code, weights not stated | 0.57 [0.49, 0.65] | 0.68 | 0.60 | 0.57 | 0.51 | 6/138 (4%, 2-9) | 16/137 (12%, 7-18) | dropped: not reliably better than chance here |
| [prithiv_siglip_face](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1) | SigLIP, face crop | Apache-2.0 | 0.56 [0.47, 0.64] | 0.72 | 0.51 | 0.57 | 0.47 | 8/138 (6%, 3-11) | 11/137 (8%, 5-14) | dropped: not reliably better than chance here |
| [npr](https://huggingface.co/dkarageo/sidbench) | NPR, neighbouring-pixel residual | mixed upstream licences | 0.53 [0.48, 0.59] | 0.43 | 0.52 | 0.58 | 0.55 | 10/138 (7%, 4-13) | 6/137 (4%, 2-9) | dropped: not reliably better than chance here |
| [organika_face](https://huggingface.co/Organika/sdxl-detector) | Swin, face crop | CC BY-NC 3.0 | 0.52 [0.45, 0.59] | 0.36 | 0.51 | 0.51 | 0.60 | 7/138 (5%, 2-10) | 5/137 (4%, 2-8) | dropped: not reliably better than chance here |
| [nyuad_face](https://huggingface.co/NYUAD-ComNets/NYUAD_AI-generated_images_detector) | ViT, face crop | Apache-2.0 | 0.50 [0.41, 0.59] | 0.36 | 0.43 | 0.51 | 0.58 | 8/138 (6%, 3-11) | 14/137 (10%, 6-16) | dropped: not reliably better than chance here |

## Video models

| model | what it is | licence | AUC, all fakes | swap | lip-sync | still brought to life | generated | false alarms | fakes caught | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| [ftcn](https://github.com/yinglinzheng/FTCN) | FTCN, 32 consecutive frames | not stated | 0.67 [0.59, 0.73] (only 273 clips) | 0.91 | 0.77 | 0.69 | 0.50 | 7/137 (5%, 2-10) | 42/136 (31%, 24-39) | dropped: blind to one kind of fake, adds nothing reliable to the mix |
| [lipforensics](https://github.com/ahaliassos/LipForensics) | mouth movement, 25 consecutive frames | MIT | 0.65 [0.58, 0.72] (only 273 clips) | 0.68 | 0.74 | 0.68 | 0.59 | 9/137 (7%, 3-12) | 11/136 (8%, 5-14) | dropped: works, adds nothing reliable to the mix |
| [dfdfcg](https://github.com/aiiu-lab/DFD-FCG) | DFD-FCG, ten frames over 3 s | research only | 0.60 [0.52, 0.68] (only 270 clips) | 0.83 | 0.81 | 0.68 | 0.37 | 8/134 (6%, 3-11) | 38/136 (28%, 21-36) | dropped: blind to one kind of fake, adds nothing reliable to the mix |

## In light, darkness and compression

AUC, and genuine clips above the limit set on unaltered clips.

| model | app: AUC | app: false alarms | light: AUC | light: false alarms | dark: AUC | dark: false alarms | hevc: AUC | hevc: false alarms | phone: AUC | phone: false alarms | mirror: AUC | mirror: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vina_face | 0.79 [0.70, 0.86] | 12/52 (23%, 14-36) | 0.83 [0.75, 0.90] | 3/52 (6%, 2-16) | 0.73 [0.63, 0.82] | 11/52 (21%, 12-34) | – | – | – | – | – | – |
| gend_pe | 0.81 [0.72, 0.88] | 8/52 (15%, 8-28) | 0.85 [0.78, 0.92] | 5/52 (10%, 4-21) | 0.79 [0.71, 0.87] | 4/52 (8%, 3-18) | 0.58 [0.47, 0.69] | 36/52 (69%, 56-80) | 0.66 [0.56, 0.76] | 27/52 (52%, 39-65) | 0.52 [0.41, 0.63] | 49/52 (94%, 84-98) |
| waverep_g4 | 0.82 [0.74, 0.89] | 10/52 (19%, 11-32) | 0.79 [0.70, 0.87] | 4/52 (8%, 3-18) | 0.82 [0.75, 0.89] | 0/52 (0%, 0-7) | 0.63 [0.53, 0.73] | 1/52 (2%, 0-10) | 0.69 [0.59, 0.79] | 1/52 (2%, 0-10) | 0.59 [0.47, 0.69] | 13/52 (25%, 15-38) |
| davdet_mvad | 0.67 [0.57, 0.77] | 13/52 (25%, 15-38) | 0.76 [0.67, 0.85] | 3/52 (6%, 2-16) | 0.66 [0.55, 0.75] | 9/52 (17%, 9-30) | – | – | – | – | – | – |
| omniaid | 0.79 [0.70, 0.87] | 1/52 (2%, 0-10) | 0.83 [0.75, 0.90] | 0/52 (0%, 0-7) | 0.74 [0.65, 0.83] | 1/52 (2%, 0-10) | – | – | – | – | – | – |
| commfor_frame | 0.75 [0.64, 0.84] | 3/52 (6%, 2-16) | 0.80 [0.71, 0.88] | 2/52 (4%, 1-13) | 0.66 [0.56, 0.77] | 9/52 (17%, 9-30) | 0.62 [0.51, 0.72] | 1/52 (2%, 0-10) | 0.61 [0.50, 0.72] | 4/52 (8%, 3-18) | 0.45 [0.35, 0.56] | 14/52 (27%, 17-40) |
| vina | 0.76 [0.66, 0.84] | 10/52 (19%, 11-32) | 0.78 [0.69, 0.86] | 2/52 (4%, 1-13) | 0.70 [0.60, 0.80] | 8/52 (15%, 8-28) | 0.69 [0.59, 0.78] | 1/52 (2%, 0-10) | 0.71 [0.60, 0.80] | 0/52 (0%, 0-7) | 0.62 [0.52, 0.73] | 0/52 (0%, 0-7) |
| probe | 0.76 [0.67, 0.85] | 6/52 (12%, 5-23) | 0.83 [0.75, 0.90] | 5/52 (10%, 4-21) | 0.72 [0.63, 0.82] | 7/52 (13%, 7-25) | – | – | – | – | – | – |
| guard_base_face | 0.73 [0.63, 0.82] | 1/52 (2%, 0-10) | 0.79 [0.70, 0.87] | 1/52 (2%, 0-10) | 0.71 [0.60, 0.81] | 0/52 (0%, 0-7) | 0.62 [0.48, 0.75] | 0/35 (0%, 0-10) | 0.65 [0.51, 0.77] | 0/35 (0%, 0-10) | 0.46 [0.32, 0.60] | 12/35 (34%, 21-51) |
| cf_face | 0.72 [0.61, 0.82] | 2/52 (4%, 1-13) | 0.77 [0.67, 0.85] | 2/52 (4%, 1-13) | 0.60 [0.50, 0.71] | 2/52 (4%, 1-13) | – | – | – | – | – | – |
| cf_lowq | 0.72 [0.61, 0.81] | 0/52 (0%, 0-7) | 0.80 [0.71, 0.88] | 2/52 (4%, 1-13) | 0.64 [0.54, 0.74] | 0/52 (0%, 0-7) | – | – | – | – | – | – |
| cf_frontier | 0.71 [0.61, 0.80] | 0/52 (0%, 0-7) | 0.79 [0.70, 0.87] | 2/52 (4%, 1-13) | 0.64 [0.54, 0.74] | 0/52 (0%, 0-7) | – | – | – | – | – | – |
| gend_clip | 0.71 [0.61, 0.81] | 11/52 (21%, 12-34) | 0.76 [0.67, 0.85] | 4/52 (8%, 3-18) | 0.66 [0.56, 0.77] | 11/52 (21%, 12-34) | 0.55 [0.45, 0.65] | 37/52 (71%, 58-82) | 0.56 [0.45, 0.67] | 25/52 (48%, 35-61) | 0.50 [0.38, 0.61] | 40/52 (77%, 64-86) |
| yermandy_clip | 0.72 [0.62, 0.81] | 15/52 (29%, 18-42) | 0.76 [0.67, 0.85] | 5/52 (10%, 4-21) | 0.70 [0.60, 0.80] | 10/52 (19%, 11-32) | – | – | – | – | – | – |
| guard_base_native | 0.72 [0.62, 0.82] | 0/52 (0%, 0-7) | 0.75 [0.64, 0.84] | 0/52 (0%, 0-7) | 0.70 [0.59, 0.80] | 1/52 (2%, 0-10) | – | – | – | – | – | – |
| dda | 0.60 [0.49, 0.70] | 1/52 (2%, 0-10) | 0.70 [0.60, 0.79] | 5/52 (10%, 4-21) | 0.55 [0.44, 0.65] | 8/52 (15%, 8-28) | – | – | – | – | – | – |
| dfb_recce | 0.67 [0.56, 0.77] | 5/52 (10%, 4-21) | 0.70 [0.59, 0.80] | 4/52 (8%, 3-18) | 0.60 [0.49, 0.72] | 10/52 (19%, 11-32) | – | – | – | – | – | – |
| dfb_xception | 0.68 [0.57, 0.78] | 4/52 (8%, 3-18) | 0.71 [0.60, 0.81] | 3/52 (6%, 2-16) | 0.61 [0.50, 0.73] | 8/52 (15%, 8-28) | – | – | – | – | – | – |
| lipforensics | 0.66 [0.56, 0.76] | 1/52 (2%, 0-10) | 0.70 [0.60, 0.80] | 1/52 (2%, 0-10) | 0.64 [0.54, 0.75] | 1/52 (2%, 0-10) | – | – | – | – | – | – |
| dfdc_b7_111 | 0.66 [0.56, 0.75] | 4/52 (8%, 3-18) | 0.68 [0.58, 0.77] | 3/52 (6%, 2-16) | 0.68 [0.58, 0.77] | 4/52 (8%, 3-18) | – | – | – | – | – | – |
| swinv2_face | 0.62 [0.51, 0.73] | 2/52 (4%, 1-13) | 0.64 [0.52, 0.74] | 4/52 (8%, 3-18) | 0.61 [0.50, 0.71] | 0/52 (0%, 0-7) | 0.64 [0.53, 0.74] | 0/52 (0%, 0-7) | 0.62 [0.51, 0.73] | 0/52 (0%, 0-7) | 0.60 [0.48, 0.70] | 0/52 (0%, 0-7) |

## With the issued colour divided out

As filmed / the known colour divided out / the measured tint divided out. The second needs the schedule of colours, the third only the video.

| model | light: AUC | light: false alarms | app: AUC | app: false alarms | this app's genuine recordings above the limit |
|---|---|---|---|---|---|
| vina_face | 0.83 / 0.81 / 0.82 | 3/52 / 4/52 / 4/52 | 0.79 / 0.78 / 0.78 | 12/52 / 10/52 / 11/52 | 1/7 / 1/7 / 1/7 |
| gend_pe | 0.85 / 0.85 / 0.86 | 5/52 / 6/52 / 4/52 | 0.81 / 0.81 / 0.81 | 8/52 / 9/52 / 10/52 | 4/7 / 4/7 / 4/7 |
| waverep_g4 | 0.79 / 0.80 / 0.79 | 4/52 / 6/52 / 6/52 | 0.82 / 0.81 / 0.80 | 10/52 / 21/52 / 23/52 | 0/7 / 0/7 / 1/7 |
| commfor_frame | 0.80 / 0.80 / 0.81 | 2/52 / 2/52 / 2/52 | 0.75 / 0.74 / 0.76 | 3/52 / 2/52 / 1/52 | 0/7 / 0/7 / 0/7 |
| vina | 0.78 / 0.78 / 0.78 | 2/52 / 2/52 / 2/52 | 0.76 / 0.76 / 0.76 | 10/52 / 8/52 / 9/52 | 3/7 / 3/7 / 3/7 |
| guard_base_face | 0.79 / 0.79 / 0.79 | 1/52 / 0/52 / 0/52 | 0.73 / 0.73 / 0.73 | 1/52 / 0/52 / 0/52 | 0/7 / 0/7 / 0/7 |
| cf_face | 0.77 / 0.78 / 0.79 | 2/52 / 1/52 / 1/52 | 0.72 / 0.74 / 0.75 | 2/52 / 2/52 / 3/52 | 0/7 / 0/7 / 0/7 |
| gend_clip | 0.76 / 0.75 / 0.75 | 4/52 / 4/52 / 4/52 | 0.71 / 0.70 / 0.71 | 11/52 / 11/52 / 10/52 | 0/7 / 0/7 / 0/7 |
| swinv2_face | 0.64 / 0.63 / 0.64 | 4/52 / 3/52 / 4/52 | 0.62 / 0.62 / 0.62 | 2/52 / 1/52 / 1/52 | 0/7 / 0/7 / 1/7 |

## This app's own recordings

Seven genuine recordings of one person: too few for a rate. The altered copies change only that person's own face, and are compared with the same recording merely re-encoded.

| model | genuine above the limit | blended back in | mouth of another moment | softened | through an image decoder |
|---|---|---|---|---|---|
| vina_face | 1/7 | 6/7 | 4/7 | 4/7 | 6/7 |
| gend_pe | 4/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| waverep_g4 | 0/7 | 3/7 | 7/7 | 3/7 | 5/7 |
| davdet_mvad | 3/7 | 7/7 | 5/7 | 6/7 | 7/7 |
| omniaid | 1/7 | 1/7 | 2/7 | 0/7 | 5/7 |
| commfor_frame | 0/7 | 7/7 | 5/7 | 7/7 | 7/7 |
| vina | 3/7 | 7/7 | 5/7 | 4/7 | 7/7 |
| probe | 6/7 | 7/7 | 2/7 | 5/7 | 7/7 |
| guard_base_face | 0/7 | 7/7 | 5/7 | 7/7 | 7/7 |
| cf_face | 0/7 | 7/7 | 5/7 | 7/7 | 7/7 |
| cf_lowq | 0/7 | 7/7 | 1/7 | 4/7 | 7/7 |
| cure | 0/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| cf_frontier | 0/7 | 7/7 | 1/7 | 6/7 | 7/7 |
| bfree | 1/7 | 7/7 | 5/7 | 7/7 | 7/7 |
| gend_clip | 0/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| cf_lowq_face | 0/7 | 6/7 | 4/7 | 4/7 | 6/7 |
| yermandy_clip | 3/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| cf_frontier_face | 0/7 | 7/7 | 4/7 | 5/7 | 7/7 |
| guard_base_native | 0/7 | 7/7 | 4/7 | 7/7 | 7/7 |
| hoopit_clip336 | 0/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| gend_dinov3 | 0/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| detectra | 0/7 | 7/7 | 4/7 | 7/7 | 7/7 |
| dda | 1/7 | 4/7 | 4/7 | 1/7 | 7/7 |
| dfb_recce | 1/7 | 7/7 | 7/7 | 7/7 | 4/7 |
| hoopit_clip14 | 2/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| dfb_xception | 3/7 | 7/7 | 4/7 | 7/7 | 7/7 |
| detectra_face | 0/7 | 7/7 | 5/7 | 7/7 | 7/7 |
| hoopit_dinov3 | 0/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| dfb_f3net | 4/7 | 7/7 | 6/7 | 6/7 | 5/7 |
| moeffd | 3/7 | 7/7 | 6/7 | 7/7 | 4/7 |
| dicome | 3/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| fsvfm_l | 4/7 | 7/7 | 7/7 | 6/7 | 7/7 |
| dfb_ucf | 2/7 | 7/7 | 6/7 | 7/7 | 5/7 |
| ftcn | 0/6 | 2/4 | 3/4 | 3/4 | 3/4 |
| openfake_face | 0/7 | 6/7 | 5/7 | 6/7 | 6/7 |
| dfb_core | 1/7 | 7/7 | 5/7 | 7/7 | 5/7 |
| dfb_srm | 0/7 | 6/7 | 7/7 | 7/7 | 2/7 |
| genconvit_ed | 0/7 | 7/7 | 6/7 | 7/7 | 5/7 |
| smogy_face | 0/7 | 3/7 | 2/7 | 5/7 | 3/7 |
| forada | 5/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| lipforensics | 0/6 | 4/4 | 4/4 | 4/4 | 1/4 |
| dfb_spsl | 0/7 | 7/7 | 7/7 | 7/7 | 3/7 |
| sbi_c23 | 1/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| vlaforge | 1/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| dfdc_b7_111 | 0/7 | 5/7 | 5/7 | 7/7 | 2/7 |
| prodet | 0/7 | 5/7 | 7/7 | 5/7 | 3/7 |
| sbi_raw | 1/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| dfb_effnb4 | 0/7 | 7/7 | 6/7 | 6/7 | 4/7 |
| swinv2_face | 0/7 | 3/7 | 2/7 | 0/7 | 4/7 |
| dfdc_b7_555 | 0/7 | 7/7 | 3/7 | 7/7 | 3/7 |
| dfdfcg | 0/6 | 6/6 | 3/6 | 6/6 | 5/6 |
| fsvfm_b | 0/7 | 6/7 | 7/7 | 7/7 | 7/7 |
| dfdc_b7_888 | 0/7 | 7/7 | 6/7 | 7/7 | 1/7 |
| fakeformer | 3/7 | 5/7 | 6/7 | 0/7 | 6/7 |
| polimi_ffpp | 0/7 | 5/7 | 3/7 | 5/7 | 4/7 |
| davdet_fakeav | 0/7 | 6/7 | 4/7 | 4/7 | 7/7 |
| polimi_dfdc | 0/7 | 6/7 | 5/7 | 7/7 | 6/7 |
| prithiv_siglip_face | 0/7 | 6/7 | 2/7 | 6/7 | 5/7 |
| npr | 0/7 | 2/7 | 4/7 | 2/7 | 4/7 |
| organika_face | 0/7 | 7/7 | 4/7 | 4/7 | 6/7 |
| nyuad_face | 0/7 | 3/7 | 3/7 | 1/7 | 2/7 |
| dfb_cnnaug | 0/7 | 7/7 | 3/7 | 7/7 | 5/7 |
| ntire_convnext_b | 1/7 | 5/7 | 7/7 | 6/7 | 6/7 |
| ntire_convnext_s | 0/7 | 5/7 | 6/7 | 7/7 | 5/7 |
| ntire_deit3 | 1/7 | 5/7 | 7/7 | 6/7 | 5/7 |
| ntire_convnext_l | 0/7 | 6/7 | 7/7 | 5/7 | 4/7 |

## Without a number

### Weights could not be had

| model | source | what stopped it |
|---|---|---|
| Effort (FF++ and Chameleon) | https://arxiv.org/abs/2411.15633 | Google Drive: download quota exceeded, twice; the authors' GitHub page did not answer on 23 December 2026 |
| DF40's CLIP-large and Xception | https://arxiv.org/abs/2406.13495 | the same |
| TwinD, BusterX++, KoreaPeter GC-ViT | Hugging Face | behind a form with terms to accept, which is the user's decision; not accepted |
| STALL | https://github.com/OmerBenHayun/STALL | needs Meta's DINOv3 file, behind terms to accept |
| FSBI | Kaggle | not offered without an account |
| AltFreezing | GitHub | only on a Chinese university drive and Baidu |
| LSDA, IID, UDD, StA, KID, NACO, DiffusionFake, TALL, StyleFlow, UNITE, DeMamba, MIRROR, ZED, the Deepfake-Eval-2024 models | papers | no usable public weights found |
| LAA-Net, FakeSTormer | https://github.com/10Ring/FakeSTormer | need mmcv and weights from Dropbox; not pursued |
| MINTIME | GitHub | its feature extractor's repository asks for a login |

### Could not run on Apple silicon or within the memory share

| model | source | what stopped it |
|---|---|---|
| M2F2-Det | https://github.com/CHELSEA234/M2F2_Det | needs flash-attention (CUDA); its bridge layers are missing from the weights file |
| MM-Det | https://github.com/SparkleXFantasy/MM-Det | needs flash-attention (CUDA) and LLaVA |
| ReMoT | https://huggingface.co/Yunncheng/ReMoT | runs, but its wavelets run on the CPU at 1.3 s a frame; not measured |
| DFD-HR | https://github.com/Disguiser15/DFD-HR | runs, but over 1 s a frame; stopped after nine minutes without finishing eight clips |
| LTF | https://huggingface.co/MuskAI/LTF-v3.3 | backbone only as a TorchScript archive, which can carry code; not loaded |
| large multimodal language models | various | too large for the time and memory a recording may take |

### Weights fetched, no adapter written

| model | source | what stopped it |
|---|---|---|
| CaDet | https://huggingface.co/Jack97/CaDet | for wholly generated video; reads one second at 256 px |
| RealForensics | https://github.com/ahaliassos/RealForensics | mouth movement, like LipForensics, which is measured above |
| Bombek1 SigLIP and DINOv2, GAPL, Smaug, TruFor, Corvi latent | Hugging Face, GRIP | general AI-picture detectors of a kind that is measured above |
| LIPINC-V2 | https://github.com/skrantidatta/LIPINC-V2 | TensorFlow only |
| NS-Net, SPAI | GitHub | need a further captioner or backbone file |

### Dropped before this round

`videomae_ffc23`, `videomae_large_dfdc`, `siglip_ateeqq` (face and frame), `vit_prithiv_v2`, `vit_dima806`, `commfor_ctx`, `swinv2_aidet_frame`. Measured on an earlier set of 82 clips; the numbers are in DETECTORS.md.
