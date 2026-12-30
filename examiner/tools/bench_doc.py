"""Writes TRIED-DETECTORS.md from the measured scores, so that no number in it is copied by hand.

    .venv-detect/bin/python bench_doc.py"""
from __future__ import annotations

import json

import numpy as np

import bench
import bench_clips as clips

HF, GH = "https://huggingface.co/", "https://github.com/"
FORGERY, WHOLE, VIDEO, OLD = "Face forgery, frame by frame", "AI-made pictures and video, frame by frame", "Video models", "In use before"
# name: (family, source, licence of the weights, what it is)
SOURCES = {
    "gend_clip": (OLD, HF + "yermandy/GenD_CLIP_L_14", "MIT", "GenD on CLIP L/14"),
    "commfor_frame": (OLD, HF + "OwensLab/commfor-model-384", "MIT", "Community Forensics ViT-S, middle of the frame"),
    "swinv2_face": (OLD, HF + "haywoodsloan/ai-image-detector-deploy", "Apache-2.0", "SwinV2, face crop"),
    "gend_pe": (FORGERY, HF + "yermandy/GenD_PE_L", "MIT", "GenD on Perception Encoder L/14"),
    "gend_dinov3": (FORGERY, HF + "yermandy/GenD_DINOv3_L", "MIT, DINOv3 terms", "GenD on DINOv3 L/16"),
    "yermandy_clip": (FORGERY, HF + "yermandy/deepfake-detection", "MIT", "GenD's predecessor, CLIP L/14"),
    "hoopit_clip14": (FORGERY, HF + "HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF", "MIT", "another team's GenD, CLIP L/14"),
    "hoopit_clip336": (FORGERY, HF + "HoopitAI/video-deepfake-detection-GenD_CLIP_L_336_FF", "MIT", "the same at 336 px"),
    "hoopit_dinov3": (FORGERY, HF + "HoopitAI/video-deepfake-detection-GenD_DINOv3_L_FF", "MIT, DINOv3 terms", "the same on DINOv3"),
    "dicome": (FORGERY, HF + "kxl0825/DiCoME", "CC BY-NC 4.0", "CLIP L/14 with LoRA, evidence heads"),
    "forada": (FORGERY, GH + "OUC-VAS/ForensicsAdapter", "CC BY-NC 4.0", "Forensics Adapter on CLIP L/14"),
    "vlaforge": (FORGERY, GH + "mala-lab/VLAForge", "MIT code, weights not stated", "CLIP L/14 with text prompts"),
    "fsvfm_b": (FORGERY, HF + "Wolowolo/fsfm-3c", "CC BY-NC 4.0", "FS-VFM ViT-B, pretrained on faces"),
    "fsvfm_l": (FORGERY, HF + "Wolowolo/fsfm-3c", "CC BY-NC 4.0", "FS-VFM ViT-L"),
    "sbi_c23": (FORGERY, GH + "mapooon/SelfBlendedImages", "research only", "Self-Blended Images, EfficientNet-B4, c23"),
    "sbi_raw": (FORGERY, GH + "mapooon/SelfBlendedImages", "research only", "the same trained on raw video"),
    "moeffd": (FORGERY, HF + "luobo91/MoE-FFD", "MIT", "ViT-B with expert adapters"),
    "genconvit_ed": (FORGERY, HF + "Deressa/GenConViT", "CC BY-NC 4.0", "ConvNeXt and Swin, autoencoder branch"),
    "ntire_convnext_b": (FORGERY, HF + "CristianLazoQuispe/RobustDeepfakeCVPR26-models", "MIT", "NTIRE 2026 entry, ConvNeXt-B"),
    "ntire_convnext_s": (FORGERY, HF + "CristianLazoQuispe/RobustDeepfakeCVPR26-models", "MIT", "ConvNeXt-S"),
    "ntire_convnext_l": (FORGERY, HF + "CristianLazoQuispe/RobustDeepfakeCVPR26-models", "MIT", "ConvNeXt-L"),
    "ntire_deit3": (FORGERY, HF + "CristianLazoQuispe/RobustDeepfakeCVPR26-models", "MIT", "DeiT3-S"),
    **{f"dfb_{k}": (FORGERY, GH + "SCLBD/DeepfakeBench/releases/tag/v1.0.1", "CC BY-NC 4.0", "DeepfakeBench " + w) for k, w in (
        ("xception", "Xception"), ("effnb4", "EfficientNet-B4"), ("core", "CORE"), ("spsl", "SPSL, phase spectrum"), ("srm", "SRM, noise residual"), ("f3net", "F3Net, frequency"),
        ("ucf", "UCF"), ("recce", "RECCE, reconstruction"), ("cnnaug", "CNN-Aug, ResNet-34"))},
    "prodet": (FORGERY, GH + "beautyremain/ProDet", "not stated", "ProDet, EfficientNet-B4"),
    "fakeformer": (FORGERY, HF + "10Ring/FakeFormer", "academic only", "FakeFormer ViT-B, blended patches"),
    "polimi_dfdc": (FORGERY, GH + "polimi-ispl/icpr2020dfdc", "GPL-3.0", "EfficientNet-B4 with attention, DFDC"),
    "polimi_ffpp": (FORGERY, GH + "polimi-ispl/icpr2020dfdc", "GPL-3.0", "the same, FF++"),
    **{f"dfdc_b7_{k}": (FORGERY, GH + "selimsef/dfdc_deepfake_challenge", "MIT", f"DFDC winner, EfficientNet-B7, seed {k}") for k in ("111", "555", "888")},
    "cf_face": (WHOLE, HF + "OwensLab/commfor-model-384", "MIT", "Community Forensics, face crop"),
    "cf_lowq": (WHOLE, HF + "Thermostatic/community-forensics-low-quality-detector-2026-08", "MIT", "retrained for poor copies, middle"),
    "cf_lowq_face": (WHOLE, HF + "Thermostatic/community-forensics-low-quality-detector-2026-08", "MIT", "face crop"),
    "cf_frontier": (WHOLE, HF + "Thermostatic/community-forensics-frontier-detector-2026-08", "MIT", "retrained on 2026 generators, middle"),
    "cf_frontier_face": (WHOLE, HF + "Thermostatic/community-forensics-frontier-detector-2026-08", "MIT", "face crop"),
    "detectra": (WHOLE, HF + "TensorFold/detectra-v1", "MIT", "another retraining, middle"),
    "detectra_face": (WHOLE, HF + "TensorFold/detectra-v1", "MIT", "face crop"),
    "smogy_face": (WHOLE, HF + "Smogy/SMOGY-Ai-images-detector", "CC BY-NC 4.0", "Swin, face crop"),
    "nyuad_face": (WHOLE, HF + "NYUAD-ComNets/NYUAD_AI-generated_images_detector", "Apache-2.0", "ViT, face crop"),
    "organika_face": (WHOLE, HF + "Organika/sdxl-detector", "CC BY-NC 3.0", "Swin, face crop"),
    "openfake_face": (WHOLE, HF + "bendavidsteel/openfake-swinv2-base", "CC BY-NC 4.0", "OpenFake's SwinV2, face crop"),
    "prithiv_siglip_face": (WHOLE, HF + "prithivMLmods/deepfake-detector-model-v1", "Apache-2.0", "SigLIP, face crop"),
    "guard_base_face": (WHOLE, HF + "Tamarillo/ai-image-forensics-guard-base", "Apache-2.0", "SigLIP2-L, face crop"),
    "guard_base_native": (WHOLE, HF + "Tamarillo/ai-image-forensics-guard-base", "Apache-2.0", "504 px as filmed"),
    "waverep_g4": (WHOLE, GH + "grip-unina/WaveRep-SyntheticVideoDetection", "GRIP, nonprofit only", "WaveRep G4, 504 px as filmed"),
    "bfree": (WHOLE, GH + "grip-unina/B-Free", "GRIP, nonprofit only", "B-Free, 504 px as filmed"),
    "dda": (WHOLE, HF + "Junwei-Xi/Dual-Data-Alignment", "Apache-2.0", "DDA, DINOv2-L"),
    "vina": (WHOLE, HF + "mgiant/VINA_checkpoints", "not stated, DINOv3 terms", "VINA, 504 px as filmed"),
    "vina_face": (WHOLE, HF + "mgiant/VINA_checkpoints", "not stated, DINOv3 terms", "VINA, face crop"),
    "omniaid": (WHOLE, HF + "Yunncheng/OmniAID", "MIT", "OmniAID, mixture of experts, takes 7 GB"),
    "probe": (WHOLE, "https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection", "not stated", "PROBE, DINOv2-L"),
    "cure": (WHOLE, HF + "mannicui0/CuRe", "Apache-2.0", "CuRe, Perception Encoder L with LoRA"),
    "npr": (WHOLE, HF + "dkarageo/sidbench", "mixed upstream licences", "NPR, neighbouring-pixel residual"),
    "davdet_mvad": (WHOLE, HF + "JielunPeng/DAV-Det", "MIT code, weights not stated", "DAV-Det's picture branch, trained on MVAD"),
    "davdet_fakeav": (WHOLE, HF + "JielunPeng/DAV-Det", "MIT code, weights not stated", "the same, trained on FakeAVCeleb"),
    "ftcn": (VIDEO, GH + "yinglinzheng/FTCN", "not stated", "FTCN, 32 consecutive frames"),
    "lipforensics": (VIDEO, GH + "ahaliassos/LipForensics", "MIT", "mouth movement, 25 consecutive frames"),
    "dfdfcg": (VIDEO, GH + "aiiu-lab/DFD-FCG", "research only", "DFD-FCG, ten frames over 3 s"),
}

# tried or looked for, but without a number: (name, source, what stopped it)
NOT_RUN = {
    "Weights could not be had": [
        ("Effort (FF++ and Chameleon)", "https://arxiv.org/abs/2411.15633", "Google Drive: download quota exceeded, twice; the authors' GitHub page did not answer on 23 December 2026"),
        ("DF40's CLIP-large and Xception", "https://arxiv.org/abs/2406.13495", "the same"),
        ("TwinD, BusterX++, KoreaPeter GC-ViT", "Hugging Face", "behind a form with terms to accept, which is the user's decision; not accepted"),
        ("STALL", GH + "OmerBenHayun/STALL", "needs Meta's DINOv3 file, behind terms to accept"),
        ("FSBI", "Kaggle", "not offered without an account"),
        ("AltFreezing", "GitHub", "only on a Chinese university drive and Baidu"),
        ("LSDA, IID, UDD, StA, KID, NACO, DiffusionFake, TALL, StyleFlow, UNITE, DeMamba, MIRROR, ZED, the Deepfake-Eval-2024 models", "papers", "no usable public weights found"),
        ("LAA-Net, FakeSTormer", GH + "10Ring/FakeSTormer", "need mmcv and weights from Dropbox; not pursued"),
        ("MINTIME", "GitHub", "its feature extractor's repository asks for a login"),
    ],
    "Could not run on Apple silicon or within the memory share": [
        ("M2F2-Det", GH + "CHELSEA234/M2F2_Det", "needs flash-attention (CUDA); its bridge layers are missing from the weights file"),
        ("MM-Det", GH + "SparkleXFantasy/MM-Det", "needs flash-attention (CUDA) and LLaVA"),
        ("ReMoT", HF + "Yunncheng/ReMoT", "runs, but its wavelets run on the CPU at 1.3 s a frame; not measured"),
        ("DFD-HR", GH + "Disguiser15/DFD-HR", "runs, but over 1 s a frame; stopped after nine minutes without finishing eight clips"),
        ("LTF", HF + "MuskAI/LTF-v3.3", "backbone only as a TorchScript archive, which can carry code; not loaded"),
        ("large multimodal language models", "various", "too large for the time and memory a recording may take"),
    ],
    "Weights fetched, no adapter written": [
        ("CaDet", HF + "Jack97/CaDet", "for wholly generated video; reads one second at 256 px"),
        ("RealForensics", GH + "ahaliassos/RealForensics", "mouth movement, like LipForensics, which is measured above"),
        ("Bombek1 SigLIP and DINOv2, GAPL, Smaug, TruFor, Corvi latent", "Hugging Face, GRIP", "general AI-picture detectors of a kind that is measured above"),
        ("LIPINC-V2", GH + "skrantidatta/LIPINC-V2", "TensorFlow only"),
        ("NS-Net, SPAI", "GitHub", "need a further captioner or backbone file"),
    ],
}
# measured on an earlier, smaller set (82 clips) and dropped then; DETECTORS.md has the numbers
EARLIER = "`videomae_ffc23`, `videomae_large_dfdc`, `siglip_ateeqq` (face and frame), `vit_prithiv_v2`, `vit_dima806`, `commfor_ctx`, `swinv2_aidet_frame`"


BY_HAND = {"probe": "dropped by hand: the automatic choice takes it for `commfor_frame`, but the gain is within chance, no licence is stated and one of this app's genuine recordings then lies above the limit"}


def reason(t, kept, a, lo):
    if t.name in kept:
        return "**in use**"
    if t.name in BY_HAND:
        return BY_HAND[t.name]
    if not np.isfinite(lo) or lo <= 0.5:
        return "dropped: not reliably better than chance here"
    fams = [t.auc(group=g) for g in bench.FAMILIES.values()]
    if min(f for f in fams if np.isfinite(f)) <= 0.55:
        return "dropped: blind to one kind of fake, adds nothing reliable to the mix"
    return "dropped: works, adds nothing reliable to the mix"


def main():
    info = clips.everything()
    ts = sorted((bench.Table(p.stem, info) for p in (clips.LAB / "scores").glob("*.json") if p.stem in SOURCES), key=lambda t: -t.auc())
    cal = json.loads((clips.HERE / "checks" / "detector" / "detectors.json").read_text()) if (clips.HERE / "checks" / "detector" / "detectors.json").exists() else {"combined": {"detectors": []}}
    from bench_choose import NAMES
    back = {v: k for k, v in NAMES.items()}
    kept = {back.get(n, n) for n in cal["combined"]["detectors"]}
    num = lambda x: "–" if not np.isfinite(x) else f"{x:.2f}"
    ci = lambda q: "–" if not np.isfinite(q[0]) else f"{q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}]"
    t = max(ts, key=lambda q: len(q.info))
    real, fake = t.pick("real", "base"), t.pick("fake", "base")
    out = ["# Detectors that were tried", "",
           "Written by `bench_doc.py` from the measured scores. What is in use and why is in [DETECTORS.md](DETECTORS.md).", "",
           f"**The sample is small.** {int(real.sum())} genuine public clips of {len(set(t.cluster[real]))} people or sources "
           f"({int(t.pick('real', 'base', phone=True).sum())} filmed by phone or webcam) and {int(fake.sum())} fakes: "
           + ", ".join(f"{int(t.pick('fake', 'base', g).sum())} {k}" for k, g in bench.FAMILIES.items())
           + ". AUC is the chance that a fake scores above a genuine clip: 0.5 is a coin toss. Brackets are 95% intervals over sources. "
           "False alarms count genuine clips above the limit that 5% of the genuine clips of *other* sources pass, so about 5% is expected in the first table.",
           "", "The conditions are simulated on 107 of these clips. `app` has coloured light on the face, sensor noise and the app's own bit rate; `light` and `dark` have one of these each. "
           "`hevc`, `phone` and `mirror` compress five to ten times harder than the app does, or shrink the face, and are stress tests.", ""]
    for fam in (OLD, FORGERY, WHOLE, VIDEO):
        out += [f"## {fam}", "", "| model | what it is | licence | AUC, all fakes | swap | lip-sync | still brought to life | generated | false alarms | fakes caught | outcome |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in (t for t in ts if SOURCES[t.name][0] == fam):
            _, url, lic, what = SOURCES[t.name]
            a = t.auc(ci=True)
            n = int(t.pick("real", "base").sum() + t.pick("fake", "base").sum())
            part = "" if n >= real.sum() + fake.sum() else f" (only {n} clips)"
            out.append(f"| [{t.name}]({url}) | {what} | {lic} | {ci(a)}{part} | " + " | ".join(num(t.auc(group=g)) for g in bench.FAMILIES.values())
                       + f" | {bench.share(*t.share_above(t.pick('real', 'base')))} | {bench.share(*t.share_above(t.pick('fake', 'base')))} | {reason(t, kept, a[0], a[1])} |")
        out.append("")
    out += ["## In light, darkness and compression", "", "AUC, and genuine clips above the limit set on unaltered clips.", "",
            "| model | " + " | ".join(f"{v}: AUC | {v}: false alarms" for v in clips.VARIANTS) + " |", "|---|" + "---|" * (2 * len(clips.VARIANTS))]
    for t in ts:
        cells = []
        for v in clips.VARIANTS:
            r = t.pick("real", v)
            cells.append(f"{ci(t.auc(v, ci=True))} | {bench.share(*t.share_above(r)) if r.any() else '–'}")
        if any(c[0] != "–" for c in cells):
            out.append(f"| {t.name} | " + " | ".join(cells) + " |")
    out += ["", "## With the issued colour divided out", "",
            "As filmed / the known colour divided out / the measured tint divided out. The second needs the schedule of colours, the third only the video.", "",
            "| model | light: AUC | light: false alarms | app: AUC | app: false alarms | this app's genuine recordings above the limit |", "|---|---|---|---|---|---|"]
    for t in ts:
        if not np.isfinite(t.auc("light", what="blind")):
            continue
        cells = []
        for v in ("light", "app"):
            cells += [" / ".join(num(t.auc(v, what=w)) for w in t.score), " / ".join("{}/{}".format(*t.share_above(t.pick("real", v), w)) for w in t.score)]
        out.append(f"| {t.name} | " + " | ".join(cells) + " | " + " / ".join("{}/{}".format(*t.share_above(t.group == "own", w)) for w in t.score) + " |")
    out += ["", "## This app's own recordings", "",
            "Seven genuine recordings of one person: too few for a rate. The altered copies change only that person's own face, and are compared with the same recording merely re-encoded.", "",
            "| model | genuine above the limit | blended back in | mouth of another moment | softened | through an image decoder |", "|---|---|---|---|---|---|"]
    for t in ts:
        by = dict(zip(t.file, t.score["raw"]))
        cells = []
        for k in ("blend", "mouth", "soft", "decoder"):
            pairs = [(by[f], by[f.split("__")[0] + "__control"]) for f in by if f.endswith("__" + k) and f.split("__")[0] + "__control" in by]
            pairs = [p for p in pairs if np.isfinite(p).all()]
            cells.append(f"{sum(a > b for a, b in pairs)}/{len(pairs)}")
        if (t.group == "own").any():
            out.append(f"| {t.name} | " + "{}/{}".format(*t.share_above(t.group == "own")) + " | " + " | ".join(cells) + " |")
    out += ["", "## Without a number", ""]
    for title, rows in NOT_RUN.items():
        out += [f"### {title}", "", "| model | source | what stopped it |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
    out += ["### Dropped before this round", "", EARLIER + ". Measured on an earlier set of 82 clips; the numbers are in DETECTORS.md.", ""]
    (clips.HERE / "notes" / "TRIED-DETECTORS.md").write_text("\n".join(out))
    missing = sorted(set(SOURCES) - {t.name for t in ts})
    print(len(ts), "models written; without scores:", missing)


if __name__ == "__main__":
    main()
