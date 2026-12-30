"""Downloads the candidate detectors of TRIED-DETECTORS.md into work/detect/weights/ and notes their hashes.

    python fetch_models.py [name ...]

Anonymous requests to the authors' own links only; nothing here is unpickled or run."""
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "work" / "detect" / "weights"
UA = {"User-Agent": "model-fetch/0.1"}
HF = "https://huggingface.co/{}/resolve/{}/{}"
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
DFB = "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/{}_best.pth"
FSFM = "finetuned_models/FS-VFM_extensions/cross_dataset_DFD_and_DiFF/{}_VF2_600e/FT_on_FF++_c23_32frames/checkpoint-min_val_loss.pth"
hf = lambda repo, rev, path: HF.format(repo, rev, path)

FILES = {
    # frame-based and CLIP/DINO/PE face forgery
    "gend_pe.safetensors": hf("yermandy/GenD_PE_L", "4fd5a38c", "model.safetensors"),
    "gend_dinov3.safetensors": hf("yermandy/GenD_DINOv3_L", "7c6ce541", "model.safetensors"),
    "fsvfm_l.pth": hf("Wolowolo/fsfm-3c", "59f7b50a", FSFM.format("ViT-L")),
    "fsvfm_b.pth": hf("Wolowolo/fsfm-3c", "59f7b50a", FSFM.format("ViT-B")),
    "effort.pth": DRIVE.format("1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI"),
    "forada.pth": DRIVE.format("1UlaAUTtsX87ofIibf38TtfAKIsnA7WVm"),
    "df40_clip_l.pth": DRIVE.format("1MzvaQSE-SpH9a5mgCXxan_J_PTZbNaPa"),
    "vlaforge.pth": DRIVE.format("1_PhtirGA_vMZWqnpZHGHHinT6QKF1d4L"),
    "dfdhr.zip": DRIVE.format("1E3C9IGBlep4JSd9IPbHTADsIEktlmHQE"),
    "sbi_c23.tar": DRIVE.format("1X0-NYT8KPursLZZdxduRQju6E52hauV0"),
    "sbi_raw.tar": DRIVE.format("12sLyqBp0VFwdpA-oZLdIOkOTkz_ZnIhV"),
    "m2f2.pth": DRIVE.format("1X1ZUZkCwqg9mrsqoOS0EoO3v5WABNBAw"),
    **{f"dfb_{k}.pth": DFB.format(k) for k in ("xception", "effnb4", "ucf", "recce", "srm", "spsl", "core", "f3net", "ffd", "cnnaug")},
    **{f"hoopit_{k}.safetensors": hf(f"HoopitAI/video-deepfake-detection-GenD_{r}_FF", rev, "model.safetensors")
       for k, r, rev in (("clip14", "CLIP_L_14", "main"), ("clip336", "CLIP_L_336", "0277da250af9"), ("dinov3", "DINOv3_L", "c0b6ef7f5aae"))},
    # video
    "ftcn_tt.pth": "https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth",
    "lipforensics.pth": DRIVE.format("1wfZnxZpyNd5ouJs0LjVls7zU0N_W73L7"),
    "realforensics.pth": DRIVE.format("1nqEVlRN51WyzMWSeB7x9okcaegFgA-BQ"),
    "dfdfcg.zip": DRIVE.format("1ydD5rnaaF0i2zLE7NidLtAhjonHoVQOk"),
    # generated pictures and video
    "waverep_g4.ckpt": "https://www.grip.unina.it/download/prog/WaveRep_SynthVideoDet/weights_dinov2_G4.ckpt",
    "bfree.zip": "https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip",
    "dda.pth": hf("Junwei-Xi/Dual-Data-Alignment", "4390d9023899", "@pth"),
    "vina.pth": hf("mgiant/VINA_checkpoints", "85374266885f", "@pth"),
    "cf_lowq.safetensors": hf("Thermostatic/community-forensics-low-quality-detector-2026-08", "6fca3e7f4365", "@safetensors"),
    "cf_frontier.safetensors": hf("Thermostatic/community-forensics-frontier-detector-2026-08", "16db135220b3", "@safetensors"),
    "detectra.safetensors": hf("TensorFold/detectra-v1", "2bbc31161daa", "@safetensors"),
    "npr.pth": hf("dkarageo/sidbench", "11e0612adc48", "npr/NPR.pth"),
    # second round
    "df40_clip_l_fs.pth": DRIVE.format("1RN6nCuApp0tSaku0FyBAi7uw3xV-CuWv"),
    "df40_clip_l_fr.pth": DRIVE.format("1dvUK1xWOYpReygwwvoCZbwSg71dbOEI_"),
    "df40_clip_l_efs.pth": DRIVE.format("1RWEoYAscBLTH8Bgeq55Tr5eDmL632AoQ"),
    "df40_xception.pth": DRIVE.format("1lyFNoNRH5I2eF4pk8BblBggSQFx63yc9"),
    "prodet.pth": DRIVE.format("18cqHkDdAxXDnbyZZ5KiZG5gD5gkh6A1v"),
    "effort_chameleon.pth": DRIVE.format("1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR"),
    "dicome.ckpt": hf("kxl0825/DiCoME", "25e02fbc1494", "dicome-best.ckpt"),
    "yermandy_clip.ckpt": hf("yermandy/deepfake-detection", "9a6857ec642d", "model.ckpt"),
    "moeffd.tar": hf("luobo91/MoE-FFD", "1d97f40ccc5b", "MoE-FFD.tar"),
    "fakeformer_b.pth": hf("10Ring/FakeFormer", "8541cb15d577", "TopDownDetector_ViTBase224_hm10_8SBI_NonOverlap100_MSE_AdamW_IN_5e5_FZ5_Batch32_200epochs_Drop0.3_model_best.pth"),
    "genconvit_ed.pth": hf("Deressa/GenConViT", "32d6e9e3c931", "genconvit_ed_inference.pth"),
    "davdet_mvad.pth": hf("JielunPeng/DAV-Det", "4f03bfce76ef", "visual_detector_MVAD.pth"),
    "davdet_fakeav.pth": hf("JielunPeng/DAV-Det", "4f03bfce76ef", "visual_detector_FakeAVCeleb.pth"),
    "mintime_x.pth": DRIVE.format("1BZkyP1il9eaxSWKVEjUFh2mkRbmascq8"),
    "mintime_m.pth": DRIVE.format("1VcY5Z5WVu4HpdPqLmwvFftUGmY_7lk7c"),
    **{f"dfdc_b7_{s}.pth": f"https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/final_{s}_DeepFakeClassifier_tf_efficientnet_b7_ns_0_{e}" for s, e in (("111", 36), ("555", 19), ("888", 40))},
    "polimi_b4_dfdc.pth": "https://f002.backblazeb2.com/file/icpr2020/EfficientNetAutoAttB4ST_DFDC_bestval-4df0ef7d2f380a5955affa78c35d0942ac1cd65229510353b252737775515a33.pth",
    "polimi_b4_ffpp.pth": "https://f002.backblazeb2.com/file/icpr2020/EfficientNetAutoAttB4ST_FFPP_bestval-ddb357503b9b902e1b925c2550415604c4252b9b9ecafeb7369dc58cc16e9edd.pth",
    **{f"ntire_{k}.pt": hf("CristianLazoQuispe/RobustDeepfakeCVPR26-models", "33c12a536ac9", f"{k}/best.pt") for k in ("lmhm_css", "lmhm_vits", "r3d_fa_csb", "r3d_fa_csl_s43", "r3d_fa_deit3_s", "r3e_fa_css")},
    "cure.pt": hf("mannicui0/CuRe", "4a6034187ef3", "weights/cure_adapter.pt"),
    "omniaid.pth": hf("Yunncheng/OmniAID", "279cae7398ac", "ckpt/checkpoint_omniaid_v2.pth"),
    "remot.pth": hf("Yunncheng/ReMoT", "e6d6a04a5fb9", "remot-vitl16.pth"),
    "ltf.pth": hf("MuskAI/LTF-v3.3", "a2a2e29c4c64", "weights/epoch_20.pth"),
    "gapl.pt": hf("AbyssLumine/GAPL", "ea0341c1ca59", "checkpoint.pt"),
    "ns_net.pth": DRIVE.format("1AyAnUDsWXIHSunC8wo2T3ARuG8ac6eYp"),
    "spai.pth": DRIVE.format("1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI"),
    "probe.pth": "https://www.modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection/resolve/master/DINOv2_best_model_step_34999.pth",
    "guard_base.safetensors": hf("Tamarillo/ai-image-forensics-guard-base", "afe0850bbcf9", "model.safetensors"),
    "smaug.safetensors": hf("abacusai/Smaug-AI-Image-Detector", "c7c95951e04a", "model.safetensors"),
    "siglip_dinov2.pt": hf("Bombek1/ai-image-detector-siglip-dinov2", "6455cf791436", "pytorch_model.pt"),
    **{f"cadet_{i}.safetensors": hf("Jack97/CaDet", "e6a58309380b", f"seed{i}/artifact_path.safetensors") for i in range(3)},
    "univfd_corvi_latent.pth": hf("dkarageo/sidbench", "11e0612adc48", "dimd/corvi22_latent_model.pth"),
    "trufor.zip": "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip",
}


def open_url(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def resolve(url):
    """`@pth` stands for the one file of that kind in the repository."""
    m = re.match(r"https://huggingface.co/(.+)/resolve/(\w+)/@(\w+)$", url)
    if not m:
        return url
    with open_url(f"https://huggingface.co/api/models/{m[1]}/revision/{m[2]}?blobs=true") as r:
        files = [s for s in json.load(r)["siblings"] if s["rfilename"].endswith("." + m[3])]
    print(m[1], [(s["rfilename"], s.get("size")) for s in files], flush=True)
    return HF.format(m[1], m[2], max(files, key=lambda s: s.get("size") or 0)["rfilename"])


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    note = ROOT / "SOURCES.json"
    known = json.loads(note.read_text()) if note.exists() else {}
    for name, url in FILES.items():
        if sys.argv[1:] and name not in sys.argv[1:] or (ROOT / name).exists():
            continue
        try:
            url, digest, size = resolve(url), hashlib.sha256(), 0
            with open_url(url) as r, open(ROOT / (name + ".part"), "wb") as f:
                while block := r.read(1 << 20):
                    digest.update(block)
                    size += len(block)
                    f.write(block)
            # Drive answers a missing file with a web page
            if size < 100_000:
                raise ValueError(f"only {size} bytes")
            (ROOT / (name + ".part")).rename(ROOT / name)
            known[name] = {"url": url, "sha256": digest.hexdigest(), "bytes": size}
            note.write_text(json.dumps(known, indent=1))
            print("ok  ", name, size, flush=True)
        except Exception as e:
            print("FAIL", name, type(e).__name__, str(e)[:200], flush=True)


if __name__ == "__main__":
    main()
