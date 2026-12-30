"""Download the sanity-set clips used in DETECTORS.md into work/samples/.

Stdlib only. Everything comes from public GitHub repos, open Hugging Face datasets and
Wikimedia Commons; no credentials. Run: python fetch_samples.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "work" / "samples"
UA = {"User-Agent": "sample-fetch/0.1"}
FFMPEG = "/opt/homebrew/bin/ffmpeg"

POLIMI = "https://raw.githubusercontent.com/polimi-ispl/icpr2020dfdc/master/"
HF = "https://huggingface.co/datasets/"
DF40 = HF + "ohjoonhee/DF40-Fake-Videos/resolve/main/test/"

# (label, group, category, in-distribution for FF++-trained detectors, URL)
DIRECT = [
    ("real", "real", "ffpp_youtube", True, POLIMI + "test/data/ffpp/original_sequences/youtube/c23/videos/004.mp4"),
    ("real", "real", "ffpp_youtube", True, POLIMI + "test/data/ffpp/original_sequences/youtube/c23/videos/519.mp4"),
    ("real", "real", "ffpp_youtube", True, POLIMI + "test/data/ffpp/original_sequences/youtube/c23/videos/634.mp4"),
    ("real", "real", "ffpp_youtube", True, POLIMI + "test/data/ffpp/original_sequences/youtube/c23/videos/750.mp4"),
    ("real", "real", "dfd_actors", False, POLIMI + "test/data/ffpp/original_sequences/actors/c23/videos/24__outside_talking_still_laughing.mp4"),
    ("real", "real", "dfdc", False, POLIMI + "notebook/samples/lynaeydofd.mp4"),
    ("fake", "swap", "ffpp_Deepfakes", True, POLIMI + "test/data/ffpp/manipulated_sequences/Deepfakes/c23/videos/519_515.mp4"),
    ("fake", "swap", "ffpp_Face2Face", True, POLIMI + "test/data/ffpp/manipulated_sequences/Face2Face/c23/videos/750_743.mp4"),
    ("fake", "swap", "ffpp_FaceSwap", True, POLIMI + "test/data/ffpp/manipulated_sequences/FaceSwap/c23/videos/634_660.mp4"),
    ("fake", "swap", "ffpp_NeuralTextures", True, POLIMI + "test/data/ffpp/manipulated_sequences/NeuralTextures/c23/videos/004_982.mp4"),
    ("fake", "swap", "dfd", False, POLIMI + "test/data/ffpp/manipulated_sequences/DeepFakeDetection/c23/videos/24_23__outside_talking_still_laughing__YR5OVD4S.mp4"),
    ("fake", "swap", "dfdc", False, POLIMI + "notebook/samples/mqzvfufzoq.mp4"),
]

# (label, group, category, dataset repo, directory, how many)
HF_DIRS = [
    ("real", "real", "celebvhq", "saeed-5959/celebv_hq_head_talking", "head_talk", 5),
    ("real", "real", "th1kh", "zhangjinyang/TalkingHead-1KH-audio", "val_cropped_clips", 5),
    ("fake", "generated", "thb_LivePortrait", "luchaoqi/TalkingHeadBench", "fake/LivePortrait/test", 2),
    ("fake", "generated", "thb_AniPortraitAudio", "luchaoqi/TalkingHeadBench", "fake/AniPortraitAudio/test", 2),
    ("fake", "generated", "thb_AniPortraitVideo", "luchaoqi/TalkingHeadBench", "fake/AniPortraitVideo/test", 2),
    ("fake", "generated", "thb_Hallo", "luchaoqi/TalkingHeadBench", "fake/Hallo/test", 2),
    ("fake", "generated", "thb_Hallo2", "luchaoqi/TalkingHeadBench", "fake/Hallo2/test", 2),
    ("fake", "generated", "thb_EmoPortrait", "luchaoqi/TalkingHeadBench", "fake/EmoPortrait/test", 2),
    ("fake", "generated", "thb_Hallo3", "luchaoqi/TalkingHeadBench", "fake/additional_dataset/Hallo3", 2),
    ("fake", "generated", "thb_MAGI-1", "luchaoqi/TalkingHeadBench", "fake/additional_dataset/MAGI-1", 2),
]

# Source videos listed as talking-head clips upstream that contain no face (spacecraft animation).
EXCLUDE_PREFIXES = ("1lSejjfNHpw",)

# Celeb-DF v2 originals behind the DF40 "cdf" fakes below, so those fakes have same-source real controls.
# Unofficial open mirror; the official Celeb-DF release is behind a request form.
CELEB_REAL_DIR = HF + "gonnerthetooner/deepfake_video_data/resolve/main/celebdf_v2/Celeb-real/"
CELEB_REAL = ["id0_0000", "id0_0003", "id0_0004", "id0_0007", "id10_0001", "id11_0001", "id12_0001",
              "id13_0001", "id16_0000", "id17_0000", "id19_0000"]

# (label, group, category, zip name, directory inside zip, how many | explicit file names)
DF40_ZIPS = [
    ("real", "real", "uadfv", "deepfacelab", "deepfacelab/real", 3),
    ("fake", "swap", "df40_deepfacelab", "deepfacelab", "deepfacelab/fake", 3),
    ("fake", "swap", "df40_inswap", "inswap", "inswap/cdf", 3),
    ("fake", "swap", "df40_simswap", "simswap", "simswap/cdf", 2),
    ("fake", "swap", "df40_wav2lip", "wav2lip", "wav2lip/cdf", 2),
    ("fake", "swap", "df40_inswap", "inswap", "inswap/cdf", ["id10_id11_0001.mp4", "id12_id10_0001.mp4", "id17_id0_0000.mp4"]),
    ("fake", "swap", "df40_simswap", "simswap", "simswap/cdf", ["id11_id10_0001.mp4", "id13_id10_0001.mp4"]),
    ("fake", "swap", "df40_wav2lip", "wav2lip", "wav2lip/cdf",
     ["id16_0000_4BwSMSCFdu0_50004.mp4", "id19_0000_3phTundagzQ_50011.mp4"]),
    ("fake", "generated", "df40_sadtalker", "sadtalker", "sadtalker/cdf", 2),
    ("fake", "generated", "df40_heygen", "heygen", "heygen/fake", 4),
]

# (category, Commons file title, [(start seconds, duration seconds), ...])
COMMONS = [
    ("commons_selfie", "File:Our Voices Selfie Videos- China in Africa.webm", [(3, 10), (40, 10)]),
    ("commons_selfie", "File:VOA OurVoices Selfie Videos- Refugees in Africa.webm", [(3, 10), (35, 10)]),
    ("commons_selfie", "File:President Biden records a selfie video with Shawn Fain of the UAW.webm", [(2, 12)]),
    ("commons_mirror", "File:Man in hotel bathroom with mirrors all around, turning and making video thereof.webm", [(2, 12), (20, 12)]),
]


# Second set (2026-12-23): genuine phone and webcam clips, and 2025-26 forgeries. Licences are the datasets' own
# (mostly CC BY-NC-ND or BY-NC-SA): for testing only, never redistributed.
PHONE_REAL = [
    ("phone_webcam", "UniDataPro/phone-and-webcam-video", [f"files/{i}/{k}_1.mp4" for i in range(1, 6) for k in ("Phone", "Web")]),
    ("phone_selfie", "UniqueData/selfie_and_video", [f"files/{i}/{k}.mp4" for i in range(1, 11) for k in (4, 8)]),
    ("webcam_live", "UniqueData/web-camera-face-liveness-detection", [f"files/real/{i}.mp4" for i in range(10)]),
    ("phone_turn", "AxonData/selfie-and-video-dataset",
     [f"Video and selfies — public sample/user_{i}/videos/video_head_turn.mp4" for i in (1, 2, 3, 4, 10, 11, 15, 17, 18)]),
    ("phone_swap_source", "UniDataPro/deepfake-videos-dataset", [f"video/{i}.mp4" for i in range(1, 5)] + ["video/5.MOV"]),
]
PHONE_SWAP = ("phone_swap", "UniDataPro/deepfake-videos-dataset", [f"deepfake/{i}.mp4" for i in range(1, 5)] + ["deepfake/5.mov"])
LIPSYNC = "AnsonShe/LipSync-A"
LIPSYNC_SWAP = {"wav2lip", "LatentSync", "IP_LAP", "DINet", "talklip", "OmniSync"}  # only the mouth is made; the rest animate a still
T2V = "machine-intelligence-lab-wvu/counterfactual-deepfake-bench"
HIFI = ("sora2", "veo3.1", "kling2.5", "wan2.5", "seedance1.0", "pixverseV5")


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


class _HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP range requests."""

    def __init__(self, url: str):
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            self.url, self.size = r.url, int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = _get(self.url, {"Range": f"bytes={self.pos}-{end}"})
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _hf_listing(repo: str, directory: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(directory)}"
    return sorted(x["path"] for x in json.loads(_get(url)) if x["type"] == "file" and x["path"].endswith(".mp4"))


def _distinct_sources(paths: list[str], n: int) -> list[str]:
    """First n clips, skipping repeats of the same source video id."""
    seen, out = set(), []
    for p in paths:
        key = Path(p).name[:11]
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) == n:
            break
    return out


def _source_real(category: str, name: str) -> str | None:
    """File name of the real clip a fake was made from, by each dataset's naming convention."""
    if category.startswith("ffpp_") and category != "ffpp_youtube":
        return f"ffpp_youtube__{name[:3]}.mp4"
    if category == "dfd":
        return "dfd_actors__" + name.split("__")[0].split("_")[0] + "__" + name.split("__")[1] + ".mp4"
    if category == "df40_deepfacelab":
        return f"uadfv__{name[:4]}.mp4"
    m = re.match(r"(id\d+)_id\d+_(\d{4})\.mp4", name) or re.match(r"(id\d+)_(\d{4})_", name)
    if m and category in ("df40_inswap", "df40_simswap", "df40_wav2lip"):
        return f"celebdf_real__{m.group(1)}_{m.group(2)}.mp4"
    return None


def _save(manifest: list, label: str, group: str, category: str, in_dist: bool, name: str, source: str, data: bytes | None):
    dest = ROOT / label / f"{category}__{name}"
    if data is not None and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    manifest.append(
        {"file": f"{label}/{dest.name}", "label": label, "group": group, "category": category, "in_dist": in_dist, "source": source}
    )
    print(f"{label:5s} {category:22s} {dest.name}", flush=True)


def _more(manifest: list) -> None:
    """The second set. `cluster` names the person or source, so that one of them counts once."""
    def add(label, group, cat, name, url, cluster, pair=None, member=None):
        dest = ROOT / label / f"{cat}__{name}"
        try:
            data = None if dest.exists() else (member() if member else _get(url))
        except Exception as e:
            print(f"SKIP {cat} {name}: {type(e).__name__} {str(e)[:100]}", flush=True)
            return None
        _save(manifest, label, group, cat, False, name, url, data)
        manifest[-1].update(cluster=cluster, batch=2, phone=cat.startswith(("phone", "webcam")), pair=pair)
        return manifest[-1]["file"]

    link = lambda repo, path: f"{HF}{repo}/resolve/main/{urllib.parse.quote(path)}"
    for cat, repo, paths in PHONE_REAL:
        for p in paths:
            who = re.search(r"(?:files/|user_|video/|real/)(\d+)", p)[1]
            add("real", "real", cat, re.sub(r"\W+", "_", p.rsplit(".", 1)[0].split("sample/")[-1]) + "." + p.rsplit(".", 1)[1].lower(), link(repo, p), f"{repo}/{who}")
    cat, repo, paths = PHONE_SWAP
    for p in paths:
        i = Path(p).stem
        add("fake", "swap", cat, Path(p).name, link(repo, p), f"{repo}/{i}", f"real/phone_swap_source__video_{i}." + ("mov" if i == "5" else "mp4"))

    api = f"https://huggingface.co/api/datasets/{LIPSYNC}/tree/main"
    for method in sorted(x["path"] for x in json.loads(_get(api)) if x["type"] == "directory"):
        fakes = [x["path"] for x in json.loads(_get(f"{api}/{method}/1_fake?limit=100")) if x["path"].endswith(".mp4")]
        for p in fakes[:1] + fakes[50:51]:
            real, name = p.replace("1_fake", "0_real"), f"{method}_{Path(p).name}"
            r = add("real", "real", "lipsync_source", name, link(LIPSYNC, real), f"{LIPSYNC}/{name}")
            add("fake", "lipsync" if method in LIPSYNC_SWAP else "reenact", f"ls_{method}", Path(p).name, link(LIPSYNC, p), f"{LIPSYNC}/{name}", r)

    rows = [r for r in csv.DictReader(io.StringIO(_get(link(T2V, "metadata.csv")).decode())) if r["primary"] in ("1", "True", "1.0")]
    for model in ("hunyuan15", "ltx23", "ltx25", "wan22"):
        mine = [r for r in rows if r["model"] == model]
        for r in mine[:: len(mine) // 5][:5]:
            add("fake", "t2v", f"t2v_{model}", Path(r["file_name"]).name, link(T2V, r["file_name"]), r["file_name"])
    for g in HIFI:
        url = link("JielunPeng/HiFi-AVDF", f"{g}.zip")
        try:
            zf = zipfile.ZipFile(io.BufferedReader(_HttpFile(url), buffer_size=1 << 20))
        except Exception as e:
            print("SKIP", g, type(e).__name__, str(e)[:100], flush=True)
            continue
        names = sorted(n for n in zf.namelist() if n.endswith("_generated.mp4") and not n.startswith("__MACOSX"))
        for n in names[:: len(names) // 5][:5]:
            source = n.replace("_generated", "")
            who = f"HiFi/{Path(source).stem}"
            r = add("real", "real", "hifi_source", f"{g}_{Path(source).name}", f"{url}!{source}", who, member=lambda: zf.read(source)) if source in zf.namelist() else None
            add("fake", "t2v", f"hifi_{g}", Path(n).name, f"{url}!{n}", who, r, member=lambda: zf.read(n))


def main() -> int:
    manifest: list[dict] = []

    for label, group, cat, in_dist, url in DIRECT:
        name = Path(url).name
        exists = (ROOT / label / f"{cat}__{name}").exists()
        _save(manifest, label, group, cat, in_dist, name, url, None if exists else _get(url))

    for label, group, cat, repo, directory, n in HF_DIRS:
        listing = [p for p in _hf_listing(repo, directory) if not Path(p).name.startswith(EXCLUDE_PREFIXES)]
        for path in _distinct_sources(listing, n):
            url = f"{HF}{repo}/resolve/main/{urllib.parse.quote(path)}"
            name = Path(path).name.lstrip("-")
            exists = (ROOT / label / f"{cat}__{name}").exists()
            _save(manifest, label, group, cat, False, name, url, None if exists else _get(url))

    for label, group, cat, zname, directory, n in DF40_ZIPS:
        url = f"{DF40}{zname}.zip"
        zf = zipfile.ZipFile(io.BufferedReader(_HttpFile(url), buffer_size=1 << 20))
        members = sorted(
            m.filename for m in zf.infolist() if m.filename.startswith(directory + "/") and m.filename.endswith(".mp4")
        )
        for member in ([f"{directory}/{x}" for x in n] if isinstance(n, list) else members[:n]):
            name = Path(member).name
            exists = (ROOT / label / f"{cat}__{name}").exists()
            _save(manifest, label, group, cat, False, name, f"{url}!{member}", None if exists else zf.read(member))

    for stem in CELEB_REAL:
        url = f"{CELEB_REAL_DIR}{stem}.mp4"
        exists = (ROOT / "real" / f"celebdf_real__{stem}.mp4").exists()
        _save(manifest, "real", "real", "celebdf_real", False, f"{stem}.mp4", url, None if exists else _get(url))

    originals = ROOT / "_originals"
    originals.mkdir(parents=True, exist_ok=True)
    for cat, title, cuts in COMMONS:
        api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "format": "json", "titles": title, "prop": "videoinfo", "viprop": "url"}
        )
        page = next(iter(json.loads(_get(api))["query"]["pages"].values()))
        url = page["videoinfo"][0]["url"]
        stem = "".join(c if c.isalnum() else "_" for c in Path(title.split(":", 1)[1]).stem)[:40]
        src = originals / f"{stem}{Path(urllib.parse.urlparse(url).path).suffix}"
        if not src.exists():
            src.write_bytes(_get(url))
        for start, dur in cuts:
            name = f"{stem}__t{start}.mp4"
            dest = ROOT / "real" / f"{cat}__{name}"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [FFMPEG, "-nostdin", "-v", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", str(src),
                     "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(dest)],
                    check=True,
                )
            _save(manifest, "real", "real", cat, False, name, f"{url}#t={start},{start + dur}", None)

    reals = {Path(m["file"]).name for m in manifest if m["label"] == "real"}
    for m in manifest:
        pair = _source_real(m["category"], Path(m["file"]).name.split("__", 1)[1]) if m["label"] == "fake" else None
        m["pair"] = f"real/{pair}" if pair in reals else None
    _more(manifest)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_real = sum(m["label"] == "real" for m in manifest)
    print(f"{len(manifest)} clips ({n_real} real, {len(manifest) - n_real} fake) -> {ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
