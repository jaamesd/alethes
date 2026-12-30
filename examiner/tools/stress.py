"""Score perturbed copies of a few sanity-set clips to see how capture conditions move the scores.

Perturbations approximate what a Alethes capture adds on top of a plain face video: mirror flip,
cycling screen-colour cast, dim noisy light, heavy compression, phone rotation metadata.

    python stress.py           # writes work/stress/, prints a markdown table
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

import cv2

from checks.detector import check as detectors

WORK = Path(__file__).resolve().parent.parent / "work"
FFMPEG = "/opt/homebrew/bin/ffmpeg"

_TINT = ",".join(
    f"colorbalance={c}s=0.4:{c}m=0.4:{c}h=0.4:enable='between(mod(t,2),{lo},{lo + 0.5})'"
    for c, lo in (("r", 0.0), ("g", 0.5), ("b", 1.0))
)

# name -> video filter (None = plain re-encode, the baseline every other row is compared to)
FILTERS = {
    "reencode": None,
    "hflip": "hflip",
    "colour_cast": _TINT,
    "low_light": "eq=brightness=-0.12:gamma=0.7,noise=alls=14:allf=t",
    "crf36": None,
    "upside_down": "hflip,vflip",
}

# Substrings of manifest file names; first match per entry is used.
PICK = {
    "real": ["celebvhq__1eKufUP5XQ", "celebvhq__3Bl8i34Z7Q", "th1kh__85UEFVcmIjI", "th1kh__A2800grpOzU",
             "commons_selfie__Our_Voices", "commons_selfie__VOA", "uadfv__0001", "dfdc__lynaeydofd"],
    "fake": ["df40_inswap__id0_id17", "df40_simswap__id0_id16_0003", "df40_deepfacelab__0001_0000",
             "df40_heygen__10", "thb_AniPortraitVideo__00865", "thb_Hallo__00698"],
}


def _encode(src: Path, dst: Path, vf: str | None, crf: int = 18, max_seconds: int = 12) -> None:
    if dst.exists():
        return
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-t", str(max_seconds), "-i", str(src), "-an"]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)]
    subprocess.run(cmd, check=True)


def _cv2_mp4v(src: Path, dst: Path, max_frames: int = 360) -> None:
    """Re-encode the way server.py's combined_video does: cv2.VideoWriter, mp4v, default quality."""
    if dst.exists():
        return
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()


def _rotated(src: Path, dst: Path, degrees: int) -> None:
    """Pixels turned a quarter turn, with display-matrix metadata (counter-clockwise degrees) that turns them back."""
    if dst.exists():
        return
    tmp = dst.with_suffix(".tmp.mp4")
    _encode(src, tmp, "transpose=1" if degrees == 90 else "transpose=2")
    subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-y", "-display_rotation", str(degrees), "-i", str(tmp), "-c", "copy", str(dst)],
        check=True,
    )
    tmp.unlink()


def main() -> int:
    samples = WORK / "samples"
    out_dir = WORK / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((samples / "manifest.json").read_text())
    names = detectors.list_detectors()
    detectors.preload(names)

    rows = []
    for label, picks in PICK.items():
        for key in picks:
            m = next(m for m in manifest if key in m["file"])
            src = samples / m["file"]
            stem = Path(m["file"]).stem[:40]
            variants = {}
            for vname, vf in FILTERS.items():
                dst = out_dir / f"{stem}__{vname}.mp4"
                _encode(src, dst, vf, crf=36 if vname == "crf36" else 18)
                variants[vname] = dst
            dst = out_dir / f"{stem}__cv2_mp4v.mp4"
            _cv2_mp4v(variants["reencode"], dst)
            variants["cv2_mp4v"] = dst
            for deg in (90, 270):
                dst = out_dir / f"{stem}__rotmeta{deg}.mp4"
                _rotated(src, dst, deg)
                variants[f"rotmeta{deg}"] = dst
            for vname, path in variants.items():
                res = detectors.score_video(str(path), 32, names)
                rows.append({"label": label, "clip": stem, "variant": vname, "result": res})
            print(stem, file=sys.stderr)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=1))

    def val(row, n):
        return row["result"]["detectors"][n].get("fake_prob")

    base = {(r["clip"], n): val(r, n) for r in rows if r["variant"] == "reencode" for n in names}
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    print("| variant | faces found | " + " | ".join(f"{n} real / fake (mean abs Δ)" for n in names) + " |")
    print("|---|---|" + "---|" * len(names))
    for v in variants:
        sel = [r for r in rows if r["variant"] == v]
        faces = sum(r["result"]["faces_found"] for r in sel)
        frames = sum(r["result"]["frames_sampled"] for r in sel)
        cells = []
        for n in names:
            real = [val(r, n) for r in sel if r["label"] == "real" and val(r, n) is not None]
            fake = [val(r, n) for r in sel if r["label"] == "fake" and val(r, n) is not None]
            delta = [abs(val(r, n) - base[(r["clip"], n)]) for r in sel if val(r, n) is not None and base[(r["clip"], n)] is not None]
            cells.append(
                f"{statistics.mean(real):.2f} / {statistics.mean(fake):.2f} ({statistics.mean(delta):.2f})"
                if real and fake
                else "err"
            )
        print(f"| {v} | {faces}/{frames} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
