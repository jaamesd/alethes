"""Fresh simulated faces through the examiner's own verdict, in the attacker's best case:
this phone really recorded it on time, and the light and the motion already agree.

  .venv-pad/bin/python face_attacks.py render DIR ; .venv-vitals/bin/python face_attacks.py score DIR > scores.json
  .venv/bin/python face_attacks.py judge scores.json

`alter()` makes the traces a forger's tools leave inside a genuine recording, for testing the deepfake detectors in this
app's own light: the same face re-blended, its mouth taken from another moment, its skin at a swap network's
resolution, its pixels through an image generator's decoder. It never puts another person's face or words in."""
import json
import multiprocessing
import os
import sys

CASES = {f"{a}, phone moved {mm} mm": dict(attack=a, seed=7100 + 10 * i + j, head=7100 + 10 * i + j, seconds=8.0, face_px=350.0, equal_luminance=True, travel_mm=float(mm))
         for i, a in enumerate(("live", "print", "print_bent", "cutout", "replay", "replay_phone", "mask")) for j, mm in enumerate((120, 8))}


def render(job):
    import solid_bench
    name, k, root = job
    return name, solid_bench._gen((name, CASES[name], os.path.join(root, str(k))))[1]


def score(root):
    from checks.solid import solid
    import solid_bench
    out = {}
    for k, name in enumerate(CASES):
        d = os.path.join(root, str(k))
        if os.path.exists(os.path.join(d, "truth.json")):
            kw = solid_bench.load_inputs(d)
            kw.pop("depth", None)  # the app does not record depth
            out[name] = {"status": "ok", "solid": solid.analyze(os.path.join(d, "video.mp4"), **kw)["solid"]}
    return out


KINDS = ("control", "blend", "mouth", "soft", "decoder")
FFMPEG = "/opt/homebrew/bin/ffmpeg"


def _disc(centre, radii, soft):
    """A feathered ellipse in the 512 px face square"""
    import cv2
    import numpy as np
    mask = np.zeros((512, 512), np.float32)
    cv2.ellipse(mask, centre, radii, 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (0, 0), soft)[..., None]


def alter(job):
    """Writes work/detect/own/<name>__<kind>.mp4. `control` is only encoded again, so that the encoder is not what is detected."""
    import subprocess
    import cv2
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from checks.detector import check as detectors
    from bench_clips import LAB
    name, path = job
    out = {k: LAB / "own" / f"{name}__{k}.mp4" for k in KINDS}
    if all(p.exists() for p in out.values()):
        return name
    out["control"].parent.mkdir(parents=True, exist_ok=True)
    device = detectors._device()
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", revision="31f26fdeee1355a5c34592e401dd41e45d25a493", use_safetensors=True, torch_dtype=torch.float16).eval().to(device)
    template = np.array([[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], np.float32) * 360 + 76
    g = np.random.default_rng(int(name[:8], 16))
    tint, warp = 1 + g.uniform(-0.06, 0.06, 3), np.array([[1 + g.uniform(0.01, 0.025), 0, g.uniform(-4, 4)], [0, 1 + g.uniform(0.01, 0.025), g.uniform(-4, 4)]], np.float32)
    cap, fps = cv2.VideoCapture(path), 30.0
    pipes, past, i = {}, [], 0
    while i < 20 * fps:
        ok, im = cap.read()
        if not ok:
            break
        if i % 2:  # every other frame is enough, and 4K warps are slow
            i += 1
            continue
        k = 1080 / min(im.shape[:2])
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        h, w = im.shape[:2]
        if not pipes:
            for k, p in out.items():
                pipes[k] = subprocess.Popen([FFMPEG, "-nostdin", "-threads", "2", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps / 2), "-i", "-", "-an",
                                             "-c:v", "hevc_videotoolbox", "-b:v", "8M", "-tag:v", "hvc1", "-pix_fmt", "yuv420p", str(p.with_suffix(".part.mp4"))], stdin=subprocess.PIPE)
        pipes["control"].stdin.write(im.tobytes())
        row = detectors._CROPPER.detect(im)
        m = None if row is None else cv2.estimateAffinePartial2D(row[4:14].reshape(5, 2), template, method=cv2.LMEDS)[0]
        if m is None:
            for k in KINDS[1:]:
                pipes[k].stdin.write(im.tobytes())
            i += 1
            continue
        size = 512 if np.hypot(*m[0, :2]) > 0.5 else 1024
        mm = m * size / 512
        square = cv2.warpAffine(im, mm, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        x = torch.from_numpy(cv2.resize(square, (512, 512), interpolation=cv2.INTER_AREA)[..., ::-1].copy()).permute(2, 0, 1)[None].half().to(device) / 127.5 - 1
        with torch.inference_mode():
            y = vae.decode(vae.encode(x).latent_dist.mean).sample
        decoded = ((y[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()[..., ::-1]
        whole, mouth = _disc((256, 290), (125, 165), 14), _disc((256, 372), (75, 42), 9)
        mw = warp.copy()
        mw[:, 2] *= size / 512
        face = {
            "blend": (np.clip(cv2.warpAffine(cv2.GaussianBlur(square, (0, 0), 1.2), mw, (size, size), borderMode=cv2.BORDER_REFLECT_101) * tint, 0, 255), whole),
            "soft": (cv2.resize(cv2.resize(square, (182, 182), interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_CUBIC), whole),
            "decoder": (cv2.resize(decoded, (size, size), interpolation=cv2.INTER_CUBIC), whole),
        }
        past.append(square)
        if len(past) > 10:
            old = cv2.resize(past.pop(0), (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            a, b = (q[int(0.6 * size):int(0.85 * size), int(0.3 * size):int(0.7 * size)].reshape(-1, 3).mean(0) for q in (square, old))
            face["mouth"] = (np.clip(old * (a / np.maximum(b, 1)), 0, 255), mouth)
        for k in KINDS[1:]:
            if k not in face:
                pipes[k].stdin.write(im.tobytes())
                continue
            new, mask = face[k]
            mask = cv2.resize(mask, (size, size))
            back = lambda q: cv2.warpAffine(q, mm, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            a = back(mask)[..., None]
            made = im + a * (back(np.asarray(new, np.float32)) - back(square.astype(np.float32)))
            pipes[k].stdin.write(np.clip(made + 0.5, 0, 255).astype(np.uint8).tobytes())
        i += 1
        if i % 40 == 1 and device.type == "mps":
            torch.mps.empty_cache()
    for k, p in pipes.items():
        p.stdin.close()
        if p.wait() == 0:
            out[k].with_suffix(".part.mp4").rename(out[k])
    return name


def main():
    what, path = sys.argv[1:3]
    if what == "render":
        with multiprocessing.get_context("spawn").Pool(4) as pool:
            for name, s in pool.imap_unordered(render, [(n, k, path) for k, n in enumerate(CASES)]):
                print(name, round(s, 1), flush=True)
    elif what == "score":
        json.dump(score(path), sys.stdout, default=float)
    else:
        import server
        from checks.head import about as head
        for name, face in json.load(open(path)).items():
            signals = [{"name": n, "result": "supports", "strength": None, "detail": n} for n in ("light_on_face", "motion")] + [head.told(face, {})]
            print(f"{name:34} {face['solid']['status']:13} {server.judge(True, [], {'status': 'ok', 'signals': signals})[0]}")


if __name__ == "__main__":
    main()
