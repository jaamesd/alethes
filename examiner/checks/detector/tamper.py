"""Where a public detector thinks a picture was edited, as a map to look at. Never part of the verdict or the score.

    checks/detector/tamper.py RECORDING-FOLDER [MODEL]      runs in .venv; writes work/tamper.json and work/tamper/<n>.png, four a second;
                                            the rear camera's go to tamper2

To use another detector, add a class with `name`, `licence` and `map(picture)` to MODELS and name it in USED (or ALETHES_TAMPER).
SparseViT is a placeholder: on public clips it does not tell fakes from real films (TRIED-SIGNALS.md)."""
import hashlib
import json
import os
import shutil
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np

from shared import ROOT
from shared import device as device_
from shared import made as made_

USED = os.environ.get("ALETHES_TAMPER", "sparsevit")
PER_SECOND, WIDE = 4, 270
THIRD_PARTY = os.path.join(os.path.dirname(ROOT), "third_party")


def device():
    return device_.name()


class SparseViT:
    """scu-zjz/SparseViT at af10bfc4, the authors' code; weights.pth holds their tensors only, so that nothing is unpickled here"""
    name, licence = "SparseViT", "CC-BY-4.0"
    SHA256 = "c113d8166c651449490ffd7f9aab95f0ed9f78b2899535286271dd8a5edd621e"

    def __init__(self):
        import torch
        where = os.path.join(THIRD_PARTY, "SparseViT")
        weights = os.path.join(where, "weights.pth")
        with open(weights, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != self.SHA256:
                raise RuntimeError("SparseViT's weights are not the ones that were tested")
        sys.path.insert(0, where)
        from SparseViT_Mul import SparseViT_Mul
        self.net = SparseViT_Mul()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.net.to(device()).eval()

    def map(self, picture):
        import torch
        x = cv2.resize(picture, (512, 512), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        with torch.no_grad():
            out = self.net(torch.from_numpy(x).permute(2, 0, 1)[None].to(device()), torch.zeros(1, 1, 512, 512, device=device()))[1]
        return out[0, 0].float().cpu().numpy()


MODELS = {"sparsevit": SparseViT}


FILMS = (made_.BACK, "tamper2"), (made_.FRONT, "tamper")  # the front camera's last: its file says that all is made


def fits(d, told):
    """Whether what a tamper.json or tamper2.json holds (`told`) belongs to that camera's film as it is now and to the detector in use. Reads no film: it goes by
    the file's size and time, or by what is known of a file written anew, so it can be asked every time the page is"""
    film = (told or {}).get("film") or {}
    path = next((p for p in (made_.film(d, names) for names, _ in FILMS) if p and os.path.basename(p) == film.get("name")), None)
    return path is not None and told.get("model") == MODELS[USED].name and (told.get("film_stat") == made_.stat(path) or film == made_.known(path))


def current(d):
    """Whether work/tamper.json and tamper2.json fit the films that are there now and the detector in use, with none for a film that is not there"""
    for names, made in FILMS:
        film, file = made_.film(d, names), os.path.join(d, "work", made + ".json")
        if film is not None:
            made_.of(film)  # from here on it is known
        if os.path.exists(file) if film is None else not fits(d, made_.told(file)):
            return False
    return True


def run(video, out, model, made="tamper"):
    """Maps over a film: `model` is anything with name, licence and map(BGR picture) -> 0 to 1 of any size"""
    done = os.path.join(out, made)
    stage = done + ".new"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    source = {"film": made_.of(video, keep=False), "film_stat": made_.stat(video)}
    film = cv2.VideoCapture(video)
    fps = film.get(cv2.CAP_PROP_FPS) or 30
    ts, share, i = [], [], 0
    while film.grab():
        if i / fps >= len(ts) / PER_SECOND:
            picture = film.retrieve()[1]
            m = np.clip(np.nan_to_num(np.asarray(model.map(picture), np.float32)), 0, 1)
            m = cv2.resize(m, (WIDE, round(WIDE * picture.shape[0] / picture.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(stage, f"{len(ts)}.png"), np.round(m * 255).astype(np.uint8))
            ts.append(round(i / fps, 4))
            share.append(round(float((m > 0.5).mean()), 4))
        i += 1
    if not ts:
        raise RuntimeError("no pictures in " + video)
    made_.drop(done + ".json")
    shutil.rmtree(done, ignore_errors=True)
    os.rename(stage, done)
    told = {**source, "model": model.name, "licence": model.licence, "counted": False, "t": ts, "flagged": share}
    with open(os.path.join(out, made + ".json.new"), "w") as f:
        json.dump(told, f, separators=(",", ":"))
    os.replace(os.path.join(out, made + ".json.new"), os.path.join(out, made + ".json"))
    return told


if __name__ == "__main__":
    work = os.path.join(sys.argv[1], "work")
    model = MODELS[sys.argv[2] if len(sys.argv) > 2 else USED]()
    for names, made in FILMS:
        film_ = made_.film(sys.argv[1], names)
        if film_ is None:
            made_.drop(os.path.join(work, made + ".json"))
            shutil.rmtree(os.path.join(work, made), ignore_errors=True)
            continue
        told = run(film_, work, model, made)
        print(made, told["model"], len(told["t"]), "pictures, flagged on average", round(100 * float(np.mean(told["flagged"])), 2), "%")
