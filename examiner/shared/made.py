"""Which film something in a recording's work folder was made from, so that it is not shown with another one."""
import hashlib
import json
import os

from shared import films

FRONT, BACK = ("video.mp4", "joined.mp4"), ("video2.mp4", "joined2.mp4")  # as checks.combined_video names them; only one of each is there


def film(d, names=FRONT):
    """The path of a camera's film, or None"""
    return next((p for p in (os.path.join(d, "work", n) for n in names) if os.path.exists(p)), None)


def stat(path):
    """Size and time of a file, by which it is known again without being read; None without one"""
    try:
        q = os.stat(path)
    except OSError:
        return None
    return [q.st_size, q.st_mtime_ns]


def known(path):
    """What of() told of the film last, if the file is still that one; never reads the film"""
    q = told(path + ".id.json")
    return {"name": os.path.basename(path), "sha256": q["sha256"]} if q.get("sha256") and q.get("stat") == stat(path) else None


def of(path, keep=True):
    """The film by name and content: an examination writes the same film anew. With `keep` it is noted beside the film for known()"""
    if noted := known(path):
        return noted
    seen = stat(path)
    with open(path, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if keep:
        new = f"{path}.id.{os.getpid()}"
        try:
            with open(new, "w") as f:
                json.dump({"stat": seen, "sha256": sha}, f)
            os.replace(new, path + ".id.json")
        except OSError:
            pass  # only slower the next time
    return {"name": os.path.basename(path), "sha256": sha}


def timeline(path):
    """Every picture's capture time as one hash, or None where they were not kept"""
    walls = films.walls(path)
    return None if walls is None else hashlib.sha256(walls.astype("<f8").tobytes()).hexdigest()


def told(path):
    """What a JSON file says, or nothing"""
    try:
        with open(path) as f:
            q = json.load(f)
        return q if isinstance(q, dict) else {}
    except (OSError, ValueError):
        return {}


def drop(path):
    if os.path.exists(path):
        os.remove(path)
