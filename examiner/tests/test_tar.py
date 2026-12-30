"""Tests of the bundle tar intake: what is unpacked and every refusal.
Run as `.venv/bin/python test_tar.py`; scratch files go under work/tar-test."""
import io
import os
import shutil
import sys
import tarfile

import server

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", "tar-test")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def build(name, entries):
    """entries: (path, bytes) for a file, or a ready TarInfo for anything else."""
    path = os.path.join(ROOT, name + ".tar")
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tar:
        for e in entries:
            if isinstance(e, tarfile.TarInfo):
                tar.addfile(e)
            else:
                info = tarfile.TarInfo(e[0])
                info.size = len(e[1])
                tar.addfile(info, io.BytesIO(e[1]))
    return path


def special(name, kind, link=""):
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, link
    return info


def attempt(name, entries, **limits):
    stage = os.path.join(ROOT, name + ".stage")
    shutil.rmtree(stage, ignore_errors=True)
    try:
        return server.unpack_tar(build(name, entries), stage, **limits), stage
    except server.Refused as e:
        return e, stage


GOOD = [("manifest.json", b"{}"), ("capture.json", b"{}"), ("parts/init.mp4", b"abc"), ("parts/seg_000001.m4s", b"defg")]


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(ROOT)
    n, stage = attempt("plain", GOOD)
    check("a plain bundle unpacks", n == 4 and open(stage + "/parts/seg_000001.m4s", "rb").read() == b"defg", f"{n} files")
    n, stage = attempt("folder", [special("rec", tarfile.DIRTYPE), special("rec/parts", tarfile.DIRTYPE)] + [("rec/" + p, b) for p, b in GOOD])
    check("one leading folder is stripped", n == 4 and os.path.exists(stage + "/manifest.json") and not os.path.exists(stage + "/rec"))
    n, stage = attempt("dot", [("./" + p, b) for p, b in GOOD])
    check("a ./ prefix is accepted", n == 4 and os.path.exists(stage + "/parts/init.mp4"))
    refusals = [
        ("a symbolic link", GOOD + [special("parts/link.bin", tarfile.SYMTYPE, "/etc/passwd")], {}, 400),
        ("a hard link", GOOD + [special("parts/hard.bin", tarfile.LNKTYPE, "manifest.json")], {}, 400),
        ("a device node", GOOD + [special("parts/dev.bin", tarfile.CHRTYPE)], {}, 400),
        ("a fifo", GOOD + [special("parts/fifo.bin", tarfile.FIFOTYPE)], {}, 400),
        ("an absolute path", GOOD + [("/etc/cron.d/x", b"x")], {}, 400),
        ("an absolute path to a bundle name", [("/manifest.json", b"{}")], {}, 400),
        ("a path with ..", GOOD + [("parts/../../escape.bin", b"x")], {}, 400),
        ("a .. folder entry", GOOD + [special("../up", tarfile.DIRTYPE)], {}, 400),
        ("another name at the top", GOOD + [("report.json", b"{}")], {}, 400),
        ("a script", GOOD + [("run.sh", b"#!/bin/sh")], {}, 400),
        ("a folder inside parts", GOOD + [("parts/sub/x.bin", b"x")], {}, 400),
        ("a part name with odd characters", GOOD + [("parts/a b;c", b"x")], {}, 400),
        ("a hidden part name", GOOD + [("parts/.hidden", b"x")], {}, 400),
        ("two folders deep", [("a/b/" + p, b) for p, b in GOOD], {}, 400),
        ("two different leading folders", [("a/manifest.json", b"{}"), ("b/parts/x.bin", b"x")], {}, 400),
        ("a leading folder for some files only", GOOD + [("rec/parts/y.bin", b"y")], {}, 400),
        ("the same file twice", GOOD + [("parts/init.mp4", b"again")], {}, 400),
        ("the same file twice under ./", GOOD + [("./manifest.json", b"{}")], {}, 400),
        ("more files than allowed", GOOD, {"max_files": 3}, 413),
        ("more bytes than allowed", GOOD, {"max_bytes": 8}, 413),
        ("no manifest", GOOD[1:], {}, 400),
    ]
    for name, entries, limits, code in refusals:
        got, stage = attempt("refuse", entries, **limits)
        check(f"refused: {name}", isinstance(got, server.Refused) and got.code == code, getattr(got, "why", f"unpacked {got} files"))
    path = build("cut", GOOD + [("parts/big.bin", b"z" * 50000)])
    with open(path, "r+b") as f:
        f.truncate(30000)
    try:
        got = server.unpack_tar(path, os.path.join(ROOT, "cut.stage"))
    except server.Refused as e:
        got = e
    check("refused: a tar cut short inside a file", isinstance(got, server.Refused), getattr(got, "why", f"unpacked {got} files"))
    with open(os.path.join(ROOT, "junk.tar"), "wb") as f:
        f.write(os.urandom(4096))
    try:
        got = server.unpack_tar(os.path.join(ROOT, "junk.tar"), os.path.join(ROOT, "junk.stage"))
    except server.Refused as e:
        got = e
    check("refused: not a tar", isinstance(got, server.Refused), getattr(got, "why", ""))
    import gzip
    with open(build("gz", GOOD), "rb") as f, gzip.open(os.path.join(ROOT, "gz.tar.gz"), "wb") as g:
        g.write(f.read())
    try:
        got = server.unpack_tar(os.path.join(ROOT, "gz.tar.gz"), os.path.join(ROOT, "gz.stage"))
    except server.Refused as e:
        got = e
    check("refused: a compressed tar (only plain tar is taken, so its size is what was sent)", isinstance(got, server.Refused), getattr(got, "why", ""))
    print(f"{sum(results)}/{len(results)} passed")
    shutil.rmtree(ROOT, ignore_errors=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
