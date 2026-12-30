"""Copies a bundle several times, each with one thing changed. Usage: tamper.py BUNDLE NEW_DIR"""
import json
import pathlib
import shutil
import sys

src, out = map(pathlib.Path, sys.argv[1:3])
if out.exists():
    sys.exit(f"{out} already exists")


def edit(name, change):
    d = out / name
    shutil.copytree(src, d)
    m = json.loads((d / "manifest.json").read_text())
    change(m, d)
    (d / "manifest.json").write_text(json.dumps(m))


def of(m, kind):
    return [b for b in m["blocks"] if b["block"]["kind"] == kind]


def media(m, d):
    p = sorted((d / "parts").glob("seg_*"))[40]
    b = bytearray(p.read_bytes())
    b[-1] ^= 1
    p.write_bytes(b)


def backdate(m, d):
    of(m, "receipt")[60]["block"]["time_ms"] -= 40


def drop_receipt(m, d):
    m["blocks"].remove(of(m, "receipt")[60])


def slot_time(m, d):
    of(m, "slot")[30]["block"]["time_ms"] += 5


def tick_entropy(m, d):
    of(m, "tick")[30]["block"]["data"]["entropy"] = "00" * 32


def swap_link(m, d):
    s = of(m, "slot")
    a, b = ([l for l in s[i]["block"]["links"] if l["rel"] == "tick"] for i in (20, 40))
    a[0]["id"] = b[0]["id"]
    s[20]["block"]["links"].sort(key=lambda l: (["", "prev", "session", "tick", "receipt", "beacon", "entry", "slot", "latest"].index(l["rel"]), l["id"]))


def truncate(m, d):
    c = sorted(of(m, "commit"), key=lambda b: b["block"]["seq"])[50]
    m["blocks"].remove(c)


for f in (media, backdate, drop_receipt, slot_time, tick_entropy, swap_link, truncate):
    edit(f.__name__, f)
