"""The page's server: which rear picture belongs to which front one, damaged recordings in the list, and pictures of another examination.
    .venv/bin/python test_viewer.py"""
import json
import os
import sys
import tempfile
import types

import numpy as np
from fastapi import HTTPException

from shared import picture
import viewer

results = []


def check(name, ok, said=""):
    results.append(bool(ok))
    print("ok  " if ok else "FAIL", name, f" [{said}]" if said != "" else "")


def rear(front, back):
    """For each front picture, the rear one shown with it; -1 for none"""
    kept = picture.part_files, picture.iter_frames, viewer.encoder
    picture.part_files, picture.iter_frames = lambda *a: [1], lambda *a, **k: ((t, np.zeros((64, 36, 3), np.uint8)) for t in back)
    viewer.encoder = lambda *a: types.SimpleNamespace(stdin=types.SimpleNamespace(write=lambda b: None, close=lambda: None), wait=lambda: 0)
    try:
        return np.array(viewer.second_view("", {"commits": []}, front, tempfile.mkdtemp())[0]["own"])
    finally:
        picture.part_files, picture.iter_frames, viewer.encoder = kept


F = 1000 / 60
front = np.arange(0, 6000, F)
own = rear(front, np.arange(200, 6000, F))
check("no rear picture before the first", (own[front < 200 - F] == -1).all() and (own[front >= 200] >= 0).all(), own[:16].tolist())
back = np.r_[np.arange(0, 4050.1, F), np.arange(4250, 6000, F)]
own = rear(front, back)
gone = (front > 4050 + F) & (front < 4250 - F)
check("none while the rear camera was interrupted", (own[gone] == -1).all() and (own[~gone & (np.abs(front - 4050) > 2 * F) & (np.abs(front - 4250) > 2 * F)] >= 0).all(), own[240:260].tolist())
own = rear(front, np.arange(0, 6000, 1000 / 30))
check("a slower rear camera is no interruption", (own >= 0).all())
own = rear(front, np.arange(0, 5000, F))
check("nor does its last picture stand for long", (own[front > 5110] == -1).all() and (own[front < 5000] >= 0).all())

viewer.DATA = d = tempfile.mkdtemp()
sids = ["%064x" % k for k in range(3)]
sids = sids if viewer.SID.match(sids[0]) else ["%032x" % k for k in range(3)]
for sid, start, model in zip(sids, (1798400000000, 1800000000000000000, 1798400000000), ("iPhone17,3", "iPhone17,3", 1)):
    os.makedirs(f"{d}/{sid}/work")
    json.dump({"commits": [{"body": {"t_start_ms": start}}]}, open(f"{d}/{sid}/manifest.json", "w"))
    json.dump({"device_model": model}, open(f"{d}/{sid}/capture.json", "w"))
    json.dump({"verdict": "error", "reasons": [], "started": 1798400001000}, open(f"{d}/{sid}/report.json", "w"))
got = {q["session"]: q["recorded"] for q in viewer.listing()}
check("a date far outside every calendar is replaced, and every recording is listed", len(got) == 3 and all(v < 4.1e12 for v in got.values()), sorted(got.values()))

w = f"{d}/{sids[0]}/work"
os.makedirs(w + "/grain")
open(w + "/grain/3.jpg", "wb").write(b"x")
open(w + "/grain.json", "w").write("{}")
v = str(os.stat(w + "/grain.json").st_mtime_ns)


def served(v):
    try:
        viewer.api_file(sids[0], "grain-3.jpg", None, v)
        return True
    except HTTPException:
        return False


import cv2

fine = np.repeat(np.random.default_rng(0).integers(0, 255, (64, 96, 1), np.uint8), 3, 2)
cv2.imwrite(w + "/grain/4.jpg", fine, [cv2.IMWRITE_JPEG_QUALITY, 100])
thin = cv2.imdecode(np.frombuffer(viewer.api_file(sids[0], "grain-4-thin.jpg", None, v).body, np.uint8), 1)
check("a thinned one keeps its grain", thin.shape == (32, 48, 3) and thin.std() > 0.8 * fine.std(), thin.std().round(1))
check("a picture is served to the page that knows its examination, and to no other", served(v) and not served(str(int(v) - 1)))
os.remove(w + "/grain.json")
check("and to none while it is made anew", not served(v))
import io
import types

import projected

left_, right_ = [k * 1000 / 60 for k in range(360)], [k * 1000 / 60 for k in range(360) if not 4000 < k * 1000 / 60 < 4799]
late_ = [t for t in left_ if 200 <= t <= 4000]
fake_ = types.SimpleNamespace(part_files=lambda d, m, k: [({"t_start_ms": t}, "") for t in (left_ if k == 1 else right_)],
                              iter_frames=lambda d, m, o, kind, init_kind, name: ((t, np.zeros((32, 32, 3), np.uint8)) for t in (left_ if kind == 1 else right_)))
encoder_ = lambda *a: types.SimpleNamespace(stdin=io.BytesIO(), wait=lambda: 0)
own_ = np.array(projected.films("", {}, fake_, encoder_, tempfile.mkdtemp())[2]["own"])
gone_ = [left_[k] for k in np.flatnonzero(own_ < 0)]
check("a rig's camera that stopped is gone at once, and back with its next picture", 4010 < gone_[0] < 4060 and 4760 < gone_[-1] < 4800 and len(gone_) == round((gone_[-1] - gone_[0]) * 0.06) + 1, (round(gone_[0]), round(gone_[-1])))
right_[:] = late_
own_ = np.array(projected.films("", {}, fake_, encoder_, tempfile.mkdtemp())[2]["own"])
there_ = [left_[k] for k in np.flatnonzero(own_ >= 0)]
check("nor does it lend a picture before its first or after its last", 170 <= there_[0] <= 201 and 3999 <= there_[-1] < 4040, (round(there_[0]), round(there_[-1])))
one_, two_ = "c" * 64, "b" * 64
full_ = {"graph": {"nodes": [{"id": one_, "kind": "commit", "t": 5, "label": "0", "sig": "s" * 128}, {"id": two_, "kind": "beacon", "label": "drand", "value": "v"}, {"id": "slot-3", "kind": "slot", "index": 3},
                                {"id": "r", "kind": "receipt", "entry": one_, "by": "a" * 64, "t": 9, "sig": "s"}, {"id": "t", "kind": "tick", "sig": "s"}],
                      "edges": [{"from": two_, "to": "slot-3", "rel": "beacon"}, {"from": "t", "to": "slot-3", "rel": "tick"}]},
         "report": {"verdict": "live", "structural": {"ok": True, "segments": [1], "slots": [{"t_ms": 1, "epoch": 0, "torch_level": 0.1, "seed": "x"}]}}, "bounds": [{"commit": 0, "id": one_}], "slots": [{"index": 3, "t": 1, "seed": "x", "qr": "Q"}]}
thin_, bare_ = viewer.slim(full_), viewer.slim(full_ | {"bounds": None})
check("the page is sent what it reads, and its names still meet", thin_["graph"]["nodes"][0]["id"] == thin_["bounds"][0]["id"] and thin_["graph"]["edges"] == [{"from": two_[:16], "to": "slot-3", "rel": "beacon"}] and "sig" not in json.dumps(thin_)
      and thin_["report"]["structural"]["slots"][0]["torch_level"] == 0.1 and not any(n["kind"] == "receipt" for n in thin_["graph"]["nodes"]) and full_["report"]["structural"]["segments"] == [1])
check("where the examiner told no bounds the receipts come along", next(n for n in bare_["graph"]["nodes"] if n["kind"] == "receipt")["entry"] == bare_["graph"]["nodes"][0]["id"])
print("VIEWER OK" if all(results) else "VIEWER FAILED")
sys.exit(not all(results))
