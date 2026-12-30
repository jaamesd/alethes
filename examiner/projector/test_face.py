"""What is said of a face from its dots and its colours, on made-up numbers: test_face.py"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import examine

bad = 0


def said(dots, tint, swing=0.1, under=0.0):
    side = dict(n=600, right=590, body_n=300, body_right=290, swing=0.1, body_swing=swing)
    rows = [dict(slot=k, sure=0.3, body=0.1, gap=0.0, apart_mm=5.0, apart_part=0.004, apart_px=0.6, relief=0.03, reached=1.0, face=True, face_lit=dots, under=[under], left=side, right=side) for k in range(40)]
    e = dict(status="ok", slots=rows, scene=None, settled=dict(before=0.05, after=0.04, spots=4000, slots=[[k, 0.04] for k in range(8)]), face_tint=tint, unit_m=1.0, own_rig=True, moved={})
    return {s["name"]: (s["result"], s["detail"]) for s in examine.judge(e)}["takes_the_light"]


for name, want, got in (
    ("dots all over a face", "supports", said(1.0, dict(left=0.9, right=0.9))),
    ("a face out of focus that takes the colours", "not_enough_evidence", said(0.0, dict(left=0.97, right=0.9), None)),
    ("a face that takes neither", "contradicts", said(0.0, dict(left=0.0, right=0.1), None)),
    ("one that takes the colours in one camera only", "contradicts", said(0.1, dict(left=0.9, right=0.05), 0.0)),
    ("one that takes the colours but not the dots seen right below it", "contradicts", said(0.7, dict(left=1.0, right=1.0), 0.002, 0.9)),
    ("no dots, and too short for the colours", "not_enough_evidence", said(0.0, dict(left=None, right=None), None)),
):
    ok = got[0] == want and ("pasted" in got[1]) == (want == "contradicts")
    bad += not ok
    print("ok  " if ok else "BAD ", name, "" if ok else got)
few = dict(slot=0, sure=0.3, body=0.1, gap=0.0, apart_mm=5.0, apart_part=0.004, apart_px=0.6, reached=1.0, face=True, face_lit=0.1, off=dict(bent=12.0, plane=6.0), **{c: dict(n=600, right=590, swing=0.1, body_swing=0.1) for c in ("left", "right")})
e = dict(status="ok", slots=[few] * 40, scene=None, settled=dict(before=0.05, after=0.04, spots=4000, slots=[[k, 0.04] for k in range(8)]), face_tint=dict(left=0.9, right=0.9), unit_m=1.0, own_rig=True, moved={})
ok = {s["name"]: s["result"] for s in examine.judge(e)}["solid_face"] == "not_enough_evidence"
bad += not ok
print("ok  " if ok else "BAD ", "a few dots on a face say nothing of its shape")
seen = dict(lit=dict(left=0.5, right=0.5), lost=dict(left=0, right=0, both=0), sheet=None)
light = lambda **more: {s["name"]: s["result"] for s in examine.judge(e | dict(scene=seen | more))}["follows_light"]
ok = light() == "not_enough_evidence" and light(holes=dict(left=0.0, right=0.0)) == "supports" and light(holes=dict(left=90.0, right=0.0)) == "not_enough_evidence"
bad += not ok
print("ok  " if ok else "BAD ", "nobody looked for pasted pieces, none was found, one was")
print("FACE OK" if not bad else f"{bad} WRONG")
sys.exit(bad > 0)
