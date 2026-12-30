"""The 3D shape of a face rules out a photo, not a screen: what that may and may not do to the verdict."""
import server
from checks.head import about as head_
from checks.light import about as face_light
from shared.score import score

S = lambda name, result="supports", **kw: {"name": name, "result": result, "strength": None, "detail": name, **kw}
judge = lambda *signals: server.judge(True, [], {"status": "ok", "signals": list(signals)})[0]
cams = lambda status, deg=70: {"status": status, "cameras": {"front": {"status": status, "views": 40, "degrees": deg}}}
ok = {"status": "ok", "solid": {"status": "solid"}}
unsure = {"status": "ok", "solid": {"status": "cannot_tell"}}
odd = {"status": "ok", "solid": {"status": "inconsistent"}}
light = S("light_on_face", on="face")
F = head_.told
checks = {
    "shape alone does not make it live": judge(light, F(unsure, cams("head"))) == "not_enough_evidence",
    "shape and checks/solid/solid.py do": judge(light, F(ok, cams("head"))) == "live",
    "shape and the phone's own reflection do": judge(light, F(unsure, cams("head")), S("own_reflection")) == "live",
    "a flat face is suspect": judge(light, F(unsure, cams("flat"))) == "suspect",
    "a flat face outweighs checks/solid/solid.py": judge(light, F(ok, cams("flat"))) == "suspect",
    "a head's shape does not excuse a contradiction": judge(light, F(odd, cams("head"))) == "suspect",
    "checks/solid/solid.py still counts without a shape": judge(light, F(ok, cams("cannot_tell"))) == "live",
    "neither says anything": F(unsure, cams("cannot_tell"))["result"] == "not_enough_evidence",
    "the right code beside a face in the wrong light is not live": judge(S("qr"), S("light_on_face", "contradicts", on="face"), S("own_reflection")) == "not_enough_evidence",
    "the right code beside an unclear light is not": judge(S("qr"), S("light_on_face", "not_enough_evidence", on="face"), S("own_reflection")) == "not_enough_evidence",
    "nor beside light on the middle of the picture, with no face in it": judge(S("qr"), S("light_on_face", on="scene"), S("own_reflection"), F({"status": "not_seen"}, {"status": "cannot_tell", "cameras": {}})) == "not_enough_evidence",
    "nor when the face was never looked at": judge(S("qr"), S("light_on_face", on="scene"), S("own_reflection")) == "not_enough_evidence",
    "nor when nothing says what the light fell on": judge(S("qr"), S("light_on_face"), S("own_reflection")) == "not_enough_evidence",
    "light measured on a face is live": judge(S("qr"), light, S("own_reflection")) == "live",
    "an interrupted examination has no score": score({"structural": {"ok": True}, "verdict": "error", "content": {"signals": [S("qr")]}})["percent"] is None,
    "a picture of a face beside the real phone is not": judge(S("qr"), S("light_on_face", "not_enough_evidence"), S("own_reflection"), S("solid_face", "not_enough_evidence")) == "not_enough_evidence",
    "one odd colour among many right ones does not untie the face": judge(S("qr"), S("light_on_face", "not_enough_evidence", on="face", strength={"bits": 69.2}), S("own_reflection"), F(unsure, cams("head"))) == "live",
    "a few bits do not tie it": judge(S("qr"), S("light_on_face", "not_enough_evidence", on="face", strength={"bits": 8.0}), S("own_reflection"), F(unsure, cams("head"))) == "not_enough_evidence",
    "the LED's light on the face ties it as the screen's does": judge(S("qr"), S("light_on_face", "not_enough_evidence", on="face"), S("led", strength={"bits": 18.5}), S("own_reflection")) == "live",
    "the LED's light on the picture as a whole does not": judge(S("qr"), S("led", strength={"p_value": 0.001}), S("own_reflection")) == "not_enough_evidence",
    "nor does a face too little lit by it": judge(S("qr"), S("led", "not_enough_evidence", strength={"bits": 5.0}), S("own_reflection")) == "not_enough_evidence",
    "nor does it excuse the wrong light from the screen": judge(S("qr"), S("light_on_face", "contradicts", on="face"), S("led", strength={"bits": 60.0}), S("own_reflection")) == "not_enough_evidence",
    "nor a flat face": judge(S("qr"), S("led", strength={"bits": 60.0}), S("own_reflection"), F(unsure, cams("flat"))) == "suspect",
    "a film of a turning head beside the real phone is not": judge(S("qr"), S("own_reflection"), F(unsure, cams("head"))) == "not_enough_evidence",
    "a recording the notaries did not cover is not fully validated": (lambda s: (s["confirmed"], s["percent"]) == (1, 50))(score({"structural": {"ok": True}, "time_confirmed": False, "verdict": "not_enough_evidence", "reasons": ["x"], "content": {"signals": [S("qr")]}})),
    "nothing that is not live is 100 %": score({"structural": {"ok": True}, "verdict": "not_enough_evidence", "content": {"signals": [S("qr")]}})["percent"] == 99,
    "a live one with every check is": score({"structural": {"ok": True}, "verdict": "live", "content": {"signals": [S("qr")]}})["percent"] == 100,
    "what checks/solid/solid.py found is said though the other check failed": "real head's depth" in F(ok, {"status": "error"})["detail"] and F(ok, {"status": "error"})["result"] == "supports",
    "a crash is not a verdict": F({"status": "error"}, {"status": "error"})["result"] == "not_enough_evidence",
    "not seen": "too briefly" in F({"status": "not_seen"}, {"status": "cannot_tell", "cameras": {}})["detail"],
}
led_ = lambda *signals: (lambda v: (v[0], any("printed photo" in n for n in v[2])))(server.judge(True, [], {"status": "ok", "signals": [S("qr"), S("led", strength={"bits": 18.5}), S("own_reflection"), *signals]}))
checks["where only the LED ties the face, it is said that a photo is not excluded"] = led_() == led_(F(unsure, cams("cannot_tell"))) == ("live", True)
checks["not so with a head's shape, or with the screen's light"] = led_(F(ok, cams("head"))) == led_(light) == ("live", False)
noise_ = lambda front, back: [S(n, r) for n, r in (("camera_noise", front), ("back_camera_noise", back)) if r]
real_ = (S("qr"), light, F(ok, cams("head")))
told = lambda *signals: server.judge(True, [], {"status": "ok", "signals": list(signals)})
checks["a face without its camera's noise is suspect, whatever else agrees"] = judge(*real_, *noise_("supports", "contradicts")) == judge(*real_, *noise_("contradicts", None)) == "suspect"
checks["one with too little of it is not called live, and it is said why"] = (lambda v: v[0] == "not_enough_evidence" and "put in while filming" in v[1][-1])(told(*real_, *noise_("supports", "not_enough_evidence")))
checks["where both cameras find it, it is live and nothing is left open"] = (lambda v: v[0] == "live" and not any("put in" in n for n in v[2]))(told(*real_, *noise_("supports", "supports")))
checks["where neither can tell, that is said beside it"] = (lambda v: v[0] == "live" and any("not excluded" in n for n in v[2]))(told(*real_))
light_ = lambda worst, n, bits=60: (lambda s: (face_light.told(s, {"status": "ok", "bits": bits, "worst": {"bits": worst}, "lit": True, "changes": n, "right": n}), s[0]["result"])[1])([S("light_on_face", "not_enough_evidence")])
close_ = [S("light_on_face", "not_enough_evidence")]
face_light.told(close_, {"status": "ok", "bits": 19.96, "worst": {"bits": -6.0}, "lit": True, "changes": 15, "right": 14})
dark_ = lambda lit: (lambda s: (face_light.told(s, {"status": "ok", "bits": -9.0, "worst": {"bits": -8.0}, "lit": lit, "changes": 15, "right": 1}), s[0]["result"])[1])([S("light_on_face", "not_enough_evidence")])
after_ = lambda lit: (lambda s: (face_light.told(s, {"status": "ok", "bits": 0.0, "worst": {"bits": 0.0}, "lit": lit, "changes": 46, "right": 5}), s[0]["result"])[1])([S("light_on_face", "contradicts")])
checks["light read off a face supports or says nothing, whatever the simpler test said"] = (after_(False), after_(True)) == ("not_enough_evidence",) * 2
checks["a television that outweighs the screen makes nobody a liar"] = (dark_(True), dark_(False)) == ("not_enough_evidence",) * 2
checks["19.96 bits are not 20, however they are printed"] = close_[0]["strength"]["bits"] < 20 and close_[0]["result"] == "not_enough_evidence"
checks["one low reading of forty is luck, of ten it is not"] = (light_(-4.5, 40), light_(-4.5, 10), light_(-7, 40)) == ("supports", "not_enough_evidence", "not_enough_evidence")
def told_(emitters):
    q = {"emitters": emitters, "slots": [{"index": 0, "torch_level": 0.5, "rgb": [1, 2, 3]}]}
    server.unlit(q)
    return "torch_level" in q["slots"][0]
checks["an LED the recorder did not use has no levels to look for"] = (told_(7), told_(3), told_(None)) == (True, False, True)
import numpy as np
t_ = np.arange(0, 12, 0.01); turn_ = np.sin(7 * t_ ** 1.2) + 0.5 * np.sin(23 * t_); imu_ = np.zeros((len(t_), 14)); imu_[:, 0] = 100 + t_; imu_[:, 2] = turn_
wall_ = np.arange(0, 12, 1 / 30); flow_ = [(1.8e9 + w, 0.01, float(np.interp(w, t_, turn_)), 0.02) for w in wall_]
motion_ = lambda rows: server.picture.motion_evidence(rows, imu_, {"pts_to_wall_ms": 1.8e12 - 100e3}, 1.8e12)
checks["tracking that begins 300 ms late is no delay: the motion still matches"] = motion_(flow_)["pass"] and motion_(flow_[9:])["pass"] and motion_(flow_[9:])["best"] > 0.95
late_ = imu_.copy(); late_[:, 1:4] = 0; late_[:14, 2] = 0.76
checks["a turn before the picture is followed is not held against it"] = server.picture.motion_evidence(flow_[9:], late_, {"pts_to_wall_ms": 1.8e12 - 100e3}, 1.8e12)["status"] == "insufficient"
box_ = server.picture.face_box; server.picture.face_box = lambda frame: np.array([-190.0, 100, 200, 200])
checks["a face leaving the picture has a colour all the same"] = bool(np.isfinite(server.picture.face_colour(np.full((1280, 720, 3), 90, np.uint8))[0]).all()); server.picture.face_box = box_
for name, passed in checks.items():
    print("ok  " if passed else "FAIL", name)
raise SystemExit(not all(checks.values()))
