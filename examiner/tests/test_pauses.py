"""A notary that goes quiet costs the time bounds of that moment, not the recording."""
import server

SLOTS = [{"index": i, "t_ms": 1000 + 16 * i, "tick_time_ms": 1000 + 16 * i} for i in range(626)]  # ten seconds
gap = lambda a, b, ms: {"from_slot": a, "to_slot": b, "ms": ms}
said = lambda *g: server.pauses({"slots": SLOTS, "gaps": list(g), "segments": [{"recv_time_ms": 11000}]})
checks = {
    "no gap, nothing said": said() is None,
    "one short pause is only told": said(gap(184, 232, 1300)) == (False, "A notary paused 2.9 seconds in. The frames made then are proven to within 1.3 seconds."),
    "two are, too": said(gap(184, 190, 300), gap(400, 440, 900))[0] is False and "and 1 more time." in said(gap(184, 190, 300), gap(400, 440, 900))[1],
    "a long one is too much": said(gap(100, 300, 2600))[0] is True,
    "so are many short ones": said(*[gap(i, i + 20, 500) for i in range(0, 600, 120)])[0] is True,
    "and one nobody can measure": said(gap(100, 110, None))[0] is True,
}
def clocked(stretched):
    """Ten seconds by the notaries, with a pause of 2.2, told by a recorder whose clock runs that much too fast"""
    slots = [{"index": i, "t_ms": 1000 + 16 * i * stretched, "tick_time_ms": 1000 + 16 * i} for i in range(626)]
    return server.pauses({"slots": slots, "gaps": [gap(100, 240, 2200)], "segments": [{"recv_time_ms": 11000}]})[0]


checks["a bound is never rounded down"] = said(gap(184, 232, 1049))[1].endswith("within 1.1 seconds.")
checks["what a pause costs does not depend on the recorder's clock"] = clocked(1.0) is clocked(1.2) is clocked(3.0) is True
two = {"slots": SLOTS, "segments": [{"recv_time_ms": 11000}], "gaps": [gap(100, 240, 1900)]}
checks["a notary whose clock is ahead does not change what a pause costs"] = server.pauses(two | {"spans": {"a": [1000, 11000], "b": [1600, 11600]}})[0] is server.pauses(two | {"spans": {"a": [1000, 11000], "b": [1000, 11000]}})[0] is False
checks["signatures after the last picture do not make a pause look shorter"] = server.pauses({"slots": SLOTS, "gaps": [gap(100, 240, 2100)], "segments": [{"recv_time_ms": 11000, "parts": [{"rel": "video"}]}, {"recv_time_ms": 15000, "parts": [{"rel": "imu"}]}]})[0] is True
checks["a gap counts however few patterns there are, and where nothing says how long was filmed"] = server.pauses({"slots": SLOTS[:1], "gaps": [gap(0, 0, 2600)], "segments": []})[0] is True and server.pauses({"slots": SLOTS[:1], "gaps": [gap(0, 0, 300)], "segments": []})[0] is True
checks["no more time is said to be unsigned than was filmed"] = "for 10.0 of 10.0 seconds" in server.pauses(two | {"spans": {"a": [1000, 11000]}, "gaps": [gap(0, 60, 6000), gap(50, 120, 6000)]})[1]
for name, passed in checks.items():
    print("ok  " if passed else "FAIL", name)
raise SystemExit(not all(checks.values()))
