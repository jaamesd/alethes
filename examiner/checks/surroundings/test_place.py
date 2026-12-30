"""The place check on true and false claims, and every US weather station as a truthful phone."""
import csv, gzip, os, numpy as np
from checks.surroundings.place import *
fails = 0
def expect(what, ok, more=""):
    global fails; fails += not ok; print("ok  " if ok else "FAIL", what, more)
L = gzip.open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests", "data", "metars.csv.gz"), "rt").read().splitlines(); i = next(k for k, x in enumerate(L) if x.startswith("raw_text")); S = []
for r in csv.DictReader(L[i:]):
    try: S.append((float(r["latitude"]), float(r["longitude"]), float(r["altim_in_hg"]) * 33.8639, float(r["elevation_m"]), r["station_id"]))
    except (TypeError, ValueError): pass
N = {s[4]: s for s in S}; st = [s[:3] for s in S if 950 < s[2] < 1070]
def fix(at, h=10, **k): return dict(at=at, error_m=20, height_m=h, height_error_m=10, times_ms=[1000, 9000], track=[at] * 4) | k
by = lambda R: {r["name"]: r["result"] for r in R}
# a phone at Salt Lake City's airport, all of it true: Denver's own report is left out of the stations it is checked by
D = N["KSLC"]; den, rest = D[:2], [s for s in st if km(s[:2], D[:2]) > 1]
hp = reads(D[2], D[3]); N1 = [dict(name="A", at=(40.7, -111.9), round_trip_ms=4)]
R = place(fix(den, D[3]), 0, 10000, N1, hp, rest, {"West": .002, "East": .4}, 1.0); expect("a true place is supported on every count", set(by(R).values()) == {"supports"}, str(by(R)))
B = N["KBOS"]; R = place(fix(B[:2], B[3]), 0, 10000, N1, hp, st, {"West": .0005, "East": .4}, 1.0); b = by(R)
expect("the same phone claiming Boston is caught by network, pressure and hum", (b["network"], b["air pressure"], b["mains hum"]) == ("contradicts",) * 3, str(b))
R = place(fix(den, D[3], times_ms=[90000]), 0, 10000); expect("fixes from another time are caught", by(R)["satellite time"] == "contradicts")
R = place(fix(den, D[3], times_ms=[-20000, 30000]), 0, 10000); expect("nor do one fix before and one after make one during", by(R)["satellite time"] == "contradicts")
R = place(fix(den, D[3], times_ms=[-20000, 5000]), 0, 10000); expect("one inside is enough", by(R)["satellite time"] == "supports")
R = place(fix(den, D[3], track=[den, (den[0] + .01, den[1]), (den[0] + .02, den[1])]), 0, 10000, walked_m=1.0); expect("a place that drives off while the phone stands is caught", by(R)["movement"] == "contradicts")
R = place(fix(den, D[3], simulated=True), 0, 10000); expect("a place iOS calls made up is caught", by(R)["source"] == "contradicts")
R = place(fix(den, None), 0, 10000); expect("with nothing to go by it says so", {v for k, v in by(R).items() if k != "satellite time"} == {"not enough"})
R = place(fix(B[:2], B[3]), 0, 10000, hum_odds={"West": .008, "East": .03}); expect("a lucky fit on another grid accuses nobody", by(R)["mains hum"] == "not enough")
D2 = N["KDEN"]; R = place(fix(D2[:2], D2[3]), 0, 10000, hum_odds={"West": .002}); expect("near the edge of a grid the hum decides nothing", by(R)["mains hum"] == "not enough")
R = place(None, 0, 1); expect("and without a place", by(R) == {"place": "not enough"})
U = [s for s in S if 24 < s[0] < 50 and -125 < s[1] < -66 and 950 < s[2] < 1070 and s[3] > -100]; A = np.array([u[:3] for u in U]); res = []
for u in U:
    k = [j for j in np.argsort(((A[:, :2] - u[:2]) ** 2).sum(1))[:12] if km(A[j, :2], u[:2]) > 1]; res.append(pressure(fix(u[:2], u[3]), reads(u[2], u[3]), A[k])["result"])
f = res.count("contradicts") / len(res); expect("true places are seldom accused by the air pressure", f < .01, f"{f:.4f} of {len(res)} stations")
print("PLACE", "OK" if not fails else f"{fails} FAILED")
