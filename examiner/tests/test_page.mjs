// The page's own reckoning of what is proven, on made-up recordings. node test_page.mjs
import { readFileSync } from "node:fs";
const src = readFileSync(new URL("../viewer/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i); if (i < 0 || j < 0) throw new Error(`not in the page any more: ${from}`); return src.slice(i, j); };
const page = new Function("data", `let frame = 0, noiseOn = false, editsOn = false, edits2On = false, pairsOn = false; const video = { paused: false }, end = () => 1e9;
${src.slice(src.search(/(const|function) before\b/), src.indexOf("function seek(t)"))}
${cut("const lag = ", "/* ---------- time, score")}
${cut("function chain(t)", "const source = ")}
${cut("const nice = ", "\n")}
${cut("function trailing()", "/* ---------- playback")}
${cut("function path(ts, vs, x, y)", "const RAISED")}
${cut("function parted(", "const nice = ")}
${cut("const pictures = ", "function faceGraphs")}
const now = () => at_; let at_ = 0, behind = 0; const frameBack = () => behind;
${cut("const median = ", "\n")}
${cut("/** The frame that look k", "/** The series with the face")}
${cut("/** The frames of the front or the rear", "/** Brings films")}
${cut("/** Which instant of matches.json", "/** The same points in both pictures")}
${cut("function cuts(back)", "function drawEdits()")}
${cut("function moved(", "function grainAt")}
let drawn = null, alone = null; const scene = { draw: (...a) => { drawn = a; }, without: (r) => { alone = r; } };
return { instant: (n, still) => { frame = behind = n; video.paused = !!still; return instant(); }, grounds, noise: (t, still) => { at_ = t; video.paused = !!still; return noiseAt(); }, stops: (which, n, back, way) => { noiseOn = which === "noise"; editsOn = edits2On = which === "edits"; pairsOn = which === "pairs"; return stop(n, back, way); }, path, parted, filmed, moved, drawAt: (k, u) => { frame = k; drawScene(u); return drawn; }, made, tightest, within, chain, nice, shownIn, lag, toPrint, windowLabel, headline, timeOf, at: (k) => { frame = k; } };`);
let bad = 0;
const check = (ok, what) => { bad += !ok; console.log(ok ? "ok  " : "FAIL", what); };
const A = "a".repeat(64), B = "b".repeat(64), t = [0, 33, 67, 100, 133, 167];
const make = (bounds, more = {}) => ({
  protocol: 2, frames: { t, fps: 30 }, bounds, report: { frame_bounds: { display_latency_ms: 30 } },
  slots: [0, 1, 2, 3].map((k) => ({ t: 50 * k, bounds: [{ notary: "aaaaaaaa", after: 50 * k - 20 }, { notary: "bbbbbbbb", after: 50 * k - 200 }] })),
  commits: t.map((x, k) => ({ index: k, end: x + 1 })),
  graph: { nodes: t.flatMap((x, k) => [{ id: `c${k}`, kind: "commit", label: `${k}`, t: x + 20 }, { kind: "receipt", entry: `c${k}`, by: A, t: x + 60 }, { kind: "receipt", entry: `c${k}`, by: B, t: x + 30 }]) }, ...more,
});
const win = (k, a, b) => ({ commit: k, by: [{ notary: "aaaaaaaa", after: a[0], before: a[1] }, { notary: "bbbbbbbb", after: b[0], before: b[1] }] });
let p = page(make(t.map((x, k) => win(k, [x - 90, x + 87], [x - 260, x + 40]))));
check(p.within(p.tightest(p.made(100))) === 177, "a window has both ends on one notary's clock: 177, not 130");
const c = p.chain(100);
check(Math.abs(c.hops.reduce((a, b) => a + b) - 177) < 1e-9, "the hops add up to it");
check(c.hops.every((v) => v >= 0), "and none is negative");
const some = t.map((x, k) => win(k, [x - 90, x + 87], [x - 260, x + 40])); some[3] = { commit: 3, by: [] };
p = page(make(some));
check(p.chain(100) === null && p.tightest(p.made(100)) === null, "a frame the examiner could not bound has no window, whatever its neighbours have");
p = page(make(t.map((x, k) => win(k, [x + 500, x + 87], [x - 260, x + 40]))));
check(p.within(p.tightest(p.made(33))) === 300, "a window that ends before it begins is none");
p = page(make(null, { report: { frame_bounds: { display_latency_ms: 0 } } }));
check(p.lag() === 0, "a measured delay of nothing stays nothing");
check(page(make(null)).nice(0).length === 1 && page(make(null)).nice(NaN).length === 1, "an axis with nothing on it");
check(page(make(null)).nice(20 * Math.log10(2)).filter(Number.isInteger).every((v) => v <= 7), "odds are marked at whole powers of ten");
const seen = [true, false, true, false, false, true], shows = (more) => { const q = page(make(t.map((x, k) => ({ ...win(k, [x - 90, x + 80], [x - 260, x + 40]), seen: seen[k], slot: seen[k] ? 1 : null })), more)); return t.map((x) => { const b = q.tightest(q.made(x)); return q.windowLabel(b, q.within(b)).startsWith("Proven"); }); };
const bounds_ = { display_latency_ms: 30 };
check(String(shows()) === String(seen), "each frame is called proven only if its own pattern was seen in it");
check(!shows({ report: { frame_bounds: bounds_, time_confirmed: false } }).some(Boolean) && !shows({ report: { frame_bounds: bounds_, verdict: "error" } }).some(Boolean) && !shows({ report: { frame_bounds: bounds_, structural: { checks: [{ name: "x", ok: false }] } } }).some(Boolean), "none is where a notary was silent, the chain failed or the examination did");
p = page(make(t.map((x, k) => ({ ...win(k, [x - 90, x + 87], [x - 260, x + 40]), slot: k === 5 ? 1 : null })), { slots: [0, 1, 2, 3].map((k) => ({ index: k, t: 50 * k, bounds: [] })) }));
check(p.shownIn(167).index === 1 && p.shownIn(100).index === 1 && p.shownIn(133).index === 2, "the pattern shown is the one read in the frame, else the one due then");
const wide = [170, 520, 530, 530, 580, 610, 200, 190, 180, 175, 170, 170], T = wide.map((_, k) => 33 * k);
p = page({ ...make(wide.map((w, k) => ({ commit: k, seen: true, by: [{ notary: "aaaaaaaa", after: T[k] - w + 40, before: T[k] + 40 }] }))), frames: { t: T, fps: 30 } });
let said = null, texts = 0; const too = T.filter((x, k) => { const was = said?.text; said = p.headline(x, x, said, 200); texts += was !== said.text; return +said.text.match(/\d+/)[0] < wide[k]; });
check(!too.length && texts < 7, "the number never says less than the frame on screen needs, and rests between");
check(p.headline(T[1], 1e6, said, 0).text.includes("520"), "standing still it is the frame's own");
const hour = make(t.map((x, k) => win(k, [x - 80 - 3.6e6, x + 90 - 3.6e6], [x - 260 - 3.6e6, x + 40 - 3.6e6]))); p = page(hour);
check(p.timeOf(100) === 100 + 90 - 3.6e6 && page(make(t.map((x, k) => win(k, [x - 80, x + 90], [x - 260, x + 40])))).timeOf(100) === 100, "a phone whose clock is an hour ahead does not date the frame: the notaries do");
const text = (ms) => p.windowLabel({ seen: true }, ms).match(/([\d.]+) seconds/)[1];
check(text(1049) === "1.1" && text(2249) === "2.3" && text(1100) === "1.1" && p.within({ before: 170.2, after: 0 }) === 171, "a bound is never rounded down");
const slots_ = [0, 0, 0, 1, 2, 3];
p = page(make(t.map((x, k) => ({ ...win(k, [x - 90, x + 87], [x - 260, x + 40]), seen: true, slot: slots_[k] })), { slots: [0, 1, 2, 3].map((k) => ({ index: k, t: 50 * k, rgb: [k, 0, 0], bounds: [] })) }));
check([[3, 110], [3, 136], [5, 180], [5, 166.9]].every(([k, u]) => { const [at, colours, , pattern] = p.drawAt(k, u); return Math.abs(pattern - slots_[k] * 0.05) < 1e-9 && Math.round(colours[0][0] * 255) === slots_[k] && Math.abs(at - u / 1000) < 1e-9; }), "the phone in 3D shows the pattern of the frame on screen, whatever the moment between two frames");
const hue = (k) => [[230, 40, 40], [40, 230, 40], [40, 40, 230], [220, 200, 40], [200, 60, 220], [60, 210, 210]][(k * k * 7 + k * 3 + (k >> 2)) % 6], long = Array.from({ length: 120 }, (_, k) => k * 17);
const late = (by, dim = 0.6) => page({ ...make(long.map((x, k) => ({ ...win(k, [x - 90, x + 87], [x - 260, x + 40]), seen: true, slot: k }))), slots: long.map((x, k) => ({ index: k, t: x, rgb: hue(k), rgb2: hue(k + 50), bounds: [] })), frames: { t: long, fps: 60, screen: long.map((_, k) => (k < by || k % 5 === 0 ? null : hue(k - by).map((v) => v * dim + 20))), screen2: long.map((_, k) => (k < by ? null : hue(k - by + 50).map((v) => v * dim + 20))) } });
check([0, 1, 4, 9].every((by) => { const [, c, , pattern] = late(by).drawAt(60, long[60]); return c[0].every((v, j) => Math.abs(v * 255 - hue(60 - by)[j]) < 1e-6) && c[1].every((v, j) => Math.abs(v * 255 - hue(110 - by)[j]) < 1e-6) && Math.abs(pattern - 1.02) < 1e-9; }), "colours filmed some patterns after their codes are drawn that much later, the codes are not");
let outside = 0; const wins = Array.from({ length: 900 }, (_, k) => [Math.round(k * 16.67) - 40 - (k * 7) % 30, Math.round(k * 16.67) + 30 + (k * 3) % 40]);
p = page({ ...make(wins.map(([a, b], k) => ({ commit: k, by: [{ notary: "aaaaaaaa", after: a, before: b }] }))), t0: 1798366166553, frames: { t: wins.map((_, k) => k * 16.67), fps: 60 } });
wins.forEach(([a, b], k) => { const x = p.toPrint(k * 16.67) - 1798366166553; outside += x < a || x > b || (x + 1798366166553) % 10 !== 0; });
check(!outside, "the time printed lies within the window it is said to be proven to, for each of 900 frames");
p = page(make(null, { slots: [{ t: 150, bounds: [] }] }));
check(p.shownIn(0) === undefined && p.shownIn(200).t === 150, "no pattern is told before the first was issued");
check(page(make(null, { slots: [] })).made(100).length === 0 && page(make(null, { commits: [], slots: [] })).made(100).length === 0, "a recording without patterns or pictures has no windows and breaks nothing");
p = page(make(t.map((x, k) => (k < 3 ? { commit: k, by: [{ notary: "bbbbbbbb", after: x - 90, before: x + 87 }] } : win(k, [x - 90, x + 87], [x - 260, x + 40]))), { slots: [{ t: 0, bounds: [{ notary: "bbbbbbbb" }] }] }));
check(p.made(0)[0].name === "Notary A" && p.made(133).map((b) => b.name).sort().join() === "Notary A,Notary B", "a notary that joins later gets a letter of its own, and the first keeps its");
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
p = page({ frames: { t: [0, 33, 67, 1100, 1133], fps: 30 }, film_fps: [30, 30], second: { at: [500, 533, 566] } });
check(same(p.filmed({ t: [0, 0.1] }), [0, 1100]) && same(p.filmed({ clock: "capture", t: [1.1] }), [1100]) && same(p.filmed({ t: [0.034, 0.1, 2] }, true), [533, 566, null]), "a reading is placed when its picture was taken, and nowhere once that camera had stopped");
check(p.path([0, 1, 2], [null, 5, null], (v) => v, (v) => v).endsWith("h.01") && !p.path([0, 1, 2], [1, 5, 3], (v) => v, (v) => v).includes("h"), "a reading that stands alone is drawn as a point");
check(p.parted([0, 500, 1000, 1500], [1, 1, 1, 1], 500, [0, 1, 4, 5]).vs.filter((v) => v === null).length === 2, "samples that are missing between two leave a gap, however close these are");
check(p.moved({ q: { outline: { 0: [1], 1: null }, head: { 0: [1], 1: null } }, a: 0, part: 0.9, i: 1 }).outline[1] === null, "a face that is lost has no outline");
p = page({ frames: { t: [0, 1533], fps: 30 }, report: { noise: { series: { clock: "capture", t: [0, 0.25, 0.5], states: ["..", "..", ".."] } } } });
check(p.noise(1533) === null && p.noise(700).i === 2 && p.noise(130).i === 1 && p.noise(0).i === 0, "past the last look at the noise there is nothing to show, and never a look that was not taken");
p = page(make(null, { slots: [{ t: 500, rgb: [255, 0, 0], bounds: [] }] }));
check(same(p.drawAt(0, 0)[1], [[0, 0, 0], [0, 0, 0]]), "before the first pattern the phone in 3D is dark");
p = page(make(null, { report: { frame_bounds: { display_latency_ms: 30 }, structural: { emitters: 2 } } }));
check(same(p.drawAt(5, 0)[1], [[0, 0, 0], [0, 0, 0]]), "and so it is where its colours were off");
// the overlays, with a page that only notes what it is asked for
const overlay = (data) => {
  const asked = [], shown = {}, canvas = { style: {}, getContext: () => ({ drawImage() {}, putImageData() {}, getImageData: () => ({ data: [] }) }) };
  const run = new Function("data", "asked", "Image", "canvas", `let frame = 0, now = () => 0, later = null, noiseOn = false, shownGrain = null, grains = new Map(); const API = "", video = { paused: false }, $ = (id) => (canvas[id] ??= { style: {}, getContext: canvas.getContext }), css = () => "#ff0000", drawNoise = () => {};
${src.slice(src.search(/(const|function) before\b/), src.indexOf("function seek(t)"))}
${cut("let editsOn = false", "function drawNoise() {").replace(/\/\*\*[^]*$/, (q) => (q.includes("function") ? q : ""))}
return { back: (k) => { frame = k; edits2On = true; drawEdit("tamper2", $("edit2"), $("k"), true); return $("edit2").hidden ? null : shownEdit.tamper2?.n; }, leave: letPicturesGo, grains: () => grains.size, on: () => edits2On, map: (k, back) => { frame = k; const m = noiseMap(back); return m && { ...m, is: grounds(m) }; } };`.replaceAll("frameBack()", "frame"));
  class Img { set src(v) { if (v) asked.push(+v.match(/-(\d+)\.png/)[1]); this.complete = true; this.naturalWidth = 1; this.naturalHeight = 1; } }
  return run(data, asked, Img, canvas);
};
const rear = [...Array.from({ length: 244 }, (_, k) => (k * 1000) / 60), ...Array.from({ length: 100 }, (_, k) => 4250 + (k * 1000) / 60)];
const seenAt = Array.from({ length: 23 }, (_, k) => k / 4);
const over = overlay({ session: "x", report: {}, frames: { t: rear, fps: 60 }, film_fps: [60, 60], second: { at: rear, own: rear.map((_, k) => k) }, tamper2: { t: seenAt, v: "1", model: "m" } });
const before_ = over.back(243), after_ = over.back(244);
check(before_ === 16 && after_ === 17, `after an interruption the detector shows a look from after it, never one from before (${before_} | ${after_})`);
const trust_ = { n: [0, 120, 240, 246, 300], across: 4, down: 2, found: ["f0", "f0", "f0", "70", "f0"], missing: ["", "", "", "08", ""] };
const maps_ = overlay({ session: "x", report: {}, frames: { t: rear, fps: 60 }, film_fps: [60, 60], second: { at: rear, own: rear.map((_, k) => (k < 300 ? k : -1)) }, trust: { front: trust_, back: trust_ } });
check(maps_.map(243).bits === "f0" && maps_.map(244).bits === "70" && maps_.map(244, true).bits === "70" && maps_.map(301, true) === null, "the map of the noise is the nearest one, never from before an interruption, and none where the rear camera had stopped");
check(same(maps_.map(246).is, ["unlit", "lit", "lit", "lit", "missing", "unlit", "unlit", "unlit"]), "at the picture's edge it is unclear as anywhere, not outside");
over.leave();
check(over.grains() === 0 && !over.on(), "a recording that was left keeps no picture waiting and no overlay on");
const broken = [...Array.from({ length: 253 }, (_, k) => (k * 1000) / 60), ...Array.from({ length: 60 }, (_, k) => 4316.7 + (k * 1000) / 60)];
p = page({ frames: { t: broken, fps: 60 }, report: { noise: { series: { clock: "capture", t: Array.from({ length: 21 }, (_, k) => k / 4), states: Array(21).fill("..") } } } });
const looks = [240, 252, 253, 256, 270].map((k) => p.noise(broken[k])?.i ?? null);
check(looks[1] === 17 && looks[2] === 18 && looks[3] === 18 && p.noise(broken[254]).part === 0, `the noise shown after an interruption was looked at after it (${looks})`);
const big = [...Array.from({ length: 126 }, (_, k) => (k * 1000) / 30), ...Array.from({ length: 60 }, (_, k) => 4366.7 + (k * 1000) / 30)];
const looked = Array.from({ length: 21 }, (_, k) => k / 4), seenAt_ = looked.map((v) => (v < 4.2 ? Math.round(v * 10) / 10 : Math.max(4.3667, v)));
p = page({ frames: { t: big, fps: 30 }, report: { noise: { series: { clock: "capture", t: looked, seen: seenAt_, states: Array(21).fill("..") } } } });
const at4k = [123, 124, 125, 126].map((k) => p.noise(big[k])?.i ?? null);
check(at4k.slice(0, 3).every((i) => i === 16) && at4k[3] >= 17, `where only every third picture is looked at, the one looked at says which stretch it tells of (${at4k})`);
p = page({ frames: { t: big, fps: 30 }, film_fps: [30, 30], tamper: { t: looked }, tamper2: { t: looked }, second: { at: big, own: big.map((_, k) => k - 1) }, report: { noise: { series: { clock: "capture", t: looked, seen: seenAt_, states: Array(21).fill("..") } } } });
check(p.stops("noise", 122) === 120 && p.noise(big[120], true)?.i === 16 && p.noise(big[122], true) === null, "standing still under the noise map, the film shows the picture it was measured in, and no other picture wears it");
check(p.stops("noise", 125) === 120 && p.stops("noise", 126) >= 126, "it never stops across an interruption");
check([120, 121, 124].map((n) => p.stops("noise", n, false, 1)).every((v) => v >= 126) && p.stops("noise", 120, false, -1) < 120 && p.stops("noise", 0, false, -1) === 0, "a step goes on to the next measured picture");
check(p.stops("edits", 121) === 120 && p.stops("edits", 122, true) === 121 && p.stops("none", 122) === 122, "so does the detector's, each camera by its own pictures; without a map nothing is moved");
p = page({ frames: { t: big, fps: 30 }, second: { at: big, own: big.map((_, k) => k - 1) }, pairs: { n: [0, 3, 6, 126], n2: [0, 2, 5, 125], points: [[], [], [], []] }, report: {} });
check(p.stops("pairs", 4) === 3 && p.stops("pairs", 4, true) === 3 && p.instant(4, true) === -1 && p.instant(3, true) === 1 && p.instant(4) === 1 && p.instant(5) === 2 && p.instant(60) === -1 && p.instant(125) === -1, "matches stand on the two pictures they were found in; while it plays they are shown for the pictures next to those, never over far ones");
const t60 = Array.from({ length: 720 }, (_, k) => (k * 1000) / 60);
p = page({ frames: { t: t60, fps: 60 }, film_fps: [60, 60], tamper2: { t: Array.from({ length: 20 }, (_, k) => k / 4) }, second: { at: t60.slice(0, 300), own: t60.map((_, k) => (k < 300 ? k : -1)) }, report: {} });
check(p.stops("edits", 600, true) === 600 && p.stops("edits", 601, true, -1) === 601 && p.stops("edits", 128, true) === 135, "a rear camera that had stopped is not brought back by its map");
const both = Array.from({ length: 480 }, (_, k) => k), front_ = both.filter((k) => k < 243 || k > 303), rear_ = both.map((k) => (k * 1000) / 60);
p = page({ frames: { t: front_.map((k) => (k * 1000) / 60), fps: 60 }, film_fps: [60, 60], tamper2: { t: Array.from({ length: 32 }, (_, k) => k / 4) }, second: { at: rear_, own: front_ }, report: {} });
const after = front_.indexOf(304), to = p.stops("edits", after, true);
check(front_[to] === 315 && front_[p.stops("edits", after - 1, true)] === 240, `nor does it show a rear picture from before an interruption of the front camera (${front_[to]})`);
const pair = new Function("data", "shown2", `let alone = null; const frame = 0, scene = { draw() {}, without(r) { alone = r; } }, shownIn = () => null, lag = () => 0;
${cut("const rearGone = ", "\n")}
${cut("const frameBack = ", "\n")}
${cut("function drawScene(t)", "/* ---------- playback")}
drawScene(0); return alone;`);
const two_ = (left, right, own = 0) => pair({ rig: {}, report: {}, slots: [], frames: { t: [left], fps: 60 }, second: { at: [right], own: [own] } }, null);
check(two_(4117, 4000) && two_(4133, 4250) && two_(4083, 4000) && !two_(4033, 4000) && two_(4000, 4000, -1), "two moments more than 50 ms apart make no scene, paused or playing");
const { nearest } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../viewer/rig.js", import.meta.url), "utf8")));
const T5 = [0, 0.08, 0.16], near5 = (t) => { const q = nearest(T5, t); return [q.f, q.g, +q.mixed.toFixed(2)].join(); };
check(near5(0.02) === "0,1,0.25" && near5(0.06) === "1,0,0.25" && near5(0.08) === "1,2,0" && near5(9) === "2,2,0" && near5(-1) === "0,1,0" && !nearest([4, 4.8], 4.2).old && nearest([4, 4.8], 4.4).old && !nearest([4, 4.8], 4.7).old, "a rig scene is drawn from the moment nearest in time, and not at all where none is near");
const hex = (rows) => rows.join("").padEnd(Math.ceil(rows.join("").length / 4) * 4, "0").match(/.{4}/g).map((v) => parseInt(v, 2).toString(16)).join("");
const map_ = { across: 6, down: 5, bits: hex(["011111", "010011", "011011", "011111", "011111"]) }, letters = (m) => page({}).grounds(m).map((v) => v[0]).join("");
check(letters(map_) === "olllll" + "oluull" + "ollull" + "olllll" + "olllll", "unlit places that reach the edge are outside the beam, those inside are not");
check(letters({ ...map_, missing: hex(["000000", "001000", "000000", "000000", "000000"]) }) === "olllll" + "olmull" + "ollull" + "olllll" + "olllll", "only what the examiner calls missing is red");
const redrawn = new Function(`const all = [], data = {}, video = { paused: true }, video2 = { requestVideoFrameCallback() {} }, rearOff = () => {}; let shown2 = null;
const drawEdits = () => all.push("edits"), drawProof = () => all.push("proof"), drawPairs = () => all.push("pairs");
${cut("function presented2(", "\n")}
presented2(0, { mediaTime: 1 }); return all;`)();
check(["edits", "proof", "pairs"].every((v) => redrawn.includes(v)), "in a pause the rear picture comes after the front one, and every map is drawn again then");
console.log("PAGE", bad ? `${bad} FAILED` : "OK"); process.exit(bad ? 1 : 0);
