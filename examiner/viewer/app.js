// See docs/DESIGN.md for what is shown and why.
import { openScene } from "scene";

const $ = (id) => document.getElementById(id);
// a page that names a folder beside it shows the one recording in there, without a server
const ONE = document.body.dataset.recording;
const NS = "http://www.w3.org/2000/svg", API = ONE ? "." : "/viewer/api/recordings";
const video = $("video"), video2 = $("video2");
let list = [], data = null, frame = 0, shown = null, paints = [], glides = [], redraw = null, refresh = null;

/* ---------- small things ---------- */

function make(node, props, kids) {
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat(Infinity).filter((k) => k != null && k !== false));
  return node;
}
const h = (tag, props = {}, ...kids) => make(document.createElement(tag), props, kids);
const s = (tag, props = {}, ...kids) => make(document.createElementNS(NS, tag), props, kids);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const rgb = (c) => `rgb(${c.map(Math.round).join(",")})`;
const pct = (v) => `${Math.round(v * 100)}%`;
const cap = (t) => t[0].toUpperCase() + t.slice(1);
const median = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
const clock = (ms, digits) => {
  if (!ms || !(Math.abs(ms) < 8.64e15)) return ["Unknown time", ""];
  const parts = new Intl.DateTimeFormat([], { hour: "numeric", minute: "2-digit", second: "2-digit", ...(digits ? { fractionalSecondDigits: digits } : {}) }).formatToParts(ms);
  const of = (type) => parts.find((p) => p.type === type)?.value ?? "", cut = parts.findIndex((p) => p.type === "fractionalSecond");
  return [`${of("hour")}:${of("minute")}:${of("second")}${cut > 0 ? parts[cut - 1].value + parts[cut].value : ""}`, of("dayPeriod")];
};
function tip(evt, rows) {
  const t = $("tip");
  t.hidden = !rows;
  if (!rows) return;
  t.replaceChildren(...rows.filter(Boolean).map((r, i) => h(i ? "div" : "b", {}, r)));
  const box = t.getBoundingClientRect();
  t.style.left = `${Math.min(innerWidth - box.width - 8, evt.clientX + 14)}px`;
  t.style.top = `${Math.min(innerHeight - box.height - 8, evt.clientY + 14)}px`;
}

/* ---------- the recording's clock ---------- */

const now = () => (data?.frames ? data.frames.t[Math.min(frame, data.frames.t.length - 1)] : 0);
const end = () => Math.max(1, (data.frames ? data.frames.t.at(-1) : data.commits.at(-1)?.end) || 0);
// the last item at or before t, in a list sorted by time
function before(items, t, of = (q) => q.t) {
  let lo = 0, hi = items.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (of(items[m]) <= t) lo = m; else hi = m - 1; }
  return lo;
}
const slotAt = (t) => { const q = data.slots[before(data.slots, t)]; return q && q.t <= t ? q : undefined; }; // none before the first
const frameAt = (t) => before(data.frames.t, t, (v) => v);
let wanted = null; // the frame asked for, until it is on screen: all that is said is of the one that is
function seek(t) {
  if (!data.frames) return;
  starved = false; // whoever looks for a place does not want it played on
  const n = frameAt(Math.max(0, Math.min(end(), t)));
  wanted = video.paused ? stop(n) : n;
  if (video.paused) video.loop = video2.loop = false; // or its last picture turns into its first
  video.currentTime = (wanted + 0.5) / data.frames.fps;
  if (data.second) video2.currentTime = ((video.paused ? stop(wanted, true) : wanted) + 0.5) / data.frames.fps;
  if (video.requestVideoFrameCallback) return headGlide?.(data.frames.t[wanted]); // the playhead stays under the finger, all else waits for the picture
  frame = wanted; paint(); rearOff();
}
/* A map tells of the one picture it was measured in. So a film that stands still under a map stands on such a picture. */
/** The frames of the front or the rear film that the map over it was measured in, by the page's numbers; null without a map */
function measured(back) {
  if (proofOn && data.trust) { const n = data.trust[back ? "back" : "front"]?.n; return n ? (back && data.second?.own ? n.map((v) => data.second.own.indexOf(v)).filter((v) => v >= 0) : n) : null; }
  if (pairsOn && data.pairs) return back ? data.pairs.n2.map((v) => (data.second?.own ? data.second.own.indexOf(v) : v)).filter((v) => v >= 0) : data.pairs.n;
  const told = back ? edits2On && data.tamper2 : noiseOn ? data.report.noise?.series : editsOn && data.tamper;
  if (!told?.t) return null;
  if (!back && noiseOn) return told.t.map((_, k) => (told.seen?.[k] === null || k >= told.states.length ? -1 : pictureOf(told, k))).filter((v) => v >= 0);
  const fps = data.film_fps?.[+back] ?? data.frames.fps, own = back && data.second?.own, at = told.t.map((v) => Math.round(v * fps));
  return own ? at.map((v) => own.indexOf(v)).filter((v) => v >= 0) : at;
}
/** Where a film stands still when frame n is asked for: at the nearest measured one of the same unbroken stretch, or at the next one that way */
function stop(n, back = false, way = 0) {
  const all = measured(back), own = (k) => (back ? data.second?.own?.[k] ?? k : k);
  if (!all?.length || own(n) < 0) return n; // a camera that had stopped has no picture there
  if (way) return (way > 0 ? all.find((v) => v > n) : all.findLast((v) => v < n)) ?? n;
  // the page's rear film is laid on the front's times, so a gap in the front one hides how far apart its pictures are
  const front = cuts(false), rear = back ? cuts(true) : [], crossed = (list, a, b) => list.some((c) => c > Math.min(a, b) && c <= Math.max(a, b));
  return all.filter((v) => !crossed(front, v, n) && !crossed(rear, own(v), own(n))).reduce((a, v) => (a == null || Math.abs(v - n) < Math.abs(a - n) ? v : a), null) ?? n;
}
/** Brings films that stand still to such pictures, and both cameras to the same moment */
function settle() {
  if (!data?.frames || !video.paused || video.seeking || wanted != null || starved) return;
  const n = stop(frame);
  if (n !== frame) return seek(data.frames.t[n]);
  const at = (stop(frame, true) + 0.5) / data.frames.fps;
  if (data.second && Math.abs(video2.currentTime - at) > 0.4 / data.frames.fps) video2.currentTime = at;
}
// When the frame at t was made: after the newest tick behind the pattern on screen, before the receipt of its hash. Per notary.
// The pattern a frame can show: what is on screen takes a moment to be in the camera's picture. The examiner measures it from the codes it read; 40 ms is usual.
const lag = () => Math.max(0, data.protocol === 2 ? data.report.frame_bounds?.display_latency_ms ?? 40 : 0), shownIn = (t) => {
  const k = data.bounds?.[frameAt(t)]?.slot; // the pattern the examiner read in this very frame, where it did
  data.numbered ??= new Map(data.slots.map((q) => [q.index, q]));
  return (k != null && data.numbered.get(k)) || slotAt(t - lag());
};
// Each window begins and ends on the same notary's clock; two clocks never make one window.
const NAMES = "ABCDEF";
function made(t) {
  // a notary keeps its letter, whenever it joined
  const names = data.names ??= [...new Set([...data.slots.flatMap((q) => q.bounds ?? []), ...(data.bounds ?? []).flatMap((q) => q.by)].map((b) => b.notary))];
  if (data.bounds) { const q = data.bounds[frameAt(t)]; return (q?.by ?? []).map((b) => ({ name: `Notary ${NAMES[names.indexOf(b.notary)] ?? "?"}`, after: b.after, before: b.before, hash: q.commit, id: q.id, seen: q.seen !== false })); }
  data.received ??= (() => {
    const index = new Map(data.graph.nodes.filter((n) => n.kind === "commit").map((n) => [n.id, +n.label])), got = {};
    for (const n of data.graph.nodes) if (n.kind === "receipt" && index.has(n.entry)) (got[n.by.slice(0, 8)] ??= new Map()).set(index.get(n.entry), n.t);
    return got;
  })();
  // times are rounded to a millisecond, so a frame may seem to fall just before the hash that covers it
  if (!data.commits.length) return [];
  const at = t + 1, c = data.commits[Math.min(data.commits.length - 1, before(data.commits, at, (q) => q.end) + (at >= data.commits[0].end ? 1 : 0))];
  return (shownIn(t)?.bounds ?? []).map((b) => ({ name: `Notary ${NAMES[names.indexOf(b.notary)] ?? "?"}`, after: b.after, before: data.received[b.notary]?.get(c.index), hash: c.index }));
}
/** The narrowest window any one notary vouches for. */
const tightest = (bounds) => bounds.filter((b) => b.before != null && b.before > b.after).reduce((a, b) => (!a || b.before - b.after < a.before - a.after ? b : a), null);
const within = (b) => (b ? Math.ceil(b.before - b.after - 1e-6) : null); // never rounded down: it is a bound
// a frame that does not show its pattern is dated by the schedule: likely, and not proven. Nor is any where the chain or a notary failed.
function windowLabel(b, w) {
  if (!w) return "No proven window for this frame";
  const r = data.report, sure = data.bounds && b.seen && r.time_confirmed !== false && r.verdict !== "error" && !(r.structural?.checks ?? []).some((c) => !c.ok);
  return `${sure ? "Proven to within" : "Within about"} ${w >= 1000 ? `${(Math.ceil(w / 100 - 1e-9) / 10).toFixed(1)} seconds` : `${w} milliseconds`}${data.second ? `, ${data.rig ? "left" : "front"} camera` : ""}`; // each camera's pictures are hashed by themselves
}

/** What is said of the frame at t. The number rests for a while, so that it can be read: it is then the widest that the coming frames need, and never less than the one on screen has. */
function headline(t, now, last, ahead) {
  const at = (u) => { const b = tightest(made(u)), w = within(b); return { w, sure: windowLabel(b, w).startsWith("Proven"), b }; }, here = at(t);
  if (last && ahead && now < last.until && here.w && last.w >= here.w && last.sure === here.sure) return last;
  let w = here.w;
  if (w && ahead) for (const u of data.frames.t) if (u > t && u <= t + ahead) { const q = at(u); if (q.sure === here.sure) w = Math.max(w, q.w); }
  return { w, sure: here.sure, until: now + 140, text: windowLabel(here.b, w) };
}
/** The time to show for the frame at t: the phone's own, unless the notaries' window says it cannot be. */
function timeOf(t) {
  const b = tightest(made(t));
  return b ? Math.min(b.before, Math.max(b.after, t)) : t;
}

/** The hundredth of a second to print for it, itself within that window: cut short it could lie before it. */
function toPrint(t) {
  const b = tightest(made(t)), at = data.t0 + timeOf(t), near = 10 * Math.round(at / 10);
  if (!b) return near;
  const [from, to] = [Math.ceil((data.t0 + b.after) / 10) * 10, Math.floor((data.t0 + b.before) / 10) * 10];
  return from > to ? at : Math.min(to, Math.max(from, near));
}

/* ---------- time, score, claims ---------- */

const CLAIMS = [["Time", ["whole"]], ["Agreement", ["qr", "codes_in_glasses", "screen_colour", "light_on_face", "led", "motion", "own_reflection", "issued_sound", "projected_pattern", "one_shape", "follows_light", "solid_scene"]], ["Place", ["place", "mains_hum"]], ["Face", ["camera_noise", "back_camera_noise", "takes_the_light", "solid_face", "living_skin", "asked_actions"]]];
// numbers that change thirty times a second cannot be read: together, about seven times a second
let rests = null; // what is said now, with the number that rests; the chain below it is of the same moment
const slow = [];
const slowly = (f) => slow.push(f);
let kept = 0; // of those, how many belong to the page and not to the open graphs

function drawTold() {
  const r = data.report, q = data.score, found = new Map((r.content?.signals ?? []).filter((x) => !(data.rig && x.counted === false && x.result === "not_enough_evidence")).map((x) => [x.name, x])); // an extra that could not be measured says nothing
  const day = (t) => new Date(data.t0 + timeOf(t)).toLocaleDateString([], { weekday: "long", month: "long", day: "numeric", year: "numeric" }) + (data.device ? `, ${data.device}` : "") + (data.source === "simulated" ? ", simulated" : "");
  $("score").className = q.against ? "against" : "";
  $("score").replaceChildren(q.against ? "Looks fake" : q.failed ? "The examination failed" : q.percent == null ? "Only the time was checked" : `${q.percent}% validated`, h("small", {}, q.against || q.failed ? "" : `${q.confirmed} of ${q.applicable} checks confirmed`), q.open || q.why ? h("p", {}, q.against ? q.why : q.open) : "", ...(data.rig ? (r.content?.signals ?? []).filter((x) => x.counted === false && x.result === "contradicts").map((x) => h("p", {}, x.detail)) : []));
  const failed = (r.structural?.checks ?? []).filter((c) => !c.ok), silent = failed.length === 1 && failed[0].name === "online.reached", broken = silent ? [] : failed, loose = r.time_confirmed === false && !silent && !broken.length, look = { supports: "", contradicts: "against", not_enough_evidence: "not" };
  const claims = CLAIMS.map(([title, names], k) => {
    const items = names.filter((n) => found.has(n)).map((n) => { const x = found.get(n), aside = x.counted === false; return h("li", { class: `${look[x.result]}${aside ? " aside" : ""}` }, h("span", {}, x.detail, aside ? h("small", {}, " Not counted.") : "")); });
    if (!k && !r.structural) items.push(h("li", { class: "not" }, "Not checked."));
    else if (!k) items.unshift(h("li", { class: broken.length ? "against" : silent || loose ? "not" : "" }, loose ? "The hashes and signatures check out, but notaries were silent for too long to prove every moment." : silent ? "The hashes and signatures check out. A notary did not answer, so its own record is not confirmed." : broken.length ? `The signed chain fails: ${broken.map((c) => c.name).join(", ")}.` : "Every hash, signature and receipt checks out."));
    if (!items.length && (title === "Place" || (title === "Face" && data.rig))) return ""; // most recordings tell none
    if (!items.length) items.push(h("li", { class: "not" }, "Not checked."));
    return h("section", {}, h("h3", {}, title), h("ul", {}, items));
  });
  $("claims").replaceChildren(...claims);
  paints.push((t) => {
    const [time, half] = clock(toPrint(t), 2), date = day(t);
    if ($("date").textContent !== date) $("date").textContent = date;
    $("clock").replaceChildren(time, h("small", {}, half));
  });
  paints.push(() => { $("within").textContent = rests.text; });
}

/* ---------- what the uncertainty is made of ---------- */

// The chain that bounds the frame at t most narrowly: randomness, pattern, frame, hash, signature, both ends by one notary. The hops add up to the uncertainty.
// bottom to top in the stacked plot: the hop that varies most on top, so it does not lift the others
const STACK = [1, 2, 3, 0];
const HOPS = [["display", "--hop1"], ["camera", "--hop2"], ["hashing", "--hop3"], ["signing", "--hop4"]];
function chain(t) {
  data.sent ??= new Map(data.graph.nodes.filter((n) => n.kind === "commit").flatMap((n) => [[n.id, n.t], [+n.label, n.t]]));
  const one = tightest(made(t));
  const q = shownIn(t);
  if (!one || !q) return null;
  const at = [one.after, q.t, t, data.sent.get(one.id ?? one.hash) ?? one.before, one.before];
  // the ends are one notary's; what lies between is told by the phone's clock, and is left out where the two clocks contradict each other
  const sound = at.every((v, i) => !i || v >= at[i - 1] - 15);
  for (let i = 1; i < 5; i++) at[i] = Math.min(one.before, Math.max(at[i - 1], at[i]));
  return { sound, at, hops: at.slice(1).map((v, i) => v - at[i]), from: one.name, by: one.name, pattern: q, hash: one.hash };
}
const source = (label) => ({ digicert: "DigiCert", globalsign: "GlobalSign", freetsa: "FreeTSA", opentimestamps: "OpenTimestamps", roughtime: "Roughtime" }[["digicert", "globalsign", "freetsa", "opentimestamps", "roughtime"].find((k) => label.includes(k))] ?? cap(label.replace(/ [\d.]+$/, "")));
// public randomness each pattern took in
function sources() {
  const by = new Map(data.graph.nodes.map((n) => [n.id, n])), got = new Map();
  for (const e of data.graph.edges) if (e.rel === "beacon" && by.get(e.to)?.kind === "slot") { const i = by.get(e.to).index; got.set(i, (got.get(i) ?? new Set()).add(source(by.get(e.from).label))); }
  return got;
}
function drawChain(host) {
  const taken = sources(), stop = (name) => h("div", { class: "stop" }, h("i"), h("b", {}, name), h("small"));
  const stops = [stop("Randomness"), stop("Pattern"), stop("Frame"), stop("Hash"), stop("Signature")], hops = HOPS.map(([name, c]) => h("div", { class: "hop", style: `--c:var(${c})` }, h("b"), h("i"), h("small", {}, name)));
  const total = h("span");
  host.append(h("div", { class: "row" }, h("span", {}, "This frame"), h("div", { class: "chain" }, stops.flatMap((a, i) => [a, hops[i]])), total));
  slowly((t) => {
    const c = chain(t);
    if (!c) { stops.forEach((n) => { n.lastChild.textContent = ""; }); stops[1].firstChild.style.background = ""; hops.forEach((n) => { n.firstChild.textContent = ""; n.classList.remove("worst"); }); total.replaceChildren("no proven window"); return; }
    const q = c.pattern, worst = Math.max(...c.hops), small = [c.from, [...(taken.get(q.index) ?? [])].slice(0, 2).join(", "), `${frame + 1}`, `${c.hash + 1}`, c.by];
    stops.forEach((n, i) => { n.lastChild.textContent = small[i]; });
    stops[1].firstChild.style.background = q.rgb && (data.report.structural?.emitters ?? 7) & 1 ? `linear-gradient(${rgb(q.rgb)} 50%, ${rgb(q.rgb2 ?? q.rgb)} 50%)` : "";
    hops.forEach((n, i) => { n.firstChild.textContent = c.sound ? `~${Math.round(c.hops[i])} ms` : ""; n.classList.toggle("worst", c.sound && c.hops[i] === worst); });
    total.replaceChildren(h("b", {}, `${Math.round(c.at[4] - c.at[0])} ms`), " total");
  });
}

/* ---------- evidence over the whole recording ---------- */

function row(host, name, height, draw, tail) {
  const svg = s("svg", { height, role: "img", "aria-label": name }), out = h("span", {}, tail ?? "");
  host.append(h("div", { class: "row" }, h("span", {}, name), h("div", {}, svg), out));
  const w = Math.max(60, svg.parentElement.clientWidth);
  svg.setAttribute("viewBox", `0 0 ${w} ${height}`);
  draw(svg, (t) => (Math.max(0, Math.min(end(), t)) / end()) * w, w, height);
  return out;
}
// a gap in the values is a gap in the line
function path(ts, vs, x, y) {
  let d = "", pen = false;
  vs.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? "L" : "M"}${x(ts[i]).toFixed(1)} ${y(v).toFixed(1)}${!pen && vs[i + 1] == null ? "h.01" : ""}`; pen = true; }); // one alone is a point
  return d;
}
const RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹", power = (n) => `10${[...String(n)].map((c) => RAISED[c]).join("")}`;
let readers = []; // what each graph says at a moment, for the one tooltip
/** Where nothing was measured for much longer than usual there is a gap, and not a line across it */
function parted(ts, vs, every, place) {
  const steps = ts.slice(1).map((t, i) => t - ts[i]).sort((a, b) => a - b), usual = every ?? steps[(steps.length - 1) >> 1] ?? 0, T = [], V = [];
  ts.forEach((t, i) => {
    if (i && (t - ts[i - 1] > 2.5 * usual || (place && place[i] - place[i - 1] > 1.5))) { T.push(ts[i - 1] + usual / 2); V.push(null); }
    T.push(t); V.push(vs[i]);
  });
  if (ts.length) { T.push(ts.at(-1) + Math.max(usual / 2, 50)); V.push(null); }
  return { ts: T, vs: V };
}
const nice = (most, n = 3) => { if (!(most > 0)) return [0]; const raw = most / n, ten = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((k) => k * ten).find((k) => k >= raw); return [...Array(Math.floor(most / step + 1e-6) + 1).keys()].map((k) => k * step); };
/** A graph over the whole recording: named lines on one axis that says what it counts. */
function chart(host, name, { lines, low = 0, high, ticks, unit = "", mark, tall = 120, says, draw, step = false }) {
  lines = lines.map((q) => (q.ts.some((t) => t == null) ? { ...q, ...Object.fromEntries(["ts", "vs", "place"].filter((k) => q[k]).map((k) => [k, q[k].filter((_, i) => q.ts[i] != null)])) } : q));
  lines = lines.map((q) => (q.step ? q : { ...q, ...parted(q.ts, q.vs, q.every, q.place) }));
  const all = lines.flatMap((q) => q.vs.filter((v) => v != null)), top = Math.max(low + 1e-6, high ?? Math.max(1e-6, ...all) * 1.08), show = ticks ?? nice(top).map((v) => [v, `${+v.toFixed(2)}${unit}`]);
  const out = row(host, name, tall, (svg, x, w, H) => {
    const y = (v) => H - 1 - ((Math.max(low, Math.min(top, v)) - low) / (top - low)) * (H - 10);
    for (const [v] of show) svg.append(s("line", { x1: 0, x2: w, y1: y(v), y2: y(v), stroke: "var(--line)" }));
    draw?.(svg, x, y, w, H);
    if (mark) svg.append(s("line", { x1: 0, x2: w, y1: y(mark[0]), y2: y(mark[0]), stroke: "var(--ink-2)", "stroke-dasharray": "4 4" }), s("text", { x: w - 4, y: y(mark[0]) - 4, "text-anchor": "end", class: "on" }, mark[1]));
    for (const q of lines) if (!q.hidden) svg.append(stroke(q.step ? stairs(q.ts, q.vs, x, y) : path(q.ts, q.vs, x, y), q.colour, q.width ?? 2, { opacity: q.opacity ?? 1 }));
    for (const [v, word] of show) svg.append(s("text", { x: 2, y: y(v) - 3, class: "on" }, word));
  }, says);
  const box = out.parentElement, first = box.firstChild;
  box.classList.add("chart");
  first.replaceChildren(h("b", {}, name), ...(lines.filter((q) => q.name).length > 1 || draw ? lines.filter((q) => q.name) : []).map((q) => h("span", { class: "key" }, h("i", { style: `background:${q.colour}` }), q.name)));
  readers.push((t) => lines.filter((q) => q.name && !q.mute).map((q) => { const v = q.ts.length ? q.vs[Math.min(q.vs.length - 1, before(q.ts, t, (k) => k))] : null; return v == null || t < q.ts[0] ? null : [q.say ?? q.name, q.word ? q.word(v) : `${+v.toFixed(1)}${unit}`]; }).filter(Boolean));
  return box;
}
function stairs(ts, vs, x, y) {
  let d = "", pen = false;
  vs.forEach((v, i) => {
    if (pen) d += `H${x(ts[i]).toFixed(1)}`;
    if (v != null) d += `${pen ? "V" : `M${x(ts[i]).toFixed(1)} `}${y(v).toFixed(1)}`;
    pen = v != null;
  });
  return pen ? `${d}H${x(end()).toFixed(1)}` : d;
}
const stroke = (d, colour, width, more = {}) => s("path", { d, fill: "none", stroke: colour, "stroke-width": width, "stroke-linejoin": "round", "stroke-linecap": "round", ...more });
/** Colours as they were measured, picture by picture; where no picture was taken there is none. Two rows for a screen in two halves. */
function strip(host, name, ...halves_) {
  const ts = data.frames.t, usual = median(ts.slice(1).map((t, i) => t - ts[i]).concat(33)), tall = halves_.length > 1 ? 7 : 12;
  row(host, name, tall * halves_.length, (svg, x) => halves_.forEach((colours, k) => {
    for (let i = 0; i < colours.length;) {
      let j = i + 1;
      while (j < colours.length && String(colours[j]) === String(colours[i]) && ts[j] - ts[j - 1] < 2.5 * usual) j++;
      if (colours[i]) svg.append(s("rect", { x: x(ts[i]), y: k * tall, width: x(Math.min(ts[j] ?? end(), ts[j - 1] + 2.5 * usual)) - x(ts[i]) + 0.6, height: tall, fill: rgb(colours[i]) }));
      i = j;
    }
  }));
}
// the screen's faint tint on a face, with the face's own colour taken out and the rest made visible
// the colours the screen was told to show, over the ones read off the face: as strong as the reading is sure
function halves(host, light, ts) {
  const two = data.slots?.some((q) => q.rgb2) || light.reads.some((q) => q.half), tall = two ? 7 : 12, colour = (k) => rgb(light.palette[k]);
  // a reading holds until that half is drawn anew, be it the same colour
  const drawn = [0, 1].map((k) => data.report.structural.slots.map((q, i) => ({ t: q.t_ms - data.t0, n: (k ? q.epoch2 : q.epoch) ?? i })).filter((q, i, all) => !i || q.n !== all[i - 1].n));
  const turn = (half, t) => drawn[half ? 1 : 0].find((q) => q.t > t + 1)?.t ?? end();
  const spans = (half) => { const all = light.reads.filter((q) => q.half === half); return all.map((q, i) => ({ ...q, from: q.t_ms - data.t0, to: Math.min(all[i + 1]?.t_ms - data.t0 || Infinity, turn(half, q.t_ms - data.t0)) })); };
  row(host, "Screen colour", two ? 14 : 12, (svg, x) => {
    data.slots.forEach((q, i) => { const t = Math.max(0, q.t), to = Math.min(end(), data.slots[i + 1]?.t ?? end()); if (!q.rgb || to <= t) return; const w = x(to) - x(t) + 0.6; svg.append(s("rect", { x: x(t), y: 0, width: w, height: tall, fill: rgb(q.rgb) })); if (two) svg.append(s("rect", { x: x(t), y: 7, width: w, height: 7, fill: rgb(q.rgb2 ?? q.rgb) })); });
  });
  row(host, "Face colour", two ? 14 : 12, (svg, x) => {
    for (const half of two ? [0, 1] : [0]) for (const q of spans(half)) {
      svg.append(s("rect", { x: x(q.from), y: 7 * half, width: Math.max(1, x(Math.min(q.to, end())) - x(q.from)), height: tall, fill: colour(q.read), opacity: Math.max(0.08, (q.sure - 0.125) / 0.875).toFixed(2) }));
    }
  }, [h("b", {}, `${light.right} of ${light.changes}`), " right"]).title = light.bits >= 1 ? `${Math.round(light.bits)} bits: colours guessed at random would fit the face this well once in 10^${Math.floor(light.bits * 0.30103)} tries.` : `${light.bits.toFixed(1)} bits: the face fits the issued colours no better than random ones.`;
}
// the codes held against what the glasses showed: dark where the issued one beat every random one
function glasses(host, got) {
  if (!got?.signals?.length) return;
  const out = row(host, "Glasses QR codes", 14, (svg, x) => got.reads.forEach((q) => svg.append(s("rect", { x: x(q.t_ms - data.t0), y: 1, width: 1.6, height: 12, fill: q.right ? "var(--seen)" : "var(--faint)" }))), [h("b", {}, `${got.right} of ${got.codes}`), " read"]);
  out.parentElement.title = `${got.bits >= 1 ? `${Math.round(got.bits)} bits: random codes would fit this well once in 10^${Math.floor(got.bits * 0.30103)} tries` : `${got.bits.toFixed(1)} bits: they fit no better than random codes`}. Each issued code is held against 1024 random ones.`;
}
/* the camera's own noise pattern, known from other recordings, looked for in this one: found where it is due, or missing.
   A place where it could not be told is left as it is. */
const ring = (q, w, H, x0 = 0) => q.map(([a, b], i) => `${i ? "L" : "M"}${(x0 + a * w).toFixed(1)} ${(b * H).toFixed(1)}`).join("") + "Z";
/** The patches at one moment: their outlines, and which of them a point lies in. */
function patchesAt(q, i, w, H) {
  const [rows, cols] = q.grid, [down, across] = q.patches, n = down * across, head = q.head[i], face = q.outline[i] && new Path2D(ring(q.outline[i], w, H));
  const place = (k) => {
    const p = new Path2D();
    if (k >= n) { const r = Math.floor((k - n) / cols), c = (k - n) % cols; p.rect((c / cols) * w, (r / rows) * H, w / cols, H / rows); return p; }
    const at = (c, r) => [(head[0] + (head[2] * c) / across + (head[4] * r) / down) * w, (head[1] + (head[3] * c) / across + (head[5] * r) / down) * H], r = Math.floor(k / across), c = k % across;
    p.moveTo(...at(c, r)); p.lineTo(...at(c + 1, r)); p.lineTo(...at(c + 1, r + 1)); p.lineTo(...at(c, r + 1)); p.closePath();
    return p;
  };
  const find = (g, x, y) => {
    if (face && head && g.isPointInPath(face, x, y)) { for (let k = 0; k < n; k++) if (g.isPointInPath(place(k), x, y)) return k; }
    return n + Math.min(rows - 1, Math.floor((y / H) * rows)) * cols + Math.min(cols - 1, Math.floor((x / w) * cols));
  };
  return { n, face, head, place, find };
}
let proofOn = false, noiseOn = false, pointed = null, grains = new Map(), shownGrain = null;
/** The frame that look k of the noise series was taken at */
function pictureOf(q, k) {
  const f = data.frames, when = q.seen?.[k] ?? q.t[k];
  if (q.clock !== "capture") return Math.min(f.t.length - 1, Math.round(when * (data.film_fps?.[0] ?? f.fps)));
  const t = f.t[0] + 1000 * when, n = Math.max(0, before(f.t, t, (v) => v));
  return n + (f.t[n + 1] - t < t - f.t[n]);
}
const noiseAt = () => {
  const q = data.report.noise.series, f = data.frames, wall = q.clock === "capture", fps = data.film_fps?.[0] ?? f.fps, at = wall ? (now() - f.t[0]) / 1000 : frameAt(now()) / fps;
  const a = Math.max(0, before(q.t, at, (v) => v)), last = Math.min(q.t.length, q.states.length) - 1, usual = median(q.t.slice(1).map((v, k) => v - q.t[k]).concat(0.25));
  // each look was taken at one picture, and tells of the unbroken stretch of film that this picture is in
  const same = (k) => { if (k > last || q.seen?.[k] === null) return false; const n = pictureOf(q, k), m = frameAt(now()); return !cuts(false).some((c) => c > Math.min(n, m) && c <= Math.max(n, m)); };
  if (video.paused) { const m = frameAt(now()), k = q.t.findIndex((_, k) => same(k) && pictureOf(q, k) === m); return k < 0 ? null : { q, a: k, part: 0, i: k, same }; }
  const [one, two] = [same(a), same(a + 1)], part = one && two ? Math.max(0, Math.min(1, (at - q.t[a]) / (q.t[a + 1] - q.t[a] || 1))) : 0, i = !one || part > 0.5 ? a + 1 : a;
  return !same(i) || Math.abs(at - q.t[i]) > 1.5 * usual ? null : { q, a: one ? a : i, part, i, same }; };
/** The series with the face where it is right now: it is kept four times a second, and moves in between. */
function moved({ q, a, part, i }) {
  const mix = (p, r) => (p && r ? p.map((v, k) => (Array.isArray(v) ? mix(v, r[k]) : v + (r[k] - v) * part)) : null), way = (of) => ({ [i]: of[i] && (mix(of[a], of[a + 1]) ?? of[i]) }); // a face that is lost has no outline
  return { ...q, outline: way(q.outline), head: way(q.head) };
}
function grainAt(i) {
  if (!data.grain) return null;
  const n = Math.min(i, data.grain.pictures - 1), key = `${data.session}/${n}`, here = (img) => (img?.complete && img.naturalWidth ? img : null);
  const ask = (key, end) => {
    if (!grains.has(key)) { const img = new Image(); img.onload = img.onerror = () => { if (noiseOn && video.paused) drawNoise(); }; img.src = `${API}/${data.session}/grain-${n}${end}.jpg?v=${data.grain.v}`; img.n = n; grains.set(key, img); if (grains.size > 60) grains.delete(grains.keys().next().value); }
    return grains.get(key);
  };
  // a megabyte each and four a second is more than most links carry: a playing film gets every second dot until it is looked at closely
  if (here(grains.get(key))) return grains.get(key);
  if (!video.paused && !pointed) return ask(`${key}-thin`, "-thin");
  const full = ask(key, "");
  return here(grains.get(`${key}-thin`)) ?? full;
}
/** The noise as specks, coloured by whether it is this camera's: how sure that is comes with every picture, as finely as it can be told. */
let paper = null;
function drawGrain(to, img) {
  const w = img.naturalWidth / 3, H = img.naturalHeight, n = w * H;
  paper ??= document.createElement("canvas"); paper.width = img.naturalWidth; paper.height = H;
  const p = paper.getContext("2d", { willReadFrequently: true }); p.drawImage(img, 0, 0);
  const grain = p.getImageData(w, 0, w, H).data, sure = p.getImageData(2 * w, 0, w, H).data, out = new ImageData(w, H), o = out.data, rgb = (v) => [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16));
  const ours = rgb(css("--noise")), bad = rgb(css("--bad"));
  for (let i = 0; i < 4 * n; i += 4) {
    const z = (sure[i] - 128) / 10, up = grain[i] - 128, speck = Math.min(1, Math.abs(up) / 90), yes = Math.max(0, Math.min(1, (z - 1) / 4)), no = Math.max(0, Math.min(1, (-z - 1) / 3)), c = no ? bad : ours, light = up > 0 ? 1 : 0.25;
    // specks everywhere, grey where nothing can be told; a gap is filled as well, so that it cannot be missed
    for (let q = 0; q < 3; q++) o[i + q] = (c[q] * (yes + no) + 170 * (1 - yes - no)) * (no ? 1 : light);
    o[i + 3] = 255 * Math.max(speck * (0.25 + 0.6 * (yes + no)), 0.5 * no);
  }
  to.width = w; to.height = H; to.getContext("2d").putImageData(out, 0, 0);
  img.sure = sure;
}
/* where a public detector thinks the picture was edited; shown only */
let editsOn = false, edits2On = false, shownEdit = {}, pairsOn = false, held = null;
// while playing, the picture before may stand until the next is here
const near = (last, img) => !!last && !video.paused && !missing(img) && Math.abs(last.n - img.n) <= 1;
// nothing more is fetched for a recording that was left
function letPicturesGo() { noiseOn = editsOn = edits2On = proofOn = pairsOn = false; held = null; drawProof(); drawPairs(); shownGrain = null; shownEdit = {}; for (const img of grains.values()) { img.onload = img.onerror = null; if (!img.complete) img.src = ""; } grains.clear(); }
const missing = (img) => !!img?.complete && !img.naturalWidth; // it could not be fetched
const again = () => { for (const [k, img] of grains) if (missing(img)) grains.delete(k); };
function editAt(i, of) {
  const n = Math.min(i, data[of].t.length - 1), key = `${data.session}/${of}/${n}`;
  if (!grains.has(key)) { const img = new Image(); img.onload = img.onerror = () => { if (video.paused) drawEdits(); }; img.src = `${API}/${data.session}/${of}-${n}.png?v=${data[of].v}`; img.n = n; grains.set(key, img); if (grains.size > 60) grains.delete(grains.keys().next().value); }
  return grains.get(key);
}
/** The pictures of a film that come right after an interruption, by number; as shared/films.py tells one */
function cuts(back) {
  const t = back ? data.second?.at ?? [] : data.frames.t;
  if (cuts.of !== t) { const steps = t.slice(1).map((v, i) => v - t[i]), usual = steps.filter((v) => v > 0).sort((p, q) => p - q); cuts.of = t; cuts.list = steps.flatMap((v, i) => (v > Math.max(100, 4 * (usual[usual.length >> 1] ?? 0)) ? [i + 1] : [])); }
  return cuts.list;
}
/** Of each place of a map: "lit" as issued, "missing" where light should be and nothing explains why it isn't, "unlit" where a shadow or something black may, and "outside" where the unlit part reaches the picture's edge, as it does beyond the projector's picture */
function grounds(m) {
  const edge = !m.noise; // the camera's noise is in all of its picture
  const n = m.across * m.down, at = (bits, k) => (parseInt(bits[k >> 2], 16) >> (3 - (k & 3))) & 1;
  const is = Array.from({ length: n }, (_, k) => (at(m.bits, k) ? "lit" : m.missing && at(m.missing, k) ? "missing" : "unlit"));
  if (!edge) return is;
  const next = []; const reach = (k) => { if (is[k] === "unlit") { is[k] = "outside"; next.push(k); } };
  for (let x = 0; x < m.across; x++) { reach(x); reach(n - 1 - x); }
  for (let y = 0; y < m.down; y++) { reach(y * m.across); reach((y + 1) * m.across - 1); }
  while (next.length) { const k = next.pop(), x = k % m.across; if (x) reach(k - 1); if (x + 1 < m.across) reach(k + 1); if (k >= m.across) reach(k - m.across); if (k + m.across < n) reach(k + m.across); }
  return is;
}
/** The map of the camera's noise (checks/noise/confidence.py) for the picture shown: the nearest one without a break in the film between */
function noiseMap(back) {
  const told = data?.trust?.[back ? "back" : "front"], n = back ? data?.second?.own?.[frameBack()] ?? frameBack() : frame;
  if (!told || n < 0) return null;
  const a = Math.max(0, before(told.n, n, (v) => v)), i = [a, a + 1].filter((k) => told.n[k] != null && !cuts(back).some((c) => c > Math.min(n, told.n[k]) && c <= Math.max(n, told.n[k]))).sort((p, q) => Math.abs(told.n[p] - n) - Math.abs(told.n[q] - n))[0];
  if (i == null) return null;
  return ((told.maps ??= [])[i] ??= { across: told.across, down: told.down, bits: told.found[i], missing: told.missing[i], noise: true });
}
function drawProof() {
  // of the stretch of a few seconds whose middle is nearest
  const parts = data?.report.content?.rig?.scene?.stretches ?? [], t = data?.frames ? data.t0 + now() : 0;
  const maps = parts.length ? parts.reduce((a, b) => (Math.abs(a.at[0] + a.at[1] - 2 * t) <= Math.abs(b.at[0] + b.at[1] - 2 * t) ? a : b)).maps : proofOn && data?.trust ? { left: noiseMap(false), right: noiseMap(true) } : null;
  const waits = proofOn && !parts.length && !data?.trust, says = parts.length ? { lit: "lit", unlit: "not lit", missing: "missing", outside: "outside" } : { lit: "noise found", unlit: "unclear", missing: "noise missing" };
  $("proofkey").hidden = !proofOn || !(maps || waits);
  if (waits) $("proofkey").replaceChildren(data?.missed?.trust ? "no map yet" : "loading");
  const ink = { lit: [10, 154, 32, 96], unlit: [240, 176, 48, 150], missing: [208, 48, 47, 200], outside: [0, 0, 0, 190] };
  let anew = false;
  for (const [id, side] of [["proof", "left"], ["proof2", "right"]]) {
    const c = $(id), m = maps?.[side];
    c.hidden = !proofOn || !m;
    if (c.hidden || c.of === m) continue;
    c.of = m; c.width = m.across; c.height = m.down; anew = true;
    const g = c.getContext("2d"), px = g.createImageData(m.across, m.down), is = grounds(m);
    is.forEach((v, k) => px.data.set(ink[v], 4 * k));
    g.putImageData(px, 0, 0); c.has = new Set(is);
  }
  // one key for both pictures
  if (anew) $("proofkey").replaceChildren(...Object.entries(says).filter(([v]) => !parts.length || $("proof").has?.has(v) || $("proof2").has?.has(v)).map(([v, name]) => h("span", {}, h("i", { style: `background:${v === "outside" ? "#777" : `rgb(${ink[v].slice(0, 3)})`}` }), name)));
}
/** Which instant of matches.json the picture shown belongs to, or -1 */
function instant() {
  const n = data?.pairs?.n;
  if (!n?.length) return -1;
  const a = Math.max(0, before(n, frame, (v) => v)), i = n[a + 1] != null && n[a + 1] - frame < frame - n[a] ? a + 1 : a;
  return video.paused ? (n[i] === frame && (!data.second?.own || data.second.own[frameBack()] === data.pairs.n2[i]) ? i : -1) : Math.abs(data.frames.t[n[i]] - data.frames.t[frame]) <= 60 ? i : -1; // a film that stands still stands on the very pictures
}
/** The same points in both pictures (checks/matches/view.py). The one pointed at is ringed in both */
function drawPairs() {
  const i = pairsOn && !rearGone() ? instant() : -1, points = i < 0 ? [] : data.pairs.points[i], limit = 10 * (data?.pairs?.fits ?? 0);
  if (held && held.i !== i) held = null;
  $("pairkey").hidden = !pairsOn;
  if (pairsOn) $("pairkey").replaceChildren(...(!data.pairs ? [data.missed?.pairs ? "not made yet" : "loading"] : !points.length ? ["no matches here"] : [["--good", data.pairs.by === "codes" ? "fits the codes" : "fits"], ["--bad", "off"]].map(([ink, name]) => h("span", {}, h("i", { style: `background:var(${ink})` }), name))));
  ["pairs", "pairs2"].forEach((id, back) => {
    const c = $(id); c.hidden = !points.length;
    if (c.hidden) return;
    const box = c.getBoundingClientRect(), q = devicePixelRatio || 1, W = Math.round(box.width * q), H = Math.round(box.height * q), g = c.getContext("2d");
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    g.clearRect(0, 0, W, H);
    points.forEach((p, k) => {
      const x = p[2 * back] / 1000 * W, y = p[2 * back + 1] / 1000 * H, me = held?.k === k;
      g.beginPath(); g.arc(x, y, (me ? 4.5 : 2.6) * q, 0, 7); g.fillStyle = css(p[4] <= limit ? "--good" : "--bad"); g.globalAlpha = held && !me ? 0.45 : 1; g.fill();
      if (me) { g.beginPath(); g.arc(x, y, 11 * q, 0, 7); g.lineWidth = 2.5 * q; g.strokeStyle = "#fff"; g.stroke(); }
    });
  });
}
function pointPair(e, back) {
  const i = instant(), box = $(back ? "pairs2" : "pairs").getBoundingClientRect(), points = i < 0 ? [] : data.pairs.points[i];
  const off = points.map((p) => Math.hypot(box.left + p[2 * back] / 1000 * box.width - e.clientX, box.top + p[2 * back + 1] / 1000 * box.height - e.clientY)), k = off.indexOf(Math.min(...off));
  held = off[k] < 30 ? { i, k } : null; drawPairs();
}
function drawEdits() { drawEdit("tamper", $("grain"), $("editkey"), editsOn); drawEdit("tamper2", $("edit2"), $("editkey2"), edits2On); }
function drawEdit(of, g0, says, wanted) {
  const told = data[of], on = wanted && !!told;
  says.hidden = !on;
  if (of === "tamper2") g0.hidden = !on;
  if (!on) return;
  // by the number of the picture in its own film: the page's rear film is laid on the front's times
  const back = of === "tamper2", n = back ? frameBack() : frame;
  if (back && data.second?.own?.[n] < 0) { g0.hidden = true; return; }
  const own = back ? data.second?.own?.[n] ?? n : n, fps = data.film_fps?.[+back] ?? data.frames.fps, at = own / fps, a = Math.max(0, before(told.t, at, (v) => v));
  // only a look at the same unbroken stretch of film tells of this picture
  const same = (k) => told.t[k] != null && !cuts(back).some((c) => c > Math.min(own, Math.round(told.t[k] * fps)) && c <= Math.max(own, Math.round(told.t[k] * fps)));
  const i = [a, a + 1].filter(same).sort((p, q) => Math.abs(told.t[p] - at) - Math.abs(told.t[q] - at))[0];
  if (i == null || (video.paused && Math.round(told.t[i] * fps) !== own)) { g0.hidden = true; return; }
  const img = editAt(i, of);
  g0.hidden = false; g0.style.opacity = 1; $("editor").textContent = data.tamper?.model ?? told.model;
  editAt(i + 1, of);
  if (!img.complete || !img.naturalWidth) { if (!near(shownEdit[of], img) || !same(shownEdit[of].n)) g0.hidden = true; return; } // rather nothing than what is left of another recording
  if (shownEdit[of] === img) return;
  shownEdit[of] = img; g0.width = img.naturalWidth; g0.height = img.naturalHeight;
  const g = g0.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, g0.width, g0.height), o = px.data, bad = [1, 3, 5].map((k) => parseInt(css("--bad").slice(k, k + 2), 16));
  for (let k = 0; k < o.length; k += 4) { const v = o[k] / 255; o[k] = bad[0]; o[k + 1] = bad[1]; o[k + 2] = bad[2]; o[k + 3] = 190 * Math.max(0, Math.min(1, (v - 0.12) / 0.5)); }
  g.putImageData(px, 0, 0);
}
function drawNoise() {
  const c = $("noise"), g0 = $("grain"), on = noiseOn && !!data.report.noise?.series?.states;
  c.hidden = !on; g0.hidden = !on || !data.grain; $("noisekey").hidden = !on;
  if (!on) return loupe();
  c.width = c.clientWidth * devicePixelRatio; c.height = c.clientHeight * devicePixelRatio;
  const at = noiseAt(), ready = !!data.grain?.fine;
  $("noisekey").classList.toggle("waits", !ready); $("noisewait").textContent = ready ? "" : data.grain === null && !data.missed?.grain ? "loading" : "no noise map yet";
  if (!at || !ready) { g0.hidden = true; return loupe(); }
  const g = c.getContext("2d"), q = moved(at), img = grainAt(at.i);
  grainAt(at.i + 1); if (!video.paused) grainAt(at.i + 2); // the next ones are asked for before they are needed
  if (img?.complete && img.naturalWidth && shownGrain !== img) { shownGrain = img; drawGrain(g0, img); }
  if (shownGrain !== img && !(near(shownGrain, img) && at.same(shownGrain.n))) g0.hidden = true;
  g0.style.opacity = 1;
  // the loupe shows the picture that was looked at, so what lies under the pointer is asked of that one
  const over = pointed && patchesAt(at.q, at.i, c.width, c.height).find(g, pointed.x * c.width, pointed.y * c.height);
  if (pointed) { const side = LENS * c.width; g.strokeStyle = "#fff"; g.lineWidth = 2 * devicePixelRatio; g.strokeRect(pointed.x * c.width - side / 2, pointed.y * c.height - side / 2, side, side); }
  if (pointed) loupe(over, q, at.i, img); else loupe();
}
/** What is under the pointer: the picture there, its noise, and how that fits this camera's own pattern as it stands and slid aside. */
const LENS = 0.09; // of the picture's width
function loupe(k, q, i, img) {
  const box = $("loupe");
  box.hidden = k == null;
  if (box.hidden) return;
  if (!box.firstChild) box.append(h("div", { class: "pair" }, h("div", {}, h("canvas", { width: 120, height: 120 }), h("small", {}, "Picture")), h("div", {}, h("canvas", { width: 120, height: 120 }), h("small", {}, "Its noise"))), h("b"), s("svg", { viewBox: "0 0 246 74" }), h("small"));
  const [one, two] = box.querySelectorAll("canvas"), side = LENS, parts = 3;
  // each file holds the picture and, beside it, that same picture's noise
  if (!img?.complete || !img.naturalWidth) for (const to of [one, two]) to.getContext("2d").clearRect(0, 0, 120, 120); // not yet here: rather nothing than another recording's
  else { const w = img.naturalWidth / parts, H = img.naturalHeight, size = side * w; for (const [to, x] of [[one, 0], [two, w]]) { const g = to.getContext("2d"); g.imageSmoothingEnabled = false; g.fillRect(0, 0, 120, 120); g.drawImage(img, x + Math.max(0, Math.min(w - size, pointed.x * w - size / 2)), Math.max(0, Math.min(H - size, pointed.y * H - size / 2)), size, size, 0, 0, 120, 120); } }
  let told = q.states[i][k];
  if (img?.sure) { const w = img.naturalWidth / 3, z = (img.sure[4 * (Math.min(img.naturalHeight - 1, Math.floor(pointed.y * img.naturalHeight)) * w + Math.min(w - 1, Math.floor(pointed.x * w)))] - 128) / 10; told = z > 3 ? "f" : z < -3 ? "m" : "u"; }
  const fits = data.grain?.match[i]?.[k], svg = box.querySelector("svg"), [title, note] = [box.children[1], box.lastChild];
  title.textContent = { f: "This camera's noise is here", m: "This camera's noise is missing here" }[told] ?? "Too faint here to tell";
  title.style.color = told === "m" ? "var(--bad)" : "";
  svg.replaceChildren(); svg.style.display = fits ? "" : "none"; note.textContent = fits ? "Match with this camera's pattern, and with the pattern slid aside" : "";
  if (fits) {
    const slid = data.grain.slid, most = Math.max(8, ...fits.map(Math.abs)), x = (v) => 8 + ((v - slid[0]) / (slid.at(-1) - slid[0])) * 230, y = (v) => 52 - (Math.max(-most * 0.2, v) / most) * 46;
    svg.append(s("line", { x1: 8, x2: 238, y1: y(0), y2: y(0), stroke: "var(--faint)" }), stroke(fits.map((v, n) => `${n ? "L" : "M"}${x(slid[n]).toFixed(1)} ${y(v).toFixed(1)}`).join(""), told === "m" ? "var(--bad)" : "var(--noise)", 2.2), s("circle", { cx: x(0), cy: y(fits[slid.indexOf(0)]), r: 4, fill: told === "m" ? "var(--bad)" : "var(--noise)" }));
    for (const v of [slid[0], 0, slid.at(-1)]) svg.append(s("text", { x: x(v), y: 72, "text-anchor": v === 0 ? "middle" : v < 0 ? "start" : "end" }, v ? `${Math.abs(v)} px` : "in place"));
  }
  const w = 268, left = pointed.cx + 22 + w > innerWidth ? pointed.cx - 22 - w : pointed.cx + 22;
  box.style.left = `${Math.max(6, left)}px`; box.style.top = `${Math.max(6, Math.min(innerHeight - box.offsetHeight - 6, pointed.cy - 90))}px`;
}
/** One of several ways to look at the same thing. */
/** Buttons over a picture are made as small as it needs to show them all */
function snug(host) {
  if (!host.classList.contains("modes")) return;
  host.style.zoom = 1;
  const room = host.parentElement.clientWidth - 16, need = host.scrollWidth;
  if (room > 0 && need > room) host.style.zoom = Math.max(0.5, room / need);
}
const snugAll = new ResizeObserver((all) => { all.forEach((q) => q.target.querySelectorAll(".modes").forEach(snug)); if (pairsOn) drawPairs(); });
function choices(host, names, chosen, pick) {
  host.hidden = names.length < 2;
  host.replaceChildren(...names.map(([id, word]) => h("button", { type: "button", role: "tab", "aria-selected": String(id === chosen), onclick: (e) => { e.stopPropagation(); pick(id); } }, word)));
  snug(host);
}
function tint(colours) {
  const some = colours.filter(Boolean), mean = [0, 1, 2].map((c) => some.reduce((a, v) => a + v[c], 0) / some.length);
  return colours.map((c) => {
    if (!c) return null;
    const r = c.map((v, k) => Math.max(0.02, v / mean[k])), light = (r[0] + r[1] + r[2]) / 3;
    return r.map((v) => Math.max(0, Math.min(255, 165 * (v / light) ** 3)));
  });
}
let tab = "Time";
const TABS = { Time: timeGraphs, Light: lightGraphs, Motion: motionGraphs, Face: faceGraphs };
function timeGraphs(host) {
  const ts = data.frames ? data.frames.t : data.commits.map((c) => (c.start + c.end) / 2), all = ts.map(chain), sum = all.map((c) => (c ? c.at[4] - c.at[0] : null)), chains = all.map((c) => (c?.sound ? c : null)), some = sum.filter((v) => v != null).sort((a, b) => a - b);
  if (!some.length) return;
  const most = Math.max(100, some[Math.floor(some.length * 0.985)]) * 1.15;
  const apart = 2.5 * median(ts.slice(1).map((t, i) => t - ts[i]).concat(1000 / 30));
  // stacked from the same four hops as the chain above
  chart(host, data.bounds ? "Uncertainty" : "Uncertainty, estimated", { high: most, unit: " ms", tall: 170, lines: [{ name: "total", colour: "var(--ink)", ts, vs: sum, width: 1.2, opacity: 0.6 }, ...STACK.toReversed().map((k) => ({ name: HOPS[k][0], colour: `var(${HOPS[k][1]})`, ts, vs: chains.map((c) => c?.hops[k] ?? null), hidden: true }))], says: [h("b", {}, `${Math.round(some[some.length >> 1])} ms`), " typical"],
    draw: (svg, x, y) => STACK.forEach((k, place) => {
      const colour = HOPS[k][1], low = (c) => STACK.slice(0, place).reduce((a, q) => a + c.hops[q], 0);
      for (let i = 0; i < ts.length;) {
        if (!chains[i]) { i++; continue; }
        let j = i + 1; while (j < ts.length && chains[j] && ts[j] - ts[j - 1] < apart) j++; // no area over missing frames
        const part = [...Array(j - i).keys()].map((n) => n + i);
        svg.append(s("path", { opacity: 0.85, fill: `var(${colour})`, d: `M${part.map((n) => `${x(ts[n]).toFixed(1)} ${y(low(chains[n]) + chains[n].hops[k]).toFixed(1)}`).join("L")}L${part.reverse().map((n) => `${x(ts[n]).toFixed(1)} ${y(low(chains[n])).toFixed(1)}`).join("L")}Z` }));
        i = j;
      }
    }) });
}
const TEN = Math.log10(2);
function rigGraph(host, rig) {
  if (!rig?.slots?.length) return;
  const share = (c, of, all) => rig.slots.map((q) => (q[c] && q[c][all] >= 40 ? (100 * q[c][of]) / q[c][all] : null)), ts = (c) => rig.slots.map((q) => (data.slots[q.slot]?.t ?? 0) + (rig.lag_ms[c] ?? 0)), sure = [rig.share.left, rig.share.right].every((v) => v != null);
  const line = (name, colour, c) => ({ name, colour, ts: ts(c), vs: share(c, "right", "n"), width: 2.2 });
  chart(host, "Pattern spots right", { low: 40, high: 104, unit: "%", mark: [50, "what guessing gets"], tall: 130, ticks: [[50, "50%"], [100, "100%"]], says: sure ? [h("b", {}, pct(Math.min(rig.share.left, rig.share.right))), " right"] : "too few to say",
    lines: [line("left camera", "var(--told)", "left"), line("right camera", "var(--seen)", "right")] });
}
function lightGraphs(host) {
  if (data.rig) return rigGraph(host, data.report.content?.rig);
  const f = data.frames, r = data.report, qr = (data.align ?? []).find((a) => a.key === "qr"), light = r.light, got = r.glasses, lamp = r.led, slots = r.structural?.slots ?? [], top = r.led?.full ?? Math.max(0, ...slots.map((q) => q.torch_level ?? 0));
  // evidence as it adds up; it ends where the examiner ends, who weighs all readings together
  const adds = (reads, total) => { let a = 0; const sum = reads.reduce((v, q) => v + q.bits, 0), scale = sum > 0 && total > 0 ? total / sum : 1; return reads.map((q) => (a += q.bits * scale * TEN)); }, at = (reads) => reads.map((q) => q.t_ms - data.t0);
  const lines = [], lights = r.structural?.emitters ?? 7;
  if (light?.status === "ok" && light.lit && light.reads.length) { const q = light.reads.slice().sort((a, b) => a.t_ms - b.t_ms); lines.push({ name: "face colour", colour: "var(--seen)", ts: at(q), vs: q.every((v) => v.so_far_bits != null) ? q.map((v) => v.so_far_bits * TEN) : adds(q, light.bits) }); }
  if (got?.signals?.length) lines.push({ name: "glasses codes", colour: "var(--told)", ...(got.so_far ? { ts: got.so_far.map((v) => v[0] - data.t0), vs: got.so_far.map((v) => v[1] * TEN) } : { ts: at(got.reads), vs: adds(got.reads, got.bits) }) });
  for (const q of lines) Object.assign(q, { step: true, width: 2.4, word: (v) => (v < 0.3 ? "nothing yet" : `1 in ${power(Math.floor(v))}`) });
  if (lines.length) { const most = Math.max(...lines.flatMap((q) => q.vs)) * 1.1; chart(host, "Guess odds", { lines, low: 0, high: most, tall: 150, ticks: nice(most).filter(Number.isInteger).map((v) => [v, v ? `1 in ${power(v)}` : ""]) }); }
  if (f) {
    const lit = (q) => (q.rgb2 ? q.rgb.map((v, k) => (v + q.rgb2[k]) / 2) : q.rgb);
    host.append(h("div", { class: "gap" }));
    if (light?.status === "ok" && light.lit) halves(host, light, f.t); else if (lights & 1 && data.slots.length) row(host, "Screen colour", 12, (svg, x) => data.slots.forEach((q, i) => {
      const t = Math.max(0, q.t), to = Math.min(end(), data.slots[i + 1]?.t ?? end());
      if (q.rgb && to > t) svg.append(s("rect", { x: x(t), y: 0, width: x(to) - x(t) + 0.6, height: 12, fill: rgb(lit(q)) }));
    }));
    if (f.screen?.some(Boolean) || f.screen2?.some(Boolean)) strip(host, "Mirror colour", f.screen, ...(f.screen2 ? [f.screen2] : []));
    const reads = r.content?.pattern?.qr ?? r.content?.pattern?.qr_glimpsed;
    const off = (ms) => (ms < 0 ? `${Math.round(-ms)} ms early` : `${Math.round(ms)} ms late`);
    if (reads?.judged?.length) { // the examiner's own decision on each code
      const late = reads.delay_used_ms ?? 0, [least, most] = reads.latency_allowed_ms ?? [-1e9, 1e9], beyond = reads.latency_ms != null && (reads.latency_ms < least || reads.latency_ms > most);
      row(host, "Mirror QR codes", 14, (svg, x) => {
        // two codes read in one picture lie on each other: what is wrong lies on top
        for (const [t, , ok] of reads.judged.slice().sort((a, b) => b[2] - a[2])) svg.append(s("rect", { x: x(t - data.t0 - late), y: 1, width: 1.6, height: 12, fill: ok && !beyond ? "var(--seen)" : "var(--bad)" }));
      }, [h("b", {}, String(reads.judged.length)), beyond ? ` read, ${off(reads.latency_ms)}` : " read"]);
    } else if (reads?.decodes && (qr?.reads || data.unissued?.length)) {
      const read = qr?.reads ?? [];
      // on time by the examiner's own reckoning: its delay, one frame and 20 ms
      const steps = f.t.slice(1).map((t, k) => t - f.t[k]).sort((a, b) => a - b), slack = (steps[steps.length >> 1] ?? 33) + 20, [least, most] = reads.latency_allowed_ms ?? [-1e9, 1e9], late = Math.max(least, Math.min(most, reads.latency_ms ?? qr?.at_ms ?? 0)), beyond = reads.latency_ms != null && (reads.latency_ms < least || reads.latency_ms > most);
      row(host, "Mirror QR codes", 14, (svg, x) => {
        const reads_ = read.map(([t, k]) => { const [p, q] = qr.shown[k], u = t - late; return [u, !beyond && Math.max(p - u, u - q) <= slack]; }).concat((data.unissued ?? []).map((t) => [t - late, false]));
        // two codes read in one picture lie on each other: what is wrong lies on top
        for (const [u, ok] of reads_.sort((a, b) => b[1] - a[1])) svg.append(s("rect", { x: x(u), y: 1, width: 1.6, height: 12, fill: ok ? "var(--seen)" : "var(--bad)" }));
      }, [h("b", {}, String(read.length + (data.unissued?.length ?? 0))), beyond ? ` read, ${off(reads.latency_ms)}` : " read"]);
    }
    glasses(host, got);
  }
  if (lamp?.status === "ok" && lamp.bits >= 10 && top) {
    const steps = slots.map((q) => ({ t: q.t_ms - data.t0, v: q.torch_level ?? 0 })).sort((a, b) => a.t - b.t);
    const reads = lamp.reads.map((q) => ({ t: q.t_ms - data.t0, from: q.from, to: q.to, step: q.step, seen: (Math.exp(Math.log1p((lamp.brighter * q.from) / top) + q.step) - 1) / lamp.brighter * top })), told = reads.filter((q) => q.from !== q.to), right = told.filter((q) => Math.sign(q.step) === Math.sign(q.to - q.from)).length;
    // what was read holds until the LED is set anew or its camera stops; if that was not read, nothing is known from there on
    const set = data.report.structural.slots.map((q, i) => ({ t: q.t_ms - data.t0, n: q.epoch ?? i })).filter((q, i, all) => i && q.n !== all[i - 1].n).map((q) => q.t);
    const at2 = data.second?.at ?? [], pause = Math.max(100, 4 * median(at2.slice(1).map((t, i) => t - at2[i]).filter((v) => v > 0).concat(17))); // as shared/films.py counts an interruption
    const gone = at2.filter((t, i) => (at2[i + 1] ?? Infinity) - t > pause), held = { ts: [], vs: [] };
    reads.forEach((q, i) => {
      held.ts.push(q.t); held.vs.push(Math.max(0, (q.seen / top) * 100));
      const stop = Math.min(set.find((t) => t > q.t + 60) ?? end(), gone.find((t) => t >= q.t) ?? end());
      if (!reads[i + 1] || reads[i + 1].t > stop + 60) { held.ts.push(stop); held.vs.push(null); }
    });
    chart(host, "LED", { high: 125, unit: "%", tall: 110, ticks: [[0, "off"], [50, "50%"], [100, "100%"]], says: [h("b", {}, `${right} of ${told.length}`), " changes right"], lines: [
      { name: "sent", colour: "var(--told)", ts: steps.map((q) => q.t), vs: steps.map((q) => (q.v / top) * 100), step: true, width: 3.5, opacity: 0.7 }, { name: "seen on face", colour: "var(--seen)", ...held, step: true, width: 1.8 }] });
  }
}
function motionGraphs(host) {
  for (const [k, name, told, seen] of [["front_gyro", "Front and gyro", "gyro", "front"], ["back_gyro", "Back and gyro", "gyro", "back"], ["front_back", "Front and back", "back", "front"]]) {
    const a = (data.align ?? []).find((q) => q.key === k);
    if (!a?.seen) continue;
    const size = [...a.seen, ...a.told].filter((v) => v != null).map(Math.abs).sort((p, q) => p - q), most = (size[Math.floor(size.length * 0.99)] || 1) * 1.1;
    chart(host, name, { low: -most, high: most, tall: 120, ticks: [[0, "still"]], says: a.aligned == null || a.aligned < 0 ? "too little to compare" : [h("b", {}, pct(a.alike ?? a.aligned)), " match", a.part ? h("small", {}, a.part) : ""],
      lines: [{ name: told, colour: "var(--told)", ts: a.t, vs: a.told, width: 3.5, opacity: 0.7, mute: true }, { name: seen, colour: "var(--seen)", ts: a.t, vs: a.seen, width: 1.5, mute: true }] });
  }
}
/** Seconds of a film as put together for the examiner, as moments: by the number of the picture, for a film knows nothing of pictures that were dropped, and the rear one may stop early */
const pictures = (back) => (back ? data.second?.at ?? [] : data.frames.t);
function filmed(series, back) {
  if (series.clock === "capture") return series.t.map((v) => v * 1000 + data.frames.t[0]);
  const at = pictures(back), fps = data.film_fps?.[+!!back] ?? data.frames.fps;
  return series.t.map((v) => at[Math.min(Math.round(v * fps), Math.round(v * fps) > at.length + fps / 3 ? -1 : at.length - 1)] ?? null);
}
function faceGraphs(host) {
  const f = data.frames, r = data.report, front = r.noise?.series?.states && f ? r.noise.series : null, rear = r.detectors_back?.combined, mix = r.detectors?.combined, scores = mix?.per_frame?.length ? Object.values(r.detectors.detectors).filter((m) => m.per_frame?.length && m.limit) : [];
  const soft = (r.soft?.signals ?? []).some((q) => q.result === "supports") && Object.entries(r.soft.cameras).find(([, c]) => c.result === "supports")?.[0];
  for (const [name, noise, due] of [["Front noise", front, r.noise?.of_due], ["Back noise", r.noise_back?.series?.states && f ? r.noise_back.series : null, r.noise_back?.of_due]]) if (noise && [...noise.face, ...noise.rest].some((v) => v != null)) {
    const ts = filmed(noise, noise !== front), share = (of) => of.map((v) => (v == null ? null : Math.max(0, v * 100)));
    chart(host, name, { high: Math.max(150, ...share(noise.face), ...share(noise.rest)) * 1.05, unit: "%", mark: [100, "as much as expected"], says: due == null ? "" : [h("b", {}, pct(Math.max(0, due))), " of expected on the face"], ticks: [[0, "none"], [100, "100%"]],
      lines: [{ name: "background", say: `noise around the face${noise === front ? "" : ", back"}`, colour: "var(--faint)", ts, vs: share(noise.rest), width: 2 }, { name: "face", say: `noise on the face${noise === front ? "" : ", back"}`, colour: "var(--noise)", ts, vs: share(noise.face), width: 2.6 }] });
  }
  if (soft && f) {
    // skin left over once the rigid head is taken away, in percent of the face's width: the largest of mouth, cheeks and chin
    const limits = Object.values(r.soft.cameras[soft]?.regions ?? {}).map((v) => v.limit), q = r.soft.series[soft], parts = ["mouth", "cheeks", "chin"].map((k) => q[k]), size = q.t.map((_, i) => { const v = parts.map((p) => p[i]).filter((x) => x != null); return v.length ? Math.max(...v.map(Math.abs)) : null; });
    chart(host, "Skin movement", { lines: [{ name: "of the face's width", colour: "var(--seen)", ts: filmed(q, soft === "back"), vs: size }], unit: "%", mark: [limits.length ? Math.min(...limits) : 0.28, "a rigid mask stays below on average"], says: "more than a mask" });
  }
  if (scores.length || rear?.per_frame?.length) {
    // samples lie evenly over a film's pictures; one that found no face is missing, and so is what a camera did not take
    const count = (m) => Math.max(2, (m === rear ? r.detectors_back : r.detectors)?.frames_sampled ?? 32), at = (m) => { const p = f ? pictures(m === rear) : []; return m.at_s && f ? m.at_s.map((v) => v * 1000 + f.t[0]) : m.at.map((v) => (p.length ? p[Math.round(v * (p.length - 1))] : v * end())); };
    const place = (m) => m.at.map((v) => v * (count(m) - 1)), every = (m) => { const t = at(m), n = place(m), one = t.slice(1).map((v, i) => (v - t[i]) / Math.max(1, n[i + 1] - n[i])); return one.length ? median(one) : undefined; };
    const over = (m) => m.per_frame.map((v) => (v / m.limit) * 100), word = (v) => `${v.toFixed(0)}% of the limit`;
    const told = (m) => (!m.judged ? "too small or blurred" : m.above_limit ? "above real clips" : "like real clips"), eyes = [...(scores.length ? [[data.rig ? "left" : "front", mix, "var(--ink)"]] : []), ...(rear?.per_frame?.length ? [[data.rig ? "right" : "back", rear, "var(--seen)"]] : [])];
    const box = chart(host, "Deepfake score", { high: Math.max(150, ...eyes.flatMap(([, m]) => over(m))) * 1.02, unit: "%", mark: [100, "1 in 50 real clips is above"], ticks: [[0, "real"], [100, "limit"]], says: eyes.map(([name, m]) => h("small", {}, h("b", {}, cap(name)), ` ${told(m)}`)),
      lines: [...scores.map((m) => ({ name: "", colour: "var(--faint)", ts: at(m), vs: over(m), every: every(m), place: place(m), width: 1 })), ...eyes.map(([name, m, colour]) => ({ name, colour, ts: at(m), vs: over(m), every: every(m), place: place(m), width: 2.2, word }))] });
    box.title = [...eyes.map(([name, m]) => `${cap(name)}, together: ${m.fake_prob.toFixed(2)}, limit ${m.limit.toFixed(2)}`), ...scores.map((m) => `${m.label}: ${m.fake_prob.toFixed(2)}, limit ${m.limit.toFixed(2)}`), (mix ?? rear).worth].join("\n");
  }
}
let headGlide = null;
function drawEvidence() {
  const host = $("evidence"), f = data.frames, play = h("button", { type: "button", id: "play", onclick: toggle }, video.paused ? "Play" : "Pause"), tabs = h("div", { class: "tabs", role: "tablist", "aria-label": "Evidence" });
  readers = []; slow.length = kept; glides = glides.filter((g) => g !== headGlide);
  const chain_ = h("div"), body = h("div"), names = Object.keys(TABS).filter((k) => { const probe = h("div"); if (k === "Time") return true; host.append(probe); TABS[k](probe); const some = probe.childElementCount > 0; probe.remove(); return some; });
  if (!names.includes(tab)) tab = "Time";
  readers = [];
  tabs.append(...names.map((k) => h("button", { type: "button", role: "tab", "aria-selected": String(k === tab), onclick: () => { tab = k; drawEvidence(); fit(); paint(); } }, k)));
  host.replaceChildren(h("div", { class: "bar" }, f && play, tabs), chain_, body);
  if (tab === "Time") drawChain(chain_);
  row(body, "", 14, (svg, x, w) => {
    const step = [500, 1000, 2000, 5000, 10000, 30000].find((q) => (q / end()) * w > 60) ?? 60000 * Math.ceil(end() / 1000 / Math.max(w, 60));
    for (let t = 0; t <= end(); t += step) svg.append(s("text", { x: x(t), y: 11, "text-anchor": t === 0 ? "start" : x(t) > w - 20 ? "end" : "middle" }, `${t / 1000}${t ? "" : " s"}`));
  });
  TABS[tab](body);

  // one playhead through every graph, and one place to drag it
  const first = body.firstElementChild.children[1], left = body.offsetLeft + first.offsetLeft - body.offsetLeft, width = first.clientWidth, y0 = body.offsetTop, tall = body.offsetHeight;
  const head = h("div", { class: "playhead", style: `left:${left}px;top:${y0}px;height:${tall}px` }), aim = h("div", { class: "playhead aim", style: `left:${left}px;top:${y0}px;height:${tall}px`, hidden: true }), scrub = h("div", { class: "scrub", style: `left:${left}px;top:${y0}px;width:${width}px;height:${tall}px` });
  host.append(head, aim, scrub);
  const at = (e) => Math.max(0, Math.min(end(), ((e.clientX - scrub.getBoundingClientRect().left) / width) * end()));
  // a finger may only want to scroll the page: it moves the playhead once it goes sideways, or by a tap
  let touched = null;
  const take_ = (e) => { touched = null; scrub.setPointerCapture(e.pointerId); video.pause(); seek(at(e)); };
  scrub.onpointerdown = (e) => { if (e.pointerType === "touch") touched = [e.clientX, e.clientY]; else take_(e); };
  scrub.onpointerup = (e) => { if (touched) take_(e); };
  scrub.onpointercancel = () => { touched = null; aim.hidden = true; tip(); };
  scrub.onpointermove = (e) => {
    if (touched) {
      const [x, y] = [e.clientX - touched[0], e.clientY - touched[1]].map(Math.abs);
      if (x < 8 || x < y) return;
      take_(e);
    }
    const t = at(e);
    if (e.buttons) seek(t);
    aim.hidden = false; aim.style.transform = `translateX(${(t / end()) * width}px)`;
    const f = data.frames, i = f && frameAt(t), usual = f && 2.5 * median(f.t.slice(1).map((v, k) => v - f.t[k]).concat(33)), blank = f && (t - f.t[i] > usual || t < f.t[0] - 0.5); // no picture was taken then
    if (blank) return tip(e, [clock(data.t0 + t, 2).join(" "), "No picture"]);
    tip(e, [clock(toPrint(t), 2).join(" "), ...(tab === "Time" ? made(t).filter((b) => b.before > b.after).map((b) => `${b.name}: ${within(b)} ms`) : []), ...readers.flatMap((r) => r(t)).map(([name, v]) => `${cap(name)}: ${v}`)]);
  };
  scrub.onpointerleave = () => { aim.hidden = true; tip(); };
  headGlide = (t) => { head.style.transform = `translateX(${(t / end()) * width}px)`; };
  glides.push(headGlide); headGlide(now());
}

/* ---------- the scene in 3D ---------- */

let scene = null, loads = 0;
async function loadScene(sid, signal) {
  const mine = asking, load = ++loads;
  scene?.close(); scene = null;
  $("head").hidden = !(data.scene || data.shape || data.turned); fit();
  if ($("head").hidden) return;
  const scene_ = data.scene || data.shape, turns = data.turned && (seenFrom === "turn" || !scene_);
  // a canvas keeps its old drawing context, so each recording gets a new one
  const canvas = $("head3d").cloneNode(); canvas.removeAttribute("style"); $("head3d").replaceWith(canvas);
  const says = $("head").querySelector(".tag"); says.textContent = "Loading 3D";
  const made = await (turns ? (await import("turned")).openTurned(canvas, `${API}/${sid}`, data.stamp, video, signal) : (data.shape ? (await import("rig")).openShape : openScene)(canvas, `${API}/${sid}`, (part) => { if (mine === asking && load === loads) says.textContent = `Loading 3D, ${pct(part)}`; }, signal));
  if (mine !== asking || load !== loads) return made?.close();
  if (turns && !made) { data.turned = false; return loadScene(sid, signal); }
  says.textContent = made?.turned ? "3D, guessed depth" : made?.guessed ? "3D, unfilmed parts guessed" : "3D";
  scene = made; $("head").hidden = !made;
  sceneModes(); fit();
  drawScene(now());
}
let seenFrom = "turn";
function sceneModes() {
  if (!scene) return;
  // with the film itself to turn, the scene need not be seen from the cameras' places as well
  const modes = data.turned ? ["turn", ...(data.scene || data.shape ? ["around"] : [])] : scene.modes, at = scene.turned ? "turn" : modes.includes(seenFrom) && seenFrom !== "turn" ? seenFrom : "around";
  const pick = (id) => { seenFrom = id; if (!scene || (id === "turn") !== !!scene.turned) loadScene(data.session, leaving?.signal).catch(console.error); else { scene.from(id); sceneModes(); } };
  choices($("scenemodes"), modes.map((m) => [m, { turn: "Turn", around: "Around", front: "Front", back: "Back" }[m]]), at, pick);
  if (at !== "around") scene.from(at);
  $("crop").hidden = at === "around" || at === "turn";
}
/** By how many patterns the screen's colours trail its codes, as filmed: a phone may draw the two by different paths. */
function trailing() {
  const share = (c) => { const l = c.map((v) => (v / 255) ** 2.2 + 1e-3), all = l[0] + l[1] + l[2]; return l.map((v) => v / all); }, f = data.frames, looks = [];
  for (const [filmed, issued] of [["screen", "rgb"], ["screen2", "rgb2"]]) f[filmed]?.forEach((c, i) => { const k = data.bounds?.[i]?.slot; if (c && k != null) looks.push([k, share(c), issued]); });
  if (looks.length < 40) return 0;
  const off = (by) => looks.reduce((sum, [k, c, issued]) => { const q = data.numbered.get(k - by), w = q && (q[issued] ?? q.rgb); return sum + (w ? share(w).reduce((s, v, j) => s + Math.abs(v - c[j]), 0) : 1); }, 0);
  const all = Array.from({ length: 13 }, (_, by) => off(by)); return all.indexOf(Math.min(...all));
}
// the video's own clock starts at its first frame
function drawScene(t) {
  if (!scene || !data.frames) return;
  // things move between two frames; the pattern is the one in the frame on screen
  const q = shownIn(data.frames.t[frame]), dark = !q || !((data.report.structural?.emitters ?? 7) & 1); // before the first pattern the screen is black, and so it is where its colours were off
  const tone = q && (data.numbered.get(q.index - (data.trailing ??= trailing())) ?? q);
  const zero = data.shape ? data.slots[0]?.t ?? 0 : data.frames.t[0]; // a rig's shape is timed from the first pattern
  if (data.rig) scene.without?.(rearGone() || Math.abs((data.second?.at?.[data.second.own?.[frameBack()] ?? -1] ?? data.frames.t[frame]) - data.frames.t[frame]) > 50); // two moments make no scene
  scene.draw((t - zero) / 1000, dark ? [[0, 0, 0], [0, 0, 0]] : tone.rgb && [tone.rgb, tone.rgb2 ?? tone.rgb].map((c) => c.map((v) => v / 255)), lag() / 1000, data.bounds?.[frame]?.slot != null && q ? (q.t - zero) / 1000 : null);
}

/* ---------- playback ---------- */

function drawOutline() {
  const f = data.frames, o = $("overlay"), q = f?.quad[frame];
  o.replaceChildren();
  if (!q) return;
  o.setAttribute("viewBox", `0 0 ${f.width} ${f.height}`);
  const d = [0, 1, 2, 3].map((i) => `${i ? "L" : "M"}${q[2 * i] * f.width} ${q[2 * i + 1] * f.height}`).join("") + "Z";
  o.append(stroke(d, "#000", 7), stroke(d, "#fff", 3));
}
function paint() {
  if (!data) return;
  const t = now();
  drawOutline(); drawNoise(); drawEdits(); drawProof(); drawPairs();
  const said = rests; rests = headline(t, performance.now(), said, video.paused ? 0 : 200);
  if (rests !== said) slow.forEach((f) => f(t));
  paints.forEach((p) => p(t));
  if (video.paused) { glides.forEach((g) => g(t)); if (wanted != null) headGlide?.(data.frames.t[wanted]); }
}
function toggle() { starved = false; if (video.paused) video.play().catch(() => {}); else video.pause(); }
// the frame actually on screen; currentTime runs ahead of it
function presented(_, meta) { shown = meta.mediaTime; if (video.paused) { take(); if (wanted === frame) wanted = null; paint(); settle(); } video.requestVideoFrameCallback(presented); }
/** Makes the frame on screen the one all else goes by; whether it was another. */
function take() {
  const f = Math.max(0, Math.min((data?.frames?.t.length ?? 1) - 1, Math.floor(shown == null ? video.currentTime * (data?.frames?.fps ?? 1) + 0.001 : shown * (data?.frames?.fps ?? 1) + 0.5)));
  if (f === frame) return false;
  frame = f; return true;
}
// the rear camera's own frame: the two can be apart for a moment
let shown2 = null;
// a phone that gets too warm drops this camera: its last picture is not shown for the rest
const rearGone = () => !!data?.second?.own && data.second.own[frameBack()] < 0;
function rearOff() {
  const off = rearGone();
  $("second").classList.toggle("off", off); $("second").querySelector(".tag").textContent = `${data?.rig ? "Right" : "Back"}${off ? ", no picture" : ""}`;
}
function presented2(_, meta) { shown2 = meta.mediaTime; rearOff(); if (video.paused) { drawEdits(); drawProof(); drawPairs(); if (data?.rig) drawScene(now()); } video2.requestVideoFrameCallback(presented2); }
const frameBack = () => (shown2 == null ? frame : Math.max(0, Math.min(data.frames.t.length - 1, Math.floor(shown2 * data.frames.fps + 0.5))));
// The rear video keeps step by running a little faster or slower. It jumps only to what has already arrived: a jump past that never catches up on a slow link.
function follow() {
  const off = video.currentTime - video2.currentTime;
  if (video2.seeking || video2.readyState < 3) return;
  const has = [...Array(video2.buffered.length).keys()].some((i) => video2.buffered.start(i) <= video.currentTime && video2.buffered.end(i) >= video.currentTime + 0.1);
  if (Math.abs(off) > 0.35 && has) video2.currentTime = video.currentTime;
  video2.playbackRate = Math.abs(off) < 0.02 ? 1 : Math.max(0.7, Math.min(1.5, 1 + off * 2));
  if (video2.paused) video2.play().catch(() => {});
}
// either one waiting for data holds both
let starved = false;
for (const v of [video, video2]) {
  v.addEventListener("waiting", () => { if (!video.paused && data?.second) { starved = true; video.pause(); } });
  v.addEventListener("canplay", () => { if (starved && video.readyState > 2 && video2.readyState > 2) { starved = false; video.play().catch(() => {}); } });
}
function tick() {
  requestAnimationFrame(tick); // first, so that nothing below can end it
  if (data?.frames && !video.paused) {
    const ts = data.frames.t;
    if (take()) { paint(); if (!video2.requestVideoFrameCallback) rearOff(); }
    // between video frames too, so the loop moves at the display's rate
    const q = Math.max(0, Math.min(ts.length - 1, video.currentTime * data.frames.fps)), k = Math.floor(q);
    glides.forEach((g) => g(ts[k] + (q - k) * ((ts[k + 1] ?? ts[k]) - ts[k])));
    if (data.second) follow();
  }
}
// the pictures get the height the graphs leave, but never less than two fifths of the window, and share the width
function fit() {
  if (matchMedia("(max-width: 720px), (max-height: 480px)").matches) return; // the stylesheet stacks them
  const high = ONE ? innerWidth * (innerWidth > 890 ? 0.7 : 1) : innerHeight; // a page makes its frame as tall as what's in it, so that height says nothing
  if (data?.rig) {
    // the scene between its two cameras, as they stood; upright pictures leave it the middle, wide ones stand above one another beside it
    const f = data.frames, shape = f ? f.width / f.height : 9 / 16, three = !$("head").hidden, wide = shape > 1 && three, space = $("stage").clientWidth, most = Math.min(Math.max(high * 0.4, high - $("evidence").offsetHeight - 74), high * 0.76);
    const tall = wide ? (most - 10) / 2 : Math.min(most, (space - (three ? 20 : 10)) / (2 * shape + (three ? 0.95 : 0)));
    $("stage").classList.toggle("beside", wide);
    $("stage").style.setProperty("--room", `${Math.round(tall)}px`); $("stage").style.setProperty("--both", `${Math.round(wide ? 2 * tall + 10 : tall)}px`);
    return;
  }
  const n = data?.second ? 2 : 1, space = $("stage").clientWidth - 10 * n, most = Math.max(high * 0.4, high - $("evidence").offsetHeight - 74), three = !$("head").hidden;
  const tall = Math.round(Math.min(most, space / (n * 9 / 16 + (three ? 9 / 16 : 0)), high * 0.72)), slim = tall * 9 / 16;
  $("stage").style.setProperty("--room", `${tall}px`);
  // the scene is a wide view: it takes what the videos leave
  $("stage").style.setProperty("--scene", `${Math.round(Math.max(slim, Math.min(tall * (data?.turned && (seenFrom === "turn" || !(data.scene || data.shape)) ? 9 / 16 : 1.35), space - n * slim)))}px`);
}

function drawAll() {
  paints = []; glides = []; slow.length = 0;
  drawTold(); kept = slow.length; drawEvidence(); glides.push(drawScene);
  // the clock has to be there before it can be given its room
  paint(); fit(); paint();
}
let asking = 0; // the newest wish to see something: what an older one brings is not shown
let leaving = null; // what is still being fetched for the recording shown stops when another is opened
async function open(sid) {
  leaving?.abort(); const { signal } = leaving = new AbortController(), mine = ++asking; pointed = null; $("loupe").hidden = true;
  $("browser").hidden = true; $("main").hidden = false;
  $("main").setAttribute("aria-busy", "true");
  if (!ONE && location.hash.slice(1) !== sid) history.pushState(null, "", `#${sid}`);
  scrollTo(0, 0);
  $("message").textContent = "";
  try {
    const r = await fetch(`${API}/${sid}${ONE ? "/data.json" : ""}`, { signal }), told = await r.json().catch(() => null);
    if (mine !== asking) return;
    if (!r.ok || !told) throw new Error(told?.detail ?? `the server answered ${r.status}`);
    data = told;
    scene?.close(); scene = null; $("scenemodes").replaceChildren(); $("head").hidden = true; // the last recording's
    frame = 0; wanted = null; rests = null; shown2 = null; starved = false; if (shown != null) shown = 0; rearOff();
    document.title = `${new Date(data.t0).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}, Alethes`;
    document.body.classList.toggle("rig", !!data.rig);
    for (const [id, word] of [["screen", data.rig ? "Left" : "Front"], ["second", data.rig ? "Right" : "Back"]]) $(id).querySelector(".tag").textContent = word;
    if (!data.frames) $("message").textContent = "No film of the front camera in this recording.";
    $("screen").hidden = !data.frames; $("second").hidden = !data.second; letPicturesGo(); pointed = null; pictureModes();
    if (data.second) video2.src = `${API}/${sid}/play2.mp4?v=${encodeURIComponent(data.stamp)}`; else { video2.removeAttribute("src"); video2.load(); }
    if (data.frames) {
      video.src = `${API}/${sid}/play.mp4?v=${encodeURIComponent(data.stamp)}`;
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
    } else { video.removeAttribute("src"); video.load(); }
    drawAll();
    $("main").setAttribute("aria-busy", "false");
    loadScene(sid, signal).catch((e) => { if (mine !== asking) return; $("head").hidden = true; console.error(e); });
  } catch (e) {
    if (mine !== asking) return;
    $("main").hidden = true;
    $("message").textContent = `This recording could not be shown: ${e.message}`;
    throw e;
  }
}

/* ---------- recordings ---------- */

const day = (ms) => !ms ? "Unknown date" : new Date(ms).toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" });
const verdict = (r) => (r.score.against ? h("span", { class: "against" }, "Looks fake") : h("span", {}, r.score.failed ? "Examination failed" : r.score.percent == null ? "Only timing checked" : `${r.score.percent}% validated`));
function drawBrowser() {
  const phone = list.filter((r) => r.source === "phone").sort((a, b) => b.recorded - a.recorded), rest = list.filter((r) => r.source !== "phone"), days = [...new Set(phone.map((r) => day(r.recorded)))];
  $("phone").replaceChildren(...(phone.length ? days.flatMap((d) => [h("h2", {}, d), h("div", { class: "cards" }, phone.filter((r) => day(r.recorded) === d).map((r) => h("button", { type: "button", class: "card", onclick: () => open(r.session) },
    r.ready ? h("img", { src: `${API}/${r.session}/poster.jpg`, alt: "", loading: "lazy" }) : h("div", { class: "empty" }, r.has_video ? "Preparing" : "No video"),
    h("strong", {}, clock(r.recorded).join(" ")), verdict(r))))]) : [h("p", { class: "sub" }, "None yet. Record one in the app and it appears here.")]));
  $("runs").replaceChildren(rest.length ? h("details", {}, h("summary", {}, `${rest.length} test runs`), h("div", { class: "scroll" }, h("table", {}, rest.map((r) => h("tr", {}, h("td", {}, h("button", { type: "button", onclick: () => open(r.session) }, r.title)), h("td", {}, new Date(r.recorded).toLocaleString()), h("td", {}, verdict(r))))))) : "");
  drawCompare();
}
const CHECKS = [["chain", "Signed chain"], ["window", "In time"], ["media", "Unaltered"], ["pattern", "Right pattern"], ["motion", "Moves with phone"], ["rigid", "Own reflection"]];
function drawCompare() {
  const best = new Map(), ran = (r) => Object.values(r.checks).filter((v) => v !== "none").length;
  for (const r of list) {
    if (r.source !== "simulated" || (r.checks.pattern === "none" && r.scenario !== "tamper-media")) continue;
    const id = `${r.scenario}/${r.situation}`;
    if (!best.has(id) || ran(r) > ran(best.get(id))) best.set(id, r);
  }
  const rows = [...best.values()].sort((a, b) => (b.honest === true) - (a.honest === true) || a.title.localeCompare(b.title)), fakes = rows.filter((r) => r.honest === false), caught = fakes.filter((r) => r.score.against).length;
  if (!fakes.length) return $("compare").replaceChildren();
  const mark = { pass: h("span", { class: "yes" }, "✓"), fail: h("span", { class: "no" }, "✕"), none: "–" };
  $("compare").replaceChildren(h("h2", {}, `${caught} of ${fakes.length} simulated attacks caught`), h("p", { class: "sub" }, "From a simulated phone, the newest full run of each. Attacks on real footage are still to be recorded."),
    h("div", { class: "scroll" }, h("table", {}, h("tr", {}, h("th", {}, "Attack"), CHECKS.map(([, n]) => h("th", {}, n)), h("th", {}, "Result")),
      rows.map((r) => h("tr", {}, h("td", {}, h("button", { type: "button", onclick: () => open(r.session) }, r.title), r.situation === "reflected" ? " (mirror)" : ""), CHECKS.map(([id]) => h("td", {}, typeof mark[r.checks[id]] === "string" ? "–" : mark[r.checks[id]].cloneNode(true))), h("td", {}, verdict(r)))))));
}
async function browse(anew = true) {
  leaving?.abort(); letPicturesGo(); const mine = ++asking; pointed = null; $("loupe").hidden = true; starved = false;
  video.pause(); tip();
  $("main").hidden = true; $("browser").hidden = false; $("message").textContent = "";
  document.title = "Alethes";
  if (location.hash) history.pushState(null, "", location.pathname + location.search);
  if (anew) scrollTo(0, 0);
  const got = await fetch(API).then((r) => r.json()).catch(() => null);
  if (mine !== asking) return;
  const same = !anew && got && JSON.stringify(got) === JSON.stringify(list);
  if (got) list = got; else $("message").textContent = "The examiner is not answering.";
  if (!same) {
    const unfolded = [...$("runs").querySelectorAll("details")].map((q) => q.open), at = scrollY;
    drawBrowser();
    if (!anew) { $("runs").querySelectorAll("details").forEach((q, i) => { q.open = !!unfolded[i]; }); scrollTo(0, at); }
  }
  clearTimeout(refresh);
  // soon while one is being prepared, else now and then for new ones
  refresh = setTimeout(() => $("main").hidden && browse(false), list.some((r) => r.source === "phone" && r.has_video && !r.ready) ? 6000 : 20000);
}

const dark = matchMedia("(prefers-color-scheme: dark)"), asked = new URLSearchParams(location.search).get("theme");
const theme = () => { document.documentElement.dataset.theme = asked ?? (dark.matches ? "dark" : "light"); if (data && !$("main").hidden) drawAll(); };
theme(); dark.addEventListener("change", theme);
$("all").onclick = () => browse();
$("stage").onclick = (e) => { if (e.target.id !== "head3d" && !e.target.closest(".modes") && !(noiseOn && e.target.closest("#screen"))) toggle(); };
let later = null;
/** What a map is told by; it may still be being made, so it is asked for again while `wants` holds */
async function fetched(key, file, wants) {
  if (data[key] !== undefined) return;
  const now = data; const sid = data.session; data[key] = null;
  const got = await fetch(`${API}/${sid}/${file}?stamp=${encodeURIComponent(data.stamp)}`, { signal: leaving?.signal }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (data !== now) return;
  data[key] = got ?? undefined; (data.missed ??= {})[key] = !got;
  drawNoise(); drawEdits(); drawProof(); drawPairs(); settle();
  if (!got && wants()) { clearTimeout(later); later = setTimeout(() => { if (data === now && wants()) fetched(key, file, wants); }, 5000); }
}
function pictureModes() {
  const lit = data.report.content?.rig?.scene?.stretches?.length, ofNoise = !lit && data.confidence, proof = lit || ofNoise ? [["proof", "Confidence"]] : [];
  const pairs = data.second && data.matches ? [["pairs", "Matches"]] : [];
  const both = (id) => { proofOn = id === "proof"; pairsOn = id === "pairs"; held = null; drawPairs(); if (pairsOn) fetched("pairs", "matches.json", () => pairsOn); drawProof(); if (proofOn && ofNoise) fetched("trust", "confidence.json", () => proofOn); };
  choices($("picturemodes2"), [["picture", "Input"], ...(data.second ? proof : []), ...pairs, ...(data.second && data.edits2 ? [["edits", "Detector"]] : [])], proofOn ? "proof" : pairsOn ? "pairs" : edits2On ? "edits" : "picture", (id) => { again(); both(id); if (proofOn || pairsOn) noiseOn = editsOn = false; edits2On = id === "edits"; pictureModes(); drawNoise(); drawEdits(); settle(); if (edits2On) fetched("tamper2", "tamper2.json", () => edits2On); });
  const ways = [["picture", "Input"], ...proof, ...pairs, ...(data.report.noise?.series?.states ? [["noise", "Noise"]] : []), ...(data.edits ? [["edits", "Detector"]] : [])];
  choices($("picturemodes"), ways, proofOn ? "proof" : pairsOn ? "pairs" : noiseOn ? "noise" : editsOn ? "edits" : "picture", (id) => {
    again(); both(id); if (proofOn || pairsOn) edits2On = false; noiseOn = id === "noise"; editsOn = id === "edits"; pointed = shownGrain = null; shownEdit = {};
    pictureModes(); drawNoise(); drawEdits(); settle();
    if (noiseOn) fetched("grain", "grain.json", () => noiseOn); else if (editsOn) fetched("tamper", "tamper.json", () => editsOn);
  });
}
$("screen").onpointerdown = $("screen").onpointermove = (e) => { const q = $("screen").getBoundingClientRect(); pointed = noiseOn && !e.target.closest(".modes") ? { x: (e.clientX - q.left) / q.width, y: (e.clientY - q.top) / q.height, cx: e.clientX, cy: e.clientY } : null; if (noiseOn) drawNoise(); };
["screen", "second"].forEach((id, back) => { $(id).addEventListener("pointermove", (e) => { if (pairsOn && data?.pairs) pointPair(e, back); }); $(id).addEventListener("pointerleave", () => { if (held) { held = null; drawPairs(); } }); });
const letGo = () => { if (pointed) { pointed = null; drawNoise(); } };
$("screen").onpointerleave = (e) => { if (e.pointerType !== "touch") letGo(); };
$("screen").onpointercancel = letGo; addEventListener("scroll", letGo, { passive: true });
document.querySelectorAll(".screen, #head").forEach((q) => snugAll.observe(q));
video.onplay = () => { wanted = null; video.loop = video2.loop = true; if (data?.second) video2.play().catch(() => {}); const b = $("play"); if (b) b.textContent = "Pause"; };
video.onpause = () => {
  video2.pause();
  if (shown != null && Math.abs(video.currentTime - shown) > 0.1) shown = null; // a busy page is told of its frames late
  if (!video.seeking) take();
  settle();
  paint(); const b = $("play"); if (b) b.textContent = "Play"; };
addEventListener("keydown", (e) => {
  if (!data?.frames || $("main").hidden || (e.target.tagName === "BUTTON" && !e.key.startsWith("Arrow"))) return; // a button in focus answers to the space bar itself
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (e.key === " ") { e.preventDefault(); toggle(); }
  if (step) { e.preventDefault(); video.pause(); const n = wanted ?? frame, back = !measured(false)?.length, on = !!measured(back)?.length; let to = n + step * (e.shiftKey ? 30 : 1); if (on) { to = n; for (let k = e.shiftKey ? 4 : 1; k; k--) to = stop(to, back, step); } seek(data.frames.t[Math.max(0, Math.min(data.frames.t.length - 1, to))]); }
});
addEventListener("resize", () => { clearTimeout(redraw); redraw = setTimeout(() => data && !$("main").hidden && drawAll(), 150); });
addEventListener("popstate", () => { const sid = location.hash.slice(1); if (sid) open(sid); else browse(); });
requestAnimationFrame(tick);
video.requestVideoFrameCallback?.(presented); video2.requestVideoFrameCallback?.(presented2);
if (ONE) { $("all").parentNode.hidden = true; open(ONE); } else if (location.hash.length > 1) open(location.hash.slice(1)); else browse();
