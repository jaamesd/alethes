// Which side a scene is first seen from, and how far a mirror without a wall goes: node test_glass.mjs
import fs from "node:fs";

let bad = 0;
const check = (ok, what) => { bad += !ok; console.log(ok ? "ok  " : "FAIL", what); };
const text = fs.readFileSync(new URL("../viewer/scene.js", import.meta.url), "utf8");
const { better, inGlass, pane, reach, stand, strays } = await import(`data:text/javascript,${encodeURIComponent(text + "\nexport { stand, strays };")}`);

// a phone at the origin, a head 4 before it, a mirror 2 behind it
const n = 20, one = (v) => Array.from({ length: n }, () => v), phone = [1, 0, 0, 0], turned = [0, 0, 1, 0];
const s = {
  t: one(0).map((_, i) => i / 10), camera: "front", qc: one(phone), cc: one([0, 0, 0]), th: one([0, 0, 4]), down: [0, 1, 0], mirror: { normal: [0, 0, 1], d: -2 },
  cameras: [{ name: "front", size: [100, 200], lens: [100, 100, 50, 100] }],
};
const at = stand(s);
let r = 7;
const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
const room = (parts) => {
  const xyz = [], size = [];
  for (const [side, count, big] of parts) for (let i = 0; i < count; i++) { xyz.push(at.across.map((a, k) => a * side * (3 + 5 * rnd()) + at.ahead[k] * 9 + at.low[k] * (6 * rnd() - 3))); size.push([big, big, big, 1]); }
  return { rooms: xyz.length, xyz: Float32Array.from(xyz.flat()), size: Float32Array.from(size.flat()) };
};
const a = better(room([[1, 9000, 0.02]]), at), b = better(room([[-1, 9000, 0.02]]), at);
check(a === -b, "it is first seen from where the filmed part of the room lies behind the person");
check(better(room([[1, 9000, 0.02], [-1, 20000, 0.6]]), at) === a, "large pieces that fill what no camera saw do not count");
check(better(room([[1, 9000, 0.02], [-1, 900, 0.02]]), at) === a, "nor do a few here and there");

check(pane(s) === null, "a lens that never faced the mirror tells nothing of it");
const p = pane({ ...s, qc: one(turned) }), far = p.corner.map((x, i) => x + p.right[i] + p.down[i]);
check(Math.abs(Math.hypot(...p.right) - 2) < 1e-6 && Math.abs(Math.hypot(...p.down) - 4) < 1e-6 && Math.abs(p.corner[2] + 2) < 1e-6 && Math.abs(far[2] + 2) < 1e-6, "the glass goes as far as the lens saw of its plane");
check(pane({ ...s, qc: one(turned), phone_known: one(0) }) === null, "not where the phone's place is a guess");
check(pane({ ...s, qc: one(turned), mirror: null }) === null, "no mirror, no glass");
{
  const w = { ...s, qc: one(turned) }, size = (q) => Math.hypot(...q), mid = p.corner.map((c, i) => c + (p.right[i] + p.down[i]) / 2), way = p.right.map((c) => c / size(p.right));
  const at = mid.map((c, i) => c + way[i] * 0.3 * size(p.right)), q = pane({ ...w, mirror: { ...w.mirror, edges: [{ at, out: way }] } });
  check(Math.abs(size(q.right) - 0.8 * size(p.right)) < 1e-6 && Math.abs(size(q.down) - size(p.down)) < 1e-6 && q.known.join() === "0,0,1,0", "an edge that was filmed ends the glass on its own side, and on no other");
  const low = pane({ ...w, mirror: { ...w.mirror, edges: [{ at: mid.map((c, i) => c - p.down[i] * 0.3), out: p.down }] } });
  check(low.known.join() === "0,0,0,1" && Math.abs(size(low.down) - 0.2 * size(p.down)) < 1e-6, "also where it lies on the far side of the middle");
}
check(JSON.stringify(inGlass([0.5, 2, 0.1, 0])) === "[0.5,2,0.1,0]", "an older scene tells only how bright the glass was filmed");
check(JSON.stringify(inGlass([0.5, 2, 0.1, 0, 2, 1, 0.5, 1, 1, 0.5])) === "[[1,0.5,0.25],[2,2,1],0.1,0]", "a newer one how warm too, for room and person apart");
check(JSON.stringify(inGlass([0.5, 2, 0.1, 0, 2, 1, 0.5, 1, 1, 0.5, 0.4, 0.3, 0.2])) === "[[1,0.5,0.25],[2,2,1],0.1,0,[0.4,0.3,0.2]]", "and the newest has the body's own light last");
{
  const kinds = [[0.8, 0.5, 0.4], [0.06, 0.05, 0.05], [0.45, 0.45, 0.44]], of = [...Array(30).fill(0), ...Array(10).fill(1), 2]; // skin, hair, a piece of wall
  const made = (of, crown = of.length) => ({ rooms: 0, heads: of.length, crown, xyz: Float32Array.from(of.flatMap((_, i) => [0.001 * i, -0.6, 0])), size: new Float32Array(4 * of.length).fill(0.5), paint: Float32Array.from(of.flatMap((k) => [...kinds[k], 1])), facing: new Float32Array(4 * of.length) }), g = made(of), filled = made([...Array(4).fill(0), ...Array(12).fill(1)], 4);
  check(strays(filled) === 0, "hair that was filled in says nothing about what was filmed");
  const pale = made([...Array(12).fill(1), ...Array(4).fill(0)], 12);
  check(strays(pale) === 0 && pale.facing.every((v) => !v), "nor is it judged by it");
  check(strays(g) === 1 && g.facing[4 * 40 + 3] > 0.8, "grey among skin at the hairline is background, skin and hair are not");
}
{
  const wide = { ...s, mirror: undefined, person_seen: one(1), cc: one(0).map((_, i) => [4 * Math.sin((i / (n - 1) - 0.5) * 1.2), 0, 4 - 4 * Math.cos((i / (n - 1) - 0.5) * 1.2)]) }; // round the head, 34 degrees each way
  const near = (u, v, e = 0.05) => Math.abs(u - v) < e, q = reach(wide, at).yaw, still = reach(s, at).yaw;
  check(near(q[0], -0.95) && near(q[1], 0.95), "one may turn a little further than the phone went");
  check(near(still[0], -still[1], 1e-6) && still[1] > 0.42 && still[1] < 0.6, "and always to where the scene is first seen from, on both sides");
  check(reach({ ...wide, whole: true }, at).yaw[1] > 100, "a whole person can be walked round");
  const shy = reach({ ...wide, person_seen: wide.cc.map((c) => (Math.abs(c[0]) < 1 ? 1 : 0)) }, at).yaw;
  check(shy[1] < 0.65, "where the phone went without seeing the person does not count");
}
console.log("GLASS", bad ? `${bad} FAILED` : "OK");
process.exit(bad ? 1 : 0);
