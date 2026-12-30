// The viewer's sorter: node test_order.mjs
import fs from "node:fs";

let bad = 0;
const check = (ok, what) => { bad += !ok; console.log(ok ? "ok  " : "FAIL", what); };
const text = fs.readFileSync(new URL("../viewer/scene.js", import.meta.url), "utf8"), from = text.indexOf("function sorter()"), body = text.slice(from, text.indexOf("\n}\n", from) + 2);
let got = null;
const box = {};
new Function("postMessage", "box", body.replace("onmessage =", "box.on =") + "; sorter();")((m) => { got = m; }, box);

let r = 1;
const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647, n = 60000, xyz = new Float32Array(3 * n);
// a wall 20 face widths off, 4 mm thick, and a finger right before the lens, which takes most of the range
for (let i = 0; i < n; i++) xyz.set([rnd() * 20 - 10, rnd() * 20 - 10, i < 100 ? 0.06 + 0.01 * rnd() : 20 + 0.03 * rnd()], 3 * i);
box.on({ data: { xyz, follow: new Float32Array(n), grip: new Float32Array(n), rooms: n, heads: n } });
const z = [0, 0, 1, 0];
box.on({ data: { planes: [z, z, z], phone: 1, order: new Uint32Array(n) } });
const far = [...got.order].map((i) => xyz[3 * i + 2]);
check(new Set(got.order).size === n, "every piece is drawn once");
check(far.every((d, k) => !k || d <= far[k - 1] + 1e-5), "the further is drawn first, though they lie a hundredth of a millimetre apart");
check(got.split === n - 100, "what is nearer than the phone is told apart");
console.log("ORDER", bad ? `${bad} FAILED` : "OK");
process.exit(bad ? 1 : 0);
