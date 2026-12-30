// The scene of a projector recording: numbers are unpacked as projector/stage.py packs them (projector/test_stage.py has the same ones).
import assert from "node:assert";
import { moments, steps } from "../viewer/stage.js";

assert.deepEqual([...steps(new Uint8Array([10, 3, 82, 87, 224, 0, 0, 2, 2, 34, 0, 0, 0, 0, 2]), 5, 1, 3)], [5, 3, 300, 0, 70000]);
// two moments of three numbers: 10 20 30, then 12 20 25
assert.deepEqual([...moments(new Uint8Array([20, 40, 60, 4, 0, 9, 0, 0, 0, 0, 0, 0]), 3, 2, 2)], [10, 20, 30, 12, 20, 25]);
assert.deepEqual([...moments(new Uint8Array([10, 20, 30, 2, 0, 251]), 3, 2, 1)], [10, 20, 30, 12, 20, 25]);
console.log("STAGE OK");
