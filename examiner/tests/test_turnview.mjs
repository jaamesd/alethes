// Which picture and which view of the Turn film is shown. node test_turnview.mjs
import { pictureAt, viewAt } from "../viewer/turned.js";
let bad = 0;
const check = (ok, what) => { bad += !ok; console.log(ok ? "ok  " : "FAIL", what); };
const s = { turn: 13, views: 16 };
check(viewAt(-13, s) === 0 && viewAt(13, s) === 15 && viewAt(-99, s) === 0 && viewAt(99, s) === 15 && [7, 8].includes(viewAt(0, s)), "every angle has a view, and none lies outside the grid");
const t = [0, 0.1, 0.2, 2, 2.1];
check(pictureAt(-0.1, t) === 0 && pictureAt(0.14, t) === 1 && pictureAt(0.16, t) === 2 && pictureAt(5, t) === -1 && pictureAt(1, t) === -1 && pictureAt(1.9, t) === 3, "the nearest picture in time, and none where none was taken");
if (bad) process.exit(1);
