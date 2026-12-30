// The whole scene as both cameras of a rig saw it: a surface from each, coloured by its own video as it plays. The right one only adds what the left one cannot see.
const VERTEX = `#version 300 es
in vec2 ray; in vec2 spot; in float a; in float b; uniform float mixed; uniform float top; uniform float near; uniform mat3 turn; uniform vec3 place; uniform mat4 view; out vec2 at;
void main() { float i = b > 0.0 && abs(a - b) < near ? mix(a, b, mixed) : a; vec3 p = turn * (vec3(ray, 1.0) / max(i * top, 0.001)) + place; at = spot; gl_Position = view * vec4(p, 1.0); }`;
const FRAGMENT = `#version 300 es
precision highp float; in vec2 at; uniform sampler2D film; uniform vec3 gain; out vec4 o;
void main() { o = vec4(texture(film, at).rgb * gain, 1.0); }`;
const LINE_V = `#version 300 es
in vec3 p; uniform mat4 view; void main() { gl_Position = view * vec4(p, 1.0); }`;
const LINE_F = `#version 300 es
precision highp float; uniform vec4 ink; out vec4 o; void main() { o = ink; }`;

const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b, k = 1) => a.map((v, i) => v + k * b[i]), dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
const middle = (v) => v.sort((a, b) => a - b)[v.length >> 1];

/** The moment nearest to t, whose surface is drawn, the one on the other side of t, and how far towards that one it is */
export function nearest(T, t) {
  let f = 0; while (f + 1 < T.length && T[f + 1] <= t) f++;
  const g = Math.min(T.length - 1, f + 1), mixed = g > f ? Math.max(0, Math.min(1, (t - T[f]) / (T[g] - T[f]))) : 0;
  const q = mixed > 0.5 ? { f: g, g: f, mixed: 1 - mixed } : { f, g, mixed };
  return { ...q, old: Math.abs(T[q.f] - t) > 0.25 }; // both cameras are needed for a distance: while one had stopped there is none
}

export async function openShape(canvas, url, _, signal) {
  const r = await fetch(`${url}/shape.bin`, { signal });
  if (!r.ok) return null;
  const buf = await r.arrayBuffer(), bytes = new Uint8Array(buf), nl = bytes.indexOf(10), head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, nl)));
  if (head.kind === "stage") return (await import("./stage.js")).openStage(canvas, head, buf, nl + 1);
  if (head.kind !== "room") return null;
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
  if (!gl) return null;
  const { cols: W, rows: R, t: T } = head, n = W * R, F = T.length, films = [document.getElementById("video"), document.getElementById("video2")];
  let o = nl + 1;
  const take = (Kind, count) => { const v = new Kind(buf.slice(o, o + count * Kind.BYTES_PER_ELEMENT)); o += count * Kind.BYTES_PER_ELEMENT; return v; };
  const eyes = head.cameras.map((c) => ({ ...c, ray: take(Float32Array, 2 * n), spot: take(Float32Array, 2 * n) }));
  for (const e of eyes) e.inv = take(Uint16Array, F * n);
  const pixel = 65534 / (head.focal * head.unit * head.top); // a step of one kept pixel between the pictures, in stored units

  const build = (v, f) => { const p = gl.createProgram(); for (const [kind, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s); } gl.linkProgram(p); return p; };
  const program = build(VERTEX, FRAGMENT), lines = build(LINE_V, LINE_F);
  gl.enable(gl.DEPTH_TEST);
  const spot = Object.fromEntries(["ray", "spot", "a", "b"].map((k) => [k, gl.getAttribLocation(program, k)])), uni = Object.fromEntries(["mixed", "top", "near", "turn", "place", "view", "gain"].map((k) => [k, gl.getUniformLocation(program, k)]));
  const fill = (data) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; };
  for (const e of eyes) {
    e.rays = fill(e.ray); e.spots = fill(e.spot); e.depth = fill(e.inv); e.faces = gl.createBuffer(); e.meshed = -1; e.count = 0;
    e.film = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, e.film);
    for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([40, 40, 40]));
  }
  // a surface ends where the distance jumps; a floor seen at a slant does not jump
  const list = new Uint32Array(6 * n);
  const mesh = (e, f) => {
    if (e.meshed === f) return;
    const v = e.inv.subarray(f * n, (f + 1) * n);
    let m = 0;
    for (let y = 0; y + 1 < R; y++) for (let x = 0; x + 1 < W; x++) {
      const p = y * W + x, a = v[p], b = v[p + 1], c = v[p + W], d = v[p + W + 1], far = Math.max(1.1 * pixel, 0.02 * a);
      if (!b || !c || Math.abs(b - c) > far) continue;
      if (a && Math.abs(a - b) < far && Math.abs(a - c) < far) { list[m++] = p; list[m++] = p + 1; list[m++] = p + W; }
      if (d && Math.abs(d - b) < far && Math.abs(d - c) < far) { list[m++] = p + 1; list[m++] = p + W; list[m++] = p + W + 1; }
    }
    e.count = m; e.meshed = f;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e.faces); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, list.subarray(0, m), gl.DYNAMIC_DRAW);
  };

  const put = (e, p) => add([0, 1, 2].map((i) => dot(e.turn[i], p)), e.place);
  // turn around whatever stands in the middle of the picture
  const some = [[], [], []], far = [], mid = (F >> 1) * n;
  for (let y = 0; y < R; y += 3) for (let x = 0; x < W; x += 3) {
    const i = y * W + x, v = eyes[0].inv[mid + i];
    if (!v) continue;
    const z = 65535 / (v * head.top), p = put(eyes[0], [eyes[0].ray[2 * i] * z, eyes[0].ray[2 * i + 1] * z, z]);
    far.push(z);
    if (Math.abs(x / W - 0.55) < 0.2 && Math.abs(y / R - 0.55) < 0.12) p.forEach((q, k) => some[k].push(q));
  }
  const centre = some[0].length ? some.map(middle) : [0, 0, 2], up = head.up, ahead = unit(sub([0, 0, 1], up.map((v) => v * up[2]))), side = cross(ahead, up);
  const start = () => ({ yaw: -0.2, up: 0.16, far: Math.hypot(...centre) * 1.28 });
  // the rig where it stands: each camera and, between them, the projector, with what it looks at
  const size = head.unit * 0.55, cone = (put, w, h) => { const c = [[-w, -h], [w, -h], [w, h], [-w, h]].map(([x, y]) => put([x * size, y * size, size])), a = put([0, 0, 0]); return c.flatMap((p, i) => [a, p, p, c[(i + 1) % 4]]); };
  const marks = [...eyes.flatMap((e) => cone((p) => put(e, p), 0.32, 0.57)), ...cone((p) => p, 0.6, 0.34)], marked = fill(new Float32Array(marks.flat()));

  let eye = start(), last = 0, closed = false, alone = false;
  const draw = (t) => {
    if (closed) return;
    last = t;
    const { f, g, mixed, old } = nearest(T, t);
    const w = Math.round(canvas.clientWidth * devicePixelRatio), H = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!w || !H) return;
    if (canvas.width !== w || canvas.height !== H) { canvas.width = w; canvas.height = H; }
    const back = add(ahead.map((v) => v * Math.cos(eye.yaw)), side, Math.sin(eye.yaw)), from = add(add(centre, back, -eye.far * Math.cos(eye.up)), up, eye.far * Math.sin(eye.up));
    const z = unit(sub(centre, from)), x = unit(cross(z, up)), y = cross(z, x), a = w / H, s = 1.75 * Math.min(1, a / 0.8), N = 0.03, Z = 200;
    const rows = [[...x.map((v) => (v * s) / a), 0], [...y.map((v) => -v * s), 0], [...z.map((v) => (v * (Z + N)) / (Z - N)), 0], [...z, 0]];
    rows.forEach((q) => { q[3] = -dot(q, from); }); rows[2][3] -= (2 * Z * N) / (Z - N);
    const view = new Float32Array(rows.flat());
    gl.viewport(0, 0, w, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(program); gl.uniformMatrix4fv(uni.view, true, view); gl.uniform1f(uni.mixed, mixed); gl.uniform1f(uni.top, head.top); gl.uniform1f(uni.near, (4 * pixel) / 65535);
    eyes.forEach((e, k) => {
      if (old || (k && alone)) return; // the right camera had stopped: its film only repeats the last picture
      mesh(e, f);
      gl.bindTexture(gl.TEXTURE_2D, e.film);
      if (films[k].readyState > 1) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, films[k]);
      const feed = (name, buffer, size, type, norm, at) => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(spot[name]); gl.vertexAttribPointer(spot[name], size, type, norm, 0, at); };
      feed("ray", e.rays, 2, gl.FLOAT, false, 0); feed("spot", e.spots, 2, gl.FLOAT, false, 0); feed("a", e.depth, 1, gl.UNSIGNED_SHORT, true, f * n * 2); feed("b", e.depth, 1, gl.UNSIGNED_SHORT, true, g * n * 2);
      gl.uniformMatrix3fv(uni.turn, true, new Float32Array(e.turn.flat())); gl.uniform3fv(uni.place, e.place); gl.uniform3fv(uni.gain, e.gain);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e.faces); gl.drawElements(gl.TRIANGLES, e.count, gl.UNSIGNED_INT, 0);
    });
    gl.useProgram(lines); for (let i = 0; i < 4; i++) gl.disableVertexAttribArray(i);
    const p = gl.getAttribLocation(lines, "p"), ink = getComputedStyle(canvas).color.match(/[\d.]+/g).slice(0, 3).map((v) => v / 255);
    gl.bindBuffer(gl.ARRAY_BUFFER, marked); gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(lines, "view"), true, view); gl.uniform4f(gl.getUniformLocation(lines, "ink"), ...ink, 1); gl.drawArrays(gl.LINES, 0, marks.length);
  };
  const again = () => draw(last), clamp = (v, a, b) => Math.max(a, Math.min(b, v)), reach = middle(far) * 4;
  canvas.setAttribute("aria-label", "The whole scene in 3D, from both cameras, with the rig where it stood. Drag to turn, pinch or scroll to come closer, double-click to go back.");
  canvas.onpointerdown = (e) => canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove = (e) => { if (!e.buttons) return; eye.yaw -= e.movementX * 0.006; eye.up = clamp(eye.up + e.movementY * 0.006, -0.6, 1.5); again(); };
  canvas.onwheel = (e) => { e.preventDefault(); eye.far = clamp(eye.far * Math.exp(e.deltaY * 0.002), 0.15, reach); again(); };
  canvas.ondblclick = () => { eye = start(); again(); };
  const sized = new ResizeObserver(again); sized.observe(canvas);
  return { modes: ["around"], from() {}, draw, without(right) { alone = right; }, close() { closed = true; sized.disconnect(); gl.getExtension("WEBGL_lose_context")?.loseContext(); } };
}
