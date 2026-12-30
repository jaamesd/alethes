// A projector recording as a scene with depth: the still room as surfaces, the person as one that moves, both coloured by the films as they play. Made by projector/stage.py.
import { nearest } from "./rig.js";

const CAMERA = `uniform mat3 R[2]; uniform vec3 at[2]; uniform vec4 lens[2]; uniform vec4 bend[2]; uniform float bend6[2]; uniform vec2 size; uniform vec2 part[2]; uniform mat3 turn[2]; uniform vec3 place[2]; uniform vec2 mid[2]; uniform vec4 box[2]; uniform float f;
uniform sampler2D film0; uniform sampler2D film1; uniform sampler2D edge0; uniform sampler2D edge1; uniform sampler2D next0; uniform sampler2D next1; uniform float mixed; uniform float light; uniform vec3 gain; uniform vec3 shade;
vec2 spot(int k, vec3 p) { vec3 q = R[k] * p + at[k]; vec2 x = q.xy / q.z; float r = dot(x, x), b = 1.0 + r * (bend[k].x + r * (bend[k].y + r * bend6[k])); vec2 t = bend[k].zw;
  x = x * b + vec2(2.0 * t.x * x.x * x.y + t.y * (r + 2.0 * x.x * x.x), t.x * (r + 2.0 * x.y * x.y) + 2.0 * t.y * x.x * x.y); x = (x * lens[k].xy + lens[k].zw + 0.5) / size; x.x = (x.x - part[k].x) / (part[k].y - part[k].x); return x; }
vec3 seen(int k, vec3 p) { return k == 0 ? texture(film0, spot(0, p)).rgb : texture(film1, spot(1, p)).rgb * gain; }
vec2 pixel(int k, vec3 p) { vec3 q = transpose(turn[k]) * (p - place[k]); return q.xy / q.z * f + mid[k]; }
// pixels inside the person's outline, less than nothing outside
float inner(int k, vec2 p) { vec2 u = (p - box[k].xy) / box[k].zw; if (any(lessThan(u, vec2(0.0))) || any(greaterThan(u, vec2(1.0)))) return -16.0;
  float v = k == 0 ? mix(texture(edge0, u).r, texture(next0, u).r, mixed) : mix(texture(edge1, u).r, texture(next1, u).r, mixed); return (v * 255.0 - 128.0) / 8.0; }
`;
const PLACE = `uniform mat3 turned; uniform vec3 placed; uniform vec2 middle; uniform float focal; uniform float fb; uniform float off; uniform mat4 view;
vec3 put(vec2 p, float d) { float z = fb / max(d - off, 1.0); return turned * vec3((p - middle) / focal * z, z) + placed; }`;
const ROOM_V = `#version 300 es
precision highp float; ${PLACE} in vec3 v; in float flag; out vec3 world; out vec2 own; out float both; out float glass;
void main() { world = put(v.xy, v.z); own = v.xy; both = mod(flag, 2.0); glass = floor(flag / 2.0); gl_Position = view * vec4(world, 1.0); }`;
const ROOM_F = `#version 300 es
precision highp float; ${CAMERA} uniform int k; uniform sampler2D plate; uniform vec2 whole; in vec3 world; in vec2 own; in float both; in float glass; out vec4 o;
void main() { vec3 still = texture(plate, own / whole).rgb * (k == 1 ? gain : vec3(1.0)), c;
  if (glass > 0.5) c = still;
  else { still *= shade; int j = 1 - k; float free = 1.0 - smoothstep(-9.0, -5.0, inner(k, own)), alike = both > 0.5 ? 1.0 - smoothstep(-9.0, -5.0, inner(j, pixel(j, world))) : 0.0; c = mix(mix(still, seen(j, world), alike), seen(k, world), free); }
  o = vec4(c * light, 1.0); }`;
const BACK_V = `#version 300 es
precision highp float; ${PLACE} in vec3 v; uniform vec2 whole; uniform vec4 ends; out vec2 u; out vec2 e; void main() { u = v.xy / whole; e = (v.xy - ends.xy) / ends.zw; gl_Position = view * vec4(put(v.xy, v.z), 1.0); }`;
const BACK_F = `#version 300 es
precision highp float; in vec2 u; in vec2 e; uniform sampler2D plate; uniform float light; uniform vec3 shade; out vec4 o;
void main() { vec2 q = min(e, 1.0 - e); o = vec4(texture(plate, clamp(u, 0.002, 0.998)).rgb * light * shade, smoothstep(0.0, 0.03, min(q.x, q.y))); }`;
const BODY_V = `#version 300 es
precision highp float; ${PLACE} in vec2 p; in float a; in float b; in float c; in float d; uniform float mixed; uniform float far; out vec3 world; out vec2 own;
void main() { own = p; world = put(p, mix(a, b, mixed) * 65535.0 / 32.0 - far * mix(c, d, mixed) * 255.0 / 16.0); gl_Position = view * vec4(world, 1.0); }`;
const BODY_F = `#version 300 es
precision highp float; ${CAMERA} uniform int k; uniform float far; in vec3 world; in vec2 own; out vec4 o;
vec3 facing(vec2 p) { return turn[k] * vec3((p - mid[k]) / f, 1.0); }
// behind what was seen: the colour of the spot before it, darker
void main() { float a = smoothstep(0.3, 1.7, inner(k, own)); if (a < 0.03) discard; vec3 p = far > 0.5 ? place[k] + facing(own) : world; o = vec4(seen(k, p) * light * (far > 0.5 ? 0.45 : 1.0), a); }`;
const LINE_V = `#version 300 es
in vec3 p; uniform mat4 view; void main() { gl_Position = view * vec4(p, 1.0); }`;
const LINE_F = `#version 300 es
precision highp float; uniform vec4 ink; out vec4 o; void main() { o = ink; }`;

const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b, k = 1) => a.map((v, i) => v + k * b[i]), dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), SIDES = ["left", "right"];

const inflate = async (bytes) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());

/** Numbers written as steps from one to the next, their bytes apart: n of them for each of `rows` lists */
export function steps(bytes, n, rows, wide) {
  const out = new Int32Array(n * rows);
  for (let r = 0; r < rows; r++) { let v = 0; const o = r * n * wide; for (let i = 0; i < n; i++) { let u = 0; for (let b = 0; b < wide; b++) u += bytes[o + b * n + i] * 2 ** (8 * b); v += (u >>> 1) ^ -(u & 1); out[r * n + i] = v; } }
  return out;
}

/** Pictures written as steps from one moment to the next: back to pictures */
export function moments(bytes, n, count, wide) {
  const out = wide === 2 ? new Uint16Array(n * count) : new Uint8Array(n * count), m = n * count;
  for (let f = 0; f < count; f++) for (let i = 0; i < n; i++) {
    const p = f * n + i, before = f ? out[p - n] : 0;
    if (wide === 2) { const u = bytes[p] | (bytes[m + p] << 8); out[p] = before + ((u >>> 1) ^ -(u & 1)); } else out[p] = before + bytes[p];
  }
  return out;
}

// Two cameras side by side saw nothing of the backs of things: further round, the scene comes apart.
const TURN = [-0.4, 0.06], TILT = [-0.05, 0.3];

export async function openStage(canvas, head, buf, start) {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
  if (!gl) return null;
  const part = (name) => { const [o, n] = head.parts[name]; return new Uint8Array(buf, start + o, n); }, open = (name) => inflate(part(name)), T = head.t, F = T.length, [W, H] = head.size;
  const films = [document.getElementById("video"), document.getElementById("video2")], cams = SIDES.map((s) => head.cameras[s]);
  const picture = async (name) => createImageBitmap(new Blob([part(name)], { type: "image/jpeg" }));
  const texture = (kind = gl.LINEAR) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, kind], [gl.TEXTURE_MAG_FILTER, kind]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; };
  const drawn = async (name) => { const im = await picture(name), t = texture(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im); return t; };
  const build = (v, f) => {
    const p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
    gl.linkProgram(p);
    const at = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; at[name.replace("[0]", "")] = gl.getUniformLocation(p, name); }
    return { p, at, spot: (name) => gl.getAttribLocation(p, name) };
  };
  const buffer = (data, kind = gl.ARRAY_BUFFER) => { const b = gl.createBuffer(); gl.bindBuffer(kind, b); gl.bufferData(kind, data, gl.STATIC_DRAW); return b; };
  const room = build(ROOM_V, ROOM_F), wall = build(BACK_V, BACK_F), body = build(BODY_V, BODY_F), lines = build(LINE_V, LINE_F);

  const surfaces = await Promise.all(SIDES.map(async (s) => {
    const [n, m] = head.parts[s], [v, t, flags] = await Promise.all([open(s + "_v"), open(s + "_t"), open(s + "_f")]), q = steps(v, n, 3, 3), xyz = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { xyz[3 * i] = q[i] / 16; xyz[3 * i + 1] = q[n + i] / 16; xyz[3 * i + 2] = q[2 * n + i] / 32; }
    return { xyz, corners: buffer(xyz), flags: buffer(flags), faces: buffer(new Uint32Array(steps(t, 3 * m, 1, 3)), gl.ELEMENT_ARRAY_BUFFER), count: 3 * m, plate: await drawn("plate_" + s) };
  }));
  const grid = (cols, rows) => { const t = new Uint32Array(6 * (cols - 1) * (rows - 1)); let k = 0; for (let y = 0; y + 1 < rows; y++) for (let x = 0; x + 1 < cols; x++) { const p = y * cols + x; t.set([p, p + cols, p + 1, p + 1, p + cols, p + cols + 1], k); k += 6; } return { faces: buffer(t, gl.ELEMENT_ARRAY_BUFFER), count: k }; };
  const { cols: bc, rows: br, x: bx, y: by } = head.back, far = new Uint16Array((await open("back")).buffer), fill = new Float32Array(3 * bc * br);
  for (let i = 0; i < bc * br; i++) { fill[3 * i] = bx[0] + ((bx[1] - bx[0]) * (i % bc)) / (bc - 1); fill[3 * i + 1] = by[0] + ((by[1] - by[0]) * Math.floor(i / bc)) / (br - 1); fill[3 * i + 2] = far[i] / 32; }
  const behind = { ...grid(bc, br), corners: buffer(fill), plate: await drawn("backs") };
  const people = await Promise.all(SIDES.map(async (s, k) => {
    const b = cams[k].box, n = b.cols * b.rows, spots = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) { spots[2 * i] = b.x + (i % b.cols) * b.grid; spots[2 * i + 1] = b.y + Math.floor(i / b.cols) * b.grid; }
    const deep = head.parts["deep_" + s] ? moments(await open("deep_" + s), n, F, 1) : null, depth = moments(await open("depth_" + s), n, F, 2), edge = moments(await open("edge_" + s), b.mcols * b.mrows, F, 1), textures = [texture(), texture()];
    return { ...grid(b.cols, b.rows), spots: buffer(spots), depth, deep, near: gl.createBuffer(), after: gl.createBuffer(), hind: gl.createBuffer(), hinder: gl.createBuffer(), edge, textures, n, cells: b.mcols * b.mrows, held: [-1, -1], b };
  }));
  const film = films.map(() => { const t = texture(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([20, 20, 20])); return t; });
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  const hold = (p, j, f) => {
    if (p.held[j] === f) return;
    p.held[j] = f;
    gl.bindBuffer(gl.ARRAY_BUFFER, j ? p.after : p.near); gl.bufferData(gl.ARRAY_BUFFER, p.depth.subarray(f * p.n, (f + 1) * p.n), gl.DYNAMIC_DRAW);
    if (p.deep) { gl.bindBuffer(gl.ARRAY_BUFFER, j ? p.hinder : p.hind); gl.bufferData(gl.ARRAY_BUFFER, p.deep.subarray(f * p.n, (f + 1) * p.n), gl.DYNAMIC_DRAW); }
    gl.bindTexture(gl.TEXTURE_2D, p.textures[j]); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, p.b.mcols, p.b.mrows, 0, gl.RED, gl.UNSIGNED_BYTE, p.edge.subarray(f * p.cells, (f + 1) * p.cells));
  };
  const flat = (m) => new Float32Array(m.flat()), both = (read) => new Float32Array(cams.flatMap(read));
  const ends = (b) => [b.x - b.fine / 2, b.y - b.fine / 2, b.mcols * b.fine, b.mrows * b.fine];
  const use = (q, k, view, mixed) => {
    gl.useProgram(q.p);
    const u = q.at, c = cams[k];
    gl.uniformMatrix4fv(u.view, true, view); gl.uniformMatrix3fv(u.turned, true, flat(c.turn)); gl.uniform3fv(u.placed, c.place); gl.uniform2fv(u.middle, c.c); gl.uniform1f(u.focal, head.f); gl.uniform1f(u.fb, head.f * head.unit); gl.uniform1f(u.off, head.off); gl.uniform1f(u.light, 1.35); if (u.shade) gl.uniform3fv(u.shade, head.shade); if (u.ends) gl.uniform4f(u.ends, bx[0], by[0], bx[1] - bx[0], by[1] - by[0]);
    if (u.whole) gl.uniform2f(u.whole, W, H);
    if (!u.R) return;
    gl.uniformMatrix3fv(u.R, true, both((a) => a.R.flat())); gl.uniform3fv(u.at, both((a) => a.at)); gl.uniform4fv(u.lens, both((a) => [a.K[0][0], a.K[1][1], a.K[0][2], a.K[1][2]])); gl.uniform4fv(u.bend, both((a) => a.dist.slice(0, 4))); gl.uniform1fv(u.bend6, both((a) => [a.dist[4]])); gl.uniform2fv(u.size, c.film); gl.uniform2fv(u.part, both((a) => a.window ?? [0, 1]));
    if (u.turn) { gl.uniformMatrix3fv(u.turn, true, both((a) => a.turn.flat())); gl.uniform3fv(u.place, both((a) => a.place)); gl.uniform2fv(u.mid, both((a) => a.c)); gl.uniform1f(u.f, head.f); }
    gl.uniform4fv(u.box, both((a) => ends(a.box))); gl.uniform1f(u.mixed, mixed); gl.uniform3fv(u.gain, head.gain); gl.uniform1i(u.k, k);
    [["film0", film[0]], ["film1", film[1]], ["edge0", people[0].textures[0]], ["edge1", people[1].textures[0]], ["next0", people[0].textures[1]], ["next1", people[1].textures[1]]].forEach(([name, t], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); if (u[name]) gl.uniform1i(u[name], i); });
  };
  const feed = (at, b, n, kind, norm) => { if (at < 0) return; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, n, kind, norm, 0, 0); }, rest = () => { for (let i = 0; i < 6; i++) gl.disableVertexAttribArray(i); };
  const plated = (q, t) => { gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(q.at.plate, 6); };

  // turn around the person, with the room to both sides
  const put = (k, x, y, d) => { const c = cams[k], z = (head.f * head.unit) / (d - head.off), p = [((x - c.c[0]) / head.f) * z, ((y - c.c[1]) / head.f) * z, z]; return add([0, 1, 2].map((i) => dot(c.turn[i], p)), c.place); };
  const some = [[], [], []], l = people[0], half = F >> 1;
  for (let y = 0; y < l.b.mrows; y += 4) for (let x = 0; x < l.b.mcols; x += 4) if (l.edge[half * l.cells + y * l.b.mcols + x] > 150) {
    const X = l.b.x + x * l.b.fine, Y = l.b.y + y * l.b.fine, i = Math.min(l.b.rows - 1, Math.round((y * l.b.fine) / l.b.grid)) * l.b.cols + Math.min(l.b.cols - 1, Math.round((x * l.b.fine) / l.b.grid));
    put(0, X, Y, l.depth[half * l.n + i] / 32).forEach((v, j) => some[j].push(v));
  }
  let centre = some[0].length ? some.map((v) => v.sort((a, b) => a - b)[v.length >> 1]) : [0, 0, 1.5], half0 = put(0, (bx[0] + bx[1]) / 2, H / 2, (head.f * head.unit) / centre[2] + head.off);
  centre[0] = 0.35 * centre[0] + 0.65 * half0[0];
  const up = head.up, ahead = [0, 0, 1], side = cross(ahead, up);
  const begin = () => ({ yaw: -0.22, up: 0.1, zoom: 1 });
  const seenFrom = (yaw, tilt) => { const back = add(ahead.map((v) => v * Math.cos(yaw)), side, Math.sin(yaw)), z = unit(add(back.map((v) => v * Math.cos(tilt)), up, -Math.sin(tilt))), x = unit(cross(z, up)); return [x, cross(z, x), z]; };
  const spread = surfaces.flatMap((e, k) => { const l = [], step = 3 * Math.max(1, Math.round(e.xyz.length / 9000)); for (let i = 0; i < e.xyz.length; i += step) l.push(sub(put(k, e.xyz[i], e.xyz[i + 1], e.xyz[i + 2]), centre)); return l; });
  // near enough to fill the pane, far enough that no way it can be turned cuts it off
  const reach = (across, upright) => Math.max(...[TURN[0], -0.22, TURN[1]].map((yaw) => { const [x, y, z] = seenFrom(yaw, 0.1), need = spread.map((q) => Math.max(Math.abs(dot(x, q)) / across, Math.abs(dot(y, q)) / upright) - dot(z, q)).sort((a, b) => a - b); return need[Math.floor(need.length * 0.995)]; }));
  // the axis it turns around stays where it is, only the height is moved to the middle of what is shown
  { const far = reach(0.6, 0.55), [, y, z] = seenFrom(-0.22, 0.1), h = spread.map((q) => dot(y, q) / (dot(z, q) + far)).sort((a, b) => a - b), off = ((h[Math.floor(h.length * 0.003)] + h[Math.floor(h.length * 0.997)]) / 2) * far; centre = add(centre, up, -off); spread.forEach((q, i) => { spread[i] = add(q, up, off); }); }
  const span = head.unit * 0.55, cone = (put, w, h) => { const c = [[-w, -h], [w, -h], [w, h], [-w, h]].map(([x, y]) => put([x * span, y * span, span])), a = put([0, 0, 0]); return c.flatMap((p, i) => [a, p, p, c[(i + 1) % 4]]); };
  const marks = [...cams.flatMap((c) => cone((p) => add([0, 1, 2].map((i) => dot(c.turn[i], p)), c.place), 0.57, 0.32)), ...cone((p) => p, 0.6, 0.34)], marked = buffer(new Float32Array(marks.flat()));

  let eye = begin(), fitted = null, last = 0, closed = false, alone = false;
  const draw = (t) => {
    if (closed) return;
    last = t;
    const { f, g, mixed } = nearest(T, t), w = Math.round(canvas.clientWidth * Math.min(2, devicePixelRatio)), h = Math.round(canvas.clientHeight * Math.min(2, devicePixelRatio));
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const a = w / h, s = 1.75 * Math.min(1, a / 0.8);
    if (fitted?.a !== a) fitted = { a, far: reach((0.97 * a) / s, 0.97 / s) };
    const far = fitted.far * eye.zoom, [x, y, z] = seenFrom(eye.yaw, eye.up), from = add(centre, z, -far), N = 0.05, Z = 60;
    const rows = [[...x.map((v) => (v * s) / a), 0], [...y.map((v) => -v * s), 0], [...z.map((v) => (v * (Z + N)) / (Z - N)), 0], [...z, 0]];
    rows.forEach((q) => { q[3] = -dot(q, from); }); rows[2][3] -= (2 * Z * N) / (Z - N);
    const view = new Float32Array(rows.flat());
    films.forEach((v, k) => { gl.bindTexture(gl.TEXTURE_2D, film[k]); if (v?.readyState > 1) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, v); });
    people.forEach((p) => { hold(p, 0, f); hold(p, 1, g); });
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    surfaces.forEach((e, k) => {
      if (k && alone) return;
      use(room, k, view, mixed); plated(room, e.plate);
      if (k) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(2, 8); }
      feed(room.spot("v"), e.corners, 3, gl.FLOAT, false); feed(room.spot("flag"), e.flags, 1, gl.UNSIGNED_BYTE, false);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e.faces); gl.drawElements(gl.TRIANGLES, e.count, gl.UNSIGNED_INT, 0); rest();
    });
    use(wall, 0, view, mixed); plated(wall, behind.plate); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(4, 16); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    feed(wall.spot("v"), behind.corners, 3, gl.FLOAT, false); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, behind.faces); gl.drawElements(gl.TRIANGLES, behind.count, gl.UNSIGNED_INT, 0); rest(); gl.disable(gl.POLYGON_OFFSET_FILL);
    // the left film shows the person, the right one what it adds at the side
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const drawBody = (k, far) => {
      const p = people[k];
      use(body, k, view, mixed); gl.uniform1f(body.at.far, far);
      feed(body.spot("p"), p.spots, 2, gl.FLOAT, false); feed(body.spot("a"), p.near, 1, gl.UNSIGNED_SHORT, true); feed(body.spot("b"), p.after, 1, gl.UNSIGNED_SHORT, true);
      if (far) { feed(body.spot("c"), p.hind, 1, gl.UNSIGNED_BYTE, true); feed(body.spot("d"), p.hinder, 1, gl.UNSIGNED_BYTE, true); }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.faces); gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0); rest();
    };
    if (people[0].deep) drawBody(0, 1);
    if (!alone) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(6, 400); drawBody(1, 0); gl.disable(gl.POLYGON_OFFSET_FILL); }
    drawBody(0, 0);
    gl.disable(gl.BLEND); gl.useProgram(lines.p); gl.uniformMatrix4fv(lines.at.view, true, view);
    const ink = (getComputedStyle(canvas).color.match(/[\d.]+/g) ?? [128, 128, 128]).slice(0, 3).map((v) => v / 255);
    gl.uniform4f(lines.at.ink, ...ink, 1); feed(lines.spot("p"), marked, 3, gl.FLOAT, false); gl.drawArrays(gl.LINES, 0, marks.length); rest();
  };
  const again = () => draw(last), held = new Map();
  // inside another page, scrolling belongs to that page
  const inside = self !== top;
  canvas.style.touchAction = inside ? "pan-y" : "none"; canvas.onmousedown = (e) => e.preventDefault();
  canvas.setAttribute("aria-label", "The whole scene in 3D, from both cameras, with the rig where it stood. Drag to turn, pinch or scroll to come closer, double-click to go back.");
  const apart = () => { const [p, q] = [...held.values()]; return Math.hypot(p[0] - q[0], p[1] - q[1]); }, nearer = (k) => { eye.zoom = clamp(eye.zoom * k, 0.3, 2); };
  canvas.onpointerdown = (e) => { canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, [e.clientX, e.clientY]); };
  canvas.onpointerup = canvas.onpointercancel = (e) => held.delete(e.pointerId);
  canvas.onpointermove = (e) => {
    const p = held.get(e.pointerId);
    if (!p) return;
    const before = held.size === 2 ? apart() : 0;
    held.set(e.pointerId, [e.clientX, e.clientY]);
    if (held.size === 2) nearer(before / Math.max(1, apart()));
    else { eye.yaw = clamp(eye.yaw - (e.clientX - p[0]) * 0.003, ...TURN); eye.up = clamp(eye.up + (e.clientY - p[1]) * 0.003, ...TILT); }
    again();
  };
  canvas.onwheel = (e) => { if (inside && !e.ctrlKey) return; e.preventDefault(); nearer(Math.exp(e.deltaY * 0.002)); again(); };
  canvas.ondblclick = () => { eye = begin(); again(); };
  const sized = new ResizeObserver(again); sized.observe(canvas);
  return { modes: ["around"], from() {}, draw, look(q) { eye = { ...eye, ...q }; again(); }, without(right) { alone = right; }, close() { closed = true; sized.disconnect(); gl.getExtension("WEBGL_lose_context")?.loseContext(); } };
}
