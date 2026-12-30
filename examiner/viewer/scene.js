// Draws scene.json and scene.bin, made by scene3d.py: the room and the person as coloured Gaussians, with the phone
// that filmed them, seen from a fixed place in the room that can be moved around them. The placing here is Scene.placed() there.


// quaternions are w, x, y, z
const mul = ([a, b, c, d], [e, f, g, h]) => [a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g, a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e];
const unit = (q) => { const n = Math.hypot(...q); return q.map((v) => v / n); };
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
const slerp = (a, b, k) => unit(mix(a, dot(a, b) < 0 ? b.map((v) => -v) : b, k));
const rows = ([w, x, y, z]) => [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
const apply = (m, v) => m.map((r) => dot(r, v));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const quaternion = (m) => {
  const w = Math.sqrt(Math.max(0, 1 + m[0][0] + m[1][1] + m[2][2])) / 2;
  if (w > 0.1) return unit([w, (m[2][1] - m[1][2]) / (4 * w), (m[0][2] - m[2][0]) / (4 * w), (m[1][0] - m[0][1]) / (4 * w)]);
  const i = [0, 1, 2].reduce((a, k) => (m[k][k] > m[a][a] ? k : a), 0), j = (i + 1) % 3, k = (i + 2) % 3, r = Math.sqrt(Math.max(0, 1 + m[i][i] - m[j][j] - m[k][k])), out = [(m[k][j] - m[j][k]) / (2 * r), 0, 0, 0];
  out[1 + i] = r / 2; out[1 + j] = (m[j][i] + m[i][j]) / (2 * r); out[1 + k] = (m[k][i] + m[i][k]) / (2 * r);
  return unit(out);
};
const mixed = (a, p, b, q) => a.map((v, i) => p * v + q * b[i]);
const left = (v, m) => [0, 1, 2].map((j) => v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j]);

const VERTEX = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D where, size, turn, paint, shapes, facing, lamps; uniform mat3 shone; uniform vec4 lamp, wall;
uniform vec4 qc, qh, qt, qg; uniform vec3 cc, th, tt, tg; uniform vec2 arm;
uniform float coef[SHAPES]; uniform vec3 gain[3], lift[3];
uniform vec4 lens; uniform vec2 film; uniform float px, there, metre; uniform int rooms, heads, backs, crown;
uniform sampler2D nodes; uniform ivec2 rows; uniform float between, aside; uniform ivec2 held;
in vec2 corner; in uint id;
out vec2 at; out vec4 colour;
mat3 mat(vec4 q) { float w = q.x, x = q.y, y = q.z, z = q.w; return mat3(1. - 2. * (y * y + z * z), 2. * (x * y + w * z), 2. * (x * z - w * y), 2. * (x * y - w * z), 1. - 2. * (x * x + z * z), 2. * (y * z + w * x), 2. * (x * z + w * y), 2. * (y * z - w * x), 1. - 2. * (x * x + y * y)); }
void main() {
  int i = int(id); ivec2 t = ivec2(i & 1023, i >> 10);
  vec4 a = texelFetch(where, t, 0), s = texelFetch(size, t, 0), c = texelFetch(paint, t, 0);
  vec3 x = a.xyz; mat3 r = mat(texelFetch(turn, t, 0)); int who = i < rooms ? 0 : 1;
  gl_Position = vec4(0, 0, 2, 1);
  mat3 bent = mat3(1.); float fill = 1.;
#ifdef NODES
  if (i >= backs || (i >= crown && i < heads)) s.w *= aside; // what fills a head no camera saw from the side
  if (i >= heads) { // four small rigid pieces of the body carry each piece, by how near it lies to them at rest
    int j = i - rooms, k = j % 170; vec4 ni = texelFetch(shapes, ivec2(SHAPES * k, j / 170), 0), nw = texelFetch(shapes, ivec2(SHAPES * k + 1, j / 170), 0), whole = vec4(0); vec3 y = vec3(0);
    for (int n = 0; n < 4; n++) {
      int m = 2 * int(ni[n]); vec4 q = normalize(mix(texelFetch(nodes, ivec2(m, rows.x), 0), texelFetch(nodes, ivec2(m, rows.y), 0), between));
      vec3 to = mix(texelFetch(nodes, ivec2(m + 1, rows.x), 0).xyz, texelFetch(nodes, ivec2(m + 1, rows.y), 0).xyz, between), rest = texelFetch(nodes, ivec2(m + 1, textureSize(nodes, 0).y - 1), 0).xyz;
      y += nw[n] * (mat(q) * (x - rest) + to); whole += nw[n] * q * (dot(q, whole) < 0. ? -1. : 1.);
      fill += aside * nw[n] * (texelFetch(nodes, ivec2(m, textureSize(nodes, 0).y - 1), 0).x - 1.); // seen from aside, an arm filmed in its own shade is lit a little
    }
    x = y; bent = mat(normalize(whole)); r = bent * r;
    int parts = int(c.w + .5); s.w *= mix(float((parts >> (2 * held.x)) & 3), float((parts >> (2 * held.y)) & 3), between) / 3.; // the arms differ from hold to hold
  }
#endif
  if (who == 1 && i < heads) {
    int j = i - rooms, k = j % 170;
    for (int n = 0; n < SHAPES; n++) x += coef[n] * texelFetch(shapes, ivec2(k * SHAPES + n, j / 170), 0).xyz;
    vec3 rest = x; vec4 q = normalize(mix(qh, qt, a.w));
    x = mix(mat(qh) * x + th, mat(qt) * x + tt, a.w);
    if (c.w > 0.) { // the arm that holds the phone goes partly with it, and only while it is held that way
      if (floor(c.w) != arm.x || arm.y <= 0.) return;
      float g = fract(c.w) / .99; s.w *= arm.y;
      x = mix(x, mat(qg) * rest + tg, g); q = normalize(mix(q, dot(q, qg) < 0. ? -qg : qg, g));
    }
    r = mat(q) * r; bent = mat(qh);
  }
  vec3 from = x - lamp.xyz;
  float past = who == 0 ? smoothstep(-.06, .06, dot(x, wall.xyz) - wall.w) : 1.; if (past <= 0.) return; // a soft edge: pieces fade, they do not pop
  // a surface filmed from one side only is not shown from the other
  vec3 way = normalize(cc - x); if (who == 1) way = transpose(bent) * way;
  vec4 f = texelFetch(facing, t, 0); float from_it = dot(way, f.xyz) - f.w, shown = smoothstep(FALL, from_it);
#ifdef NODES
  if (i >= heads) shown = smoothstep(mix(-.35, -.9, aside), mix(0., -.5, aside), from_it); // a limb is round: its rim, seen a little from behind, closes it
#endif
  if (shown <= 0.) return;
  mat3 rc = mat(qc);
  x = rc * (x - cc);
  if (x.z < .05) return;
  if (metre > 0. && i >= heads) { s.w *= smoothstep(.08, .13, x.z / metre); if (s.w <= 0.) return; } // a finger right before the lens would veil the whole picture
  mat3 m = rc * r; m[0] *= s.x; m[1] *= s.y; m[2] *= s.z;
  // a piece far beside the picture is flattened as if at its edge, as in training: else it smears across all of it
  vec2 edge = .65 * film / lens.xy, slant = clamp(x.xy / x.z, -edge, edge);
  vec3 u = vec3(lens.x / x.z, 0, -lens.x * slant.x / x.z), v = vec3(0, lens.y / x.z, -lens.y * slant.y / x.z);
  vec3 mu = u * m, mv = v * m;
  float A = dot(mu, mu) + px, B = dot(mu, mv), D = dot(mv, mv) + px;
  float mid = .5 * (A + D), off = length(vec2(.5 * (A - D), B)), l1 = mid + off, l2 = max(mid - off, .5 * px);
  s.w *= 1. - smoothstep(1., 1.15, 3. * sqrt(l1) / max(film.x, film.y)); if (s.w <= 0.) return; // nor were pieces wider than the picture drawn in training
  vec2 e = abs(B) > 1e-6 ? normalize(vec2(B, l1 - A)) : (A >= D ? vec2(1, 0) : vec2(0, 1));
  vec2 p = vec2(lens.x * x.x / x.z + lens.z, lens.y * x.y / x.z + lens.w);
  float reach = 3. * sqrt(min(l1, 4e5));
  if (p.x < -reach || p.y < -reach || p.x > film.x + reach || p.y > film.y + reach) return;
  at = 3. * corner;
  p += at.x * sqrt(min(l1, 4e5)) * e + at.y * sqrt(l2) * vec2(-e.y, e.x);
  // the screen's halves and the LED light each piece by its own measure, less with the square of its distance from the phone
  if (who == 1 && i < heads && lamp.w > 0.) c.rgb *= 1. + shone * texelFetch(lamps, t, 0).rgb * (.09 / max(dot(from, from) * lamp.w, .02));
  int own = i < rooms ? 0 : i < heads ? 1 : 2; colour = vec4(max(c.rgb * (1. + gain[own]) + lift[own], 0.) * fill, (who == 1 ? s.w * there : s.w) * shown * past);
  gl_Position = vec4(p.x / film.x * 2. - 1., 1. - p.y / film.y * 2., 1. - .1 / x.z, 1); // how deep, as the phone has it: its own surface hides what is behind it
}`;
const FRAGMENT = `#version 300 es
precision highp float; in vec2 at; in vec4 colour; out vec4 o;
void main() { float a = colour.a * exp(-.5 * dot(at, at)); if (a < .004) discard; o = vec4(colour.rgb * a, a); }`;

// What no camera filmed: a blur of the room around it, from ever coarser copies of the room's own picture.
const BLUR = 256, CUT = 2.2; // face widths before the mirror that go
const MIST_VERTEX = `#version 300 es
in vec2 corner; out vec2 at; void main() { at = corner * .5 + .5; gl_Position = vec4(corner, 0, 1); }`;
const MIST_FRAGMENT = `#version 300 es
precision highp float; in vec2 at; out vec4 o; uniform sampler2D room; uniform vec3 usual;
vec4 soft(float l) {
  float d = .5 * exp2(l) / ${BLUR}.; vec4 s = vec4(0);
  for (int x = -1; x < 2; x++) for (int y = -1; y < 2; y++) s += textureLod(room, at + d * vec2(x, y), l) * float((2 - abs(x)) * (2 - abs(y)));
  return s / 16.;
}
void main() {
  vec4 c = vec4(0);
  // from the wall round it: closer by, a thin dark rail would colour the whole gap
  for (float l = 6.; l < 9.; l++) c += soft(l) * (1. - c.a);
  c += vec4(usual, 1) * .03 * (1. - min(1., c.a)); // where hardly a piece is near, their colour is mostly rounding
  o = vec4(c.rgb / max(c.a, .001), 1); // nothing is left clear: the page behind would shine through a dark room
}`;

// The phone, to scale: one unit is a face's width, taken as 145 mm. Slices from the far face to the near one give it
// its thickness; outlines are worked out per pixel, so they stay smooth.
const USUAL = 1 / 145, SLICES = 7; // a scene may say how long its own unit is
const PHONE_VERTEX = `#version 300 es
precision highp float; uniform vec4 qc, qp, lens; uniform vec3 cc, cp, middle; uniform vec2 film, reach; uniform float z;
in vec2 corner; out vec2 at;
mat3 mat(vec4 q) { float w = q.x, x = q.y, y = q.z, z = q.w; return mat3(1. - 2. * (y * y + z * z), 2. * (x * y + w * z), 2. * (x * z - w * y), 2. * (x * y - w * z), 1. - 2. * (x * x + z * z), 2. * (y * z + w * x), 2. * (x * z + w * y), 2. * (y * z - w * x), 1. - 2. * (x * x + y * y)); }
void main() {
  at = corner * reach * 1.08;
  vec3 x = mat(qc) * (transpose(mat(qp)) * (vec3(at, z) + middle) + cp - cc);
  gl_Position = x.z < .05 ? vec4(0, 0, 2, 1) : vec4(((lens.xy * x.xy + lens.zw * x.z) / film * 2. - x.z) * vec2(1, -1), x.z - .1, x.z); // with depth, or the codes slide as it tilts
}`;
const PHONE_FRAGMENT = `#version 300 es
precision highp float; in vec2 at; out vec4 o; uniform vec2 reach; uniform float face, near, mirror, there, led, glow, rim; uniform vec3 top, bottom; uniform sampler2D codes; uniform vec2 coded;
float box(vec2 p, vec2 half_, float r) { vec2 d = abs(p) - half_ + r; return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - r; }
float inside(float d) { return clamp(.5 - d / max(fwidth(d), 1e-5), 0., 1.); }
// one of the two codes, where the phone puts it; from afar its squares run together into grey, as they do to the eye
float square(vec2 p, float middle, float which) {
  vec2 q = (vec2(mirror * p.x, p.y) / ${USUAL.toFixed(6)} - vec2(0, -middle)) / 46.4 + .5; float fine = clamp(1.6 - 21. * max(fwidth(q.x), fwidth(q.y)), 0., 1.);
  if (q.x < 0. || q.y < 0. || q.x > 1. || q.y > 1.) return 0.;
  return mix(.5, texelFetch(codes, ivec2(min(q * 21., 20.)) + ivec2(which * 21., 0), 0).r, fine);
}
void main() {
  if (glow > .5) { float r = length(at) / reach.x, g = led * there * (exp(-r * r * 90.) + .35 * exp(-r * r * 9.) * (1. - smoothstep(.8, 1., r))); o = vec4(vec3(1., .97, .9) * g, g * .6); return; }
  float mm = ${USUAL.toFixed(6)}, body = box(at, reach, 9.5 * mm); vec3 c = vec3(.52, .53, .55);
  if (near > .5 && face > .5) {
    c = mix(c, vec3(.03), inside(box(at, reach - 1. * mm, 8.6 * mm)));
    vec3 lit = at.y < -6.5 * mm ? top : bottom;
    if (coded.x > .5) lit *= 1. - square(at, 35.45, 0.);
    if (coded.y > .5) lit *= 1. - square(at, -22.36, 1.);
    c = mix(c, lit, inside(box(at, reach - 2.6 * mm, 7. * mm)));
    c = mix(c, vec3(.02), inside(box(at + vec2(0, reach.y - 8.5 * mm), vec2(10., 3.) * mm, 3. * mm)));
  } else if (near > .5) {
    c = mix(c, vec3(.16, .17, .19), inside(box(at, reach - 1. * mm, 8.6 * mm)));
    vec2 p = at + vec2(-mirror * (reach.x - 14. * mm), reach.y - 23. * mm);
    c = mix(c, vec3(.24, .25, .27), inside(box(p, vec2(9.5, 19.) * mm, 9.5 * mm)));
    for (float k = -1.; k < 2.; k += 2.) { float d = length(p - vec2(0, k * 9.6 * mm)); c = mix(c, vec3(.04), inside(d - 7.2 * mm)); c = mix(c, vec3(.12, .15, .22), inside(d - 3.4 * mm)); }
  }
  float a = inside(body); if (rim > .5 ? a > .99 : rim > -.5 && a <= .99) discard;
  a *= there; o = vec4(c * a, a);
}`;

// The wall the mirror hangs on, as filmed; where there is glass, what the scene looks like from behind it.
const WALL_VERTEX = `#version 300 es
precision highp float; uniform vec4 qc, lens; uniform vec3 cc, corner0, right, down; uniform vec2 film; in vec2 corner; out vec2 at; out vec3 x;
mat3 mat(vec4 q) { float w = q.x, x = q.y, y = q.z, z = q.w; return mat3(1. - 2. * (y * y + z * z), 2. * (x * y + w * z), 2. * (x * z - w * y), 2. * (x * y - w * z), 1. - 2. * (x * x + z * z), 2. * (y * z + w * x), 2. * (x * z + w * y), 2. * (y * z - w * x), 1. - 2. * (x * x + y * y)); }
void main() {
  at = corner * .5 + .5; x = mat(qc) * (corner0 + at.x * right + at.y * down - cc);
  gl_Position = vec4((lens.x * x.x + lens.z * x.z) / film.x * 2. - x.z, x.z - (lens.y * x.y + lens.w * x.z) / film.y * 2., 0, x.z);
}`;
const WALL_FRAGMENT = `#version 300 es
precision highp float; in vec2 at; in vec3 x; out vec4 o; uniform sampler2D picture, mask, back; uniform vec2 film; uniform float there; uniform vec3 light;
void main() {
  vec4 m = texture(mask, at); vec3 c = texture(picture, at).rgb * light;
  vec4 r = textureLod(back, vec2(1. - gl_FragCoord.x / film.x, gl_FragCoord.y / film.y), 0.);
  c = mix(c, r.rgb + (1. - r.a) * vec3(.05), m.g);
  o = vec4(c, 1) * m.r * there;
}`;

// Where no wall was found, the glass alone: soft at its edges but for those that were filmed.
const PANE_FRAGMENT = `#version 300 es
precision highp float; in vec2 at; in vec3 x; out vec4 o; uniform sampler2D back; uniform vec2 film; uniform float there; uniform vec4 soft;
void main() {
  vec4 r = textureLod(back, vec2(1. - gl_FragCoord.x / film.x, gl_FragCoord.y / film.y), 0.); vec2 e = smoothstep(vec2(0), soft.xy, at) * smoothstep(vec2(0), soft.zw, 1. - at);
  o = vec4(r.rgb + (1. - r.a) * vec3(.05), 1) * e.x * e.y * there;
}`;

// far to near, by counting, twice: solid pieces lie millimetres apart on a wall, and in one count to 65536 those of 2 cm fall together there; runs beside the page
function sorter() {
  let xyz, follow, grip, rooms, heads, depth, order, by, share, key, half;
  onmessage = ({ data: m }) => {
    if (m.xyz) { ({ xyz, follow, grip, rooms, heads, by, share } = m); depth = new Float32Array(follow.length); key = new Uint32Array(follow.length); half = new Uint32Array(follow.length); return; }
    const n = follow.length, [r, h, t, g] = m.planes, phone = 1 / Math.max(0.05, m.phone);
    order = m.order;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const x = xyz[j], y = xyz[j + 1], z = xyz[j + 2], f = follow[i];
      let d = 0;
      if (i >= heads) for (let k = 4 * (i - heads), e = k + 4; k < e; k++) { const p = 4 * by[k], a = m.nodes; d += share[k] * (a[p] * x + a[p + 1] * y + a[p + 2] * z + a[p + 3]); }
      else d = i < rooms ? r[0] * x + r[1] * y + r[2] * z + r[3] : (1 - f) * (h[0] * x + h[1] * y + h[2] * z + h[3]) + f * (t[0] * x + t[1] * y + t[2] * z + t[3]);
      if (grip[i] && g) { const k = grip[i] % 1 / 0.99; d = (1 - k) * d + k * (g[0] * x + g[1] * y + g[2] * z + g[3]); }
      d = d < 0.05 ? 20 : 1 / d; // nearness, so that close things are told apart best
      depth[i] = d; d = depth[i]; if (d < lo) lo = d; if (d > hi) hi = d; // as it is kept, or the nearest goes past the end and round to the back
    }
    const q = 4294967000 / (hi - lo || 1), fine = new Uint32Array(65537), rough = new Uint32Array(65537);
    for (let i = 0; i < n; i++) { const k = key[i] = (depth[i] - lo) * q; fine[(k & 65535) + 1]++; rough[(k >>> 16) + 1]++; }
    for (let i = 0; i < 65536; i++) { fine[i + 1] += fine[i]; rough[i + 1] += rough[i]; }
    for (let i = 0; i < n; i++) half[fine[key[i] & 65535]++] = i;
    for (let i = 0; i < n; i++) { const j = half[i]; order[rough[key[j] >>> 16]++] = j; }
    let split = 0;
    for (let i = 0; i < n; i++) if (depth[i] < phone) split++;
    postMessage({ order, split }, [order.buffer]);
  };
}

function unpack(bin, s) {
  const rooms = s.room.count, n = rooms + s.person.count + (s.body?.count ?? 0), heads = !s.nodes ? n : s.body ? rooms + s.person.count : rooms, tall = Math.ceil(n / 1024), v = new DataView(bin), four = () => new Float32Array(4 * 1024 * tall);
  const where = four(), size = four(), turn = four(), paint = four(), xyz = new Float32Array(3 * n), follow = new Float32Array(n), grip = new Float32Array(n), lamps = s.person.lamp ? new Uint8Array(4 * 1024 * tall) : null;
  const net = s.nodes, deep = Math.ceil((n - rooms) / 170), shapes = new Float32Array(4 * 170 * s.shapes * deep);
  const facing = s.facing ? four() : null;
  let at = 0;
  for (let i = 0; i < n; i++) {
    const p = i < rooms ? s.room : s.body && i >= heads ? s.body : s.person;
    for (let k = 0; k < 3; k++) {
      where[4 * i + k] = xyz[3 * i + k] = p.low[k] + v.getUint16(at + 2 * k, true) / 65535 * (p.high[k] - p.low[k]);
      size[4 * i + k] = Math.exp(v.getUint8(at + 6 + k) / 255 * 16 - 12);
      paint[4 * i + k] = v.getUint8(at + 14 + k) / 255 * 1.5 - 0.25;
    }
    size[4 * i + 3] = v.getUint8(at + 9) / 255;
    const q = unit([0, 1, 2, 3].map((k) => v.getInt8(at + 10 + k)));
    turn.set(q, 4 * i);
    if (i >= heads) paint[4 * i + 3] = v.getUint8(at + 17);
    if (i >= rooms && i < heads) {
      follow[i] = where[4 * i + 3] = v.getUint8(at + 17) / 255;
      for (let a = 0, j = 4 * s.shapes * (i - rooms); a < s.shapes; a++) for (let k = 0; k < 3; k++) shapes[j + 4 * a + k] = v.getInt8(at + 18 + 3 * a + k) / 127 * p.reach;
      const end = at + p.size - 2 - (lamps ? 3 : 0), h = s.arm ? v.getUint8(end - 2) : 0;
      if (h) grip[i] = paint[4 * i + 3] = h + v.getUint8(end - 1) / 255 * 0.99;
      if (lamps) for (let k = 0; k < 3; k++) lamps[4 * i + k] = v.getUint8(end + k);
    }
    // the side each was filmed from, in two bytes; 0, 0 is not known
    if (facing && v.getUint8(at + p.size - 2)) {
      const a = (v.getUint8(at + p.size - 2) - 128) / 127, b = (v.getUint8(at + p.size - 1) - 128) / 127, z = 1 - Math.abs(a) - Math.abs(b), under = Math.max(-z, 0);
      facing.set(unit([a - Math.sign(a) * under, b - Math.sign(b) * under, z]), 4 * i);
    }
    at += p.size;
  }
  if (facing && s.whole) for (let i = heads; i < n; i++) facing[4 * i + 3] = -2; // shown from every side
  const g = { rooms, heads, crown: heads - (s.body ? s.person.back ?? 0 : 0), n, tall, deep, where, size, turn, paint, shapes, xyz, follow, grip, facing, lamps };
  if (net) carried(g, s, new Int16Array(bin.slice(at + at % 2)));
  return g;
}
/** Which nodes carry each piece of the person, and every node's path as a picture: a row for each moment, and one more for where they rest. */
function carried(g, s, path) {
  const { count: m, rest, reach, times, low, high } = s.nodes, tall = times.length + 1, a = g.nodes = new Float32Array(8 * m * tall);
  for (let r = 0, k = 0; r < times.length; r++) for (let i = 0; i < m; i++, k += 7) {
    const o = 8 * (r * m + i); for (let j = 0; j < 4; j++) a[o + j] = path[k + j] / 32767;
    for (let j = 0; j < 3; j++) a[o + 4 + j] = low[j] + (path[k + 4 + j] + 32767) / 65534 * (high[j] - low[j]);
  }
  for (let i = 0; i < m; i++) { const o = 8 * (times.length * m + i); a[o] = s.nodes.fill?.[i] ?? 1; for (let j = 0; j < 3; j++) a[o + 4 + j] = rest[3 * i + j]; }
  const n = g.n - g.heads, at = 4 * s.shapes; g.by = new Uint16Array(4 * n); g.share = new Float32Array(4 * n);
  for (let i = 0; i < n; i++) {
    const [x, y, z] = g.xyz.subarray(3 * (g.heads + i), 3 * (g.heads + i) + 3), d = [9e9, 9e9, 9e9, 9e9], w = [0, 0, 0, 0];
    for (let k = 0; k < m; k++) {
      const u = (x - rest[3 * k]) ** 2 + (y - rest[3 * k + 1]) ** 2 + (z - rest[3 * k + 2]) ** 2; if (u >= d[3]) continue;
      let q = 3; while (q > 0 && d[q - 1] > u) { d[q] = d[q - 1]; w[q] = w[q - 1]; q--; } d[q] = u; w[q] = k;
    }
    const f = d.map((v, q) => Math.exp(-v / (2 * reach[w[q]] ** 2)) + 1e-6), sum = f[0] + f[1] + f[2] + f[3];
    for (let q = 0; q < 4; q++) { g.by[4 * i + q] = w[q]; g.share[4 * i + q] = f[q] / sum; const o = at * (g.heads - g.rooms + i) + q; g.shapes[o] = w[q]; g.shapes[o + 4] = f[q] / sum; }
  }
}
/** Each node's place at one moment, as a plane of depth: how far along `z` a piece resting at x ends up. */
function planesOf(g, s, z, off, [a, b, k]) {
  const m = s.nodes.count, A = g.nodes, out = new Float32Array(4 * m), last = s.nodes.times.length;
  for (let i = 0; i < m; i++) {
    const o = 8 * (a * m + i), p = 8 * (b * m + i), r = 8 * (last * m + i) + 4, R = rows(unit([0, 1, 2, 3].map((j) => A[o + j] + (A[p + j] - A[o + j]) * k))), l = left(z, R);
    let d = off; for (let j = 0; j < 3; j++) { d += z[j] * (A[o + 4 + j] + (A[p + 4 + j] - A[o + 4 + j]) * k) - l[j] * A[r + j]; out[4 * i + j] = l[j]; } out[4 * i + 3] = d;
  }
  return out;
}

// where the view starts: behind the phone, a little up and to one side, so that the phone is beside the face
const VIEW = { side: 0.42, above: 0.16, tall: 0.88, near: 2.2, far: 14 };
/** Leaves out what only the edge of a few frames saw, and slivers: from further back they show as smears. */
function tidy(g, s) {
  if (g.facing) {
    for (let i = 0; i < g.rooms; i++) { const [p, q] = [...g.size.subarray(4 * i, 4 * i + 3)].sort((a, b) => b - a); if (p > 0.35 && p > 9 * q) g.size[4 * i + 3] = 0; }
    if (g.heads > g.rooms) strays(g);
    return;
  }
  const step = Math.max(1, Math.floor(s.t.length / 40)), shots = [];
  for (let i = 0; i < s.t.length; i += step) shots.push([rows(s.qc[i]), s.cc[i]]);
  const [fx, fy, mx, my] = s.lens, [w, h] = s.size, seen = new Float32Array(g.rooms); g.facing = new Float32Array(g.size.length);
  for (let i = 0; i < g.rooms; i++) {
    const x = g.xyz.subarray(3 * i, 3 * i + 3);
    for (const [r, c] of shots) {
      const a = x[0] - c[0], b = x[1] - c[1], d = x[2] - c[2], z = r[2][0] * a + r[2][1] * b + r[2][2] * d;
      if (z < 0.1) continue;
      const u = fx * (r[0][0] * a + r[0][1] * b + r[0][2] * d) / z + mx, v = fy * (r[1][0] * a + r[1][1] * b + r[1][2] * d) / z + my;
      if (u > 0 && v > 0 && u < w && v < h) { const far = Math.hypot(a, b, d); seen[i]++; g.facing[4 * i] -= a / far; g.facing[4 * i + 1] -= b / far; g.facing[4 * i + 2] -= d / far; }
    }
    const f = Math.hypot(...g.facing.subarray(4 * i, 4 * i + 3)) || 1; for (let k = 0; k < 3; k++) g.facing[4 * i + k] /= f;
    const [p, q, o] = [...g.size.subarray(4 * i, 4 * i + 3)].sort((a, b) => b - a);
    if (seen[i] < 0.06 * shots.length || (p > 0.35 && p > 9 * q)) g.size[4 * i + 3] = 0;
  }
  // the person is judged as a whole, by the sides the head was filmed from
  const mean = unit(s.t.map((_, i) => apply(rows([s.qh[i][0], ...s.qh[i].slice(1).map((v) => -v)]), unit(s.cc[i].map((v, k) => v - s.th[i][k])))).reduce((a, v) => a.map((q, k) => q + v[k])));
  for (let i = g.rooms; i < g.n; i++) g.facing.set(mean, 4 * i);
}
/** Bright pieces among the hair, and grey ones among skin along the hairline, are background caught between strands: right from where they were filmed, wrong from the side. */
function strays(g) {
  const CELL = 0.05, cells = new Map(), light = (i) => (g.paint[4 * i] + g.paint[4 * i + 1] + g.paint[4 * i + 2]) / 3, warm = (i) => g.paint[4 * i] - g.paint[4 * i + 2];
  const at = (i, k) => Math.floor(g.xyz[3 * i + k] / CELL) + 512, key = (x, y, z) => (x * 1024 + y) * 1024 + z;
  for (let i = g.rooms; i < g.crown; i++) {
    if (g.size[4 * i + 3] < 0.1) continue;
    const c = key(at(i, 0), at(i, 1), at(i, 2)); let list = cells.get(c); if (!list) cells.set(c, list = []); if (list.length < 40) list.push(i);
  }
  let found = 0;
  for (let i = g.rooms; i < g.crown; i++) {
    const [x, y, z] = g.xyz.subarray(3 * i, 3 * i + 3);
    if (y > -0.35 && Math.abs(x) < 0.36 && z < 0.2) continue; // the face itself: eyes, teeth and glasses glint
    const round = [], a = at(i, 0), b = at(i, 1), c = at(i, 2);
    for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++) for (let w = -1; w < 2; w++) { const l = cells.get(key(a + u, b + v, c + w)); if (l) round.push(...l); }
    if (round.length < 8) continue;
    const middle = (of) => of.sort((p, q) => p - q)[of.length >> 1], usual = middle(round.map(light)), skin = round.filter((q) => light(q) > 0.35).map(warm);
    if ((usual < 0.3 && light(i) > usual + 0.1) || (skin.length >= 8 && light(i) > 0.25 && warm(i) < 0.4 * middle(skin))) { g.facing[4 * i + 3] = 0.9; found++; }
  }
  return found;
}
/** Where what a mirror shows is drawn, before it is turned over. */
function behind(gl, made) {
  const back = gl.createTexture(), into = gl.createFramebuffer(), deep = gl.createRenderbuffer(); made.push(back); let size = "";
  return (w, h) => {
    if (size !== `${w} ${h}`) {
      size = `${w} ${h}`; gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_2D, back); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, into); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, back, 0);
      gl.bindRenderbuffer(gl.RENDERBUFFER, deep); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, deep);
    }
    return into;
  };
}
/** How far the glass surely goes: what the lenses saw of its plane while they faced it. Null when they hardly did. */
export function pane(s) {
  if (!s.mirror) return null;
  const { normal: m, d } = s.mirror, low = unit(s.down ?? median(s.qc.map((q) => rows(q)[1]))), v = unit(low.map((x, i) => x - dot(low, m) * m[i])), h = cross(v, m), spans = [];
  s.t.forEach((_, i) => {
    if (s.phone_known && s.phone_known[i] < 0.5) return;
    const own = rows(s.qc[i]), side = Math.sign(dot(m, s.th[i]) - d) || 1;
    for (const c of s.cameras ?? []) {
      const r = c.name === s.camera ? own : own.map((x, k) => (k === 1 ? x : x.map((y) => -y))), z = r[2];
      if (side * dot(z, m) > -0.8) continue;
      const hits = [[0, 0], [1, 0], [0, 1], [1, 1]].map(([a, b]) => {
        const [x, y] = [(a * c.size[0] - c.lens[2]) / c.lens[0], (b * c.size[1] - c.lens[3]) / c.lens[1]], ray = z.map((q, k) => q + x * r[0][k] + y * r[1][k]), far = (d - dot(s.cc[i], m)) / dot(ray, m);
        return far > 0 && far < 40 ? s.cc[i].map((q, k) => q + far * ray[k]) : null;
      });
      if (hits.every(Boolean)) spans.push([h, v].flatMap((e) => { const w = hits.map((q) => dot(q, e)); return [Math.min(...w), Math.max(...w)]; }));
    }
  });
  if (spans.length < 10) return null;
  const at = (k, q) => spans.map((w) => w[k]).sort((a, b) => a - b)[Math.round(q * (spans.length - 1))], [l, r_, t, b] = [at(0, 0.02), at(1, 0.98), at(2, 0.02), at(3, 0.98)], ends = [l, t, r_, b], known = [0, 0, 0, 0];
  for (const { at: x, out } of s.mirror.edges ?? []) { // the edges that were filmed
    const across = Math.abs(dot(out, h)) > Math.abs(dot(out, v)), axis = across ? h : v, k = (across ? 0 : 1) + (dot(out, axis) > 0 ? 2 : 0);
    ends[k] = dot(x, axis); known[k] = 1;
  }
  return place(m, d, h, v, ends, known);
}
function place(m, d, h, v, [l, t, r_, b], known) {
  return { known, corner: m.map((x, i) => d * x + l * h[i] + t * v[i]), right: h.map((x) => x * (r_ - l)), down: v.map((x) => x * (b - t)) };
}
/** The wall and its glass, or the glass alone: its pictures, and how they are drawn. */
async function hang(gl, s, base, made) {
  const place_ = s.wall ?? pane(s);
  if (!place_) return null;
  const load = async (name) => createImageBitmap(await (await fetch(`${base}/${name}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const pictures = s.wall ? await Promise.all(["wall.jpg", "wallmask.png"].map(load)).catch(() => null) : [];
  if (!pictures) return null;
  const build = (type, text) => { const q = gl.createShader(type); gl.shaderSource(q, text); gl.compileShader(q); if (!gl.getShaderParameter(q, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(q)); return q; };
  const p = gl.createProgram(); gl.attachShader(p, build(gl.VERTEX_SHADER, WALL_VERTEX)); gl.attachShader(p, build(gl.FRAGMENT_SHADER, s.wall ? WALL_FRAGMENT : PANE_FRAGMENT)); gl.bindAttribLocation(p, 0, "corner"); gl.linkProgram(p);
  const loc = Object.fromEntries(["qc", "lens", "cc", "corner0", "right", "down", "film", "picture", "mask", "back", "there", "light", "soft"].map((k) => [k, gl.getUniformLocation(p, k)]));
  const { corner, right, down, known } = place_, many = gl.getExtension("EXT_texture_filter_anisotropic");
  pictures.forEach((q, i) => {
    const tex = gl.createTexture(); made.push(tex); gl.activeTexture(gl.TEXTURE9 + i); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, q);
    gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); if (many) gl.texParameteri(gl.TEXTURE_2D, many.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  });
  const mid = corner.map((x, i) => x + (right[i] + down[i]) / 2), corners = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]].map(([a, b]) => corner.map((x, i) => x + a * right[i] + b * down[i]));
  const size = [right, down].map((x) => Math.hypot(...x)), n = cross(unit(right), unit(down));
  return {
    mid, known,
    /** Whether a picture shows something past an edge that was filmed */
    beside({ qc, cc }, lens, w, h) {
      const r = rows(qc), to = dot(n, corner.map((x, i) => x - cc[i]));
      return !!known?.some(Boolean) && [[0, 0], [1, 0], [0, 1], [1, 1]].some(([a, b]) => {
        const x = (a * w - lens[2]) / lens[0], y = (b * h - lens[3]) / lens[1], ray = r[2].map((z, k) => z + x * r[0][k] + y * r[1][k]), far = to / dot(ray, n);
        if (!(far > 0)) return true;
        const at = cc.map((c, k) => c + far * ray[k] - corner[k]), [u, v] = [dot(at, right) / size[0] ** 2, dot(at, down) / size[1] ** 2];
        return (known[0] && u < 0) || (known[1] && v < 0) || (known[2] && u > 1) || (known[3] && v > 1);
      });
    },
    inView({ qc, cc }, lens, w, h) {
      const r = rows(qc), at = corners.map((x) => { const y = x.map((v, i) => v - cc[i]), z = dot(r[2], y); return z < 0.05 ? null : [lens[0] * dot(r[0], y) / z + lens[2], lens[1] * dot(r[1], y) / z + lens[3]]; }), ok = at.filter(Boolean);
      if (!ok.length) return false;
      if (ok.length < at.length) return true;
      return Math.max(...ok.map((q) => q[0])) > 0 && Math.min(...ok.map((q) => q[0])) < w && Math.max(...ok.map((q) => q[1])) > 0 && Math.min(...ok.map((q) => q[1])) < h;
    },
    draw({ qc, cc }, lens, w, h, there, light) {
      gl.useProgram(p); gl.uniform4fv(loc.qc, qc); gl.uniform4fv(loc.lens, lens); gl.uniform3fv(loc.cc, cc); gl.uniform3fv(loc.corner0, corner); gl.uniform3fv(loc.right, right); gl.uniform3fv(loc.down, down);
      gl.uniform2f(loc.film, w, h); gl.uniform1f(loc.there, there); gl.uniform3fv(loc.light, light ?? [1, 1, 1]); gl.uniform1i(loc.picture, 9); gl.uniform1i(loc.mask, 10); gl.uniform1i(loc.back, 11); if (known) gl.uniform4fv(loc.soft, known.map((k) => (k ? 0.01 : 0.15)));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}
const median = (list) => list[0].map((_, k) => list.map((v) => v[k]).sort((a, b) => a - b)[list.length >> 1]);
/** The codes the screen showed, two squares side by side; returns what to show at a moment. */
function squares(gl, phone, made) {
  const none = { show: () => [0, 0], led: () => 0, rgb: () => [[0, 0, 0], [0, 0, 0]], top: 1 };
  if (!phone?.t.length) return none;
  const bits = phone.squares.map((h) => { const b = h.match(/../g).map((x) => parseInt(x, 16)); return Uint8Array.from({ length: 441 }, (_, i) => (b[i >> 3] >> (7 - (i & 7)) & 1) * 255); });
  const both = new Uint8Array(42 * 21), tex = gl.createTexture(); let last = "";
  gl.activeTexture(gl.TEXTURE6); made.push(tex); gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  const slot = (t) => { let lo = 0, hi = phone.t.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (phone.t[m] <= t) lo = m; else hi = m - 1; } return phone.t[lo] <= t ? lo : -1; }; // before the first pattern nothing is lit
  return {
    led: (t) => phone.led[slot(t)] ?? 0, top: Math.max(...phone.led) || 1, rgb: (t) => (phone.rgb?.[slot(t)] ?? none.rgb()).map((c) => c.map((x) => x / 255)),
    show(t) {
      const c = phone.codes[slot(t)] ?? [-1, -1], has = c.map((i) => (bits[i] ? 1 : 0));
      if (last !== String(c)) {
        last = String(c);
        c.forEach((i, k) => { for (let y = 0; y < 21; y++) for (let x = 0; x < 21; x++) both[y * 42 + k * 21 + x] = bits[i]?.[y * 21 + x] ?? 0; });
        gl.activeTexture(gl.TEXTURE6); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 42, 21, 0, gl.RED, gl.UNSIGNED_BYTE, both); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      }
      return has;
    },
  };
}
/** The room's own colour, all in all */
function usual(g) {
  const sum = [0, 0, 0]; let all = 0;
  for (let i = 0; i < g.rooms; i++) { const w = g.size[4 * i + 3]; all += w; for (let k = 0; k < 3; k++) sum[k] += w * g.paint[4 * i + k]; }
  return sum.map((v) => (all ? v / all : 0.3));
}
/** The fixed place: turns about the upright through the middle of what happens. */
function stand(s) {
  const some = s.person_seen ? s.t.map((_, i) => i).filter((i) => s.person_seen[i] > 0.5) : s.t.map((_, i) => i), use = some.length ? some : [0];
  const head = median(use.map((i) => s.th[i])), phone = median(use.map((i) => s.cc[i])), low = unit(s.down ?? median(s.qc.map((q) => rows(q)[1])));
  const flat = head.map((v, i) => v - phone[i]), up = dot(flat, low), ahead = unit(flat.map((v, i) => v - up * low[i])), across = unit(cross(low, ahead));
  const middle = head.map((v, i) => v - 0.25 * flat[i] + 0.35 * low[i]);
  // far enough back that the head and the phone stay in the picture the whole time
  const off = use.flatMap((i) => [s.th[i], s.cc[i]]).map((p) => Math.hypot(...p.map((v, k) => v - middle[k]))).sort((a, b) => a - b)[Math.floor(use.length * 1.9)];
  return { middle, low, ahead, across, away: Math.min(9, Math.max(5, 2.6 + 1.5 * off)) };
}
function eyeAt(at, yaw, pitch, away) {
  const flat = at.ahead.map((v, i) => Math.cos(yaw) * v - Math.sin(yaw) * at.across[i]), z = unit(flat.map((v, i) => Math.cos(pitch) * v + Math.sin(pitch) * at.low[i]));
  const x = unit(cross(at.low, flat)), y = cross(z, x);
  return { qc: quaternion([x, y, z]), cc: at.middle.map((v, i) => v - away * z[i]) };
}
/** How far one may turn round a person: a little past where the phone, or its place in the glass, saw them from. Further round there is nothing but torn edges. */
export function reach(s, at, more = 0.35) {
  if (s.whole) return { yaw: [-1e9, 1e9], pitch: [-0.2, 0.9] }; // a person made whole has a back
  const { normal: m, d } = s.mirror ?? {}, turned = [];
  s.t.forEach((_, i) => {
    if (s.person_seen && !(s.person_seen[i] > 0.5)) return;
    const c = s.cc[i], from = m ? [c, c.map((v, k) => v - 2 * (dot(c, m) - d) * m[k])] : [c];
    for (const q of from) { const to = s.th[i].map((v, k) => v - q[k]); turned.push(Math.atan2(-dot(to, at.across), dot(to, at.ahead))); }
  });
  turned.sort((a, b) => a - b);
  const of = (q) => turned[Math.round(q * (turned.length - 1))] ?? 0, side = VIEW.side + 0.05;
  return { yaw: [Math.max(-1.35, Math.min(-side, of(0.02) - more)), Math.min(1.35, Math.max(side, of(0.98) + more))], pitch: [-0.2, 0.6] };
}
/** Gains of room and person in the glass and what is added to each: one a colour where the scene tells their tints */
export const inGlass = (q) => (q.length < 10 ? q : [[4, 5, 6].map((i) => q[0] * q[i]), [7, 8, 9].map((i) => q[1] * q[i]), q[2], q[3], ...(q.length < 13 ? [] : [q.slice(10, 13)])]); // a body's own light last

/** Which side shows more of the room as it was filmed: 1 or -1. Large pieces, and few of them, only fill gaps. */
export function better(g, at) {
  const count = (side) => {
    const { qc, cc } = eyeAt(at, VIEW.side * side, VIEW.above, at.away), r = rows(qc), f = 0.5 / Math.tan(VIEW.tall / 2), cells = new Uint32Array(1600);
    for (let i = 0; i < g.rooms; i++) {
      if (g.size[4 * i + 3] < 0.2) continue;
      const x = [0, 1, 2].map((k) => g.xyz[3 * i + k] - cc[k]), z = dot(r[2], x), u = f * dot(r[0], x) / z + 0.5, v = f * dot(r[1], x) / z + 0.5;
      if (z > 0.5 && u > 0 && v > 0 && u < 1 && v < 1 && Math.max(...g.size.subarray(4 * i, 4 * i + 3)) * f / z < 0.0125) cells[(u * 40 | 0) * 40 + (v * 40 | 0)]++;
    }
    return cells.filter((n) => n > 4).length;
  };
  return count(1) >= count(-1) ? 1 : -1;
}

/** A scene on this canvas, or null when the recording has none. draw(seconds) shows that moment of the video. */
export async function openScene(canvas, base, told, signal) {
  canvas.style.opacity = 0; // fades in with its first picture
  const s = await (await fetch(`${base}/scene.json`, { signal })).json();
  if (!s.shown) return null;
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true });
  if (!gl) return null;
  const answer = await fetch(`${base}/scene.bin`, { priority: "high", signal });
  if (!answer.ok) return null;
  const parts = [], whole = +answer.headers.get("content-length") || 0; let got = 0;
  for (const stream = answer.body.getReader(); ;) { const { done, value } = await stream.read(); if (done) break; parts.push(value); got += value.length; if (whole) told?.(got / whole); }
  const bytes = await new Blob(parts).arrayBuffer();
  const build = (vertex, fragment) => {
    const made = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const q = gl.createShader(type);
      gl.shaderSource(q, text); gl.compileShader(q); gl.attachShader(made, q);
      if (!gl.getShaderParameter(q, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(q));
    }
    gl.bindAttribLocation(made, 0, "corner"); gl.linkProgram(made);
    return made;
  };
  const MM = s.unit_m ? 1 / (1000 * s.unit_m) : USUAL, WIDE = 71.6 * MM, TALL = 147.6 * MM, THICK = 7.8 * MM, scaled = (text) => text.replaceAll(USUAL.toFixed(6), MM.toFixed(6));
  const g = unpack(bytes, s), p = build(VERTEX.replace("#version 300 es", s.nodes ? "#version 300 es\n#define NODES" : "#version 300 es").replaceAll("SHAPES", s.shapes).replace("FALL", s.facing ? "-.35, 0." : "-.2, .2"), FRAGMENT), body = build(PHONE_VERTEX, scaled(PHONE_FRAGMENT)), mist = build(MIST_VERTEX, MIST_FRAGMENT);
  tidy(g, s);
  gl.useProgram(p);
  const u = (name) => gl.getUniformLocation(p, name), made = [];
  [["where", g.where, 1024, g.tall], ["size", g.size, 1024, g.tall], ["turn", g.turn, 1024, g.tall], ["paint", g.paint, 1024, g.tall], ["shapes", g.shapes, 170 * s.shapes, g.deep], ["facing", g.facing, 1024, g.tall]].forEach(([name, data, w, h], i) => {
    gl.activeTexture(gl.TEXTURE0 + i); made.push(gl.createTexture()); gl.bindTexture(gl.TEXTURE_2D, made[i]);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    gl.uniform1i(u(name), i);
  });
  gl.activeTexture(gl.TEXTURE8); made.push(gl.createTexture()); gl.bindTexture(gl.TEXTURE_2D, made.at(-1));
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, g.lamps ? 1024 : 1, g.lamps ? g.tall : 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, g.lamps ?? new Uint8Array(4)); gl.uniform1i(u("lamps"), 8);
  if (s.nodes) {
    gl.activeTexture(gl.TEXTURE12); made.push(gl.createTexture()); gl.bindTexture(gl.TEXTURE_2D, made.at(-1));
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2 * s.nodes.count, s.nodes.times.length + 1, 0, gl.RGBA, gl.FLOAT, g.nodes); gl.uniform1i(u("nodes"), 12);
  }
  const small = gl.createTexture(), into = gl.createFramebuffer();
  gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, small); gl.texStorage2D(gl.TEXTURE_2D, 9, gl.RGBA8, BLUR, BLUR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, into); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, small, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.useProgram(mist); gl.uniform1i(gl.getUniformLocation(mist, "room"), 7); gl.uniform3fv(gl.getUniformLocation(mist, "usual"), usual(g)); gl.useProgram(p);
  const quad = gl.createBuffer(), corner = gl.getAttribLocation(p, "corner"), id = gl.getAttribLocation(p, "id");
  gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(corner); gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  gl.vertexAttribDivisor(id, 1);
  gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.uniform1i(u("rooms"), g.rooms); gl.uniform1i(u("heads"), g.heads); gl.uniform1i(u("backs"), g.n - (s.body?.back ?? 0)); gl.uniform1i(u("crown"), g.crown);
  const loc = Object.fromEntries(["qc", "qh", "qt", "cc", "th", "tt", "coef", "gain", "lift", "lens", "film", "px", "there", "metre", "qg", "tg", "arm", "shone", "lamp", "wall", "rows", "between", "aside", "held"].map((k) => [k, u(k)]));
  const on = Object.fromEntries(["qc", "qp", "lens", "cc", "cp", "middle", "film", "reach", "z", "face", "near", "mirror", "there", "top", "bottom", "codes", "coded", "led", "glow", "rim"].map((k) => [k, gl.getUniformLocation(body, k)]));
  const coded = squares(gl, s.phone, made);
  gl.useProgram(body); gl.uniform1i(on.codes, 6); gl.useProgram(p);
  const at = stand(s), ends = g.n > g.rooms ? reach(s, at) : { yaw: [-1e9, 1e9], pitch: [-0.5, 1.35] }, start = { yaw: VIEW.side * better(g, at), pitch: VIEW.above, away: at.away };

  let lag = 0, moment = 0, view = { ...start }, goal = { ...start }, held = null, moving = false, due = false, closed = false, screen = [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8]], mode = "around";
  const sorting = () => {
    const worker = new Worker(URL.createObjectURL(new Blob([`(${sorter})()`], { type: "text/javascript" }))), me = { ids: gl.createBuffer(), sorted: 0, split: 0, worker };
    let spare = new Uint32Array(g.n), wanted = null, sent = null, waits = 0;
    worker.postMessage({ xyz: g.xyz, follow: g.follow, grip: g.grip, rooms: g.rooms, heads: g.heads, by: g.by, share: g.share });
    // An order made for another place or moment draws blotches: until the right one is there the last picture stays, though never for long
    me.late = (z, t) => { const off = !!me.of && (dot(me.of.z, z) < 0.9 || Math.abs(me.of.t - t) > 0.4), now = performance.now(); waits = off ? waits || now : 0; return off && now - waits < 400; };
    me.sort = (planes, phone, nodes, step, t = 0) => {
      const key = [...planes.flat(), phone, step ?? 0].map((v) => v.toFixed(4)).join();
      if (!spare || key === wanted) return;
      wanted = key; sent = { z: planes[0].slice(0, 3), t }; worker.postMessage({ planes, phone, order: spare, nodes: nodes?.() }, [spare.buffer]); spare = null;
    };
    worker.onmessage = ({ data }) => {
      if (closed) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, me.ids); gl.bufferData(gl.ARRAY_BUFFER, data.order, gl.DYNAMIC_DRAW);
      spare = data.order; me.of = sent; me.sorted = g.n; me.split = data.split; ask();
    };
    return me;
  };
  const direct = sorting(), glass = s.mirror ? behind(gl, made) : null, hung_ = glass ? await hang(gl, s, base, made) : null, wall = s.wall ? hung_ : null, open = s.wall ? null : hung_, mirrored = glass && sorting();
  // however many things ask for a new picture, there is one per refresh of the display
  const ask = () => { if (!due) { due = true; requestAnimationFrame(() => { due = false; picture(); }); } };
  // pattern: when the pattern read in this very picture was put on the screen, in seconds; else it is the one due then
  const draw = (t, colours, late = 0, pattern = null) => { moment = t; lag = pattern == null ? late - 1e-4 : t - pattern - 1e-3; if (colours) screen = colours; ask(); };

  function picture() {
    if (closed) return;
    const t = moment;
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    let lo = 0, hi = s.t.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (s.t[m] <= t) lo = m; else hi = m - 1; }
    const b = Math.min(s.t.length - 1, lo + 1), k = b > lo ? Math.max(0, Math.min(1, (t - s.t[lo]) / (s.t[b] - s.t[lo]))) : 0;
    const v = (name) => mix(s[name][lo], s[name][b], k), q = (name) => slerp(s[name][lo], s[name][b], k);
    const qp = q("qc"), cp = v("cc"), qh = q("qh"), near = q("qt"), qt = dot(near, qh) < 0 ? near.map((x) => -x) : near, th = v("th"), tt = v("tt");
    // which way the arm is held changes at once, not little by little
    const now = k < 0.5 ? lo : b, arm = s.arm && s.arm.on[now] > 0 ? { q: s.arm.qg[now], t: s.arm.tg[now], of: s.arm.of[now] + 1, on: s.arm.on[now] } : null;
    if (arm && s.arm.of[lo] === s.arm.of[b]) { arm.q = slerp(s.arm.qg[lo], s.arm.qg[b], k); arm.t = mix(s.arm.tg[lo], s.arm.tg[b], k); }
    const room = v("light_room"), person = v("light_person"), below = s.light_body ? v("light_body") : person, back = s.camera === "back", LENS = { front: [6.1 * MM, 61 * MM, 0], back: [-WIDE / 2 + 14 * MM, TALL / 2 - 32.6 * MM, 0] }, middle = s.middle ?? LENS[s.camera] ?? LENS.front;
    // the video goes on before and after the stretch that was rebuilt: the room stays, the person and the phone fade
    const within = Math.max(0, 1 - 4 * Math.max(0, s.t[0] - t, t - s.t.at(-1)));
    const there = within * (Array.isArray(s.person_seen) ? s.person_seen[lo] + (s.person_seen[b] - s.person_seen[lo]) * k : 1);
    const splats = (by, from, count) => {
      if (!count) return;
      gl.useProgram(p); gl.enableVertexAttribArray(id); gl.bindBuffer(gl.ARRAY_BUFFER, by.ids); gl.vertexAttribIPointer(id, 1, gl.UNSIGNED_INT, 0, 4 * from);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    };
    gl.useProgram(p);
    gl.uniform4fv(loc.qh, qh); gl.uniform4fv(loc.qt, qt); gl.uniform3fv(loc.th, th); gl.uniform3fv(loc.tt, tt);
    // whichever side of the phone is towards the person lights them
    const [upper, lower] = coded.rgb(t - lag), facing_ = s.arm?.of ?? s.towards, front = facing_ ? facing_[now] === 0 : s.camera === "front", led_ = front ? 0 : coded.led(t - lag) / coded.top, by_ = s.person.lamp ?? 0;
    gl.uniformMatrix3fv(loc.shone, false, [...(front ? upper : [0, 0, 0]), ...(front ? lower : [0, 0, 0]), led_, led_, led_].map((x) => x * by_)); gl.uniform4f(loc.lamp, ...cp, by_ ? s.unit_m ** 2 : 0);
    gl.uniform1f(loc.metre, s.unit_m ? 1 / s.unit_m : 0);
    gl.uniform4fv(loc.qg, arm?.q ?? [1, 0, 0, 0]); gl.uniform3fv(loc.tg, arm?.t ?? [0, 0, 0]); gl.uniform2f(loc.arm, arm?.of ?? 0, arm?.on ?? 0);
    let step = null;
    if (s.nodes) { // the net has moments of its own
      const T = s.nodes.times; let a = 0, e = T.length - 1; while (a < e) { const m = (a + e + 1) >> 1; if (T[m] <= t) a = m; else e = m - 1; }
      const f = Math.min(T.length - 1, a + 1); step = [a, f, f > a ? Math.max(0, Math.min(1, (t - T[a]) / (T[f] - T[a]))) : 0]; gl.uniform2i(loc.rows, a, f); gl.uniform1f(loc.between, step[2]); const H = s.nodes.hold; gl.uniform2i(loc.held, H?.[a] ?? 0, H?.[f] ?? 0);
    }
    if (s.coef) gl.uniform1fv(loc.coef, v("coef"));
    // Gains of room and person, one or one a colour, and what is added through a camera's own eyes. That was reckoned for the head, which has some added already; a body lit on its own account has not.
    const lit = (r, q, up = 0, deep = null, low = null) => { // low: the body's, with nothing added
      const by = (k, i) => k[i] ?? k, less = [3, 4, 5].map((i) => (deep == null ? 0 : person[i] - below[i])); gl.useProgram(p);
      gl.uniform3fv(loc.gain, [...room.slice(0, 3).map((x, i) => (1 + x) * by(r, i) - 1), ...[person, below].flatMap((l, k) => l.slice(0, 3).map((x, i) => (1 + x) * by((k && low) || q, i) - 1))]);
      gl.uniform3fv(loc.lift, [...room.slice(3).map((x, i) => x * by(r, i) + up), ...person.slice(3).map((x, i) => x * by(q, i) + (deep ?? 0)), ...below.slice(3).map((x, i) => (low ? x * low[i] : (x + less[i]) * by(q, i) + (deep ?? 0)))]);
    };
    lit(1, 1);
    gl.uniform1f(loc.px, 0.3);
    const shows = coded.show(t - lag), led = coded.led(t - lag);

    let stay = false; // the picture in the glass is not ready, so neither is this one
    /** The scene from one place, into a picture w by h: what is behind the phone, the phone, then what is in front of it. */
    const shot = (qc, cc, lens, by, cut, target, hung, held_) => {
      const z = rows(qc)[2], off = -dot(z, cc);
      by.sort([[...z, off], [...left(z, rows(qh)), dot(z, th) + off], [...left(z, rows(qt)), dot(z, tt) + off], ...(arm ? [[...left(z, rows(arm.q)), dot(z, arm.t) + off]] : [])], dot(z, (held_ ?? { cp }).cp) + off, step && (() => planesOf(g, s, z, off, step)), step && step[0] + step[2], t);
      if (!by.sorted || by.late(z, t) || stay) return false;
      gl.useProgram(p); gl.uniform4fv(loc.qc, qc); gl.uniform3fv(loc.cc, cc); gl.uniform4f(loc.wall, ...cut);
      // the room alone, small, for what goes behind everything
      const fs = BLUR / h;
      gl.bindFramebuffer(gl.FRAMEBUFFER, into); gl.viewport(0, 0, BLUR, BLUR); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform4fv(loc.lens, [lens[0] * BLUR / w, lens[1] * fs, lens[2] * BLUR / w, lens[3] * fs]); gl.uniform2f(loc.film, BLUR, BLUR); gl.uniform1f(loc.there, 0);
      splats(by, 0, by.sorted);
      gl.bindFramebuffer(gl.FRAMEBUFFER, target); gl.viewport(0, 0, w, h); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.depthMask(false); gl.activeTexture(gl.TEXTURE7); gl.generateMipmap(gl.TEXTURE_2D);
      gl.useProgram(mist); gl.disableVertexAttribArray(id); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      hung?.();
      // The phone's own surface decides what it hides: it goes first and leaves its depth. Its soft rim and the LED's glow come when it is their turn among the pieces.
      // While it fades it has no surface, and is drawn whole at its turn.
      const solid = within > 0.99, hold = (part) => {
        if (!held_) return;
        const { qp, cp } = held_;
        const seen = Math.sign(dot(rows(qp)[2], cp.map((x, i) => x - cc[i]))) || 1; // 1 when the lens points away from here
        gl.useProgram(body); gl.disableVertexAttribArray(id);
        gl.uniform4fv(on.qc, qc); gl.uniform4fv(on.qp, qp); gl.uniform4fv(on.lens, lens); gl.uniform3fv(on.cc, cc); gl.uniform3fv(on.cp, cp); gl.uniform3fv(on.middle, middle);
        gl.uniform2f(on.film, w, h); gl.uniform2f(on.reach, WIDE / 2, TALL / 2); gl.uniform1f(on.face, back === seen > 0 ? 1 : 0); gl.uniform1f(on.mirror, back ? 1 : -1);
        gl.uniform3fv(on.top, screen[0]); gl.uniform3fv(on.bottom, screen[1]);
        gl.uniform1f(on.there, within); gl.uniform2fv(on.coded, shows); gl.uniform1f(on.glow, 0);
        const deep_ = (back && s.middle ? 1 : -1) * THICK / 2; // the measured middle is the screen's, the usual one lies in the surface of the leading lens
        gl.uniform1f(on.rim, part);
        if (part === 0) gl.depthMask(true);
        if (within) for (let i = 0; i < SLICES; i++) {
          gl.uniform1f(on.z, deep_ + seen * THICK * (0.5 - i / (SLICES - 1))); gl.uniform1f(on.near, i === SLICES - 1 ? 1 : 0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
        gl.depthMask(false);
        if (part && within && led > 0 && back !== seen > 0) { // the lit LED, on the side with the lenses
          gl.uniform1f(on.glow, 1); gl.uniform1f(on.led, Math.min(1, 0.45 + 1.4 * led)); gl.uniform2f(on.reach, 34 * MM, 34 * MM); gl.uniform1f(on.z, deep_ - seen * THICK / 2);
          // 15.8 mm beside the main lens and 9.5 above it: measured from its reflection
          gl.disable(gl.DEPTH_TEST); gl.uniform3fv(on.middle, back ? [-15.8 * MM, -9.5 * MM, middle[2]] : [middle[0] - (WIDE / 2 - 29.8 * MM), middle[1] - (TALL / 2 - 23.1 * MM), middle[2]]);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          if (solid) gl.enable(gl.DEPTH_TEST);
        }
      };
      if (solid) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); hold(0); }
      gl.useProgram(p); gl.uniform4fv(loc.lens, lens); gl.uniform2f(loc.film, w, h); gl.uniform1f(loc.there, there);
      splats(by, 0, by.split);
      hold(solid ? 1 : -1);
      splats(by, by.split, by.sorted - by.split);
      gl.disable(gl.DEPTH_TEST);
      return true;
    };

    // where it is seen from: a place in the room, or one of the phone's own lenses
    let eye, lens, phone = { qp, cp };
    if (mode === "around") {
      eye = eyeAt(at, view.yaw, view.pitch, view.away);
      const f = h / 2 / Math.tan(VIEW.tall / 2); lens = [f, f, w / 2, h / 2];
    } else {
      const own = rows(qp); let other = own.map((r, i) => r.map((x) => (mode === s.camera || i === 1 ? x : -x)));
      const mid = cp.map((x, i) => x + left(middle, own)[i]);
      let cc = mode === s.camera ? cp : mid.map((x, i) => x - left(LENS[mode], other)[i]);
      const e = s.joint && mode === s.camera ? null : s.eyes?.[mode], sure = e ? e.on[lo] + (e.on[b] - e.on[lo]) * k : 0;
      if (sure > 0) { // before the wall its place is taken from the wall, and the phone in the mirror goes with it
        cc = mix(cc, mix(e.cc[lo], e.cc[b], k), sure); other = rows(slerp(quaternion(other), slerp(e.qc[lo], e.qc[b], k), sure));
        const at_ = cc.map((x, i) => x + left(mode === s.camera ? middle : LENS[mode], other)[i]), main = mode === s.camera ? other : other.map((r, i) => (i === 1 ? r : r.map((x) => -x)));
        if (!s.joint) phone = { qp: quaternion(main), cp: at_.map((x, i) => x - left(middle, main)[i]) };
      }
      const [cy, sy, cx, sx] = [Math.cos(view.yaw), Math.sin(view.yaw), Math.cos(view.pitch), Math.sin(view.pitch)], [r, l, a] = other;
      const right = mixed(r, cy, a, -sy), ahead_ = mixed(r, sy, a, cy);
      eye = { qc: quaternion([right, mixed(l, cx, ahead_, sx), mixed(ahead_, cx, l, -sx)]), cc };
      const c = s.cameras.find((q) => q.name === mode), zoom = s.zoom?.[mode], f = h / c.size[1] / view.away * (zoom ? zoom[lo] + (zoom[b] - zoom[lo]) * k : 1); lens = [c.lens[0] * f, c.lens[1] * f, w / 2 + (c.lens[2] - c.size[0] / 2) * f, h / 2 + (c.lens[3] - c.size[1] / 2) * f];
    }
    const turn_ = mode === "around" ? s.whole ? 1 : Math.min(1, Math.max(0, (Math.cos(view.yaw) + 0.35) / 0.5)) : 0; gl.useProgram(p); gl.uniform1f(loc.aside, turn_ * turn_ * (3 - 2 * turn_)); // no more once behind the person, whose back nobody filmed
    // from beyond the mirror one looks through the wall it hangs on: that wall, and what hangs there, is cut away
    let cut = [0, 0, 0, -1], ahead = 0, side = 1;
    const framed = mode !== "around" && open?.known?.some(Boolean); // round glass whose edges were filmed, frame and wall lie where they are
    const close_ = !wall && !framed ? CUT : mode === "around" ? 0.4 : 0.05, eases = mode === "around" ? 0.8 : 0.1; // the phone itself does come this near the glass
    const m = s.mirror?.normal, d = s.mirror?.d;
    let plain = 0;
    if (m) {
      side = Math.sign(dot(m, th) - d) || 1; ahead = side * (dot(m, eye.cc) - d);
      if (wall) plain = Math.min(1, Math.max(0, (ahead - close_) / eases));
      if (ahead < close_) cut = [...m.map((x) => side * x), side * d + CUT * Math.min(1, (CUT - ahead) / CUT)];
      else if (wall) cut = [...m.map((x) => side * x), side * d + 0.02 + (1 - plain) * (CUT - close_)]; // what is cut away comes back as the wall does
    }
    let hung = null;
    const own = s.own?.[mode], seen = own && mix(own[lo], own[b], k);
    // a lens that faces the mirror is taken to see nothing else, unless an edge that was filmed is in its picture
    const filled = !wall && m && mode !== "around" && side * dot(rows(eye.qc)[2], m) < -0.8 && !open?.beside(eye, lens, w, h);
    const part = !filled && open && (mode !== "around" || s.whole) && ahead > 0.3 && open.inView(eye, lens, w, h); // as a lens turns to the glass, it shows in what no wall stands before
    if (filled || part || (plain && wall.inView(eye, lens, w, h))) {
      // the glass shows what is seen from behind it, turned over
      const flip = (x) => x.map((q, i) => q - 2 * dot(x, m) * m[i]), r = rows(eye.qc).map(flip); r[0] = r[0].map((x) => -x);
      const cc = eye.cc.map((x, i) => x - 2 * (dot(eye.cc, m) - d) * m[i]), dim = s.glass?.[mode];
      if (dim) lit(...inGlass(mix(dim[lo], dim[b], k))); // through the phone's own camera the glass is as bright and as warm as it was filmed
      else if ((filled || part) && own) lit(seen.slice(0, 3), seen.slice(4, 7), seen[3], seen[7]);
      const drawn = shot(quaternion(r), cc, [lens[0], lens[1], w - lens[2], lens[3]], mirrored, [...m.map((x) => side * x), side * d + 0.02], glass(w, h), null, phone);
      stay = !drawn && mirrored.sorted;
      if (dim || filled || part) lit(1, 1);
      if (filled) {
        if (!drawn) return;
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, glass(w, h)); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
        gl.blitFramebuffer(0, 0, w, h, w, 0, 0, h, gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        canvas.style.opacity = 1;
        return;
      }
      if (drawn || wall) hung = () => { gl.disableVertexAttribArray(id); hung_.draw(eye, lens, w, h, part ? within : plain, s.wall?.light && mix(s.wall.light[lo], s.wall.light[b], k)); };
    }
    if (own) lit(seen.slice(0, 3), seen.slice(4, 7), seen[3], seen[7]); // as bright and as warm as this camera films it
    if (!shot(eye.qc, eye.cc, lens, direct, cut, null, hung, mode === "around" ? phone : null)) return;
    canvas.style.opacity = 1;
  }

  // eases to where the hand has put it, and stays there
  const glide = () => {
    moving = false;
    if (closed) return;
    let left_ = 0;
    for (const k of ["yaw", "pitch", "away"]) { const d = goal[k] - view[k]; left_ += Math.abs(d); view[k] += d * 0.28; }
    if (left_ > 1e-3) go(); else view = { ...goal };
    picture();
  };
  const go = () => { if (!moving) { moving = true; requestAnimationFrame(glide); } };
  const zoom = (by) => { goal.away = mode === "around" ? Math.min(VIEW.far, Math.max(VIEW.near, goal.away * by)) : Math.min(2.5, Math.max(0.4, goal.away * by)); go(); };
  const fingers = new Map(), spread = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
  canvas.onclick = (e) => e.stopPropagation();
  canvas.onpointerdown = (e) => { fingers.set(e.pointerId, [e.clientX, e.clientY]); held = true; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = (e) => {
    const was = fingers.get(e.pointerId);
    if (!was) return;
    const before = fingers.size === 2 && spread();
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.size === 2) return zoom(before / Math.max(1, spread()));
    const [yaw, pitch] = mode === "around" ? [ends.yaw, ends.pitch] : [[-1e9, 1e9], [-0.5, 1.35]], within = (v, [a, b]) => Math.min(b, Math.max(a, v));
    goal.yaw = within(goal.yaw - (e.clientX - was[0]) * 0.007, yaw); goal.pitch = within(goal.pitch + (e.clientY - was[1]) * 0.006, pitch); go();
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => fingers.delete(e.pointerId);
  // the wheel moves the page until the scene has been taken hold of
  canvas.onpointerleave = () => { held = null; };
  canvas.addEventListener("wheel", (e) => { if (!held && !e.ctrlKey) return; e.preventDefault(); zoom(Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0015))); }, { passive: false });
  const home = () => (mode === "around" ? start : { yaw: 0, pitch: 0, away: 1 });
  canvas.ondblclick = () => { const h_ = home(), round = Math.round((goal.yaw - h_.yaw) / (2 * Math.PI)) * 2 * Math.PI; goal = { ...h_, yaw: h_.yaw + round }; go(); };
  const from = (name) => { mode = name; view = { ...home() }; goal = { ...view }; ask(); };
  const close = () => { closed = true; for (const q of [direct, mirrored]) if (q) { q.worker.terminate(); gl.deleteBuffer(q.ids); } made.forEach((x) => gl.deleteTexture(x)); gl.deleteBuffer(quad); gl.deleteProgram(p); gl.deleteProgram(body); };
  return { draw, close, from, guessed: !!s.whole, modes: ["around", ...(Array.isArray(s.cameras) ? s.cameras.map((c) => c.name) : [])], camera: s.camera, look: (yaw, pitch, away) => { goal = { yaw, pitch, away: away ?? goal.away }; view = { ...goal }; ask(); } };
}
