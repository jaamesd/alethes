// The film of the camera that saw the person directly, seen from a little to either side (checks/turned/film.py): one film with a grid of views, of which one is shown.
export const viewAt = (yaw, s) => Math.max(0, Math.min(s.views - 1, Math.round(((yaw + s.turn) / (2 * s.turn)) * (s.views - 1))));
/** The picture nearest to that second of the recording, as a place in the film; -1 where none was taken within a quarter of a second */
export function pictureAt(t, times) {
  let a = 0, b = times.length - 1;
  while (a < b) { const m = (a + b) >> 1; if (times[m] < t) a = m + 1; else b = m; }
  const i = a > 0 && t - times[a - 1] < times[a] - t ? a - 1 : a;
  return Math.abs(times[i] - t) <= 0.25 ? i : -1;
}
export async function openTurned(canvas, base, stamp, leads, signal) {
  const s = await fetch(`${base}/turned.json?stamp=${encodeURIComponent(stamp)}`, { signal }).then((r) => (r.ok ? r.json() : null));
  if (!s) return null;
  const film = document.createElement("video"), g = canvas.getContext("2d"), cols = s.views / s.rows;
  Object.assign(film, { muted: true, playsInline: true, preload: "auto", src: `${base}/turned.mp4?v=${s.v}` });
  let yaw = 0, goal = null, wanted = -1, closed = false, came = performance.now();
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const at = () => (wanted + 0.5) / s.fps;
  const show = () => {
    // the newest wish counts, also one that came while the film was still on its way to an older one
    if (leads.paused && wanted >= 0 && !film.seeking && Math.abs(film.currentTime - at()) > 0.4 / s.fps) film.currentTime = at();
    if (closed) return;
    if (wanted < 0) return g.clearRect(0, 0, canvas.width, canvas.height); // nothing was filmed then
    if (film.readyState < 2) return;
    // until it is taken hold of it sways, as a still view looks like the film itself
    yaw = goal ?? (calm ? 0 : Math.sin((performance.now() - came) / 1600) * s.turn * 0.75);
    const k = viewAt(yaw, s), q = devicePixelRatio || 1, W = Math.round(canvas.clientWidth * q), H = Math.round(canvas.clientHeight * q);
    if (!W || !H) return;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const w = film.videoWidth / cols, h = film.videoHeight / s.rows, by = Math.max(W / w, H / h), x = W / by, y = H / by;
    g.drawImage(film, (k % cols) * w + (w - x) / 2, Math.floor(k / cols) * h + (h - y) * 0.25, x, y, 0, 0, W, H);
  };
  const keep = () => { if (closed) return; requestAnimationFrame(keep); show(); };
  try {
    await new Promise((yes, no) => { film.addEventListener("loadeddata", yes, { once: true }); film.addEventListener("error", no, { once: true }); signal?.addEventListener("abort", no, { once: true }); });
  } catch { return null; }
  keep();
  const across = (e) => { const q = canvas.getBoundingClientRect(); goal = Math.max(-1, Math.min(1, 2 * (e.clientX - q.left) / q.width - 1)) * s.turn; };
  const free = () => { goal = null; came = performance.now(); };
  canvas.onpointermove = across; canvas.onpointerdown = (e) => { across(e); if (e.pointerType === "touch") canvas.setPointerCapture(e.pointerId); }; canvas.onpointerleave = free; canvas.onpointercancel = free;
  return {
    modes: ["turn"], guessed: true, turned: true,
    draw(t) {
      wanted = pictureAt(t, s.t);
      if (wanted < 0 || leads.paused) return film.pause();
      const off = at() - film.currentTime;
      if (Math.abs(off) > 0.4 && !film.seeking) film.currentTime = at();
      film.playbackRate = Math.abs(off) < 0.08 ? 1 : Math.max(0.6, Math.min(1.6, 1 + off));
      if (film.paused) film.play().catch(() => {});
    },
    from() {},
    close() { closed = true; film.pause(); film.removeAttribute("src"); film.load(); canvas.onpointermove = canvas.onpointerdown = canvas.onpointerleave = canvas.onpointercancel = null; },
  };
}
