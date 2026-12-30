const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Explanations for the sources of randomness. Without this script the browser shows its own tooltip
{
  const box = Object.assign(document.createElement("div"), { id: "tip", hidden: true }), hide = () => (box.hidden = true);
  document.body.append(box);
  for (const g of document.querySelectorAll(".tip")) {
    const t = g.querySelector("title"), words = t.textContent; t.remove();
    const show = () => {
      box.textContent = words; box.hidden = false;
      const r = g.getBoundingClientRect(), w = box.offsetWidth, x = Math.min(Math.max(r.left, 8), document.documentElement.clientWidth - w - 8);
      box.style.left = `${x + scrollX}px`; box.style.top = `${r.bottom + scrollY + 6}px`;
    };
    g.addEventListener("pointerenter", show); g.addEventListener("focus", show); g.addEventListener("click", show);
    g.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && hide()); g.addEventListener("blur", hide);
  }
  addEventListener("keydown", (e) => e.key === "Escape" && hide());
}

// Animated figures: they run only while on screen, and hold still for people who ask for less motion
{
  const figs = [...document.querySelectorAll("figure:has(animate)")], seen = new Map();
  const run = (fig, on) => fig.querySelectorAll("svg").forEach((s) => (on ? s.unpauseAnimations() : s.pauseAnimations()));
  if (calm) for (const a of document.querySelectorAll("animate, animateTransform, animateMotion")) a.remove();
  else if (figs.length && "IntersectionObserver" in window) {
    const watch = new IntersectionObserver((es) => es.forEach((e) => {
      const f = seen.get(e.target); f.shown = e.isIntersecting;
      if (f.shown && !f.begun) { f.begun = true; e.target.querySelectorAll("svg").forEach((s) => s.setCurrentTime(0)); }
      run(e.target, f.shown);
    }), { threshold: 0.2 });
    for (const fig of figs) { seen.set(fig, { shown: false, begun: false }); run(fig, false); watch.observe(fig); }
  }
}

// Marks the section being read in the sidebar
{
  const links = [...document.querySelectorAll("nav a")], heads = links.map((a) => document.querySelector(a.hash));
  let queued = false;
  const mark = () => {
    queued = false;
    const end = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    const at = end ? heads.length - 1 : heads.findLastIndex((h) => h.getBoundingClientRect().top < innerHeight * 0.3);
    links.forEach((a, i) => (i === at ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
  };
  addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(mark); } }, { passive: true });
  addEventListener("resize", mark); mark();
}

// The viewer in the demo is as tall as what it shows
for (const v of document.querySelectorAll("iframe")) v.addEventListener("load", () => {
  const page = v.contentDocument?.body;
  if (page) new ResizeObserver(() => (v.style.height = `${page.offsetHeight}px`)).observe(page);
});
