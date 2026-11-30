// Drag-to-wipe comparison: each card stacks a "Segmented" video over a "Removed" video; all cards in a group
// share one divider position. The divider sweeps on its own until the viewer drags it.
(() => {
  "use strict";
  window.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-wipe-group]").forEach((group) => {
      const cards = [...group.querySelectorAll("[data-wipe]")];
      const videos = cards.flatMap((c) => [...c.querySelectorAll("video")]);
      let x = 50, auto = true, t0 = performance.now();
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

      const set = (pct) => {
        x = Math.max(0, Math.min(100, pct));
        cards.forEach((c) => {
          c.querySelector(".wipe-over").style.clipPath = `inset(0 ${100 - x}% 0 0)`;
          c.querySelector(".wipe-handle").style.left = `${x}%`;
          c.querySelector(".wipe-handle").setAttribute("aria-valuenow", Math.round(x));
        });
      };
      set(50);

      // keep every video of the group on the same frame
      const lead = videos[0];
      const sync = () => {
        for (const v of videos.slice(1)) if (Math.abs(v.currentTime - lead.currentTime) > 0.06) v.currentTime = lead.currentTime;
      };
      const start = () => { videos.forEach((v) => { const p = v.play(); if (p) p.catch(() => {}); }); };
      new IntersectionObserver((es) => {
        if (es.some((e) => e.isIntersecting)) start(); else videos.forEach((v) => v.pause());
      }, { rootMargin: "200px" }).observe(group);

      const loop = (now) => {
        if (auto && !reduce) set(50 + 42 * Math.sin((now - t0) / 1400));
        sync();
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);

      cards.forEach((c) => {
        const stage = c.querySelector(".wipe-stage"), handle = c.querySelector(".wipe-handle");
        const toPct = (e) => { const r = stage.getBoundingClientRect(); return ((e.clientX - r.left) / r.width) * 100; };
        let dragging = false;
        stage.addEventListener("pointerdown", (e) => { dragging = true; auto = false; stage.setPointerCapture(e.pointerId); set(toPct(e)); });
        stage.addEventListener("pointermove", (e) => { if (dragging) set(toPct(e)); });
        stage.addEventListener("pointerup", () => { dragging = false; });
        stage.addEventListener("pointercancel", () => { dragging = false; });
        handle.addEventListener("keydown", (e) => {
          if (e.key === "ArrowLeft" || e.key === "ArrowRight") { auto = false; set(x + (e.key === "ArrowLeft" ? -5 : 5)); e.preventDefault(); }
        });
      });
    });
  });
})();
