// gfem additions to Shibuya's own JS. Shibuya toggles the drawer (#head-nav) and
// sets aria-expanded; this adds the rest of the gfem behaviour.
(function () {
  // 1. Header nav: mark the current section (Shibuya's nav-links.html emits no current state).
  const here = location.pathname;
  const links = [...document.querySelectorAll(".sy-head-links a[href]")];
  const section = (a) => new URL(a.getAttribute("href"), location.href).pathname.replace(/[^/]*$/, "");
  const brand = document.querySelector(".sy-head-brand");
  const root = brand ? new URL(brand.getAttribute("href"), location.href).pathname.replace(/[^/]*$/, "") : "/";
  let best = null;
  for (const a of links) {
    const p = new URL(a.getAttribute("href"), location.href).pathname;
    const s = section(a);
    if (p === here || (s !== root && here.startsWith(s) && (!best || s.length > section(best).length))) best = a;
  }
  // a section is a directory (tutorials/, recipes/, api/); single pages match exactly
  if (best) best.setAttribute("aria-current", "page");

  // 2. Notebook cells cannot take :emphasize-lines:, so a cell tagged "decisive" gets its
  //    jax.grad / jax.value_and_grad line washed like an emphasized code-block line.
  document.querySelectorAll(".cell.tag_decisive .cell_input .highlight pre > span[data-line]").forEach((l) => {
    if (/jax\.(value_and_)?grad\(/.test(l.textContent)) l.innerHTML = '<span class="hll">' + l.innerHTML + "</span>";
  });
  // 3. On-page TOC: before the first scroll, mark the first section (Shibuya's scroll-spy takes over).
  const toc = document.querySelector(".localtoc li");
  if (toc && !document.querySelector(".localtoc li.active") && scrollY < 40) toc.classList.add("active");

  // 4. Search modal: the "search page" link carries the typed query to Sphinx's search page.
  document.querySelector(".gfem-search-page")?.addEventListener("click", (e) => {
    const q = document.querySelector("#gfem-search-modal .pf-input")?.value.trim();
    if (q) e.currentTarget.search = "?q=" + encodeURIComponent(q);
  });

  // 5. Sidebar groups: each caption toggles its list. The group holding this page opens;
  //    the others keep the state last chosen in this browser (closed by default).
  const store = {
    get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
    set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
  };
  document.querySelectorAll(".globaltoc").forEach((tree, t) => {
    tree.querySelectorAll(":scope > p.caption").forEach((cap, i) => {
      const list = cap.nextElementSibling;
      if (!list || list.tagName !== "UL" || list.children.length < 2) return;
      const label = cap.textContent.trim(), key = "gfem-toc:" + label;
      const here = !!list.querySelector(".current");
      const set = (open) => { b.setAttribute("aria-expanded", open); list.hidden = !open; };
      const b = document.createElement("button");
      b.type = "button";
      b.className = "gfem-toc-toggle";
      list.id ||= `gfem-toc-${t}-${i}`;
      b.setAttribute("aria-controls", list.id);
      b.append(...cap.childNodes);
      cap.append(b);
      set(here || store.get(key) === "open");
      b.addEventListener("click", () => {
        const open = b.getAttribute("aria-expanded") !== "true";
        set(open);
        store.set(key, open ? "open" : "closed");
      });
    });
  });

  // 6. Figures. A scene is loaded on a click: "Rotate in 3D" swaps the still for the iframe
  //    of the theme on show, whose data-src is the offline viewer (nothing is fetched before).
  //    A loop plays while it is on screen, unless the reader paused it, and stays on its
  //    poster under reduced motion (its controls still play it).
  document.querySelectorAll("figure.gfem-scene-figure").forEach((fig) => {
    const open = fig.querySelector(".gfem-scene-open");
    if (!open) return;
    open.hidden = false;
    // only the theme on show loads: the other one stays hidden by Shibuya's theme classes,
    // and loads when the theme is switched
    const load = () => fig.querySelectorAll("iframe.gfem-scene:not([hidden])").forEach((frame) => {
      if (getComputedStyle(frame).display !== "none" && !frame.src) frame.src = frame.dataset.src;
    });
    open.addEventListener("click", () => {
      fig.querySelectorAll("iframe.gfem-scene").forEach((frame) => { frame.hidden = false; });
      fig.querySelectorAll(":scope > img").forEach((img) => { img.hidden = true; });
      open.hidden = true;
      load();
      new MutationObserver(load).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    });
  });
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const loops = document.querySelectorAll("figure.gfem-loop video");
  if ("IntersectionObserver" in window) {
    // A pause the observer did not ask for is the reader's: it stops autoplay for that loop
    // until the reader plays it again. A user pause is told from the observer's by a flag set
    // just before the observer's own pause(), which the "pause" event then consumes.
    const watch = new IntersectionObserver((entries) => {
      if (still.matches) return;
      entries.forEach((e) => {
        const v = e.target;
        if (e.isIntersecting) {
          if (!v.dataset.userPaused) v.play().catch(() => {});
        } else if (!v.paused) {
          v.dataset.autoPause = "1";
          v.pause();
        }
      });
    }, { threshold: 0.5 });
    loops.forEach((v) => {
      v.addEventListener("pause", () => {
        if (v.dataset.autoPause) delete v.dataset.autoPause;
        else v.dataset.userPaused = "1";
      });
      v.addEventListener("play", () => { delete v.dataset.userPaused; });
      watch.observe(v);
    });
    // Reduced motion turned on in mid-session: every loop stops, and none starts by itself
    // (turned off again, the loops in view start again, unless the reader paused them).
    still.addEventListener("change", () => {
      loops.forEach((v) => {
        if (still.matches && !v.paused) { v.dataset.autoPause = "1"; v.pause(); }
        watch.unobserve(v);
        watch.observe(v);
      });
    });
  }

  // 7. Drawer: focus moves to the first link on open; Escape closes and returns focus to Menu.
  const btn = document.querySelector(".gfem-menu"), nav = document.getElementById("head-nav");
  if (!btn || !nav) return;
  btn.addEventListener("click", () => {
    requestAnimationFrame(() => {
      if (btn.getAttribute("aria-expanded") === "true") nav.querySelector(".sy-head-links a, .gfem-drawer-tree a")?.focus();
    });
  });
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && btn.getAttribute("aria-expanded") === "true") { btn.click(); btn.focus(); }
  });
})();
