"use strict";
// Shared by the run catalogue and the evaluator pages. Text/nodes only; never HTML strings.
window.ResearchHelp = (() => {
  let serial = 0, active = null;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
  function close(restore = false) {
    if (!active) return;
    const a = active; active = null; clearTimeout(a.timer);
    a.panel.hidden = true; a.button.setAttribute("aria-expanded", "false");
    if (restore) a.button.focus({ preventScroll: true });
    // focus() fires the focus handler: closing with Escape must stay closed.
    if (active === a) { active = null; a.panel.hidden = true; a.button.setAttribute("aria-expanded", "false"); }
  }
  function place(a) {
    const r = a.button.getBoundingClientRect(), p = a.panel;
    const margin = 12, width = Math.max(0, Math.min(380, innerWidth - margin * 2));
    p.style.width = width + "px";
    p.style.left = Math.max(margin, Math.min(r.left, innerWidth - width - margin)) + "px";
    p.style.maxHeight = Math.max(40, innerHeight - margin * 2) + "px";
    const height = p.getBoundingClientRect().height;
    const below = r.bottom + height <= innerHeight - margin;
    p.style.top = Math.max(margin, Math.min(below ? r.bottom : r.top - height, innerHeight - height - margin)) + "px";
  }
  function note(label, ...content) {
    const wrap = el("span", "research-help"), button = el("button", "help-trigger", "!");
    button.type = "button";
    button.id = "help-button-" + ++serial;
    button.setAttribute("aria-label", "About " + label);
    button.setAttribute("aria-expanded", "false");
    const panel = el("span", "help-panel");
    panel.id = "help-content-" + serial;
    panel.hidden = true; panel.setAttribute("role", "note"); panel.setAttribute("aria-labelledby", button.id);
    button.setAttribute("aria-controls", panel.id);
    panel.append(el("strong", "help-title", label));
    const body = el("span", "help-body");
    body.id = "help-description-" + serial; button.setAttribute("aria-describedby", body.id);
    for (const c of content.flat()) if (c != null && c !== false) body.append(c);
    const dismiss = el("button", "help-close", "Close help"); dismiss.type = "button";
    dismiss.addEventListener("click", () => close(true));
    panel.append(body, dismiss); wrap.append(button, panel);
    const a = { wrap, button, panel, pinned: false, timer: null };
    const open = () => { clearTimeout(a.timer); if (active !== a) { close(); active = a; a.pinned = false; } panel.hidden = false; button.setAttribute("aria-expanded", "true"); place(a); };
    wrap.addEventListener("pointerenter", (e) => { if (e.pointerType !== "touch") open(); });
    wrap.addEventListener("pointerleave", () => { a.timer = setTimeout(() => { if (active === a && !a.pinned && !wrap.contains(document.activeElement)) close(); }, 150); });
    wrap.addEventListener("focusin", open);
    wrap.addEventListener("focusout", (e) => { if (!wrap.contains(e.relatedTarget) && active === a) close(); });
    button.addEventListener("click", () => { if (active === a && a.pinned) close(); else { open(); a.pinned = true; } });
    return wrap;
  }
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && active) { e.preventDefault(); close(true); } });
  document.addEventListener("click", (e) => { if (active && !active.wrap.contains(e.target)) close(); });
  window.addEventListener("resize", () => { if (active) place(active); });
  window.addEventListener("scroll", () => { if (active) { if (!active.wrap.isConnected) close(); else place(active); } }, true);
  function enhance(root = document) {
    for (const source of root.querySelectorAll("[data-help]")) {
      const label = source.getAttribute("data-help"), row = el("span", "help-note");
      row.append(label, note(label, ...source.childNodes)); source.replaceWith(row);
    }
  }
  document.addEventListener("DOMContentLoaded", () => enhance());
  return { note, close, enhance };
})();
