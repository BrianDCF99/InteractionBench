"use strict";
// DOM helpers, shared widgets, top bar and tabs.
function h(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) { if (v) e.addEventListener(k.slice(2), v); }
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, String(v));
  }
  for (const c of kids.flat()) { if (c != null && c !== false) e.append(c); }
  return e;
}
const SVGNS = "http://www.w3.org/2000/svg";   // an XML namespace name, not a request
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) { if (k === "text") e.textContent = v; else e.setAttribute(k, String(v)); }
  for (const c of kids) { if (c) e.append(c); }
  return e;
}
// hiddenTabs (config/tabs.json) are not in the tab bar and nothing links to them; their #hash route still works. To bring one back, move its entry into "tabs".
const route = () => ([...CONFIG.tabs, ...(CONFIG.hiddenTabs || [])].some(([id]) => "#" + id === location.hash) ? location.hash.slice(1) : CONFIG.tabs[0][0]);   // the first tab is the landing page

const st_chip = (kind, text, title) => h("span", { class: "chip st-" + kind, title: title || null, text });
// The basis of one threshold (guess / reported / observed / calibrated, its source in the tooltip) and whether the value is the shipped default or a user value.
// `info` is a record of meta.thresholds; null when the report recorded none (an older report): said so, never assumed.
function basisChips(info) {
  if (!info) return h("span", {}, st_chip("todo", "basis not recorded", "this report was made before the basis of each threshold was recorded"));
  const user = info.origin && info.origin.kind === "user";
  return h("span", { class: "bchips" }, st_chip(info.basis, info.basis, info.basis + ": " + info.basis_source), " ",
    st_chip(user ? "user" : "default", user ? "your value" : "default", originText(info.origin)));
}
const tableThr = (t, key) => (t && t.thresholds && t.thresholds[key]) || null;
const candSpan = (t, i, text, extra) => { const e = h("span", { class: (i === st.method ? "sel " : "") + (extra || ""), text }); e.style.color = candColor(t.columns[i]); return e; };
const colsStyle = (n) => "grid-template-columns:minmax(0,1.5fr)" + " minmax(0,1fr)".repeat(n);

// ---- top bar and tabs ------------------------------------------------------------------------------
function renderTop() {
  const t = cur(), top = document.getElementById("top");
  top.replaceChildren(
    h("div", { class: "group", role: "group", "aria-label": "Clip" },
      shown().map((x) => h("button", { class: "pill", "aria-pressed": String(x.clip_id === st.clip), title: "clip " + x.clip_id + ", scenario " + x.header.scenario,
        onclick: () => { st.clip = x.clip_id; st.frame = 0; st.play = false; st.method = Math.min(st.method, x.columns.length - 1); render(); } },
        CONFIG.scenarios[x.header.scenario] + " " + x.clip_id))),
    h("div", { class: "group", role: "group", "aria-label": "Method" },
      (t ? t.columns : []).map((c, i) => {
        const b = h("button", { class: "pill", "aria-pressed": String(i === st.method), title: c, onclick: () => { st.method = i; render(); } }, h("span", { class: "dot" }), candName(c));
        b.style.setProperty("--c", candColor(c));
        return b;
      })),
    h("span", { class: "tag", text: CONFIG.tag }),
    h("div", { class: "note", text: CONFIG.licence }));
}
const TABS = CONFIG.tabs;
function renderTabs() {
  renderWorkspaceNav();
  const nav = document.getElementById("tabs"), now = route();
  nav.replaceChildren(...TABS.map(([id, label], i) => h("button", { role: "tab", id: "tab-" + id, "aria-selected": String(id === now), "aria-controls": "root",
    tabindex: id === now ? "0" : "-1", onclick: () => { location.hash = "#" + id; },
    onkeydown: (e) => {
      const to = { ArrowRight: (i + 1) % TABS.length, ArrowLeft: (i + TABS.length - 1) % TABS.length, Home: 0, End: TABS.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault(); location.hash = "#" + TABS[to][0];
      setTimeout(() => { const b = document.getElementById("tab-" + TABS[to][0]); if (b) b.focus(); }, 0);
    } }, label)));
  const root = document.getElementById("root");
  root.setAttribute("role", "tabpanel"); root.setAttribute("aria-labelledby", "tab-" + now);
}

// Help keeps complete explanations available without interrupting the working surface.
const helpNote = (label, ...content) => ["Rules", "Viewer", "Results", "Interaction types", "Data sources"].includes(label)
  ? h("span", { class: "page-help" }, window.ResearchHelp.note(label, ...content))
  : h("div", { class: "help-note" }, label, window.ResearchHelp.note(label, ...content));
function renderWorkspaceNav() {
  const nav = document.getElementById("workspace-nav");
  if (!nav) return;
  const now = route(), paths = [["library", "Library", "Choose an interaction"], ["rules", "Rules", "Set scoring"], ["viewer", "Viewer", "Compare runs"], ["results", "Results", "Review and export"]];
  const flow = document.getElementById("workspace-flow"), index = paths.findIndex(([id]) => id === now);
  if (flow) flow.replaceChildren(...[paths[index - 1], paths[index + 1]].filter(Boolean).map(([id, label, sub]) => h("a", { href: "#" + id, "data-next": id }, label + ": " + sub)));
  nav.replaceChildren(
    RESULTS_PAGE ? h("a", { class: "back-link", href: "/", text: "All runs" }) : h("span", { class: "workspace-name", text: "Interaction evaluation" }),
    h("span", { class: "workspace-name", text: RESULTS_PAGE ? "Evaluation workspace" : "Saved metrics" }),
    window.ResearchHelp.note("workspace", "Choose an interaction in Library, edit scoring in Rules, compare saved runs in Viewer and download from Results. The tabs keep unsaved edits while this page stays open. Apply recomputes the saved clip; navigating alone does not score it."));
}

function referenceNote(label) {
  if (!label) return null;
  const provisional = /stand.in|provisional|not recorded/i.test(label);
  return h("div", { class: "help-note" }, provisional ? st_chip("guess", "Human reference: provisional") : "Human reference", window.ResearchHelp.note("human reference provenance", label));
}
