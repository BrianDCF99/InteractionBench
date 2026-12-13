"use strict";
// Rules tab, steps 4 and 5: which metrics to measure (the type's bank, written to the scenario's metric_scope) and your own metrics matched to ours.

// ---- step 4: the metric bank --------------------------------------------------------------------------------------------------------
function stepMetrics(ty, r, t, live) {
  const pill = (m) => {
    const b = h("button", { class: "mpill pick", "aria-pressed": String(r.ticked.includes(m.scope)), onclick: () => {
      r.ticked = r.ticked.includes(m.scope) ? r.ticked.filter((x) => x !== m.scope) : [...r.ticked, m.scope];
      if (st.rs) st.rs.on = null;   // Results follows the ticks made here
      b.setAttribute("aria-pressed", String(r.ticked.includes(m.scope))); live(); } }, keyName(m.key));
    return b;
  };
  const own = r.own.filter((m) => m.maps_to === "own").map((m) => h("button", { class: "mpill pick", "aria-pressed": String(m.on !== false), onclick: (e) => { m.on = m.on === false; e.currentTarget.setAttribute("aria-pressed", String(m.on)); } }, m.label || m.name));
  return card(4, "Which metrics to measure", "This is the metric bank for the type chosen in step 1. Tap to choose.",
    CONFIG.bank.groups.flatMap(([gid, title]) => {
      const items = CONFIG.bank.metrics.filter((m) => m.group === gid && inScope(r.base, m));
      return gid === "physical" ? [h("p", { class: "glabel", text: title }), h("div", {}, CONFIG.bank.physics.map((x) => h("button", { class: "mpill pick", disabled: true, title: DEMO && DEMO.physics ? "measured for every physics run and shown in its card (Viewer, Results); not chosen here" : "needs physics runs, which do not exist yet" }, x)))]
        : items.length ? [h("p", { class: "glabel", text: title }), h("div", {}, items.map(pill))] : [];
    }),
    own.length ? [h("p", { class: "glabel", text: "Your metrics" }), h("div", {}, own), h("p", { class: "small muted", text: "Your own metrics are listed in the metrics file you export; evalkit does not compute them." })] : null,
    helpNote("Measurement windows", h("p", { class: "small muted", text: "Hand gap and task success only exist inside the window; the rest are measured over the whole clip." })));
}

// ---- step 5: bring your own metrics ---------------------------------------------------------------------------------------------------
const LEVEL = { matched: ["met", "matched"], confirm: ["guess", "please confirm"], needs: ["notmet", "needs you"] };
function stepOwn(ty, r, t, live) {
  if (DEMO_MENUS) return card(null, "Your metrics (optional)", "Not in this demo: it needs a metrics file of your own. The metric bank in step 4 is the menu.");
  const mine = CONFIG.bank.metrics.filter((m) => inScope(r.base, m)), words = (m) => [m.key, m.scope, keyName(m.key), ...m.aliases];
  const load = (text) => {
    const p = parseOwn(text);
    if (!p.ok) { r.ownErr = p.errors; r.own = []; return render(); }
    r.ownErr = [];
    r.own = p.metrics.map((m) => { const g = matchOwn(m.name, mine.map((x) => ({ scope: x.scope, words: words(x) }))); return { ...m, level: g.level, maps_to: g.scope || "own", confirmed: false }; });
    render();
  };
  const picker = h("input", { type: "file", accept: ".json,.yaml,.yml,.txt", "aria-label": "Upload your metrics file", onchange: (e) => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    const rd = new FileReader(); rd.onload = () => load(String(rd.result)); rd.onerror = () => { r.ownErr = ["file: could not be read"]; render(); }; rd.readAsText(f);
  } });
  const rows = r.own.map((m) => h("tr", {}, h("td", { class: "mono", text: m.name }), h("td", {}, h("select", { "aria-label": "Match for " + m.name, onchange: (e) => { m.maps_to = e.target.value; m.confirmed = false; } },
      h("option", { value: "own", selected: m.maps_to === "own" }, "Keep as my own metric"), mine.map((x) => h("option", { value: x.scope, selected: m.maps_to === x.scope }, keyName(x.key))))),
    h("td", {}, st_chip(...LEVEL[m.confirmed ? "matched" : m.level]))));
  return card(null, "Your metrics (optional)", "Have your own metric definitions? Upload them and we match them to ours. Optional.",
    h("div", { class: "fld" }, h("label", { text: "Metrics file (JSON or YAML)" }), picker, h("button", { onclick: () => download("metrics_file_format.yaml", OWN_TEMPLATE) }, "Download our format")),
    r.ownErr && r.ownErr.length ? h("ul", { class: "errs", role: "alert" }, r.ownErr.map((e) => h("li", { text: e }))) : null,
    r.own.length ? h("div", {}, h("p", { class: "glabel", text: "We matched your names. Please check them." }),
      h("table", { class: "own" }, h("thead", {}, h("tr", {}, h("th", { text: "Your name" }), h("th", { text: "Our metric" }), h("th", {}))), h("tbody", {}, rows)),
      h("div", { class: "btns" }, h("button", { onclick: () => { r.own.forEach((m) => { m.confirmed = true; if (m.maps_to !== "own" && !r.ticked.includes(m.maps_to)) r.ticked.push(m.maps_to); }); r.ownMsg = "Matches confirmed. Matched metrics are ticked in step 4; the rest are listed there as yours."; render(); } }, "Confirm matches")),
      r.ownMsg ? h("p", { class: "small", role: "status", text: r.ownMsg }) : null) : helpNote("Metric file format", h("p", { class: "small muted", text: "No file yet. The format holds names, units and which direction is better: no numbers." })));
}
