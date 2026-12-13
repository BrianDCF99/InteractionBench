"use strict";
// Discover terminal-launched evaluations without replacing the reader's Rules draft or pane choices.
// This endpoint exists only on the saved-results server; static evaluator pages keep their build-time data.
let discoveryTimer = null;
async function discoverResults() {
  try {
    if (st.applying || document.hidden) return;
    const revision = await fetch("api/revision", { headers: { Accept: "application/json" } });
    if (!revision.ok) throw new Error("results revision returned " + revision.status);
    if ((await revision.json()).fingerprint === DEMO.fingerprint) return;
    const response = await fetch("api/snapshot", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("results discovery returned " + response.status);
    const next = await response.json();
    if (!next || typeof next.fingerprint !== "string" || !next.data || !next.demo || !next.config) throw new Error("invalid results snapshot");
    if (next.fingerprint === DEMO.fingerprint) return;
    const old = DATA.evaluations || [];
    if (st.vw) for (const tile of st.vw.tiles) {
      const entry = old.find((e) => e.clip === tile.clip && e.column === tile.method && (tile.mode === "kinematic" ? e.representative : e.mode === tile.mode));
      const candidates = (next.data.evaluations || []).filter((e) => entry && e.clip === entry.clip);
      const matching = candidates.filter((e) => entry && entry.evaluation_id && e.evaluation_id === entry.evaluation_id);
      // A run can have several evaluated profiles/settings. Prefer its exact
      // evaluation, retaining its catalogue key when duplicate copies exist.
      let current = matching.find((e) => e.mode === entry.mode);
      // Root reconfiguration changes opaque keys and display labels. Only a
      // unique evaluation identity can safely recover that run across roots.
      if (!current && matching.length === 1) current = matching[0];
      if (!current && entry) current = candidates.find((e) => e.mode === entry.mode && e.column === entry.column);
      if (current) {
        tile.method = current.column;
        if (tile.mode !== "kinematic") tile.mode = current.mode;
      }
    }
    Object.assign(DATA, next.data);
    Object.assign(DEMO, next.demo);
    Object.assign(CONFIG, next.config.theme, next.config.tabs, next.config.metrics, { viewer: next.config.viewer });
    // The snapshot carries raw library/registry data, just like data.js. Apply
    // the same set-specific normalization used on initial page load.
    applyDemoMenus(DEMO, DATA, CONFIG);
    const footer = document.getElementById("demo-footer"), banner = document.getElementById("demo-banner");
    if (footer && footer.firstChild) footer.firstChild.textContent = DEMO.footer;
    if (banner) banner.textContent = DEMO.banner;
    // Inputs write their draft into st before rendering. Restore the focused field and text
    // selection after updating the page, so panes and readouts use the same refreshed dataset.
    const active = document.activeElement, fields = [...document.querySelectorAll("input,select,textarea")];
    const index = fields.indexOf(active), label = active && active.getAttribute("aria-label");
    const selection = active && typeof active.selectionStart === "number" ? [active.selectionStart, active.selectionEnd] : null;
    render();
    if (index >= 0) {
      const updated = [...document.querySelectorAll("input,select,textarea")];
      const replacement = (label && updated.find((e) => e.getAttribute("aria-label") === label)) || updated[index];
      if (replacement && typeof replacement.focus === "function") {
        replacement.focus({ preventScroll: true });
        if (selection && typeof replacement.setSelectionRange === "function") replacement.setSelectionRange(...selection);
      }
    }
  } catch (error) {
    // Keep the loaded results and drafts during a server restart. The next bounded poll tries again.
    console.warn("Results discovery: " + error.message);
  } finally {
    discoveryTimer = setTimeout(discoverResults, 5000);
  }
}
if (RESULTS_PAGE) discoveryTimer = setTimeout(discoverResults, 5000);

// A run card opens that outcome's own replay, rather than an arbitrary default method.
if (RESULTS_PAGE) {
  const selected = new URLSearchParams(location.search).get("outcome");
  if (selected) {
    const entry = (DATA.evaluations || []).find((e) => e.outcome_key === selected);
    if (entry) {
      const table = shown().find((t) => t.clip_id === entry.clip && t.columns.includes(entry.column));
      const type = table && DATA.library.types.find((t) => t.id === table.header.scenario);
      if (type) {
        st.type = type.id; st.clip = entry.clip;
        const r = vw(); r.count = 3;
        r.tiles.slice(0, r.count).forEach((t) => { t.type = type.id; t.clip = entry.clip; });
        Object.assign(r.tiles[1], { kind: "robot", method: entry.column, mode: "kinematic", editing: false });
        Object.assign(r.tiles[2], { kind: "robot", method: entry.column, mode: entry.mode, editing: false });
        render();
      }
    } else {
      const message = document.createElement("p"); message.className = "failmsg";
      message.setAttribute("role", "status"); message.textContent = "The selected run is not available in this evaluation set. Choose another saved run.";
      document.getElementById("workspace-nav").after(message);
    }
  }
}
