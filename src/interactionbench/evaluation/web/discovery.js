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
      const current = entry && (next.data.evaluations || []).find((e) => e.clip === entry.clip && e.run === entry.run && e.mode === entry.mode);
      if (current) tile.method = current.column;
    }
    Object.assign(DATA, next.data);
    Object.assign(DEMO, next.demo);
    Object.assign(CONFIG, next.config.theme, next.config.tabs, next.config.metrics, { viewer: next.config.viewer });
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
