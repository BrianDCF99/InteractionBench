"use strict";
// Data of another schema or a newer version (DATA_PROBLEM, 00_core.js): said on every route, never shown as if it were read
function renderUnreadable() {
  document.getElementById("top").replaceChildren();
  document.getElementById("root").replaceChildren(h("div", { class: "card", role: "alert" },
    h("p", { text: "These results cannot be shown: " + DATA_PROBLEM + "." }),
    h("p", { class: "small muted", text: "Open them with the version of InteractionBench that wrote them, or evaluate the runs again with this one." })));
}
function render() {
  if (DATA_PROBLEM) { renderUnreadable(); return; }
  cancelAnimationFrame(raf);
  window.ResearchHelp.close();
  const t = cur(), root = document.getElementById("root");
  renderTabs();
  if (route() === "rules") { document.getElementById("top").replaceChildren(); root.replaceChildren(renderRules()); return; }   // needs no report either
  if (route() === "results") { document.getElementById("top").replaceChildren(); root.replaceChildren(...[banner(), renderResults()].filter(Boolean)); return; }
  if (route() === "viewer") { document.getElementById("top").replaceChildren(); root.replaceChildren(...[banner(), renderViewer()].filter(Boolean)); return; }   // needs no clip pills: each viewer picks its own
  if (route() === "library") { document.getElementById("top").replaceChildren(); root.replaceChildren(renderLibrary()); return; }   // needs no report
  if (!t) { document.getElementById("top").replaceChildren(); root.replaceChildren(h("p", { text: "No handshake or hug report was given to the builder." })); return; }
  ui = {};
  renderTop();
  
  if (route() === "define") { root.replaceChildren(renderDefine(t)); return; }
}
if (shown().length) { st.clip = shown()[0].clip_id; }
window.addEventListener("hashchange", () => { if (st.vw) st.vw.play = false; render(); });
if (DATA || DATA_PROBLEM) render();
if (SERVED && !DEMO_MENUS && !RESULTS_PAGE) refreshLibrary();   // the demo keeps the menu of build time; the results page loads your types

// Move keyboard users into the current panel without changing the app's hash route.
const skipContent = document.getElementById("skip-content");
if (skipContent) skipContent.addEventListener("click", (event) => {
  event.preventDefault();
  const panel = document.getElementById("root");
  panel.focus(); panel.scrollIntoView({ block: "start" });
});
