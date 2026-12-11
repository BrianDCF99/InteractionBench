"use strict";
// The run catalogue of `interactionbench results`. Everything comes from this server's JSON
// endpoints (/api/runs, /api/sets, /api/jobs); the only request that changes anything is
// POST /api/evaluate, which runs a configured evaluation config on one run in the background.
// No value is computed here and nothing is rendered from HTML strings.

const RB = (() => {
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "text") e.textContent = String(v);
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) e.append(typeof kid === "string" ? document.createTextNode(kid) : kid);
    return e;
  };
  const chip = (status) => h("span", { class: "chip " + String(status || "unknown"), text: String(status || "unknown") });
  const enc = encodeURIComponent;
  const state = { runs: null, sets: [], jobs: [], busy: false, polling: null, refreshing: false, stamp: null };

  async function getJSON(url) {
    const resp = await fetch(url, { headers: { Accept: "application/json" } });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.error + (body.diagnostic ? " (diagnostic " + body.diagnostic + ")" : ""));
    return body;
  }

  function coverage(ev) {
    const p = ev.physics || {};
    const c = p.coverage || {};
    if (p.status !== "available") return p.reason ? "physics: not available (" + p.reason + ")" : "";
    if (c.frames_observed === undefined) return "physics: available";
    return "physics: " + c.frames_observed + " of " + c.frames_total + " frames observed" + (c.note ? " — " + c.note : "");
  }

  function evaluationRow(run, ev) {
    const files = ev.status === "completed" ? ev.outputs.filter((n) => !n.startsWith("frames/") && !n.startsWith("viewer/") && !n.startsWith("common/")) : [];
    return h("li", {},
      chip(ev.status), " ", h("b", { text: ev.name }), h("span", { class: "muted small", text: " · clip " + (ev.clip || "?") + " · " + (ev.method || "?") + (ev.scenario ? " · " + ev.scenario : "") + " · " + (ev.finished_at || "") }),
      ev.reason ? h("div", { class: "small", text: ev.reason }) : null,
      ev.status === "completed" ? h("div", { class: "small muted", text: coverage(ev) }) : null,
      files.length ? h("ul", { class: "files small" }, files.map((n) => h("li", {}, h("a", { href: "/api/runs/" + run.run + "/evaluations/" + ev.evaluation_key + "/files/" + n.split("/").map(enc).join("/"), text: n })))) : null);
  }

  function evaluateButtons(run, configs) {
    if (!configs.length) return h("span", { class: "small muted", text: "Start the server with --evaluation-config FILE to evaluate runs here." });
    const finalized = ["completed", "terminated", "failed", "cancelled"].includes(run.summary.classification);
    return configs.flatMap((name) => {
      const done = run.evaluations.some((e) => e.name === name && e.status === "completed");
      return [h("button", { type: "button", disabled: !finalized || state.busy, title: finalized ? null : "only finalized runs are evaluated", onclick: () => submit(run.run, name, done) },
        (done ? "Re-evaluate with " : "Evaluate with ") + name), " "];
    });
  }

  function runRow(run, configs) {
    const s = run.summary, r = run.replay;
    return h("tr", {},
      h("td", {}, h("b", { text: s.run_id || run.folder }), h("div", { class: "small muted", text: run.root + ": " + run.folder })),
      h("td", {}, chip(s.classification), s.execution_status && s.execution_status !== s.classification ? [" ", chip(s.execution_status)] : null,
        s.reason ? h("div", { class: "small", text: s.reason }) : null,
        s.termination ? h("div", { class: "small muted", text: "termination: success " + s.termination.success + (s.termination.reason ? " (" + s.termination.reason + ")" : "") }) : null),
      h("td", { class: "small" }, "controller " + (s.controller || "?") + " · actors " + (s.actors || []).join(", ") + " · last tick " + (s.last_verified_tick === null || s.last_verified_tick === undefined ? "none" : s.last_verified_tick) + (s.simulated_s ? " · " + s.simulated_s.toFixed(2) + " s" : "")),
      h("td", {}, r.status === "available" ? h("a", { href: "/api/runs/" + run.run + "/replay.json", text: "replay.json" }) : h("span", { class: "small muted", text: "no replay: " + r.reason })),
      h("td", {}, run.evaluations.length ? h("ul", {}, run.evaluations.map((e) => evaluationRow(run, e))) : h("span", { class: "small muted", text: "not evaluated" }),
        h("div", {}, evaluateButtons(run, configs))));
  }

  function renderRuns() {
    const box = document.getElementById("runs"), notes = document.getElementById("notes");
    const data = state.runs;
    notes.replaceChildren(...[
      data.web_viewer && !data.web_viewer.available ? h("p", { class: "small note", text: "3D viewer: " + data.web_viewer.note }) : null,
      data.truncated && data.truncated.length ? h("p", { class: "small note", text: "Folders deeper than " + data.max_depth + " levels were not searched: " + data.truncated.map((t) => t.root + ": " + t.folder).join(", ") + ". Start the server with a larger --max-depth to list them." }) : null,
      data.rejected && data.rejected.length ? h("p", { class: "small note", text: "Not read (an outcome file is a link or not a regular file): " + data.rejected.map((r) => r.root + ": " + r.folder + " (" + r.reason + ")").join(", ") + "." }) : null].filter(Boolean));
    if (!data.runs.length) { box.replaceChildren(h("p", { class: "muted", text: "No saved outcomes in " + data.roots.map((r) => r.label).join(", ") + "." })); return; }
    box.replaceChildren(h("table", {},
      h("tr", {}, ["Run", "Execution", "Trial", "Replay", "Evaluations"].map((t) => h("th", { text: t }))),
      data.runs.map((run) => runRow(run, data.configs))));
  }

  function renderSets() {
    const box = document.getElementById("sets");
    if (!state.sets.length) { box.replaceChildren(h("p", { class: "muted", text: "No completed evaluations yet. Run `interactionbench evaluate OUTCOME --config FILE`, or evaluate a run below." })); return; }
    box.replaceChildren(h("table", {}, h("tr", {}, ["Evaluation", "Outcomes", "Clips", "Pages"].map((t) => h("th", { text: t }))),
      state.sets.map((s) => h("tr", {}, h("td", {}, h("b", { text: s.name })), h("td", { text: String(s.outcomes) }), h("td", { class: "small", text: s.clips.join(", ") }),
        h("td", {}, h("a", { href: "/sets/" + enc(s.name) + "/", text: "Metrics page" }), " · ", h("a", { href: "/sets/" + enc(s.name) + "/site/", text: "Results site" }), " · ",
          h("a", { href: "/sets/" + enc(s.name) + "/site/overview.html", text: "Overview" }), " · ", h("a", { href: "/sets/" + enc(s.name) + "/builder.html", text: "Scenario builder" }))))));
  }

  function renderJobs() {
    const box = document.getElementById("jobs");
    if (!state.jobs.length) { box.replaceChildren(h("p", { class: "muted", text: "None yet." })); return; }
    box.replaceChildren(h("ul", {}, state.jobs.map((j) => h("li", {}, chip(j.status), " ", j.config + " on run " + j.run.slice(0, 9) + (j.force ? " (re-evaluation)" : ""),
      j.result ? h("span", { class: "small muted", text: " → " + j.result.status + (j.result.reused ? " (reused)" : "") + (j.result.reason ? ": " + j.result.reason : "") }) : null,
      j.error ? h("span", { class: "small", text: " → " + j.error + (j.diagnostic ? " (diagnostic " + j.diagnostic + ")" : "") }) : null))));
  }

  function status(text) { document.getElementById("status").textContent = text; }

  async function refresh() {
    if (state.refreshing) return;
    state.refreshing = true;
    try {
      const [runs, sets, jobs] = await Promise.all([getJSON("/api/runs"), getJSON("/api/sets"), getJSON("/api/jobs")]);
      const stamp = JSON.stringify([runs, sets, jobs]);
      Object.assign(state, { runs, sets, jobs });
      if (stamp !== state.stamp) { renderSets(); renderRuns(); renderJobs(); state.stamp = stamp; }
      status(runs.runs.length + " runs · " + sets.length + " evaluation sets");

    } catch (e) { status("Could not load: " + e.message); }
    finally {
      state.refreshing = false;
      if (!state.polling) state.polling = setTimeout(() => { state.polling = null; refresh(); }, state.jobs.some((j) => j.status === "queued" || j.status === "running") ? 1500 : 5000);
    }
  }

  async function submit(run, config, force) {
    state.busy = true; renderRuns();
    try {
      const resp = await fetch("/api/evaluate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run, config, force }) });
      const body = await resp.json();
      if (!resp.ok) throw new Error(body.error);
      status("Evaluation " + body.status + ": " + config);
    } catch (e) { status("Evaluation not started: " + e.message); }
    state.busy = false;
    await refresh();
  }

  return { h, refresh, submit, state, coverage };
})();

document.getElementById("refresh").addEventListener("click", () => RB.refresh());
RB.refresh();
