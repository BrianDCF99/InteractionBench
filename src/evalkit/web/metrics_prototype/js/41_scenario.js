"use strict";
// The Rules tab's pure logic: the scenario file it writes, which metrics go into it, and matching the user's own metric names. No DOM:
// tests/test_rules_page.py runs this file under node.
//
// Scenario file layout: "# comment" lines, then one `key: <JSON>` line per top-level key. That is valid YAML, so evalkit loads it like any scenario.
// shortcut: importing reads only this layout, not hand-written block YAML; upgrade to a YAML parser if people import other layouts.
const SCENARIO_KEYS = ["name", "tuned", "expect_contact", "contact_pairs", "trigger", "phases", "success", "torso_box", "sanity", "metric_scope", "hard_limits", "basis", "provenance"];
// A value the user sets on the Rules page rests on nothing but their choice: its basis becomes a stated guess and the file records that this page wrote it.
// `drop` lists thresholds that no longer exist (an edited success rule loses the paper's std and wrists/agents options). Returns the doc.
const USER_BASIS = { basis: "guess", source: "set by the user on the Rules page; no source given" };
function markUser(doc, keys, drop) {
  doc.basis = { ...(doc.basis || {}) };
  for (const k of keys) doc.basis[k] = { ...USER_BASIS };
  for (const k of drop || []) delete doc.basis[k];
  doc.provenance = { created_by: "rules_page" };
  return doc;
}
const SUCCESS_TYPES = ["handshake", "hug", "distance_duration", "distance_share", "none"];
const scenarioText = (doc, note) => "# " + note + "\n" + SCENARIO_KEYS.filter((k) => k in doc).map((k) => k + ": " + JSON.stringify(doc[k])).join("\n") + "\n";

// ---- the fall rule: a thresholds config file (evalkit.thresholds.ThresholdSettings reads it: `evalkit report ... --thresholds FILE`) ----
// f = { rule: "A" | "C" | "custom", pelvis, min, force } with the custom rule's numbers as the reader typed them (strings). Rule A is the default and needs no file.
function fallErrors(f) {
  const e = [];
  if (!["A", "C", "custom"].includes(f.rule)) { e.push("choose a fall rule"); return e; }
  if (f.rule !== "custom") return e;
  if (f.pelvis === "" || !(Number(f.pelvis) > 0)) e.push("pelvis height must be a number above 0 m");
  if (f.min === "" || !(Number(f.min) > 0)) e.push("minimum time below it must be a number above 0 s");
  if (f.force !== "" && !(Number(f.force) >= 0)) e.push("floor-contact force must be 0 N or more, or empty");
  return e;
}
function fallDocument(f) {
  if (!f || fallErrors(f).length) throw new Error("Choose a valid fall rule before applying");
  const doc = { thresholds_version: 1, fall_rule: f.rule, values: {} };
  if (f.rule === "custom") {
    doc.values["fall.custom.pelvis_z_m"] = { value: Number(f.pelvis), ...USER_BASIS };
    doc.values["fall.custom.min_duration_s"] = { value: Number(f.min), ...USER_BASIS };
    doc.values["fall.custom.torso_force_n"] = { value: f.force === "" ? null : Number(f.force), ...USER_BASIS };
  }
  return doc;
}
function thresholdsFileText(f, type) {
  if (!f || f.rule === "A" || fallErrors(f).length) return null;
  const lines = ["# Thresholds config written by the Rules page for " + type + ". Use it: evalkit report ... --thresholds <this file>", "thresholds_version: 1", "fall_rule: " + JSON.stringify(f.rule)];
  if (f.rule === "custom") {
    const v = { "fall.custom.pelvis_z_m": { value: Number(f.pelvis), ...USER_BASIS }, "fall.custom.min_duration_s": { value: Number(f.min), ...USER_BASIS } };
    if (f.force !== "") v["fall.custom.torso_force_n"] = { value: Number(f.force), ...USER_BASIS };
    lines.push("values: " + JSON.stringify(v));
  }
  return lines.join("\n") + "\n";
}

// problems that evalkit's scenario loader would refuse (mirrors scenario_from_dict for the fields this page edits)
function scenarioErrors(d, roles) {
  const e = [];
  for (const k of ["name", "contact_pairs", "trigger", "phases", "success", "metric_scope"]) if (!(k in d)) e.push("missing " + k);
  if (e.length) return e;
  const t = d.trigger, s = d.success, whole = Number.isInteger;
  if (!(t.tau_m > 0 && whole(t.k_frames) && t.k_frames >= 1 && (t.margin_m === undefined || t.margin_m >= 0))) e.push("trigger needs tau_m above 0, k_frames a whole number from 1, margin_m from 0");
  if (!(d.phases.hold_trim_frac >= 0 && d.phases.hold_trim_frac < 0.5)) e.push("phases.hold_trim_frac must be from 0 up to (not including) 0.5");
  if (!SUCCESS_TYPES.includes(s.type)) e.push("success.type must be one of " + SUCCESS_TYPES.join(", "));
  if (s.type === "distance_duration" && !(s.dist_m > 0 && whole(s.min_frames) && s.min_frames >= 1)) e.push("success needs dist_m above 0 and a whole number of frames from 1");
  if (["distance_duration", "distance_share"].includes(s.type)) {
    if (!d.contact_pairs.length) e.push("a success rule needs at least one body-part pair");
    for (const k of ["pairs", "agents"]) if (s[k] !== undefined && !["any", "all"].includes(s[k])) e.push("success." + k + " must be any or all");
    if (s.agents === "all" && !d.contact_pairs.every((p) => p.symmetric === true)) e.push("agents: all needs symmetric contact pairs");
  }
  if (s.type === "distance_share") {
    if (typeof s.dist_m !== "number" || !Number.isFinite(s.dist_m) || s.dist_m <= 0) e.push("success.dist_m must be finite and above 0");
    if (typeof s.share_of_window !== "number" || !Number.isFinite(s.share_of_window) || !(s.share_of_window > 0 && s.share_of_window <= 1)) e.push("success.share_of_window must be a finite fraction above 0 and at most 1");
    if (Object.keys(s).some((k) => !["type", "dist_m", "share_of_window", "pairs", "agents"].includes(k))) e.push("distance_share has unsupported success fields");
  }
  d.contact_pairs.forEach((p, i) => { if (!roles.includes(p.a) || !(roles.includes(p.b) || p.b === "torso")) e.push("contact_pairs[" + i + "] names an unknown body part"); });
  return e;
}

function parseScenario(text, roles) {
  const doc = {}, errors = [];
  String(text).split(/\r?\n/).forEach((raw, i) => {
    if (!raw.trim() || raw.trim()[0] === "#") return;
    const m = /^([a-z_]+):\s*(.+)$/.exec(raw);
    if (!m || !SCENARIO_KEYS.includes(m[1])) { errors.push("line " + (i + 1) + ": expected `key: value` with a scenario key"); return; }
    try { doc[m[1]] = JSON.parse(m[2]); } catch (e) { errors.push("line " + (i + 1) + ": the value of " + m[1] + " must be JSON (this page writes it that way)"); }
  });
  const bad = errors.length ? errors : scenarioErrors(doc, roles);
  return bad.length ? { ok: false, errors: bad } : { ok: true, doc, errors: [] };
}

// metric_scope for the ticked bank metrics: bank entries follow the ticks, everything else (wrist_in_torso, f1_in_window, ...) stays as the type has it
function scopeFor(base, ticked, bankScopes, successOn) {
  const keep = (n) => !bankScopes.includes(n) || ticked.includes(n);
  const inWindow = (base.in_window || []).filter((n) => (n === "success" ? successOn : keep(n)));
  return { whole_clip: (base.whole_clip || []).filter(keep), in_window: successOn && !inWindow.includes("success") ? [...inWindow, "success"] : inWindow };
}

// ---- your own metrics: a file of names, matched to ours -------------------------------------------------------------------------
// Metrics file v1 (JSON, or YAML written like the file "Download our format" gives): metrics_version: 1, metrics: [{name, label?, unit?, better?: lower|higher|unknown}].
// Definitions only: no numbers yet. After matching, each entry also carries maps_to: one of our metrics, or "own".
const OWN_TEMPLATE = "# Metrics file v1: your own metrics, definitions only. The Rules page matches the names to ours.\nmetrics_version: 1\nmetrics:\n"
  + "  - name: wrist_dist_cm\n    label: Wrist distance\n    unit: cm\n    better: lower\n  - name: naturalness_score\n    label: Naturalness\n    better: higher\n";
const BETTER = ["lower", "higher", "unknown"];

function parseOwn(text) {
  const t = String(text).trim(), errors = [];
  let doc;
  if (t[0] === "{") { try { doc = JSON.parse(t); } catch (e) { return { ok: false, errors: ["file: not valid JSON (" + e.message + ")"] }; } } else {
    doc = { metrics: [] }; let cur = null;
    t.split(/\r?\n/).forEach((raw, i) => {
      const line = raw.replace(/(^|\s)#.*$/, "").replace(/\s+$/, "");
      if (!line.trim()) return;
      const item = /^\s*-\s+(.*)$/.exec(line), kv = /^\s*([A-Za-z_]+):\s*(.*)$/.exec(item ? item[1] : line);
      if (item) { cur = {}; doc.metrics.push(cur); }
      if (!kv) { errors.push("line " + (i + 1) + ": expected key: value"); return; }
      if (kv[1] === "metrics_version") doc.metrics_version = Number(kv[2]); else if (kv[1] !== "metrics" && cur) cur[kv[1]] = kv[2].replace(/^['"]|['"]$/g, "");
      else if (kv[1] !== "metrics") errors.push("line " + (i + 1) + ": " + kv[1] + " is outside a metric");
    });
  }
  if (errors.length) return { ok: false, errors };
  if (doc.metrics_version !== 1) errors.push("metrics_version: must be 1");
  if (!Array.isArray(doc.metrics) || !doc.metrics.length) errors.push("metrics: must be a list with at least one metric");
  const seen = new Set();
  (Array.isArray(doc.metrics) ? doc.metrics : []).forEach((m, i) => {
    const p = "metrics[" + i + "]";
    if (typeof m.name !== "string" || !/^[A-Za-z0-9_. -]{1,60}$/.test(m.name)) errors.push(p + ".name: letters, digits, _ . - and spaces, up to 60");
    else if (seen.has(m.name)) errors.push(p + ".name: " + m.name + " is listed twice"); else seen.add(m.name);
    if (m.better !== undefined && !BETTER.includes(m.better)) errors.push(p + ".better: must be " + BETTER.join(", "));
    for (const k of ["label", "unit"]) if (m[k] !== undefined && typeof m[k] !== "string") errors.push(p + "." + k + ": must be text");
  });
  return errors.length ? { ok: false, errors } : { ok: true, metrics: doc.metrics, errors: [] };
}
const ownFileText = (entries) => "# Your metrics, matched by the Rules page (maps_to: one of our metrics, or own).\nmetrics_version: 1\nmetrics:\n"
  + entries.map((m) => "  - name: " + m.name + "\n" + ["label", "unit", "better"].filter((k) => m[k]).map((k) => "    " + k + ": " + m[k] + "\n").join("") + "    maps_to: " + m.maps_to + "\n").join("");

// name -> {scope, level}: matched (same words as ours), confirm (shares a word), needs (nothing in common). `cands`: [{scope, words: [alias, ...]}]
const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const STOP = new Set(["cm", "m", "s", "score", "of", "the", "in", "max", "mean", "avg"]);
const toks = (s) => norm(s).split(" ").filter((w) => w && !STOP.has(w));
function matchOwn(name, cands) {
  const exact = cands.find((c) => c.words.some((w) => toks(w).join(" ") === toks(name).join(" ")));
  if (exact) return { scope: exact.scope, level: "matched" };
  const mine = new Set(toks(name));
  let best = null, bestN = 0;
  for (const c of cands) {
    const n = new Set(c.words.flatMap(toks).filter((w) => mine.has(w))).size;
    if (n > bestN) { best = c.scope; bestN = n; }
  }
  return best ? { scope: best, level: "confirm" } : { scope: null, level: "needs" };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { markUser, USER_BASIS, fallErrors, fallDocument, thresholdsFileText, scenarioText, scenarioErrors, parseScenario, scopeFor, parseOwn, ownFileText, matchOwn, OWN_TEMPLATE };
}
