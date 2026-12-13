"use strict";
// Rules tab: step 6 (your pass/fail lines), the preview, the scenario file with export / import / preset, and the tab itself.
// Lines live in st.rules[type id] (rules file v1, evaluated by RulesCore); the scenario is the working copy r.doc.
const linesDoc = (ty) => st.rules[ty.id] || (st.rules[ty.id] = { rules_version: 1, interaction_type: ty.id, rules: [] });
const tickedRow = (r, key) => CONFIG.bank.metrics.some((m) => r.ticked.includes(m.scope) && (m.key === key || (m.scope === "hand_gap" && key.startsWith("hand_gap"))));
const lineChoices = (ty, r) => { const t = rlTable(ty, r); return t ? metricChoices(t).filter((row) => tickedRow(r, row.key)) : []; };

// the optional hard limit (automatic fail) typed next to a target: "" when fine or empty, else one short reason
function limitError(f) {
  if (f.limit === "" || f.limit == null) return "";
  const v = Number(f.limit), t = f.value === "" ? null : Number(f.value);
  if (!isFinite(v)) return "The hard limit must be a number.";
  if (v < 0) return "The hard limit cannot be below 0.";
  if (t !== null && isFinite(t) && (f.must_be === "at_most" ? v < t : v > t)) return "The hard limit must be " + (f.must_be === "at_most" ? "at least" : "at most") + " the target: past it the clip fails.";
  return "";
}
function addLine(ty, r, f) {
  const doc = linesDoc(ty), row = RulesCore.metricRows(rlTable(ty, r))[f.metric];
  let n = doc.rules.length + 1; while (doc.rules.some((x) => x.id === "r" + n)) n++;
  const rule = { id: "r" + n, metric: f.metric, must_be: f.must_be, value: { value: f.value === "" ? NaN : Number(f.value), unit: row ? row.unit : "", source: f.source || "guess" } };
  if (f.limit !== "" && f.limit != null) { const why = limitError(f); if (why) { r.errs = [why]; return false; } rule.hard_limit = { value: Number(f.limit), unit: row ? row.unit : "", source: "guess" }; }
  const cand = { ...doc, rules: [...doc.rules, rule] }, v = RulesCore.validate(cand, rlTagged(ty));
  if (!v.ok) { r.errs = v.errors; return false; }
  st.rules[ty.id] = cand; r.errs = []; r.note = ""; return true;
}
function setLines(ty, r, doc, note) {   // replace all lines (preset or import), only if the file is valid for this type
  const v = RulesCore.validate(doc, rlTagged(ty));
  if (!v.ok) { r.errs = v.errors; r.note = ""; return; }
  st.rules[ty.id] = doc; r.errs = []; r.note = note;
}
const presetOf = (ty) => { const p = PRESETS && PRESETS[baseOf(ty)]; return p ? { ...deep(p), interaction_type: ty.id } : null; };
const unitOf = (ty, r, key) => { const row = RulesCore.metricRows(rlTable(ty, r))[key]; return row ? unitText(row) : ""; };

// ---- step 6 ---------------------------------------------------------------------------------------------------------------------
function stepLines(ty, r, t, live) {
  if (DEMO_MENUS) return stepLinesDemo(ty, r, t, live);
  const doc = linesDoc(ty), choices = lineChoices(ty, r), f = r.f, tab = rlTable(ty, r), preset = presetOf(ty);
  const better = (key) => (choices.find((x) => x.key === key) || {}).better === "higher" ? "at_least" : "at_most";   // "good means" starts from the metric's own direction
  if (!choices.some((x) => x.key === f.metric)) { f.metric = choices.length ? choices[0].key : ""; f.must_be = better(f.metric); }
  const nameOf = (key) => displayName(RulesCore.metricRows(tab)[key]);
  const reads = h("div", { class: "callout" }), limErr = h("p", { class: "small", role: "alert" });
  live.add(() => { limErr.textContent = limitError(f); });
  live.add(() => { reads.textContent = f.metric ? ty.name + " clips: " + nameOf(f.metric).toLowerCase() + " must be " + RulesCore.WORDS[f.must_be] + " " + (f.value === "" ? "…" : fmt(Number(f.value))) + " " + unitOf(ty, r, f.metric) : "Choose a metric in step 4 that this type's report has."; });
  const lines = doc.rules.map((x, i) => h("div", { class: "fld" }, h("span", { text: tab ? ruleSentence(tab, x) : x.metric }), sourceTag(x.value.source),
    h("button", { "aria-label": "Remove line " + x.id, onclick: () => { doc.rules.splice(i, 1); r.errs = []; r.note = ""; render(); } }, "Remove")));
  const suggested = preset ? preset.rules.filter((x) => choices.some((c) => c.key === x.metric)) : [];
  return card(6, "Your pass/fail lines", "A pass/fail line turns a measured number into \"met\" or \"not met\". You decide where each line sits. The tool never decides for you.",
    h("div", { class: "wcard" }, h("b", { text: "How a line works" }), helpNote("Writing a passing target", h("ol", {},
      h("li", {}, h("b", { text: "Pick a metric" }), " you chose in step 4, for example Hand gap."),
      h("li", {}, h("b", { text: "Say which direction is good." }), " \"At most\" keeps a metric small (for example hand gap, robot overlap, foot skating) and \"At least\" keeps it large (for example contact preserved). Which direction is good is your decision, not the tool's."),
      h("li", {}, h("b", { text: "Give a value" }), " in the metric's own units, such as 30 cm."))),
      helpNote("Passing targets", h("p", { class: "small muted", text: "Every robot run on a clip of this type is then marked met or not met for that line. A metric with no line is still measured and shown, just without a verdict." }))),
    h("p", { class: "glabel", text: "Your lines for " + ty.name }), lines.length ? lines : h("p", { class: "small muted", text: "None yet." }),
    h("p", { class: "glabel", text: "Add a line" }),
    tab ? h("div", { class: "line" },
      h("div", { class: "fld" }, h("label", { text: "1 · Metric" }), h("select", { "aria-label": "Metric", onchange: (e) => { f.metric = e.target.value; f.must_be = better(f.metric); render(); } },
        choices.map((x) => h("option", { value: x.key, selected: x.key === f.metric }, displayName(x) + (unitText(x) ? " (" + unitText(x) + ")" : ""))))),
      h("div", { class: "fld" }, h("label", { text: "2 · Good means" }), h("select", { "aria-label": "Good means", onchange: (e) => { f.must_be = e.target.value; live(); } },
        RulesCore.MUST_BE.map((m) => h("option", { value: m, selected: m === f.must_be }, RulesCore.WORDS[m])))),
      h("div", { class: "fld" }, h("label", { text: "3 · Value" }), h("input", { type: "number", step: "any", value: f.value, "aria-label": "Value", oninput: (e) => { f.value = e.target.value; live(); } })),
      h("div", { class: "fld" }, h("label", { text: "Hard limit (automatic fail), optional" }), h("input", { type: "number", step: "any", value: f.limit || "", placeholder: "no limit", "aria-label": "Hard limit", oninput: (e) => { f.limit = e.target.value; live(); } }),
        h("span", { class: "small muted", text: "Past this value the clip fails, whatever the rest looks like." })),
      h("button", { disabled: !choices.length, onclick: () => { if (addLine(ty, r, f)) { f.value = ""; f.limit = ""; } render(); } }, "Add line"))
      : h("p", { class: "small muted", text: "No report for this type is loaded in the page, so a line cannot be checked yet." }),
    r.errs && r.errs.length ? h("ul", { class: "errs", role: "alert" }, r.errs.map((e) => h("li", { text: e }))) : null,
    limErr,
    h("div", {}, h("span", { class: "small muted", text: "Reads as" }), reads),
    h("p", { class: "glabel", text: "Shipped example values for " + ty.name }),
    helpNote("Example values", h("p", { class: "small muted", text: "Examples, not recommendations: values that ship with the tool so you can see how a line reads. Each shows its basis; \"Use\" copies it into your lines and you can change it." })),
    suggested.length ? suggested.map((x) => h("div", { class: "fld" }, h("span", { text: ruleSentence(tab, x) }), sourceTag(x.value.source),
      h("button", { onclick: () => { addLine(ty, r, { metric: x.metric, must_be: x.must_be, value: String(x.value.value), source: x.value.source }); render(); } }, "Use")))
      : h("p", { class: "small muted", text: "None for this type." }),
    h("p", { class: "glabel", text: "Where a number comes from" }),
    [["guess", "A starting value we picked. Not checked against anything."], ["reported", "A value taken from a paper or dataset, with the source named."],
     ["observed", "Measured on the human mocap clips you have, for example the largest hand gap a person showed."], ["calibrated", "Tuned using clips you marked as good or bad."]]
      .map(([k, txt]) => h("div", { class: "fld" }, st_chip(k, k), window.ResearchHelp.note(k, txt))), fallRuleCard(ty));
}

// ---- right column: preview (easy to drop: delete this function and its one call), scenario file, export / import ---------------------------
function previewCard(ty, r) {
  const t = rlTable(ty, r), tt = t && rlTagged(ty).find((x) => x.clip_id === t.clip_id), doc = linesDoc(ty);
  if (!t) return h("div", { class: "wcard" }, h("h3", { text: "Preview" }), h("p", { class: "small muted", text: "No report for this type is loaded in the page, so there is nothing to check your lines against." }));
  const style = colsStyle(t.columns.length), rows = ["awd", "contact_preservation"].map((k) => allRows(t).find((x) => x.r.key === k)).filter(Boolean);
  return h("div", { class: "wcard" }, h("h3", { text: "Preview on clip " + t.clip_id }),
    doc.rules.length ? rulesResultTable(tt, RulesCore.evaluate(doc, tt)) : h("p", { class: "small muted", text: "No lines yet." }), h("details", { class: "default-comparison" }, h("summary", { text: "Tool default comparison (untuned)" }), builtinBlock(t)),
    h("p", { class: "glabel", text: "Compared with the human mocap" }),
    h("div", { class: "grid small muted", style }, h("span"), ...t.columns.map((c, i) => candSpan(t, i, candName(c), "cn"))),
    rows.map(({ r: row }) => h("div", { class: "grid row", style }, h("span", {}, displayName(row), dirText(row) ? window.ResearchHelp.note(displayName(row), dirText(row)) : null),
      ...row.cells.map((c, i) => (isNum(c) ? candSpan(t, i, fmt(c.value), "mono") : h("span", { class: "muted", text: "n/a" }))))),
    h("p", { class: "small muted", text: "Checked in this page. report.json is not changed." }));
}

function fileCard(ty, r, live) {
  const pre = h("pre", { class: "code wrap", tabindex: "0", "aria-label": "Scenario file preview" }), errs = h("ul", { class: "errs", role: "alert" });
  const exp = h("button", { onclick: () => {   // one download per file; the metrics file only when you matched some
    download(ty.id + ".yaml", scenarioText(outDoc(r), note(ty)));
    download("rules_" + ty.id + ".yaml", RulesCore.dump(linesDoc(ty)));
    if (r.own.length) download("my_metrics_" + ty.id + ".yaml", ownFileText(r.own));
    const thf = thresholdsFileText(st.fall, ty.id);                       // only when the fall rule is not the default
    if (thf) download("thresholds_" + ty.id + ".yaml", thf);
  } }, "Export scenario and rules");
  const note = (x) => "Scenario written by the Rules page for " + x.name + ". UNTUNED: the numbers are choices, not calibrated values.";
  live.add(() => {
    const e = scenarioErrors(outDoc(r), DATA.library.roles);
    pre.textContent = scenarioText(outDoc(r), note(ty)); errs.replaceChildren(...e.map((x) => h("li", { text: x }))); exp.disabled = e.length > 0;
  });
  const imp = h("input", { type: "file", accept: ".json,.yaml,.yml,.txt", "aria-label": "Import a scenario or rules file", onchange: (e) => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    const rd = new FileReader(); rd.onload = () => { importFile(ty, r, String(rd.result)); render(); }; rd.onerror = () => { r.errs = ["file: could not be read"]; render(); }; rd.readAsText(f);
  } });
  const preset = presetOf(ty);
  return h("div", { class: "wcard" }, h("h3", { text: "Scenario file this page writes" }), h("details", { class: "scenario-preview" }, h("summary", { text: "Preview YAML" }), pre), errs,
    helpNote("Scenario files", "The scenario file includes the metrics you chose and your pass/fail lines. Export downloads these settings; Preview YAML shows the exact file. Import accepts an existing scenario or rules file."),
    h("div", { class: "btns" }, exp, h("button", { disabled: !preset, title: preset ? null : "no preset for this type", onclick: () => { setLines(ty, r, preset, "Loaded the " + baseOf(ty) + " preset: " + CONFIG.presetNote + "."); render(); } }, "Load a preset")),
    h("div", { class: "fld" }, h("label", { text: "Import" }), imp),
    r.note ? h("p", { class: "small", role: "status", text: r.note }) : null);
}
function importFile(ty, r, text) {   // a rules file (has rules_version) or a scenario file written by this page
  let isRules = /^\s*[{"]?rules_version/m.test(text);
  try {
    const document = JSON.parse(text);
    isRules = document !== null && typeof document === "object" && Object.prototype.hasOwnProperty.call(document, "rules_version");
  } catch (_) { /* YAML is parsed by the existing rules/scenario reader below. */ }
  if (isRules) {
    const p = RulesCore.parse(text);
    if (!p.ok) { r.errs = p.errors; return; }
    if (p.doc.interaction_type !== ty.id) { r.errs = ["interaction_type: this rules file is for " + p.doc.interaction_type + "; choose that type in step 1 first"]; return; }
    return setLines(ty, r, p.doc, "Imported " + p.doc.rules.length + " line(s).");
  }
  const p = parseScenario(text, DATA.library.roles);
  if (!p.ok) { r.errs = p.errors; return; }
  if (p.doc.hard_limits) { const d = linesDoc(ty); const rules = d.rules.map((x) => { const hl = p.doc.hard_limits.find((q) => q.metric === x.metric && q.must_be === x.must_be); return hl ? { ...x, hard_limit: { value: hl.value, unit: hl.unit, source: hl.source } } : x; });
    if (RulesCore.validate({ ...d, rules }, rlTagged(ty)).ok) st.rules[ty.id] = { ...d, rules }; }
  r.doc = p.doc; r.how = p.doc.success.type === "distance_share" ? "share" : "any"; r.share = 100 * (p.doc.success.share_of_window || 0.8); r.ticked = CONFIG.bank.metrics.filter((m) => inScope(r.base, m) && [...(p.doc.metric_scope.whole_clip || []), ...(p.doc.metric_scope.in_window || [])].includes(m.scope)).map((m) => m.scope);
  r.errs = []; r.note = "Imported the scenario file. Its name is kept as " + ty.id + ".";
}

// ---- Apply (results page): compute the evaluations of one clip again with this scenario ----------------------------------------------
// The whole scenario file this page writes is sent (body-part pairs, trigger, leniency, trim, success rule, metrics to measure). The server names it after the
// clip's interaction type, checks it with the evaluator's own loader, and computes every evaluation of the clip again: each method's kinematic report and each
// physics run read again from its outcome, with the per-frame curves. The pass/fail lines stay in the page and are checked against the new numbers.
const RULES_APPLIED = ["selected fall rule and its values", "the scenario file this page writes: body-part pairs, trigger distance and frames, leniency, trim, success rule, metrics to measure"];
const rulesNotApplied = (r) => r.own.some((m) => m.maps_to === "own" && m.on !== false) ? ["your own metrics: evalkit does not compute them"] : [];
const docKey = (d) => JSON.stringify({ ...d, name: null });
function applyCard(ty, r, live) {
  if (!RESULTS_PAGE) return null;   // only the results server computes evaluations again; elsewhere this page writes files
  const t = rlTable(ty, r);
  if (!t) return h("div", { class: "wcard" }, h("h3", { text: "Apply" }), h("p", { class: "small muted", text: "No evaluated clip of this type is in this set, so there is nothing to apply the scenario to." }));
  const label = "Apply to clip " + t.clip_id, status = h("p", { class: "small", role: "status" }), why = h("p", { class: "small muted" }), changed = h("p", { class: "small" });
  const a = st.applied && st.applied.kind === "rules" && st.applied.clip === t.clip_id ? st.applied : null;
  const btn = h("button", { class: "primary", onclick: () => applyRules(ty, r, t, btn, status, label) }, st.applying ? "Computing the evaluations again, this can take a minute" : label);
  live.add(() => {
    const e = scenarioErrors(outDoc(r), DATA.library.roles), off = rulesNotApplied(r);
    btn.disabled = st.applying || e.length > 0;
    why.textContent = e.length ? "Fix the scenario first: " + e.join("; ") : "Sends: " + RULES_APPLIED.join("; ") + "." + (off.length ? " Not applied (not part of the scenario format): " + off.join("; ") + "." : "");
    changed.textContent = a && docKey(a.scenarioDoc || {}) !== docKey(outDoc(r)) ? "Your settings changed since this Apply: Apply again to use them." : "";
  });
  return h("div", { class: "wcard" }, h("h3", { text: "Apply to the evaluations" }),
    helpNote("Apply", h("p", { class: "small muted", text: "Computes every evaluation of clip " + t.clip_id + " again with this scenario: each method's report and each physics run, read again from its outcome. The Viewer, Results and Export then show the new numbers; your pass/fail lines are checked against them in the page." })),
    btn, why, status, changed,
    a ? h("p", { class: "small", text: "Applied to clip " + a.clip + " (" + a.folder + "): " + a.sentence } ) : null,
    a ? h("button", { onclick: () => { st.applied = null; st.fall.edited = false; st.focus = null; render(); } }, "Reset to the evaluated results") : null);
}
async function applyRules(ty, r, t, btn, status, label) {
  const doc = outDoc(r);
  st.applying = true; btn.disabled = true; btn.textContent = "Computing the evaluations again, this can take a minute"; status.textContent = "";
  try {
    const body = await postApply({ clip: t.clip_id, scenario: doc, ...(st.fall.edited ? { thresholds: fallDocument(st.fall) } : {}) });
    st.applied = appliedState(body, t, { kind: "rules", type: ty.id, scenarioDoc: doc, applied: RULES_APPLIED, notApplied: rulesNotApplied(r) });
    st.applying = false; st.focus = null; render();
  } catch (e) {
    st.applying = false; btn.disabled = false; btn.textContent = label; status.textContent = "Apply failed: " + e.message;
  }
}

// ---- the tab ---------------------------------------------------------------------------------------------------------------------
function renderRules() {
  const r = rl(), ty = typeById(r.type), t = rlTable(ty, r), fns = [];
  const live = () => fns.forEach((f) => f());
  live.add = (f) => { fns.push(f); f(); };
  const withOwn = (a, b) => (...x) => h("div", {}, a(...x), b(...x));   // step 4 shows "Your metrics (optional)" below the metric bank
  const step = [stepApplies, stepWhen, stepHolds, withOwn(stepMetrics, stepOwn), stepOwn, stepLines][r.step - 1];
  const nextVisible = (from, d) => { let n = from + d; while (HIDDEN_STEPS.includes(n)) n += d; return n; };
  const go = (n) => () => { r.step = n; render(); };
  const body = step(ty, r, t, live), side = h("div", { class: "panel" }, previewCard(ty, r), fileCard(ty, r, live), applyCard(ty, r, live));
  return h("div", {}, h("h1", { text: "Rules" }), banner(),
    helpNote("Rules", h("p", { class: "small muted", text: "Say what the interaction is, which metrics to measure, and what counts as success. The tool measures; the pass/fail lines are yours. This page writes the scenario file for you." + (RESULTS_PAGE ? " Apply (right) computes the evaluations of a clip again with it." : "") })),
    h("div", { class: "dgrid" }, h("div", { class: "panel" },
      h("div", { class: "stepper" }, STEPS.map((label, i) => ({ label, n: i + 1 })).filter((x) => !HIDDEN_STEPS.includes(x.n)).map((x, k) => h("button", { class: "stp" + (r.step === x.n ? " on" : ""), "aria-current": r.step === x.n ? "step" : null, onclick: go(x.n) }, h("span", { class: "stn", text: k + 1 }), x.label))),
      body,
      h("div", { class: "nav" }, r.step > 1 ? h("button", { onclick: go(nextVisible(r.step, -1)) }, "Back") : h("span"), r.step < 6 ? h("button", { onclick: go(nextVisible(r.step, 1)) }, "Next: " + STEPS[nextVisible(r.step, 1) - 1]) : h("button", { class: "primary", title: "the metrics and targets chosen here carry to the Viewer", onclick: () => { location.hash = "#viewer"; } }, "Next: open in Viewer"))), side));
}
