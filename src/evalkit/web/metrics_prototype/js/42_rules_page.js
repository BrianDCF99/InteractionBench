"use strict";
// Rules tab: say what the interaction is, which metrics to measure and what counts as success. It edits a working copy (r.doc) of the chosen type's
// scenario and shows the file it would write. Steps 1-3 live here, 4-5 in 43_rules_metrics.js, step 6 and the right column in 44_rules_lines.js.
// "live" functions refresh the text that depends on a control, so a slider keeps its focus while it is dragged.
const STEPS = ["Applies to", "When it happens", "How long it holds", "Metrics", "Your metrics", "Pass/fail lines"];
const HIDDEN_STEPS = [5];   // "Your metrics" now sits below "Which metrics to measure" (step 4); its step stays in the code and is skipped in the stepper and the Next / Back buttons
const PREVIEW_CHIP = "preview only: not applied yet";   // a page without the results server does not rerun the report with these choices
// steps 2 and 3 on the results page: Apply computes the evaluations again with these settings (44_rules_lines.js applyCard)
const stepChip = () => !RESULTS_PAGE ? st_chip("todo", PREVIEW_CHIP) : st.applied && st.applied.kind === "rules" ? st_chip("met", "applied to clip " + st.applied.clip) : st_chip("todo", "not applied yet: use Apply");
const partLabel = (p) => p.charAt(0).toUpperCase() + p.slice(1).replace(/_/g, " ");
const near = (a, b) => Math.abs(a - b) < 1e-9;
const deep = (x) => JSON.parse(JSON.stringify(x));

// the working copy for the chosen type; rebuilt when the type changes
function rl() {
  const ty = typeById(st.type), use = ty && ty.doc ? ty : DATA.library.types.find((x) => x.doc);
  if (!st.rl || st.rl.type !== use.id) {
    st.rl = { type: use.id, step: 1, source: "", clip: "", base: deep(use.doc), doc: deep(use.doc), how: use.doc.success.type === "distance_share" ? "share" : "any", share: 100 * (use.doc.success.share_of_window || 0.8), own: [], msg: "", f: { metric: "", must_be: "at_most", value: "" }, ticked: defaultTicked(use) };
  }
  return st.rl;
}
// the metrics a type measures by default (its headline rows); st.rl.ticked once Rules has been opened for that type
const defaultTicked = (ty) => { const head = HEADLINE[baseOf(ty)] || []; return CONFIG.bank.metrics.filter((m) => inScope(ty.doc, m) && head.some((k) => k === m.key || (m.scope === "hand_gap" && k.startsWith("hand_gap")))).map((m) => m.scope); };
const tickedFor = (ty) => (st.rl && st.rl.type === ty.id ? st.rl.ticked : defaultTicked(ty));
const inScope = (doc, m) => [...(doc.metric_scope.whole_clip || []), ...(doc.metric_scope.in_window || [])].includes(m.scope);
const rlTables = (ty) => shown().filter((t) => t.header.scenario === baseOf(ty));
const rlTable = (ty, r) => { const ts = rlTables(ty); return ts.find((t) => t.clip_id === r.clip) || ts.find((t) => t.clip_id === st.clip) || ts[0] || null; };
const rlTagged = (ty) => rlTables(ty).map((t) => (t.header.scenario === ty.id ? t : { ...t, header: { ...t.header, scenario: ty.id } }));   // a user type reads the reports of the type it is based on
const successOn = (r) => r.doc.success.type !== "none";
const noContact = (r) => r.doc.expect_contact === false;     // reach: no interaction window, so steps 2 and 3 do not apply
// the passing targets that carry a hard limit, as the scenario file lists them (hard_limits: new optional key; the targets themselves stay in the rules file)
const hardLimits = (type) => ((st.rules[type] || {}).rules || []).filter((x) => x.hard_limit).map((x) => ({ metric: x.metric, must_be: x.must_be, value: x.hard_limit.value, unit: x.hard_limit.unit, source: x.hard_limit.source }));
const outDoc = (r) => { const d = { ...r.doc, name: r.type, metric_scope: scopeFor(r.base.metric_scope, r.ticked, CONFIG.bank.metrics.map((m) => m.scope), successOn(r)) }, hl = hardLimits(r.type); delete d.hard_limits; if (hl.length) d.hard_limits = hl; return d; };

// a slider that shows its value while dragged and stores it on release
function slider(label, min, max, value, show, set, live) {
  const out = h("span", { class: "sv", text: show(value) });
  const inp = h("input", { type: "range", min, max, step: 1, value, "aria-label": label,
    oninput: (e) => { out.textContent = show(Number(e.target.value)); }, onchange: (e) => { set(Number(e.target.value)); out.textContent = show(Number(e.target.value)); live(); } });
  return h("div", { class: "sl" }, inp, out);
}
const card = (n, title, why, ...kids) => h("div", { class: "wcard" }, h("div", { class: "step" }, n === null ? null : h("span", { class: "num", text: n > 5 ? n - 1 : n }), h("h2", { text: title }), why ? window.ResearchHelp.note(title, why) : null, n === 2 || n === 3 ? stepChip() : null), ...kids);
const notApplicable = (n, title) => card(n, title, "Reach expects no contact, so there is no interaction window and no success task to set here.");

// ---- step 1: which clips this applies to ------------------------------------------------------------------------------------------
function stepApplies(ty, r, t, live) {
  const types = DATA.library.types.filter((x) => x.doc), clips = ty.clips.filter((c) => !r.source || c.source === r.source);
  const hit = clips.filter((c) => !r.clip || c.clip === r.clip);
  const count = h("p", { class: "small", text: hit.length ? "Applies to " + clipsText(hit.length) + ": " + hit.map((c) => c.clip + " (" + c.source + ")").join(", ") + "." : "Applies to no clips yet." });
  const pick = (e) => { const v = e.target.value.trim().toLowerCase(), m = types.find((x) => x.name.toLowerCase() === v || x.id === v); if (m) { st.type = m.id; st.rl = null; } r.msg = m ? "" : "Pick a type from the list."; render(); };
  return card(1, "Applies to", "Everything on the next steps belongs to an interaction type. Narrow it to one data source or one clip only if you need to.",
    h("div", { class: "line" },
      h("div", { class: "fld" }, h("label", { text: "Motion capture source" }), h("select", { "aria-label": "Motion capture source", onchange: (e) => { r.source = e.target.value; r.clip = ""; render(); } },
        h("option", { value: "" }, "Any source"), DATA.library.sources.map((s) => h("option", { value: s, selected: s === r.source }, s)))),
      h("div", { class: "fld" }, h("label", { text: "Interaction type" }), DEMO_MENUS ? h("select", { "aria-label": "Interaction type", onchange: (e) => { st.type = e.target.value; st.rl = null; render(); } }, types.map((x) => h("option", { value: x.id, selected: x.id === ty.id }, x.name)))
        : h("input", { type: "text", list: "rl-types", value: ty.name, placeholder: "Search or choose", "aria-label": "Interaction type", onchange: pick }),
        h("datalist", { id: "rl-types" }, types.map((x) => h("option", { value: x.name })))),
      h("div", { class: "fld" }, h("label", { text: "Clip" }), h("select", { "aria-label": "Clip", onchange: (e) => { r.clip = e.target.value; render(); } },
        h("option", { value: "" }, "All matching clips"), clips.map((c) => h("option", { value: c.clip, selected: c.clip === r.clip }, "Clip " + c.clip))))),
    r.msg ? h("p", { class: "small", role: "alert", text: r.msg }) : null, count);
}

// ---- the fall rule (physics runs): the reader picks InteractionBench's rule A, the PDF's rule C or their own, the way they set a hand-gap line --------------------------------
// Live on this page: the choice, its numbers, the basis chips and the exported thresholds file. NOT live: the fall time and the "after a fall" marks (and every number computed before or
// after the fall): they are made from the simulator's recorded states, which the page does not hold, so they update when the report is rerun with the exported file.
const allPhysBlocks = (clip) => {
  const original = DEMO && DEMO.physics || {};
  return (clip ? [clip] : Object.keys(original)).flatMap((id) => {
    // Apply owns this clip's physics, including an empty response from a report-only
    // server. Never describe the old fall as the newly computed result.
    const methods = st.applied && st.applied.clip === id ? st.applied.physics || {} : original[id] || {};
    return Object.values(methods).flatMap((m) => Object.values(m));
  });
};
function fallMatches(f, b) {   // does this report's block already use the reader's rule?
  const sel = b && b.fall && b.fall.rule_selected;
  if (!sel) return f.rule === "A";
  if (f.rule !== sel.rule) return false;
  if (f.rule !== "custom") return true;
  return Number(f.pelvis) === sel.values.pelvis_z_m && Number(f.min) === sel.values.min_duration_s && (f.force === "" ? sel.values.torso_force_n === null : Number(f.force) === sel.values.torso_force_n);
}
function fallRuleCard(ty) {
  const f = st.fall, D = DATA.fall_defaults || { A: {}, C: {} }, table = rlTable(ty, rl()), b0 = allPhysBlocks(table ? table.clip_id : st.clip)[0] || null, A = D.A, C = D.C;
  if (RESULTS_PAGE && !f.edited && b0 && b0.fall && b0.fall.rule_selected) {
    const sel = b0.fall.rule_selected, v = sel.values || {};
    Object.assign(f, { rule: sel.rule, pelvis: v.pelvis_z_m === undefined ? "" : String(v.pelvis_z_m), min: v.min_duration_s === undefined ? "" : String(v.min_duration_s), force: v.torso_force_n == null ? "" : String(v.torso_force_n) });
  }
  const label = { A: "Rule A (default): InteractionBench's, pelvis below " + A.pelvis_z_m + " m for " + A.min_duration_s + " s", C: "Rule C: the PDF's (3.4), height error above " + C.height_error_m + " m or rotation above " + C.rotation_error_rad + " rad", custom: "My own rule" };
  const errs = h("ul", { class: "errs", role: "alert" }), chips = h("div", { class: "small" }), status = h("div", { class: "small", role: "status" });
  const mine = { basis: USER_BASIS.basis, basis_source: USER_BASIS.source, origin: { kind: "user", from: "Rules page" } };
  const refresh = () => {
    errs.replaceChildren(...fallErrors(f).map((x) => h("li", { text: x })));
    const keys = f.rule === "A" ? ["fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s"] : f.rule === "C" ? ["fall.rule_c.height_error_m", "fall.rule_c.rotation_error_rad"] : [];
    chips.replaceChildren(...(f.rule === "custom" ? [["pelvis height", f.pelvis, "m"], ["minimum time", f.min, "s"], ["floor-contact force", f.force, "N"]].filter(([, v]) => v !== "").flatMap(([n, v, u]) => [n + " " + v + " " + u + " ", basisChips(mine), "  "])
      : keys.flatMap((k) => [k.replace(/^fall\./, "") + " " + (b0 && b0.thresholds && b0.thresholds[k] ? thrValue(b0.thresholds[k]) : "?") + " ", basisChips(b0 && b0.thresholds && b0.thresholds[k]), "  "])));
    const same = fallMatches(f, b0), d = b0 && b0.fall && b0.fall.default_rule;
    const nodes = [];
    if (!b0) nodes.push("No physics runs are loaded in this page: the choice goes into the exported file only.");
    else {
      const sel = b0.fall.rule_selected;
      nodes.push("In this report: first fall " + fmt(b0.fall.first_fall_time_s) + " s by rule " + (sel ? sel.rule + (sel.is_default ? "" : " (your rule)") : "A") + (d ? "; by the default rule A: " + fmt(d.first_fall_time_s) + " s." : "."), " ");
      nodes.push(same ? "The numbers on this page were made with the rule you picked."
        : [st_chip("todo", "needs a rerun", "the page cannot recompute a fall from the states it holds"), " The numbers on this page were made with a different rule. " + (RESULTS_PAGE ? "Use Apply to clip to recompute the selected fall rule with the scenario. " : "") + "Updated live: your choice, its numbers, the basis chips and the exported file. Needs a rerun: the fall time, the AFTER A FALL marks and every number computed before or after the fall (whole-clip numbers do not change). Rerun the report with the file the Export button writes: evalkit report ... --thresholds thresholds_" + ty.id + ".yaml"]);
    }
    status.replaceChildren(...nodes.flat());
  };
  const num = (aria, key, unit) => h("div", { class: "fld" }, h("label", { text: aria }), h("input", { type: "number", min: 0, step: "any", value: f[key], "aria-label": aria, oninput: (e) => { f[key] = e.target.value; f.edited = true; refresh(); } }), h("span", { class: "small muted", text: unit }));
  refresh();
  return h("div", { class: "wcard" }, h("h3", { text: "Fall rule (physics runs)" }),
    helpNote("Fall rules", h("p", { class: "small muted", text: "Which rule decides when a robot has fallen. The fall time and the AFTER A FALL marks follow it; the default rule A is always shown beside yours. Choosing never changes a number on this page by itself." })),
    h("div", { class: "btns", role: "group", "aria-label": "Fall rule" }, ["A", "C", "custom"].map((k) => h("button", { "aria-pressed": String(f.rule === k), onclick: () => { f.rule = k; f.edited = true; render(); } }, label[k]))),
    f.rule === "custom" ? h("div", {}, num("Pelvis height (m)", "pelvis", "m: the pelvis below this height counts as down"), num("Minimum time below it (s)", "min", "s: how long it must stay below"),
      num("Floor-contact force (N), optional", "force", "N: a pelvis or torso floor contact above this force also counts as a fall; leave empty to ignore floor contact")) : null,
    chips, errs, status);
}

// ---- step 2: when the interaction is happening ------------------------------------------------------------------------------------
// "Suggest": the largest gap between the human wrists inside the window the report found, rounded up to a whole cm. It is an observed number, not a rule.
function suggestCm(t) {
  const w = t && t.curves && t.header.windows[0];
  if (!w) return null;
  const fps = t.curves.fps, vals = t.curves.human_raw.slice(Math.round(w.start_s * fps), Math.round(w.end_s * fps));
  return vals.length ? Math.ceil(Math.max(...vals)) : null;
}
// The chip beside a threshold this page edits: a value you changed is a stated guess of yours (the file records that this page wrote it); otherwise what the
// report recorded for it (basis and origin), or "basis not recorded".
function thrChip(d, t, key, live) {
  const box = h("div", { class: "small" });
  live.add(() => {
    const mine = d.basis && d.basis[key] && d.provenance && d.provenance.created_by === "rules_page", rec = tableThr(t, key);
    box.replaceChildren(mine ? basisChips({ basis: d.basis[key].basis, basis_source: d.basis[key].source, origin: { kind: "user", from: "Rules page" } }) : basisChips(rec));
  });
  return box;
}
function stepWhen(ty, r, t, live) {
  if (noContact(r)) return notApplicable(2, "When the interaction is happening");
  const d = r.doc, pairs = d.contact_pairs, fps = (t && t.header.fps) || CONFIG.fps, roles = DATA.library.roles;
  const part = (p, k, i) => h("select", { "aria-label": "Body part " + (k === "a" ? "A" : "B") + (pairs.length > 1 ? " of pair " + (i + 1) : ""), onchange: (e) => { p[k] = e.target.value; live(); } },
    (k === "a" ? roles.filter((x) => x !== "torso") : roles).map((x) => h("option", { value: x, selected: x === p[k] }, partLabel(x))));
  const len = CONFIG.leniencyCm.reduce((b, c, i) => (Math.abs(c - d.trigger.margin_m * 100) < Math.abs(CONFIG.leniencyCm[b] - d.trigger.margin_m * 100) ? i : b), 0);   // nearest of strict / medium / lenient
  const win = h("div", { class: "callout" }), cm = suggestCm(t);
  live.add(() => {
    const w = t && t.header.windows[0], same = t && t.trigger && ["tau_m", "k_frames", "margin_m"].every((k) => near(t.trigger[k], d.trigger[k]));
    win.textContent = !t ? "No report is loaded for this type, so there is no human clip to find the window on."
      : !w ? "No window was found on the human clip."
      : "Window found on the human clip: " + w.start_s.toFixed(2) + " to " + w.end_s.toFixed(2) + " s (" + w.frames + " frames)." + (w.cut_off_by_clip_end ? " It is cut off by the end of the clip." : "")
        + (same ? "" : RESULTS_PAGE ? " That is the window report.json found with its own settings; Apply (right) finds it again with yours and computes every evaluation of the clip again."
          : " That is the window report.json found with its own settings; finding it again with yours needs a rerun, which is not connected yet.");
  });
  return card(2, "When the interaction is happening", "The tool watches the human clip to find the stretch where this interaction happens. That stretch is the window all robots are scored on. Starting values are guesses.",
    pairs.map((p, i) => h("div", { class: "line" }, h("div", { class: "fld" }, h("label", { text: "Body part A" }), part(p, "a", i)), h("span", { class: "muted", text: "meets" }),
      h("div", { class: "fld" }, h("label", { text: "Body part B" }), part(p, "b", i)),
      pairs.length > 1 ? h("button", { "aria-label": "Remove pair " + (i + 1), onclick: () => { pairs.splice(i, 1); render(); } }, "Remove") : null)),
    h("div", { class: "btns" }, h("button", { onclick: () => { pairs.push({ a: "right_wrist", b: "right_wrist", symmetric: true }); render(); } }, "Add another pair")),
    h("p", { class: "sq", text: "How close do they have to get?" }),
    slider("How close", 1, 60, Math.round(d.trigger.tau_m * 100), (v) => v + " cm", (v) => { d.trigger.tau_m = v / 100; markUser(d, ["trigger.tau_m"]); }, live), thrChip(d, t, "trigger.tau_m", live),
    h("div", { class: "btns" }, h("button", { disabled: cm === null, "aria-pressed": String(!!r.showObs), title: cm === null ? "needs the exported gap curve of this clip (tools/export_gap_curves.py)" : "shows a number; changes nothing",
      onclick: () => { r.showObs = !r.showObs; render(); } }, "Show the human's largest gap"),
      r.showObs && cm !== null ? h("span", { class: "small muted" }, "Observed on the human clip: the largest gap between the human wrists inside the window is " + cm + " cm. Nothing was changed; it is a measurement, not a recommended value. ",
        st_chip("observed", "observed", "measured on the human clip loaded here")) : null),
    h("p", { class: "sq", text: "How long must they stay that close before it counts?" }),
    slider("How long", 1, 90, d.trigger.k_frames, (v) => (v / fps).toFixed(2) + " s (" + v + " frames)", (v) => { d.trigger.k_frames = v; markUser(d, ["trigger.k_frames"]); }, live), thrChip(d, t, "trigger.k_frames", live),
    h("p", { class: "sq", text: "How forgiving should the end be?" }),
    slider("Leniency at the end", 0, 2, len, (v) => CONFIG.leniencyNames[v] + " (" + CONFIG.leniencyCm[v] + " cm of slack)", (v) => { d.trigger.margin_m = CONFIG.leniencyCm[v] / 100; markUser(d, ["trigger.margin_m"]); }, live), thrChip(d, t, "trigger.margin_m", live),
    helpNote("Window ending · guess", h("p", { class: "small muted", text: "Strict ends the moment the hands part. Lenient lets them drift a little first. GUESS: only 5 cm matches the shipped scenarios; 0 and 10 cm are placeholders." })),
    h("p", { class: "sq", text: "Ignore the edges of the window" }),
    slider("Trim", 0, 40, Math.round(d.phases.hold_trim_frac * 100), (v) => v + "%", (v) => { d.phases.hold_trim_frac = v / 100; markUser(d, ["phases.hold_trim_frac"]); }, live), thrChip(d, t, "phases.hold_trim_frac", live),
    helpNote("Window edges", h("p", { class: "small muted", text: "Skips the first and last part of the window so the scored part is the steady middle." })), win);
}

// ---- step 3: how long it holds ----------------------------------------------------------------------------------------------------
function stepHolds(ty, r, t, live) {
  if (noContact(r)) return notApplicable(3, "How long it holds");
  const d = r.doc, s = d.success, fps = (t && t.header.fps) || CONFIG.fps, W = t ? t.header.windows.reduce((a, w) => a + w.frames, 0) : 0;
  if (s.type === "none") return card(3, "How long it holds", "This type has no success task, and this page cannot add one yet.");
  r.how = s.type === "distance_share" ? "share" : "any";
  const edit = (patch) => { const share = r.how === "share", keep = { dist_m: s.dist_m, pairs: s.pairs || (s.wrists === "both" ? "all" : "any"), agents: s.agents === "both" ? "all" : s.agents || "any", ...(share ? { share_of_window: s.share_of_window === undefined ? r.share / 100 : s.share_of_window } : { min_frames: s.min_frames || 1 }) }; for (const k of Object.keys(s)) delete s[k]; Object.assign(s, { type: share ? "distance_share" : "distance_duration", ...keep, ...patch }); markUser(d, Object.keys(s).filter((k) => k !== "type").map((k) => "success." + k), ["success.max_std_m", "success.wrists", "success.std_of", share ? "success.min_frames" : "success.share_of_window"]); };
  const secs = h("span", { class: "small muted" }), frames = h("span", { class: "small muted" });
  live.add(() => { secs.textContent = s.min_frames + " frames is about " + (s.min_frames / fps).toFixed(2) + " s"; frames.textContent = W ? "about " + sharedFrames(r.share, W) + " of " + W + " frames, not counted in a row (rounded up)" : ""; });
  return card(3, "How long it holds", "What counts as the interaction succeeding on the robots, inside the window.",
    h("div", { class: "btns" }, [["any", "At any moment"], ["share", "At least a share of the window"]].map(([k, txt]) => h("button", { "aria-pressed": String(r.how === k), onclick: () => { if (r.how !== k) { r.how = k; edit({}); } render(); } }, txt))),
    r.how === "share" ? h("div", {}, slider("Share of window", 1, 100, r.share, (v) => v + "%", (v) => { r.share = v; edit({ share_of_window: v / 100 }); }, live), frames,
      helpNote("Share of window", "Counts qualifying frames across all human contact windows. Frames need not be consecutive. Missing samples do not shrink the window. An empty window cannot succeed.")) : null,
    r.how === "share" ? null : h("div", { class: "fld" }, h("label", { text: "Frames in a row" }), DEMO_MENUS ? framesChoice(s, edit, live) : null, h("input", { hidden: DEMO_MENUS, type: "number", min: 1, step: 1, value: s.min_frames, "aria-label": "Frames in a row",
      oninput: (e) => { const v = Number(e.target.value); if (Number.isInteger(v) && v >= 1) { edit({ min_frames: v }); live(); } } }), secs), r.how === "share" ? thrChip(d, t, "success.share_of_window", live) : thrChip(d, t, "success.min_frames", live),
    h("p", { class: "sq", text: "How close must the hands stay?" }),
    slider("Success distance", 1, 100, Math.round(s.dist_m * 100), (v) => v + " cm", (v) => { edit({ dist_m: v / 100 }); }, live), thrChip(d, t, "success.dist_m", live),
    ["distance_duration", "distance_share"].includes(s.type) ? null : h("p", { class: "small muted", text: "Changing these turns this type's success rule into the distance rule selected here." }));
}
