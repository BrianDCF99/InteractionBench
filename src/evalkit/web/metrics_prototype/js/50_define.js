"use strict";
// ---- define success tab: a design preview, nothing is saved ----------------------------------------------
let ds = null;
function dsFor(t) {
  const p = ((t.trigger && t.trigger.contact_pairs) || [])[0] || [], nm = (x) => CONFIG.partFrom[x] || (x ? String(x).replace(/_/g, " ") : CONFIG.parts[0]);
  const sc = (t.trigger && t.trigger.success) || {};
  return { clip: t.clip_id, a: nm(p[0]), b: nm(p[1]), measure: "distance", same: p[0] !== undefined && p[0] === p[1], task: "reference", tol: "Standard", limit: "", how: "share", share: 80,
           run: sc.min_frames !== undefined ? String(sc.min_frames) : "" };
}
const SERVED = typeof location !== "undefined" && /^https?:$/.test(location.protocol || "") && ["127.0.0.1", "localhost"].includes(location.hostname);
const WRIST = CONFIG.wristParts;
function contactPairOf(a, b) {   // the v1 pair choices of the scenario builder; null = not expressible in v1
  if (a === "right wrist" && b === "right wrist") return "right_wrist_to_right_wrist";
  if (a === "either wrist" && b === "either wrist") return "either_wrist";
  if (WRIST.includes(a) && b === "torso surface") return "wrist_to_partner_torso";
  return null;
}
// What can be applied: only controls v1 can express. Everything else stays "preview only" and is never sent.
function applyPlan(t) {
  const pair = contactPairOf(ds.a, ds.same ? ds.a : ds.b), tr = t.trigger || {}, sc = tr.success || {}, lim = Number(ds.limit);
  let blocked = null;
  if (ds.task !== "limit") blocked = "Apply needs \u201cStay within a fixed limit\u201d with a number in cm: the only success rule the v1 format can express.";
  else if (ds.limit === "" || !isFinite(lim) || lim <= 0) blocked = "Enter the limit in cm.";
  else if (ds.measure !== "distance") blocked = "Overlap depth is preview only: the v1 format measures distance.";
  else if (!pair) blocked = "These body parts are preview only: v1 knows right wrist to right wrist, either wrist to either wrist, and wrist to torso.";
  else if (tr.tau_m === undefined || tr.k_frames === undefined || sc.min_frames === undefined) blocked = "The loaded report does not store the trigger numbers that v1 needs.";
  if (blocked) return { blocked };
  const choices = { name: "applied_rule", interaction: t.header.scenario, contact_pair: pair, trigger_cm: Math.round(tr.tau_m * 1000) / 10, trigger_min_frames: tr.k_frames,
                    success: { cm: lim, min_frames: sc.min_frames } };
  return { blocked: null, pair, request: { clip: t.clip_id, choices },
    applied: ["body parts (" + pair.replace(/_/g, " ") + ")", "fixed limit " + lim + " cm", "trigger numbers and frames in a row kept at the report's values"],
    notApplied: ["tolerance (strict, standard, lenient)", "share of the window", "frames-in-a-row field"] };
}
function download(name, text) {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type: "text/plain" })), download: name });
  document.body.append(a); a.click(); a.remove();
}
const TASKS = CONFIG.tasks;
function plainWords(t) {
  const W = t.header.windows.reduce((a, w) => a + w.frames, 0), partB = ds.same ? ds.a : ds.b;
  const what = (ds.measure === "distance" ? "distance" : "overlap depth") + " between the " + ds.a + " of person A and the " + partB + " of person B";
  if (ds.task === "none") return "In this " + t.header.scenario + ", there is no success task. Only the automatic checks run.";
  const how = ds.how === "any" ? "at any moment of the window" : "for at least " + ds.share + "% of the window (about " + sharedFrames(ds.share, W) + " of " + W + " frames, not counted in a row)";
  const lim = ds.task === "reference"
    ? "within " + ds.tol + " (" + CONFIG.tolerances.find((x) => x[0] === ds.tol)[1] + " × forearm length, length not measured yet; a guess) of the human reference"
    : "within " + (ds.limit !== "" ? ds.limit + " cm" : "a limit in cm (not entered yet)");
  return "In this " + t.header.scenario + ", the robot passes when, " + how + ", the " + what + " is " + lim + ".";
}
function ruleFile(t) {
  const L = ["# Preview only: not validated against the code schema", "schema_version: 2", "scenario: " + t.header.scenario,
    "body_parts:", "  person_a: " + ds.a, "  person_b: " + (ds.same ? ds.a : ds.b), "  same_part_on_both: " + ds.same, "  measure: " + (ds.measure === "distance" ? "distance" : "overlap_depth"),
    "success:", "  type: " + ({ reference: "stay_close_to_reference", limit: "fixed_limit", none: "none" })[ds.task]];
  if (ds.task === "reference") L.push("  tolerance: {value: " + CONFIG.tolerances.find((x) => x[0] === ds.tol)[1] + ", unit: forearm_length, source: guess}", "  forearm_length: not_measured_yet");
  if (ds.task === "limit") L.push(ds.limit !== "" ? "  limit: {value: " + ds.limit + ", unit: cm, source: guess}" : "  limit: pending");
  if (ds.task !== "none") {
    L.push("  hold:", "    mode: " + (ds.how === "any" ? "any_moment" : "share_of_window"));
    if (ds.how === "share") L.push("    share: {value: " + ds.share + ", unit: percent_of_window, source: guess}", "    counted_in_a_row: false");
  }
  L.push("# trigger numbers are not edited here; see Advanced (read from the report)");
  return L.join("\n");
}
// The one request that changes anything on the server: POST /api/apply (the define tab's rule, or the Rules tab's scenario). Its errors are thrown with the server's message.
async function postApply(request) {
  const resp = await fetch("/api/apply", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
  const body = await resp.json();
  if (!resp.ok || body.error) throw new Error(body.error || "the request failed");
  return body;
}
async function applyNow(t, ref, refresh) {
  const plan = applyPlan(t);
  if (plan.blocked) return;
  if (!SERVED) {   // file://: no request is made; the rule is written as scenario.yaml for the commands shown below
    const r = BuilderCore.build(BUILDER_SPEC, plan.request.choices);
    if (!r.ok) { ref.applyStatus.textContent = "Cannot write the scenario: " + r.errors.join("; "); return; }
    download("scenario.yaml", r.yaml);
    ref.applyStatus.textContent = "scenario.yaml downloaded. Run the commands below from the project folder.";
    return;
  }
  st.applying = true; refresh(); ref.applyStatus.textContent = "";
  try {
    const body = await postApply(plan.request);
    const old = DATA.tables.find((x) => x.clip_id === t.clip_id), od = dsFor(old);
    st.applied = appliedState(body, t, { kind: "define", applied: plan.applied, notApplied: plan.notApplied }, (nt) => {
      // evalkit serve returns the report only: the exported gap curves still fit when the body parts AND the numbers that find the window are unchanged (the
      // rule keeps the report's trigger distance and frames); a changed window needs curves computed again, which only the results server does
      if (!(old.curves && contactPairOf(od.a, od.same ? od.a : od.b) === plan.pair && sameWindowRule(old.trigger, nt.trigger))) return false;
      const sc = (nt.trigger && nt.trigger.success) || {};
      nt.curves = Object.assign({}, old.curves, { threshold_cm: sc.dist_m * 100, threshold_source: "success rule of the applied report (scenario.success.dist_m)", rule: sc });
      return true;
    });
    st.focus = null;
    st.applying = false; render();
  } catch (e) {
    st.applying = false; refresh(); ref.applyStatus.textContent = "Apply failed: " + e.message;
  }
}
// The response of POST /api/apply as the page's applied state for one clip: the new table, and, from the results server, the per-frame curves and every
// physics run of the clip computed again with the applied scenario, the report records and the scenario file. A server that returns the report only
// (evalkit serve) gets `legacyCurves(table)` to decide whether the exported curves still fit; its physics runs (if the page has any) are not shown for the
// applied rule rather than shown with numbers of the old one.
function appliedState(body, t, meta, legacyCurves) {
  const unread = SchemaCore.appliedProblem(body);   // an answer of another schema or a newer version is refused, never shown
  if (unread) throw new Error(unread);
  const nt = body.data && body.data.tables.find((x) => x.clip_id === t.clip_id);
  if (!nt) throw new Error("the new report has no table for this clip");
  nt.header.scenario = t.header.scenario;   // the written scenario is named after the rule (applied_rule); the page keeps the interaction type for pills and headline rows
  const server = !!body.curves;   // the results server computed the curves (and the physics) again
  const curvesOk = server ? !!nt.curves : !!(legacyCurves && legacyCurves(nt));
  const physics = body.physics || (DEMO && DEMO.physics ? {} : null);
  // every evaluation of the clip computed again, by its identity (the results server): its own records and own table (47_results_page.js fullRecords)
  const evaluations = Array.isArray(body.evaluations) ? body.evaluations : null;
  (evaluations || []).forEach((e) => { if (e.table && e.table.header) e.table.header.scenario = t.header.scenario; });
  return { ...meta, clip: t.clip_id, table: nt, sentence: body.sentence, curvesOk, curvesNote: server && !nt.curves ? body.curves.reason || "" : "",
    physics, physicsNote: !body.physics && DEMO && DEMO.physics ? "physics runs are not shown for this rule: this server computes the kinematic report only" : "",
    reports: body.reports || null, evaluations, scenarioYaml: body.scenario_yaml || null, folder: body.folder, runs: body.runs || [] };
}
// the trigger numbers that find the interaction window, compared where both reports store them
const WINDOW_KEYS = ["tau_m", "k_frames", "margin_m", "k_end_frames", "hysteresis"];
const sameWindowRule = (a, b) => !!(a && b) && WINDOW_KEYS.every((k) => !(k in a) || !(k in b) || (typeof a[k] === "number" && typeof b[k] === "number" ? Math.abs(a[k] - b[k]) < 1e-9 : a[k] === b[k]));
function banner() {
  const a = st.applied;
  if (!a) return null;
  const runs = (a.runs || []).filter((x) => x.physics).length;
  return h("div", { class: "callout wcard", role: "status" },
    a.kind === "rules" ? h("div", {}, h("b", { text: "Scenario applied to clip " + a.clip + ": " }), a.sentence.replace(/\.$/, "") + ". Every evaluation of the clip was computed again"
      + (runs ? " (" + runs + " physics run" + (runs > 1 ? "s" : "") + " read again from their outcomes)" : "") + "; do not compare with the evaluated results.")
      : h("div", {}, h("b", { text: "Rule applied: " }), a.sentence.replace(/\.$/, "") + ". Results use the current rule format; do not compare with the default run."),
    h("div", { class: "small", text: "Applied: " + a.applied.join("; ") + "." + (a.notApplied.length ? " Not applied (preview only): " + a.notApplied.join("; ") + "." : "") }),
    a.curvesOk ? null : h("div", { class: "small", text: "per-frame view not refreshed for this rule" + (a.curvesNote ? ": " + a.curvesNote : "") }),
    a.physicsNote ? h("div", { class: "small", text: a.physicsNote }) : null,
    h("div", { class: "btns" }, h("button", { onclick: () => { st.applied = null; st.focus = null; render(); } }, "Reset to default")));
}
function renderDefine(t) {
  if (!ds || ds.clip !== t.clip_id) ds = dsFor(t);
  const hd = t.header, W = hd.windows.reduce((a, w) => a + w.frames, 0), T = hd.n_frames / hd.fps, ref = {};
  const sel = (id, opts, val, onch, label) => { const e = h("select", { id, "aria-label": label || id, onchange: (ev) => onch(ev.target.value) }, opts.map(([v, txt, off]) => h("option", { value: v, selected: v === val, disabled: !!off }, txt))); ref[id] = e; return e; };
  const fld = (label, ...kids) => h("div", { class: "fld" }, h("label", { text: label }), ...kids);
  const partOpts = (cur) => [...CONFIG.parts, ...(CONFIG.parts.includes(cur) ? [] : [cur])].map((x) => [x, x]);
  const refresh = () => {
    ref.b.disabled = ds.same; ref.b.value = ds.same ? ds.a : ds.b;
    TASKS.forEach(([k], i) => ref.tasks[i].setAttribute("aria-pressed", String(ds.task === k)));
    CONFIG.tolerances.forEach(([k], i) => ref.tols[i].setAttribute("aria-pressed", String(ds.tol === k)));
    ref.tolRow.hidden = ds.task !== "reference"; ref.limRow.hidden = ds.task !== "limit"; ref.holdCard.hidden = ds.task === "none";
    ref.howBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(ds.how === ["any", "share"][i])));
    ref.shareRow.hidden = ds.how !== "share";
    ref.shareText.textContent = "about " + sharedFrames(ds.share, W) + " of " + W + " frames, not counted in a row (rounded up)";
    ref.shareVal.textContent = ds.share + "%";
    ref.words.textContent = plainWords(t); ref.code.textContent = ruleFile(t);
    const plan = applyPlan(t);
    ref.applyBtn.disabled = !!plan.blocked || st.applying;
    ref.applyBtn.textContent = st.applying ? "Running report, this can take a minute" : (SERVED ? "Apply rule" : "Download scenario.yaml");
    ref.applyWhy.textContent = plan.blocked || ("Sends only: " + plan.applied.join("; ") + ". Preview only, not sent: " + plan.notApplied.join("; ") + ".");
    ref.cmds.hidden = SERVED || !!plan.blocked;
    ref.cmds.textContent = plan.blocked ? "" : "python -m evalkit check-scenarios --scenario scenario.yaml --clips " + t.clip_id + "\n"
      + "python -m evalkit report --clips " + t.columns.map((c) => "data/common/" + t.clip_id + "_" + c + ".npz").join(" ") + " --scenario scenario.yaml --out site/applied/<a new folder> --no-plots --profiles anatomical"
      + (t.columns.includes("gmr") ? " --ratio-from gmr" : "");
  };
  ref.applyBtn = h("button", { onclick: () => applyNow(t, ref, refresh) }, "Apply rule");
  ref.applyWhy = h("div", { class: "small muted" }); ref.applyStatus = h("div", { class: "small", role: "status" });
  ref.cmds = h("pre", { class: "code", "aria-label": "Commands to run" });
  ref.tasks = TASKS.map(([k, name, tag]) => h("button", { title: tag, onclick: () => { ds.task = k; refresh(); } }, name, h("span", { class: "small muted", text: " (" + tag + ")" })));
  ref.tols = CONFIG.tolerances.map(([k, f]) => h("button", { onclick: () => { ds.tol = k; refresh(); } }, k + "  " + f + " × forearm"));
  ref.howBtns = [["any", "At any moment"], ["share", "At least a share of the window"]].map(([k, txt]) => h("button", { onclick: () => { ds.how = k; refresh(); } }, txt));
  ref.shareVal = h("b"); ref.shareText = h("span", { class: "small muted" });
  const slider = h("input", { type: "range", min: CONFIG.shares[0], max: CONFIG.shares[CONFIG.shares.length - 1], step: 10, value: ds.share, "aria-label": "Share of the window",
    oninput: (e) => { ds.share = Number(e.target.value); refresh(); } });
  ref.shareRow = h("div", { class: "fld" }, slider, ref.shareVal, h("span", { class: "small muted", text: CONFIG.shares.join("  ") }), h("div", { class: "small" }, ref.shareText));
  const previewChip = () => st_chip("todo", "preview only: not applied yet", "not part of the v1 rule format, so it is never sent");
  ref.tolRow = h("div", {}, h("div", { class: "btns" }, ...ref.tols), h("div", { class: "small" }, st_chip("guess", "guess", "picked by us, no source"), " forearm length not measured yet ", previewChip()));
  ref.limRow = fld("Limit (cm)", h("input", { type: "number", min: 0, step: "any", "aria-label": "Limit in cm", oninput: (e) => { ds.limit = e.target.value; refresh(); } }), st_chip("guess", "guess", "picked by us, no source"), h("span", { class: "small muted", text: "applied" }));
  ref.runRow = fld("Frames in a row", h("input", { type: "number", min: 1, step: 1, value: ds.run, "aria-label": "Frames in a row", oninput: (e) => { ds.run = e.target.value; } }), previewChip());
  ref.holdCard = h("div", { class: "wcard" }, h("h3", {}, "How long it holds ", previewChip()), h("div", { class: "btns" }, ...ref.howBtns), ref.shareRow, ref.runRow);
  ref.words = h("p", {}); ref.code = h("pre", { class: "code", tabindex: "0", "aria-label": "Rule file preview" });
  const dlg = h("dialog", { "aria-label": "What is the window?" }, h("h3", { text: "What is the window?" }),
    h("p", { text: "The window is the stretch of the clip where the human pair is in contact range. It opens when the human distance stays under the trigger distance for the required number of frames, and it closes when the distance grows past it again. Success and the contact metrics are scored only inside it." }),
    h("button", { onclick: () => dlg.close && dlg.close() }, "Close"));
  const advanced = t.trigger || {};
  const advRows = [["trigger distance (tau)", "tau_m", "m"], ["frames to open the window", "k_frames", "frames"], ["frames to close it", "k_end_frames", "frames"], ["close margin", "margin_m", "m"], ["hysteresis", "hysteresis", ""], ["hold trim fraction", "hold_trim_frac", ""]]
    .filter(([, k]) => advanced[k] !== undefined).map(([name, k, u]) => name + ": " + advanced[k] + (u ? " " + u : ""));
  if (advanced.success) advRows.push("success rule in this report: " + Object.entries(advanced.success).map(([k, v]) => k + " " + v).join(", "));
  const questions = t.groups.filter((g) => g.group !== "success" && g.group !== "other").map((g) => ({ title: g.title.split(":")[0], qs: g.rows.filter((r) => r.cells.some((c) => c.status === "ok" || c.status === "ran")).map((r) => CONFIG.questions[r.key] || displayName(r)) })).filter((g) => g.qs.length);
  const left = h("div", { class: "panel" },
    h("div", { class: "wcard" }, h("h3", { text: "Interaction type" }),
      sel("type", CONFIG.types.map((x) => [x, x === hd.scenario ? x : x + " (not scored yet)", x !== hd.scenario]), hd.scenario, () => {}, "Interaction type")),
    h("div", { class: "wcard" }, h("h3", { text: "Body parts" }),
      fld("Person A part", sel("a", partOpts(ds.a), ds.a, (v) => { ds.a = v; refresh(); }, "Person A part")),
      fld("Person B part", sel("b", partOpts(ds.b), ds.same ? ds.a : ds.b, (v) => { ds.b = v; refresh(); }, "Person B part")),
      fld("Measure", sel("m", [["distance", "distance"], ["overlap", "overlap depth"]], ds.measure, (v) => { ds.measure = v; refresh(); }, "Measure")),
      h("label", { class: "fld" }, h("input", { type: "checkbox", checked: ds.same, "aria-label": "Same body parts on both people", onchange: (e) => { ds.same = e.target.checked; refresh(); } }), "measure between the same body parts")),
    h("div", { class: "wcard" }, h("h3", { text: "Required success task" }), h("div", { class: "btns" }, ...ref.tasks), ref.tolRow, ref.limRow),
    ref.holdCard,
    h("div", { class: "wcard" }, h("h3", { text: SERVED ? "Apply to the report" : "Run it yourself" }), ref.applyBtn, ref.applyWhy, ref.applyStatus, ref.cmds),
    h("div", { class: "wcard" }, h("button", { onclick: () => { if (dlg.showModal) dlg.showModal(); else dlg.setAttribute("open", ""); } }, "What is the window?"), dlg),
    h("details", { class: "card" }, h("summary", { text: "Advanced" }),
      h("p", { class: "small muted", text: "Read-only numbers from the loaded report." }), hd.tuned === false ? st_chip("guess", "guess", "the report marks this scenario untuned") : null,
      h("pre", { class: "code" }, advRows.join("\n") || "none in this report")),
    h("details", { class: "card" }, h("summary", { text: "Also checked automatically" }),
      questions.map((g) => h("div", {}, h("div", { class: "glabel", text: g.title }), h("ul", {}, g.qs.map((q) => h("li", { class: "small", text: q })))))));
  const bandsStrip = bands(hd);
  const right = h("div", { class: "panel" },
    h("div", { class: "wcard" }, h("h3", { text: "In plain words" }), ref.words),
    h("div", { class: "wcard" }, h("h3", { text: "Anticipated window" }), bandsStrip,
      h("div", { class: "axis-row" }, h("span", { text: "0 s" }), h("span", { text: T.toFixed(2) + " s" })),
      h("div", { class: "legend", text: "Blue: window. Orange: hold. From the report; no per-frame curve is available." }),
      hd.windows.some((w) => w.cut_off_by_clip_end) ? h("span", { class: "chip st-todo", text: "cut off by the end of the clip" }) : null),
    h("div", { class: "wcard" }, h("h3", { text: "Rule file (typed, generated)" }), ref.code,
      h("div", { class: "btns" }, st_chip("todo", "Reference passes: pending"), st_chip("todo", "Mismatched pair fails: pending")),
      h("p", { class: "small muted", text: "guess = picked by us, no source" })));
  const out = h("div", {}, h("p", {}, h("span", { class: "preview", text: "Preview: does not save or change any scenario file" })),
    h("p", { class: "small muted", text: "Choices do not change the report numbers yet." }),
    h("p", { class: "small", text: "Rules here are evaluated in the page; they do not change report.json" }),
    h("p", {}, h("button", { onclick: () => { location.hash = "#viewer"; } }, "Use defaults and continue to Viewer")),
    h("div", { class: "dgrid" }, left, right));
  refresh();
  return out;
}
