"use strict";
// Results tab: bar charts of the ticked metrics for the runs set up on the Viewer page, and the export (46_export_core.js builds the files).
const EXPORT_ITEMS = [["summary", "Metrics summary (CSV)", "One row per metric, grouped like the metrics summary. Includes your pass/fail lines and met or not met."],
  ["flagged", "Flagged frames (CSV)", "The frame numbers and times where the hand gap is flagged. Other metrics have no per-frame values yet."],
  ["charts", "Charts (PNG)", "One image per chart, as shown on this page."],
  ["full", "Full results (report.json)", "The report.json records of these runs, embedded in the page when it was built, for scripts. A physics viewer exports its own run's report."],
  ["files", "Scenario and rules files", "The settings these numbers were scored with, so someone can rerun them."]];
// shown only on a page with physics runs (Brian's results): the physics viewers' own numbers, never written into the kinematic files
const PHYSICS_ITEM = ["physics", "Physics results (CSV)", "One row per measurement of each physics viewer, with its run id, retargeter and controller. Values measured after a fall are marked; a value that is not available is empty, with the reason."];
const KINEMATIC_ITEMS = ["summary", "flagged", "charts"];   // these need a kinematic viewer

function rs() {
  if (!st.rs) st.rs = { on: null, open: false, inc: { summary: true, flagged: false, charts: false, full: false, files: false, physics: true }, off: {}, layout: "table", msg: "" };
  return st.rs;
}
const robotRuns = () => shownTiles(vw()).map((tl, i) => ({ tl, i, run: runOf(tl) })).filter((x) => x.tl.kind === "robot" && !isPhysicsTile(x.tl));   // a physics viewer has no kinematic bars: its numbers are in the physics results below
// The export has its own list: the kinematic viewers (as on the charts) AND the physics viewers that have results, so a page showing only physics viewers can still export them.
const exportRuns = () => shownTiles(vw()).map((tl, i) => ({ tl, i, run: runOf(tl), phys: isPhysicsTile(tl) ? physBlock(tl) : null })).filter((x) => x.tl.kind === "robot" && (!isPhysicsTile(x.tl) || x.phys));
const runMeta = (x) => ({ viewer: x.i + 1, source: x.tl.src, type: x.tl.type, clip: x.tl.clip, method: x.tl.method, mode: x.tl.mode, policy: x.tl.policy,
  ...(x.phys ? { run_id: x.phys.source.run_id, retargeter: x.phys.source.retargeter, controller: x.phys.source.controller, status: x.phys.source.status } : {}),
  ...(st.applied && st.applied.clip === x.tl.clip && st.applied.folder ? { applied: st.applied.folder } : {}) });   // numbers of an applied scenario say which Apply made them
const orNull = (v) => (v === undefined ? null : v);
// the report records the page holds: the embedded ones, with an applied clip's records replaced by the ones Apply computed (a server that returns no records
// leaves the applied clip without any, never with the records of the rule it replaced)
const reportRecords = () => { const A = st.applied; return A ? [...DATA.reports.filter((rec) => String(rec.clip_id) !== A.clip), ...(A.reports || [])] : DATA.reports; };
// Full results on a results page (DATA.evaluations, webui.evaluation_entries): every evaluation by its identity (its evaluation key), with the clip, column
// and mode (its run) it is shown as. A kinematic viewer shows its column's newest evaluation (the column's records, in DATA.reports); a physics viewer
// shows one run, whose own evaluation may be an older one of the column or a repeat of the same controller, and exports that evaluation's own records
// (its own physics section and source), never the column's newest. After Apply on a clip, each is the unit Apply computed again for it
// (st.applied.evaluations); a run Apply did not compute has no records rather than another run's (fullMissing names it). Each evaluation is exported once, however many viewers
// show it. Pages without DATA.evaluations (the evaluator's own pages) export the records of the chosen clip and column, as they always did.
function fullRecords(sel) {
  const out = new Map();
  for (const x of sel) {
    const A = st.applied && st.applied.clip === x.tl.clip ? st.applied : null, E = A ? A.evaluations : DATA.evaluations;
    // an Apply answer without evaluations (a server that computes the column reports only): a kinematic viewer has its column's applied records, a physics
    // viewer none
    const e = E ? E.find((y) => y.clip === x.tl.clip && y.column === x.tl.method && (x.phys ? y.mode === x.tl.mode : y.representative))
      : !x.phys ? { id: "column " + x.tl.method, clip: x.tl.clip, column: x.tl.method, run: null, representative: true, records_in: "reports" } : null;
    if (!e) continue;
    const view = { viewer: x.i + 1, shown_as: x.phys ? "physics run" : "kinematic reference", mode: x.tl.mode }, key = (A ? "applied " : "") + e.id;
    if (out.has(key)) { out.get(key).from.viewers.push(view); continue; }
    const records = e.records || (e.records_in === "reports" ? reportRecords().filter((rec) => String(rec.clip_id) === e.clip && rec.variant === e.column) : []);
    // its passing targets: the column of the table the page shows (the column's newest evaluation) or the evaluation's own table, never another's
    out.set(key, { settings: e.settings || null, records, table: e.representative ? undefined : e.table || null,
      from: { evaluation: e.id, evaluation_id: e.evaluation_id === undefined ? null : e.evaluation_id, run: e.run, column: e.column, viewers: [view], applied: A ? A.folder : null } });
  }
  return [...out.values()];
}
// The chosen viewers none of whose records are in the Full results file (results page: its evaluation is not on the page, or Apply did not compute it again;
// any page: no report of its clip and method). The export says so by name; a chosen run is never left out silently.
function fullMissing(sel, has) {
  return sel.filter((x) => !has(x)).map((x) => "Viewer " + (x.i + 1) + " (" + tileSummary(x.tl) + (x.phys ? " · run " + x.phys.source.run_id : "") + "): no report records"
    + (st.applied && st.applied.clip === x.tl.clip ? " of the applied scenario" : "") + " are on this page, so Full results has none for it.");
}
// one physics viewer's measurements as CSV rows (46_export_core.js physicsCsv): what the physics results table shows, with the after-a-fall and coverage notes
function physicsRows(x) {
  const b = x.phys, run = runMeta(x), f = b.fall, it = b.interaction, g = it.hand_gap_cm, tr = b.tracking, cf = b.contact_force, je = cf.joint_effort || {}, cov = b.source.coverage || {};
  const gp = "measured at the " + (g.measurement_point || "point not recorded");   // where the robot's hand gap is measured, from the run's own report (kept in the note: the metric names are the CSV's keys)
  const th = (...keys) => { const T = b.thresholds || {}, ks = keys.filter((k) => k in T); return b.thresholds ? [ks.map((k) => k + "=" + thrValue(T[k])).join("; "), ks.map((k) => T[k].basis).join("; "), ks.map((k) => T[k].origin.kind).join("; ")] : ["not recorded", "not recorded", "not recorded"]; };
  const r = (metric, unit, value, note, thr) => ({ run, metric, unit, value: orNull(value), note: note || "", thr });   // thr: [thresholds, basis, origin] texts for the rows a threshold decides
  const nAfter = orNull(tr.frames_after_first_fall), afterAll = nAfter ? "includes " + nAfter + " frames at or after the first fall" : "";
  const bff = tr.before_first_fall, effort = je.status === "available";
  const effortWhy = effort ? "" : "not available: " + (je.reason || "the outcome holds no effort measurement");
  const success = it.success.physics;
  const successRows = success.status === "available" ? Object.entries(success.results).filter(([,v]) => v && typeof v.success === "boolean").map(([key, v]) =>
    r("Success on the physics output (" + key + ")", "bool", Number(v.success), [v.threshold_label, it.success.mark, "fixed reference height ratio " + success.height_ratio_robot_over_human].filter(Boolean).join("; ")))
    : [r("Success on the physics output", "bool", null, (success.status === "partial" ? "unknown: " : success.status === "not_applicable" ? "not applicable: " : "not available: ") + success.reason)];
  return [
    r("Frames with physics data", "frames", orNull(b.source.frames_observed) === null ? b.source.kept_frames : b.source.frames_observed, cov.note || "every frame of the clip"),
    r("First fall (either robot)", "s", f.first_fall_time_s, f.first_fall_time_s === null ? "no fall by the rule in force" : "frame " + f.first_fall_frame + "; rule: " + f.robot1.rule, th(...fallKeysFor(b))),
    ...(f.default_rule && f.rule_selected && !f.rule_selected.is_default ? [r("First fall by the default rule A", "s", f.default_rule.first_fall_time_s, f.default_rule.first_fall_time_s === null ? "no fall by rule A" : "frame " + f.default_rule.first_fall_frame + "; rule: " + f.default_rule.text, th("fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s"))] : []),
    ...["robot1", "robot2"].map((k, i) => r("Robot " + (i + 1) + " falls at", "s", f[k].time_s, f[k].fell ? "" : "never (rule " + (f.rule_selected ? f.rule_selected.rule : "A") + ")", th(...fallKeysFor(b)))),
    r("Hand gap, window mean, physics output", "cm", g.physics_window_mean, [g.mark, g.not_observed_mark, gp].filter(Boolean).join("; ")),
    r("Hand gap, window mean before the first fall, physics output", "cm", g.physics_window_mean_before_fall, gp),
    r("Hand gap, window mean after the first fall, physics output", "cm", g.physics_window_mean_after_fall, [g.physics_window_mean_after_fall === null ? "" : "measured after a fall", gp].filter(Boolean).join("; ")),
    ...["robot1", "robot2"].flatMap((k, i) => [
      r("MPJPE, all frames with physics data, robot " + (i + 1), "m", tr.all_frames[k].mpjpe_m, afterAll),
      r("MPJPE before the first fall, robot " + (i + 1), "m", bff && !bff.status ? bff[k].mpjpe_m : null, bff && bff.status ? "not available: " + bff.reason : bff ? "" : "no frame after a fall: see all frames"),
      r("Global position error, all frames with physics data, robot " + (i + 1), "m", tr.all_frames[k].global_position_error_m, afterAll),
      r("Joint angle RMS, all frames with physics data, robot " + (i + 1), "rad", tr.all_frames[k].joint_angle_rms_rad, afterAll),
      r("Ticks with floor contact, robot " + (i + 1), "ticks", cf[k].ticks_with_floor_contact, "of " + cf[k].ticks + " ticks"),
      r("Floor net force peak, robot " + (i + 1), "N", cf[k].floor_net_force_peak_n, "vector sum of the floor contact forces"),
      r("Joint effort clamped share, robot " + (i + 1), "fraction", effort ? je.clamped_fraction[i] : null, effortWhy),
      r("Peak measured joint effort, robot " + (i + 1), "N m", effort ? je.peak_measured_nm[i] : null, effortWhy)]),
    r("Ticks with robot-robot contact", "ticks", cf.robot_robot.ticks_with_contact, "counted from the contact rows, independent of the net force; " + (cf.count_resolution || "")),
    ...successRows];
}

// one chart per ticked metric: a bar per robot viewer (in the viewer's colour), scaled from zero to the larger of the bars and your line
function resultPanels(robots, ty, rows) {
  return rows.map((row) => {
    const cells = robots.map((x) => { const mine = x.run && allRows(x.run.t).find((y) => y.r.key === row.key); return mine ? mine.r.cells[x.run.col] : { status: "na", value: null, reason: "no data for this run" }; });
    const p = panelOf({ columns: robots.map((x) => "v" + (x.i + 1)), header: { scenario: ty.id } }, { ...row, cells }, -1, {});
    p.bars.forEach((b, k) => { b.color = CONFIG.viewer.colors[robots[k].i]; b.label = "Viewer " + (robots[k].i + 1); b.selected = true; });
    const rule = linesDoc(ty).rules.find((x) => x.metric === row.key);
    if (rule) {   // the dashed line is your pass/fail line, in the metric's own unit
      const vmax = Math.max(Math.abs(rule.value.value), ...p.bars.filter((b) => b.kind === "bar").map((b) => Math.abs(b.value)));
      p.bars.forEach((b) => { if (b.kind === "bar") b.frac = Math.abs(b.value) / vmax; });
      p.line = { value: rule.value.value, frac: Math.abs(rule.value.value) / vmax };
    }
    return p;
  });
}

// ---- export -----------------------------------------------------------------------------------------------------------------------
function saveBlob(name, data, type) {
  const a = h("a", { href: URL.createObjectURL(new Blob([data], { type })), download: name });
  document.body.append(a); a.click(); a.remove();
}
// The text of an exported chart is measured with the browser's own fonts (the same browser draws the PNG): the picture is as wide as its widest line, so the
// metric's title and unit and every run's identity (source, type, clip, method, mode, policy, and the applied scenario that made its numbers) are never cut off.
// A line wider than PNG_TEXT.maxW wraps onto more lines at its " · " separators (else at spaces, else inside a long word); the bars keep their own width.
const PNG_TEXT = { pad: 10, maxW: 620, indent: 12, title: { size: 13, weight: 700, lead: 17 }, line: { size: 10, weight: 400, lead: 13 } };
let pngMeasure = null;
function textWidth(text, f) {
  if (pngMeasure === null) { const c = document.createElement("canvas"); pngMeasure = (c && typeof c.getContext === "function" && c.getContext("2d")) || false; }
  if (!pngMeasure) return text.length * f.size * 0.7;   // nothing to measure with: wider than any sans-serif text, so a line is never cut off
  pngMeasure.font = f.weight + " " + f.size + "px sans-serif";
  return pngMeasure.measureText(text).width;
}
// text as lines no wider than maxW (where it can be): its " · " parts while they fit, a part that is too wide by its words, a word that is too wide in pieces
function wrapText(text, f, maxW) {
  const lines = [], fits = (s) => textWidth(s, f) <= maxW;
  let line = "";
  const add = (piece, sep) => {
    if (!line) { line = piece; return; }
    if (fits(line + sep + piece)) { line += sep + piece; return; }
    lines.push(sep === " · " ? line + " ·" : line); line = piece;
  };
  const word = (w, sep) => {
    if (fits(w)) return add(w, sep);
    let rest = w;
    while (rest) { let n = rest.length; while (n > 1 && !fits(rest.slice(0, n))) n--; add(rest.slice(0, n), sep); sep = ""; rest = rest.slice(n); }
  };
  String(text).split(" · ").forEach((part, i) => { if (fits(part)) add(part, i ? " · " : ""); else part.split(" ").forEach((w, j) => word(w, j ? " " : i ? " · " : "")); });
  if (line) lines.push(line);
  return lines;
}
// One chart as an SVG picture {svg, W, H, S}: the title (with its unit) above, the bars, and below them one identity per run, so the picture says where its
// numbers come from. W and H are CSS pixels; the PNG is S times that.
function chartPicture(p, runs) {
  const T = PNG_TEXT, chartW = 24 + p.bars.length * 56, maxW = Math.max(T.maxW, chartW - 2 * T.pad);
  const title = wrapText(p.name + (p.unit ? " (" + p.unit + ")" : ""), T.title, maxW);
  const ids = runs.flatMap((x) => wrapText("Viewer " + x.viewer + ": " + [x.source, x.type, "clip " + x.clip, x.method, x.mode, x.policy || "no policy", ...(x.applied ? ["applied scenario " + x.applied] : [])].join(" · "), T.line, maxW - T.indent)
    .map((text, k) => ({ text, x: T.pad + (k ? T.indent : 0) })));
  // the bars keep their own width; the label of your pass/fail line ends at the bars' right end (panelSvg), so the bars move right when it is wider than them
  const lineW = p.line ? textWidth("your line " + fmt(p.line.value), T.line) : 0, chartX = Math.max(0, Math.ceil(lineW + T.pad - (chartW - 8)));
  const W = Math.ceil(Math.max(chartX + chartW, ...title.map((t) => 2 * T.pad + textWidth(t, T.title)), ...ids.map((t) => t.x + T.pad + textWidth(t.text, T.line)))) + 2;
  const top = T.pad + title.length * T.title.lead + 4, below = top + 122 + 6, H = below + ids.length * T.line.lead + T.pad, S = 2;
  const font = (f) => ({ "font-size": f.size, "font-weight": f.weight, "font-family": "sans-serif" });
  const svg = sv("svg", { xmlns: SVGNS, width: W * S, height: H * S, viewBox: "0 0 " + W + " " + H },
    sv("rect", { width: W, height: H, fill: "#ffffff" }),
    ...title.map((t, k) => sv("text", { class: "png-title", x: T.pad, y: T.pad + T.title.size + k * T.title.lead, fill: "#1d1d1b", ...font(T.title), text: t })),
    sv("svg", { x: chartX, y: top, width: chartW, height: 122, viewBox: "0 0 " + chartW + " 122", overflow: "visible" }, sv("style", { text: "line{stroke:#888;stroke-width:1} .thr{stroke:#1d1d1b;stroke-width:1.5;stroke-dasharray:4 3} text{font:10px sans-serif;fill:#1d1d1b} .na{fill:#666}" }), ...panelSvg(p).childNodes),
    ...ids.map((t, k) => sv("text", { class: "png-run", x: t.x, y: below + T.line.size + k * T.line.lead, fill: "#444", ...font(T.line), text: t.text })));
  return { svg, W, H, S, title, ids: ids.map((t) => t.text) };
}
function pngOf(p, runs) {   // the PNG of one chart (chartPicture)
  const { svg, W, H, S } = chartPicture(p, runs);
  return new Promise((ok, no) => {
    const img = new Image(), url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)], { type: "image/svg+xml" }));
    img.onload = () => { const c = document.createElement("canvas"); c.width = W * S; c.height = H * S; c.getContext("2d").drawImage(img, 0, 0); URL.revokeObjectURL(url); c.toBlob((b) => b.arrayBuffer().then((buf) => ok(new Uint8Array(buf))), "image/png"); };
    img.onerror = () => no(new Error("could not draw " + p.name)); img.src = url;
  });
}

// everything the export panel can produce for the chosen runs and ticks. The kinematic files (summary, flagged frames, charts) list the kinematic viewers only;
// the physics viewers go to their own file, so a physics run is never given the kinematic run's values.
function exportModel(m) {
  const sel = m.ex.filter((x) => !rs().off[x.i]), kin = sel.filter((x) => !x.phys), phys = sel.filter((x) => x.phys), runs = kin.map(runMeta), s = summary(vw(), m.on);
  const rows = kin.length ? s.groups.flatMap((g) => g.rows.map((row) => ({ group: g.title, metric: displayName(row), unit: unitText(row), line: s.lineText(row),
    thr: describeThresholds(row.key, kin[0] && runThresholds(kin[0].run), DATA.threshold_map),       // thresholds this metric depends on, their basis and origin (from the report)
    defThr: (() => { const d = m.ty && kin.map((x) => lineDetails(m.ty, x, row.key)).find(Boolean); return d ? (d.def && d.def.label ? d.def.label : "no default threshold for this metric") : ""; })(),
    cells: kin.map((x) => { const c = s.cell(x, row), dt = m.ty ? lineDetails(m.ty, x, row.key) : null, u = dt && dt.rule.value.unit ? " " + dt.rule.value.unit : "", y = dt && dt.yours, d = dt && dt.def && !dt.def.unavailable ? dt.def : null;
      // your line's detail and the tool's default for this run, as text (table CSV) and as separate values (long CSV)
      return { value: c.n, status: c.chip[1], thr: describeThresholds(row.key, runThresholds(x.run), DATA.threshold_map), yours: y ? closenessText(y, u) : "", def: dt ? defaultText(dt.def) : "",
        long: dt ? [y ? y.closest : "", y && y.n !== null ? y.under : "", y ? y.margin : "", d ? (d.success ? "yes" : "no") : "", d ? d.label : (dt.def ? "" : "no default threshold for this metric"),
          d && d.closest !== null ? d.closest : "", d ? d.under : "", d && d.margin !== null ? d.margin : ""] : null }; }) }))) : [];
  return { sel, kin, phys, runs, rows, s, physRuns: phys.map(runMeta), physRows: phys.flatMap(physicsRows) };
}
const csvOf = (em) => (rs().layout === "table" ? tableCsv : longCsv)(em.runs, em.rows);
const previewOf = (em) => (em.kin.length ? csvOf(em) : em.phys.length ? physicsCsv(em.physRuns, em.physRows) : "");
function flaggedOf(em, m) {
  const v = vw();
  return em.kin.flatMap((x) => { const f = flagsOf({ ...v, from: x.i + 1, replay: "hand_gap" }), c = x.run && x.run.t.curves && x.run.t.curves.candidates[x.run.t.columns[x.run.col]], fps = isRate(f.fps) ? f.fps : x.run && runWin(x.run).fps;   // each run's own frames, at its own frame rate
    return f.flags.map((fr) => ({ run: runMeta(x), metric: "Hand gap", frame: fr, time_s: (fr / fps).toFixed(3), value: c.values[fr], threshold_cm: f.lim && f.lim.cm, threshold_source: f.lim && f.lim.src })); });
}
async function exportFiles(m) {
  const em = exportModel(m), inc = rs().inc, ty = m.ety, files = [], notes = [];
  if (!em.sel.length) return { files, base: "interactionbench", notes };
  const filePart = (value) => String(value).replace(/[^A-Za-z0-9_.-]+/g, "_");
  const first = runMeta(em.sel[0]), base = "interactionbench_" + filePart(first.type) + "_" + filePart(first.clip);
  if (inc.summary && em.kin.length) files.push({ name: base + "_metrics_summary.csv", data: csvOf(em) });
  if (inc.flagged && em.kin.length) files.push({ name: base + "_flagged_frames.csv", data: flaggedCsv(em.runs, flaggedOf(em, m)) });
  if (inc.charts && em.kin.length && m.ty) for (const p of resultPanels(em.kin, m.ty, em.s.groups.flatMap((g) => g.rows))) files.push({ name: base + "_chart_" + p.key + ".png", data: await pngOf(p, em.runs) });
  if (inc.physics && em.phys.length && DEMO && DEMO.physics) files.push({ name: base + "_physics_results.csv", data: physicsCsv(em.physRuns, em.physRows) });
  if (inc.full) {   // the records as they are; a record gains the NEW key passing_targets only when you set targets (no existing key changes)
    // own: the table its verdicts come from (undefined: the column of the table the page shows; null: none is loaded, so no verdicts)
    const doc = linesDoc(ty), withTargets = (rec, own) => {
      const t = own === undefined ? tableOf(String(rec.clip_id)) : own, i = t ? t.columns.indexOf(rec.variant) : -1;
      return i < 0 || !doc.rules.length ? rec : { ...rec, passing_targets: RulesCore.verdicts(doc, ty.id === t.header.scenario ? t : { ...t, header: { ...t.header, scenario: ty.id } })[i] };
    };
    // a results page: each record also gains the NEW key exported_from, the identity of its own evaluation and the viewers that show it
    const groups = DATA.evaluations ? fullRecords(em.sel) : null, mine = (x) => (rec) => String(rec.clip_id) === x.tl.clip && rec.variant === x.tl.method;
    const records = groups ? groups.flatMap((x) => x.records.map((rec) => ({ ...withTargets(rec, x.table), exported_from: x.from })))
      : reportRecords().filter((rec) => em.sel.some((x) => mine(x)(rec))).map((rec) => withTargets(rec));
    files.push({ name: base + "_report.json", data: JSON.stringify(records, null, 1) });
    notes.push(...fullMissing(em.sel, groups ? (x) => groups.some((g) => g.records.length && g.from.viewers.some((v) => v.viewer === x.i + 1)) : (x) => records.some(mine(x))));
  }
  if (inc.files) {
    if (DATA.evaluations) {
      const groups = fullRecords(em.sel), available = groups.filter((g) => g.settings && g.settings.scenario_yaml);
      const homogeneous = available.length === groups.length && new Set(available.map((g) => JSON.stringify(g.settings))).size === 1;
      available.forEach((g, i) => {
        if (homogeneous && i > 0) return;
        const suffix = homogeneous ? "" : "_evaluation_" + (i + 1), name = base + suffix;
        files.push({ name: name + "_scenario.yaml", data: g.settings.scenario_yaml });
        if (g.settings.robot_yaml) files.push({ name: name + "_robot.yaml", data: g.settings.robot_yaml });
        if (g.settings.thresholds_yaml) files.push({ name: name + "_thresholds.yaml", data: g.settings.thresholds_yaml });
        files.push({ name: name + "_settings.json", data: JSON.stringify({ ...g.settings, exported_from: homogeneous ? available.map((x) => x.from) : [g.from] }, null, 1) });
      });
      groups.filter((g) => !g.settings || !g.settings.scenario_yaml).forEach((g) => notes.push("Evaluation " + g.from.evaluation + ": no kept scoring definition; no substitute scenario was exported."));
    } else {
      const A = st.applied && st.applied.clip === first.clip && st.applied.scenarioYaml ? st.applied : null;
      files.push({ name: base + "_scenario.yaml", data: A ? A.scenarioYaml : ty.scenario });
    }
    files.push({ name: base + "_rules.yaml", data: RulesCore.dump(linesDoc(ty)) });
  }
  return { files, base, notes };
}
async function downloadExport(m) {
  const r = rs();
  try {
    const { files, base, notes } = await exportFiles(m);
    if (!files.length) { r.msg = "Tick at least one item to include."; return render(); }
    if (files.length === 1) saveBlob(files[0].name, files[0].data, "text/plain"); else saveBlob(base + "_export.zip", zipStore(files), "application/zip");
    r.msg = (files.length === 1 ? "Downloaded " + files[0].name + "." : "Downloaded " + files.length + " files as one zip.") + (notes.length ? " " + notes.join(" ") : "");
  } catch (e) { r.msg = "Export failed: " + e.message; }
  render();
}
function exportPanel(m) {
  const r = rs(), em = exportModel(m), lines = previewOf(em).split("\n").slice(0, em.sel.length + 5).join("\n");
  const items = [...EXPORT_ITEMS, ...(DEMO && DEMO.physics ? [PHYSICS_ITEM] : [])];
  const offWhy = (k) => (KINEMATIC_ITEMS.includes(k) && !em.kin.length ? "Needs a kinematic viewer: the physics viewers' numbers are in Physics results (CSV)."
    : k === "physics" && !em.phys.length ? "No physics viewer is chosen." : null);
  const box = (label, on, set, sub, off) => h("div", { class: "xo" },
    h("label", { class: "export-option" }, h("input", { type: "checkbox", "aria-label": label, checked: on, disabled: !!off, onchange: (e) => { set(e.target.checked); render(); } }), h("b", { text: label })),
    off ? h("span", { class: "small muted", text: sub }) : window.ResearchHelp.note(label, sub));
  return h("div", { class: "wcard xpanel", role: "dialog", "aria-label": "Export" },
    h("div", { class: "step" }, h("h2", { text: "Export" }), h("button", { onclick: () => { r.open = false; render(); } }, "Close")),
    helpNote("Export contents", h("p", { class: "small muted", text: "Choose what to download for the runs on this page. Every file records each run's source, type, clip, method, mode and policy." })),
    h("p", { class: "glabel", text: "What to include" }), items.map(([k, label, sub]) => box(label, r.inc[k] && !offWhy(k), (v) => { r.inc[k] = v; }, offWhy(k) || sub, !!offWhy(k))),
    h("p", { class: "glabel", text: "Which runs" }), m.ex.map((x) => box("Viewer " + (x.i + 1), !r.off[x.i], (v) => { r.off[x.i] = !v; }, tileSummary(x.tl) + (x.phys ? " · run " + x.phys.source.run_id : ""))),
    box("Human mocap values, where available", false, () => {}, "None: the reports hold no per-metric human values.", true),
    h("p", { class: "glabel", text: "CSV layout" }), h("div", { class: "btns" }, [["table", "Like the table (default)"], ["long", "One row per metric per run"]].map(([k, txt]) => h("button", { "aria-pressed": String(r.layout === k), onclick: () => { r.layout = k; render(); } }, txt))),
    h("details", { class: "export-preview" }, h("summary", { text: "Preview CSV" }), h("pre", { class: "code wrap", "aria-label": "CSV preview", text: lines })),
    h("div", { class: "btns" }, h("button", { disabled: !em.sel.length, onclick: () => downloadExport(m) }, "Download"), h("button", { onclick: () => { r.open = false; render(); } }, "Cancel")),
    r.msg ? h("p", { class: "small", role: "status", text: r.msg }) : null);
}

// ---- the tab ----------------------------------------------------------------------------------------------------------------------
function viewerCard(tl, i) {
  const robot = tl.kind === "robot", name = robot ? "Viewer " + (i + 1) : "Human Mocap Reference";
  return h("div", { class: "wcard" }, h("div", { class: "thead" }, h("span", { class: "dotc", style: "background:" + CONFIG.viewer.colors[i] }), h("b", { text: name }),
    robot ? h("span", { class: "chip st-todo", text: tileRun(tl) || candName(tl.method) + " · " + (tl.mode === "physics" ? "physics" : "kinematic") }) : null),
    h("p", { class: "small", text: [tl.src, (typeById(tl.type) || { name: tl.type }).name, "clip " + tl.clip].join(" · ") }),
    h("p", { class: "small muted", text: robot ? (DEMO && DEMO.choices ? "Physics: " + modeName(tl.mode) : "Policy: " + policyName(tl.policy)) : "Not scored: the reference has no bars." }));
}
// Your passing targets, one row per target and one cell per robot viewer: the state as colour AND text, the value, the target, the hard limit if set, and for a per-frame metric the worst frame
// with a button that opens the Viewer at that frame. A summary line above counts the states per viewer.
// ---- the tool's default verdict beside the reader's own line ----------------------------------------------------------------------------------------------
// A reader's pass/fail line is shown with what the tool's own threshold says for the same run, as PLAIN TEXT labelled "at default threshold X (basis)" and with the closest value,
// the frames under and the margin for both. The tool has a default only for the hand-gap lines (its built-in success rule); any other metric says so. The default is for comparison:
// it is never used to colour, order or count runs.
const sgn = (v, f) => (v >= 0 ? "+" : "-") + f(Math.abs(v));
const f2 = (v) => (Math.abs(v) >= 1 ? v.toFixed(2) : fmt(v));
function closenessText(c, unit) {   // {closest, under, n, margin} -> "closest 31.00 cm, 0 of 74 window frames meet it, margin -1.00 cm"
  if (!c) return "not available";
  if (c.n === null) return "value " + f2(c.closest) + unit + " (one value for the whole clip: no frames), margin " + sgn(c.margin, f2) + unit;
  return "closest " + f2(c.closest) + unit + ", " + c.under + " of " + c.n + " window frames meet it, margin " + sgn(c.margin, f2) + unit;
}
// the reader's line: the closest window frame, how many window frames meet it and the margin of the closest frame to the target, from the exported per-frame curve when the line's metric has one;
// otherwise the one value of the clip and its margin. margin > 0: inside the target by that much.
function readerCloseness(t, rule, col, cell) {
  // the same complete, valid window the verdict reads (RulesCore.windowSeries); a missing or incomplete curve falls back to the whole-clip number, never to a clipped window
  const lim = rule.value.value, atMost = rule.must_be === "at_most", ser = RulesCore.windowSeries(t, col, rule.metric);
  if (ser) {
    const vals = RulesCore.windowFrames(ser).map((i) => ser.values[i]);
    if (vals.length) { const closest = vals.reduce((a, v) => (atMost ? Math.min(a, v) : Math.max(a, v))); return { closest, under: vals.filter((v) => (atMost ? v <= lim : v >= lim)).length, n: vals.length, margin: atMost ? lim - closest : closest - lim }; }
  }
  return typeof cell.value === "number" ? { closest: cell.value, under: null, n: null, margin: atMost ? lim - cell.value : cell.value - lim } : null;
}
// the tool's default verdict for the run's column, from the report's stored success block and its recorded threshold; null when the tool has none for this metric
function defaultVerdict(t, col, metric) {
  const kind = (DATA.default_verdict_map || {})[metric];
  if (!kind) return null;
  const own = t.success_details && t.success_details[col];
  const rec = !own && DATA.reports.find((x) => String(x.clip_id) === String(t.clip_id) && x.variant === col && x.keypoint_profile === "anatomical"), s = rec && rec.result.in_window && rec.result.in_window.success;
  const v = own ? own.values : s && (s.distance_std || s.distance_duration || s.distance_share || s.box_surface), e = own ? own.threshold : tableThr(t, "success.dist_m");
  if (!v || !v.threshold_label) return { kind, unavailable: "this report holds no default verdict for it" };
  const basis = e ? e.basis : "basis not recorded";
  return { kind, success: v.success, label: v.threshold_label + " (" + basis + ")", closest: v.closest_gap_m === null ? null : v.closest_gap_m * 100, under: v.n_frames_under_threshold, n: v.n_window_frames,
    margin: v.margin_m === null ? null : v.margin_m * 100 };
}
const defaultText = (d) => (!d ? "no default threshold for this metric" : d.unavailable ? "default verdict: " + d.unavailable
  : "default: " + (d.success ? "yes" : "no") + " " + d.label + "; " + (d.closest === null ? "no finite gap in the window" : "closest " + d.closest.toFixed(2) + " cm, " + d.under + " of " + d.n + " window frames under, margin " + sgn(d.margin, (v) => v.toFixed(2)) + " cm")
    + (d.kind === "other" ? " [the default hug rule measures the wrist to the partner's torso, not this line's quantity]" : ""));
// everything for one line and one run: the reader's own detail and the tool's default (used by the card below and by the exports)
function lineDetails(ty, x, key) {
  const doc = linesDoc(ty), k = doc.rules.findIndex((r) => r.metric === key);
  if (k < 0) return null;
  const t = ty.id === x.run.t.header.scenario ? x.run.t : { ...x.run.t, header: { ...x.run.t.header, scenario: ty.id } }, col = x.run.t.columns[x.run.col];
  const rule = doc.rules[k], cell = RulesCore.evaluate(doc, t).rows[k].cells[x.run.col];
  return { rule, cell, yours: cell.status === "not evaluated" ? null : readerCloseness(x.run.t, rule, col, cell), def: defaultVerdict(x.run.t, col, key) };
}
// Every threshold the shown report used, with its value, basis (guess / reported / observed / calibrated), source and origin (shipped default or your value). From the report's
// meta.thresholds; a physics run adds the fall rules from its own block. An older report that recorded none says so.
function thresholdsCard(t, physBlk, identity) {
  const rows = [], add = (key, e) => rows.push(h("tr", {}, h("td", { text: e.name || key, title: key }), h("td", { class: "mono", text: thrValue(e) }), h("td", {}, basisChips(e)), h("td", {}, window.ResearchHelp.note(e.name || key, e.basis_source + " · " + originText(e.origin)))));
  Object.entries((t && t.thresholds) || {}).forEach(([k, e]) => add(k, e));
  Object.entries((physBlk && physBlk.thresholds) || {}).forEach(([k, e]) => add(k, e));
  return h("details", { class: "card threshold-details" }, h("summary", { text: "Thresholds used" + (identity ? " · " + identity : "") }),
    helpNote("Threshold provenance", h("p", { class: "small muted", text: "What each number rests on: guess = picked by us, reported = taken from a source named here (not re-checked), observed = measured on data in hand, calibrated = tuned on clips marked good or bad. Default = read from a shipped file; your value = set by you." })),
    rows.length ? h("div", { class: "table-scroll", tabindex: "0", "aria-label": "Thresholds, scroll for more columns" }, h("table", { class: "rtab" }, h("thead", {}, h("tr", {}, ["Threshold", "Value", "Basis and origin", "Source"].map((x) => h("th", { text: x })))), h("tbody", {}, rows)))
      : h("p", { class: "small" }, basisChips(null), " This report records no basis for its thresholds."));
}
function targetsCard(ty, robots) {
  const doc = linesDoc(ty), live = robots.filter((x) => x.run);
  if (!doc.rules.length || !live.length) return null;
  const rows0 = RulesCore.metricRows(live[0].run.t);
  const results = live.map((x) => ({ x, res: RulesCore.evaluate(doc, ty.id === x.run.t.header.scenario ? x.run.t : { ...x.run.t, header: { ...x.run.t.header, scenario: ty.id } }) }));
  const count = ({ x, res }, s) => res.rows.filter((r) => r.cells[x.run.col].status === s).length;
  const line = results.map((q) => candName(q.x.tl.method) + " (Viewer " + (q.x.i + 1) + "): " + count(q, "fails") + " fail, " + count(q, "not met") + " do not meet target, " + count(q, "met") + " meet target").join("  ·  ");
  const style = "grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) minmax(0,1fr)" + " minmax(0,1.5fr)".repeat(live.length);
  // the worst frame is the run's own (its time named when the viewers mix frame rates): the Viewer opens at its time on the shared timeline
  const g = geometry(vw()), open = (f, x) => () => { vw().frame = atTimeline(g, f, runWin(x.run).fps); location.hash = "#viewer"; };
  return h("div", { class: "wcard" }, h("h2", { text: "Your passing targets" }),
    h("p", { role: "status", class: "mono", text: line }),
    helpNote("Reading verdicts", h("p", { class: "small muted", text: "Under each verdict: yours (closest value, window frames that meet your target, margin) and the tool's default threshold for the same run, labelled with its basis. The default is shown for comparison only: it never colours, orders or counts the runs." })),
    h("div", { class: "grid small muted", style }, h("span", { text: "Metric" }), h("span", { text: "Target" }), h("span", { text: "Hard limit" }), ...live.map((x) => h("span", { text: candName(x.tl.method) + " (Viewer " + (x.i + 1) + ")" }))),
    doc.rules.map((rule, k) => { const m = rows0[rule.metric];
      return h("div", { class: "grid row", style }, h("span", { text: m ? displayName(m) : rule.metric }),
        h("span", { text: RulesCore.WORDS[rule.must_be] + " " + fmt(rule.value.value) + (rule.value.unit ? " " + rule.value.unit : "") }),
        h("span", { text: rule.hard_limit ? "fails past " + fmt(rule.hard_limit.value) + " " + rule.hard_limit.unit : "none" }),
        ...results.map(({ x, res }) => { const c = res.rows[k].cells[x.run.col], u = rule.value.unit ? " " + rule.value.unit : "", dt = lineDetails(ty, x, rule.metric);
          return h("span", {}, statusChip(c), " ", c.status === "not evaluated" ? null : h("span", { class: "mono", text: fmt(c.value) + u }),
            dt && dt.yours ? h("div", { class: "small muted", "data-kind": "yours" }, "yours: " + closenessText(dt.yours, u)) : null,
            h("div", { class: "small muted", "data-kind": "default" }, defaultText(dt && dt.def)),
            c.worst_frame !== undefined ? h("div", { class: "small" }, "worst " + fmt(c.worst_value) + u + " at " + frameText(g, c.worst_frame, runWin(x.run).fps) + " ", h("button", { class: "small", onclick: open(c.worst_frame, x), "aria-label": "Open the Viewer at frame " + c.worst_frame + " (" + candName(x.tl.method) + ", " + (m ? displayName(m) : rule.metric) + ")" }, "Open at frame " + c.worst_frame)) : null); })); }));
}
function renderResults() {
  const r = rs(), robots = robotRuns(), first = robots.find((x) => x.run), ty = first && typeById(first.tl.type);
  const ex = exportRuns(), firstPhys = ex.find((x) => x.phys), ety = ty || (firstPhys && typeById(firstPhys.tl.type)) || null;   // export works with physics viewers only
  const all = ty ? CONFIG.bank.metrics.filter((m) => inScope(ty.doc, m)) : [], on = r.on || (ty ? tickedFor(ty) : []);
  const set = (scope, v) => { r.on = v ? [...on, scope] : on.filter((x) => x !== scope); render(); };
  const rows = ty ? CONFIG.bank.metrics.filter((m) => on.includes(m.scope) && inScope(ty.doc, m)).flatMap((m) => rowsFor(m, first.run.t)) : [];
  const m = { robots, ty, on, ex, ety };
  const group = ([gid, title]) => {
    const items = all.filter((x) => x.group === gid), ps = resultPanels(robots, ty, rows.filter((row) => items.some((x) => rowsFor(x, first.run.t).includes(row))));
    if (gid === "physical" && DEMO && DEMO.physics) return physicsResults();
    if (gid === "physical") return [h("h2", { text: title }), h("p", { class: "small muted", text: "Placeholder: no physics results exist yet, and the repo ties none to a run, so there is nothing to chart here." })];
    return ps.length ? [h("h2", { text: title }), h("div", { class: "cgrid" }, ps.map(panelNode))] : [];
  };
  return h("div", { style: "position:relative" }, h("div", { class: "thead" }, h("div", { style: "flex:1" }, h("h1", { text: "Results" }),
    helpNote("Results", h("p", { class: "small muted", text: "Results show the metrics you tick as charts, grouped as in the metrics summary. The first group answers \"how accurate is the robot to the human mocap?\" The dashed line, when there is one, is your own pass/fail line." }))),
    clipSwitch(), h("button", { "aria-expanded": String(r.open), onclick: () => { r.open = !r.open; r.msg = ""; render(); } }, "Export")),
    r.open ? (ety ? exportPanel(m) : h("p", { class: "small", role: "status", text: "Nothing to export: no viewer shows a run with results." })) : null,
    h("h2", { text: "What each viewer is showing" }), h("div", { class: "vgrid" }, shownTiles(vw()).map((tl, i) => (tl.kind ? viewerCard(tl, i) : null)).filter(Boolean)),
    ty ? targetsCard(ty, robots) : null,
    ...robots.filter((x) => x.run).map((x) => thresholdsCard({ ...x.run.t, thresholds: runThresholds(x.run) }, null, "Viewer " + (x.i + 1))),
    ...ex.filter((x) => x.phys).map((x) => thresholdsCard(null, x.phys, "Viewer " + (x.i + 1))),
    ty ? h("div", { class: "rlayout" }, h("div", { class: "wcard" }, h("h3", { text: "Metrics" }), h("p", { class: "small muted", text: on.filter((s) => all.some((x) => x.scope === s)).length + " of " + all.length + " ticked" }),
      CONFIG.bank.groups.filter(([gid]) => gid !== "physical").flatMap(([gid, title]) => [h("p", { class: "glabel", text: title }), ...all.filter((x) => x.group === gid).map((x) => h("label", { class: "xo" },
        h("input", { type: "checkbox", "aria-label": keyName(x.key), checked: on.includes(x.scope), onchange: (e) => set(x.scope, e.target.checked) }), " " + keyName(x.key)))])), h("div", { class: "wcard" }, CONFIG.bank.groups.flatMap(group)))
      : h("div", {}, h("p", { class: "small", text: "No kinematic robot viewer with results yet. Set one up on the Viewer page." }), ...(DEMO && DEMO.physics ? physicsResults() : [])),
    h("div", { class: "nav" }, h("button", { onclick: () => { location.hash = "#viewer"; } }, "Back"), h("span")));
}
