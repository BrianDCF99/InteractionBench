// Demo build only (DEMO is set by demo.js): the replay panes, ready choices for typed values, and the ready pass/fail list. Menus come from configs/demo.yaml.
// Nothing here computes a result: the panes show frames rendered from the stored run files, the lines go through the same RulesCore as v1.

// ---- replay panes: one JPEG per frame, own frame count and rate per run; frames past a run's end hold its last frame -------------------
// Runs of one clip may be evaluated at different frame rates: every pane shows ITS OWN recorded frame nearest the shared timeline's time (paneAt), so at
// 0.5 s a 30 fps run shows its frame 15 and a 15 fps run its frame 7 or 8, never frame 15 (its 1.0 s). With one rate the pane's frame is the timeline's.
const frameInfo = (tl) => { const run = tl.kind === "human" ? "human" : tl.mode === "kinematic" ? tl.method : null, c = run && (DEMO.frames[tl.clip] || {})[run]; return c ? { run, ...c } : null; };
// f: a frame of the pane itself (paneAt converts a timeline frame)
const frameUrl = (tl, f) => { const c = frameInfo(tl); return c ? "frames/" + tl.clip + "/" + c.run + "/" + String(paneFrame(f, c.n_frames)).padStart(4, "0") + ".jpg" + (c.v ? "?v=" + encodeURIComponent(c.v) : "") : null; };   // v: the version of a results-server frame set (its evaluation), so a cached frame is never a stale one
// a pane's own frame: from 0 to its last frame (a shorter run holds its last frame), never a negative or fractional file name
const paneFrame = (f, n) => Math.max(0, Math.min(Number.isFinite(f) ? Math.round(f) : 0, n - 1));
// the timeline's frame f as the pane x's own frame {k, raw, ended} (00_core.js ownFrame), at the pane's own rate x.c.fps
const paneAt = (x, f) => { const g = ui.v && ui.v.g; return ownFrame(f, g && g.fps, x.c.fps, x.c.n_frames); };
// a series (gapSeries: its own rate s.fps) read at the time of the pane's frame k (the same evaluation: the same frame; 00_core.js sameRate); null past the
// series' last sample in time (00_core.js ownSampleAt), so a series at another rate never lends its last value to a later frame of the pane
const seriesAt = (x, k) => (x.s && isRate(x.s.fps) && isRate(x.c.fps) && !sameRate(x.s.fps, x.c.fps) ? ownSampleAt(k, x.c.fps, x.s.fps, x.s.vals.length) : k);
// the pane's own time and frame when the timeline mixes rates (empty otherwise: the caption reads as it always did)
const paneTime = (x, k) => { const g = ui.v && ui.v.g; return g && g.mixed && isRate(x.c.fps) ? " (" + (k / x.c.fps).toFixed(2) + " s)" : ""; };
// The timing of what a viewer pane shows, {fps, n}: its 3D replay's own rate and frame count (DEMO.viewer3d.timing, a results page) or its rendered frames;
// null when the page has neither, and the viewer follows its run's report (32_viewer_page.js tileTiming)
const paneTiming = (tl) => {
  const V = DEMO.viewer3d, name = V && V.timing ? v3Name(tl) : null, own = name && V.timing[name];
  if (own && isRate(own.fps) && Number.isInteger(own.n_frames) && own.n_frames > 0) return { fps: own.fps, n: own.n_frames };
  const c = frameInfo(tl);
  return c && isRate(c.fps) && Number.isInteger(c.n_frames) && c.n_frames > 0 ? { fps: c.fps, n: c.n_frames } : null;
};
const frameCache = new Map();   // url -> Image, so stepping and playing never wait for the file
const GAP_COLORS = { normal: "#1D9E75", flagged: "#EF9F27", worst: "#E24B4A", fail: "#B3261E" };   // the hand-gap line: green, orange on a flagged frame, red on the worst frame
function framesPane(tl, i, color) {
  const c = frameInfo(tl);
  if (!c) return null;   // no run: the v1 box says "no data for this run"
  const img = h("img", { class: "vimg", alt: "Viewer " + (i + 1) + ": " + (tl.kind === "human" ? "human mocap" : candName(tl.method)) + " replay", style: "width:100%;height:auto;display:block;background:#fff" });
  const cap = h("p", { class: "small muted" }), paneNote = paneCaption(cap);
  // the hand-gap line: wrist positions projected into this clip's fixed camera when the frames were rendered (tools/render_demo_frames.py, overlay.json)
  const ov = (DEMO.overlay[tl.clip] || {})[c.run], s = gapSeries(tl);
  let svg = null, line = null, ends = null, label = null, stats = null, lim = null;
  if (ov && s) {
    lim = gapLimit(s.cv, typeById(tl.type)); stats = gapStats(s, lim.cm);
    line = sv("line", { "stroke-width": 3, "stroke-linecap": "round" }); ends = [sv("circle", { r: 5, stroke: "#fff", "stroke-width": 1.5 }), sv("circle", { r: 5, stroke: "#fff", "stroke-width": 1.5 })];
    label = sv("text", { "font-size": 15, "font-weight": 700, "text-anchor": "middle", fill: "#fff", stroke: "#1d1d1b", "stroke-width": 3.5, "paint-order": "stroke", "font-family": "sans-serif" });
    svg = sv("svg", { viewBox: "0 0 " + ov.size[0] + " " + ov.size[1], "aria-label": "Hand gap drawn on the replay", style: "position:absolute;inset:0;width:100%;height:100%;pointer-events:none" }, line, ...ends, label);
  }
  (ui.imgs = ui.imgs || []).push({ tl, img, cap, brief: paneNote.brief, c, ov, s, stats, lim, svg, line, ends, label });
  for (let k = 0; k < c.n_frames; k++) { const u = frameUrl(tl, k); if (!frameCache.has(u)) { const im = new Image(); im.src = u; frameCache.set(u, im); } }
  return h("div", {}, h("div", { style: "position:relative;border:3px solid " + color + ";border-radius:6px;overflow:hidden;line-height:0" }, img, svg), paneNote.node);
}
// ended: the shared time is past the time of the pane's last recorded frame (paneAt, 00_core.js ownFrame: also when its nearest frame rounds to that last
// frame). The pane holds its last picture, but no line, value, flag or worst mark is drawn on
// it: the run has no measurement at that time, and its last one is never shown as the current one.
function demoGap(x, fp, ended) {   // draw the gap of this pane's run at the pane's own frame fp (its wrists), from the series' frame at that time (sf)
  if (!x.svg) return;
  const sf = seriesAt(x, fp), w = x.ov.wrists[fp], v = sampleAt(x.s.vals, sf), k = x.s.pair && x.s.pair[sf], on = !ended && vw().showGap && w && v !== null && k !== undefined && k !== null;   // no finite gap at this frame: no line, never a neighbour's
  x.svg.style.display = on ? "" : "none";
  if (!on) return;
  const hard = x.lim && x.lim.hard != null && v > x.lim.hard && sf >= x.s.from && sf < x.s.to;   // past the hard limit: the clip fails on this frame
  const a = w[Math.floor(k / 2)], b = w[2 + (k % 2)], kind = hard ? "fail" : sf === x.stats.worst ? "worst" : x.stats.flags.includes(sf) ? "flagged" : "normal", col = GAP_COLORS[kind];
  x.line.setAttribute("stroke-width", kind === "fail" ? 6 : 3);
  x.line.setAttribute("x1", a[0]); x.line.setAttribute("y1", a[1]); x.line.setAttribute("x2", b[0]); x.line.setAttribute("y2", b[1]); x.line.setAttribute("stroke", col);
  x.ends.forEach((e, j) => { e.setAttribute("cx", (j ? b : a)[0]); e.setAttribute("cy", (j ? b : a)[1]); e.setAttribute("fill", col); });
  x.label.textContent = fmt(v) + " cm" + (kind === "fail" ? " (past the limit)" : kind === "worst" ? " (worst)" : "");
  x.label.setAttribute("x", (a[0] + b[0]) / 2); x.label.setAttribute("y", Math.min(a[1], b[1]) - 9);
}
// ---- the embedded InteractionBench viewer (third_party/ib_viewer), DEMO.viewer3d = {method, replays: {clip: {mode: replay name}}, runs: {clip: {n_frames, fps}}, caption} ----
// A pane is an iframe of the viewer build with ?replay=<name>; the page's frame counter stays in charge: demoFrames(f) sends every frame to it (window.ibViewer.seek)
// and the viewer's own controls are hidden. The hand-gap line is drawn by the viewer itself (a neutral 3D line between the two wrists with its length in cm; the page
// tells it which pair, which point and the reader's target through window.ibViewer.setMeasure), and the gap of the current frame is also written under the pane, from the
// same series the charts use: the two are the same number. A physics pane (Brian's simulator run) says AFTER A FALL from the first fall on. If the viewer does not report ready within V3_WAIT_MS
// (build missing, served from file://, no WebGL) the pane falls back to the rendered frames when there are some, else to a note.
const V3_WAIT_MS = (window.EM_DEMO && window.EM_DEMO.v3_wait_ms) || 15000;   // the results page allows longer: its 3D panes are the main view
const v3Name = (tl) => {   // the replay of this viewer: V.replays[clip][method][mode] (Brian's build), or V.replays[clip][mode] with V.method (the single-run build)
  const V = DEMO.viewer3d, r = V && tl.kind === "robot" && V.replays[tl.clip];
  const m = r && (r[tl.method] || (!V.method || tl.method === V.method ? r : null));
  return (m && m[tl.mode]) || null;
};
// V.timing: a replay's own frame count and rate (a results page: each evaluation keeps its own rate); V.frames: a replay's own frame count (a run that ended
// early has fewer); V.runs: one count and rate per clip (a build whose runs of a clip share a rate)
const v3Info = (tl) => {
  const V = DEMO.viewer3d, name = v3Name(tl), r = V.runs && V.runs[tl.clip], f = frameInfo(tl), own = V.frames && V.frames[name], timed = V.timing && V.timing[name], kind = tl.mode === "kinematic" ? "kinematic reference" : "physics run";
  if (timed && isRate(timed.fps) && Number.isInteger(timed.n_frames)) return { kind, n_frames: timed.n_frames, fps: timed.fps };
  return r ? { kind, ...r, ...(own ? { n_frames: own } : {}) } : f;
};
// where this run's human motion comes from (DEMO.viewer3d.human[clip][method], from its import receipt: tools/build_ib_page.py); else the page-wide text
const humanOf = (tl, fallback) => { const H = DEMO.viewer3d && DEMO.viewer3d.human, r = H && H[tl.clip] && H[tl.clip][tl.method]; return r || fallback || ""; };
function demoPane(tl, i, color) {
  const name = v3Name(tl), c = name && v3Info(tl);
  if (!name || !c) return framesPane(tl, i, color);
  const V = DEMO.viewer3d, s = gapSeries(tl), lim = s ? gapLimit(s.cv, typeById(tl.type)) : null, stats = s && lim ? gapStats(s, lim.cm) : null;
  const phys = tl.mode !== "kinematic" ? physBlock(tl) : null, fallFrame = phys ? phys.fall.first_fall_frame : null, runLabel = tileRun(tl);
  const caption = humanOf(tl, V.caption), label = humanOf(tl, V.label);
  const src = "viewer3d/index.html" + (name === "replay" ? "" : "?replay=" + encodeURIComponent(name) + (caption ? "&caption=" + encodeURIComponent(methodLabel(tl.method) + ", " + (phys ? String(phys.source.controller).toUpperCase() : "kinematic")) : ""));
  const frame = h("iframe", { title: "Viewer " + (i + 1) + ": " + (runLabel || candName(tl.method) + " " + c.kind) + " (InteractionBench viewer)", src, style: "width:100%;aspect-ratio:16/9;border:0;display:block;background:#1a2036" });
  const cap = h("p", { class: "small muted", text: "Loading the 3D viewer…" }), paneNote = paneCaption(cap), gap = h("p", { class: "mono", "aria-live": "off" });
  const box = h("div", { style: "border:3px solid " + color + ";border-radius:6px;overflow:hidden;line-height:0" }, frame);
  const wrap = h("div", {}, box, paneNote.node, gap, referenceNote(label));
  // the distance line of the viewer: drawn at the point the report measured at, between the same wrists the chart uses
  const run = phys ? null : runOf(tl), short = phys ? phys.interaction.hand_gap_cm.measurement_point : run && (((run.t.hand_gap_points || {})[run.t.columns[run.col]] || run.t.hand_gap_point || {}).short);
  const meas = { short: short || "point not recorded", point: measurePointOf(short), scenario: tl.type, vals: s ? s.vals : [], fallFrame };
  const x = { tl, c, s, lim, stats, frame, cap, brief: paneNote.brief, gap, fallFrame, phys, meas, ready: false, reported: null, sent: null, measureSent: null, canLine: null };
  x.timer = setTimeout(() => {
    if (x.ready) return;
    const fb = frameInfo(tl) ? framesPane(tl, i, color) : h("p", { class: "small", role: "status", text: "The 3D viewer did not start. It needs the page served by `evalkit serve` (not file://) and WebGL." });
    wrap.replaceWith(fb); ui.v3 = (ui.v3 || []).filter((y) => y !== x);
  }, V3_WAIT_MS);
  (ui.v3 = ui.v3 || []).push(x);
  return wrap;
}
window.addEventListener("message", (e) => {
  const d = e.data;
  if (!d || (d.type !== "ib-ready" && d.type !== "ib-frame")) return;
  const x = (ui.v3 || []).find((y) => y.frame.contentWindow === e.source);
  if (!x) return;
  if (d.type === "ib-ready") {
    x.ready = true; clearTimeout(x.timer); x.sent = null; x.measureSent = null;
    try { const info = JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()); x.canLine = !!info.available && (x.meas.point !== "palm" || !!info.palm); } catch (err) { x.canLine = false; }   // an older build has no line
    demoFrames(Math.round(vw().frame)); return;
  }
  x.reported = d.frame;
  v3Caption(x, Math.round(vw().frame));
});
// tell the viewer what to draw: shown or hidden, which pair, which point, the reader's target (a neutral tick), the fall frame (the label says "after the fall"), how the chart rounds
function v3Measure(x) {
  if (!x.ready || !x.canLine) return;
  const cfg = JSON.stringify(measureConfig({ ...x.meas, show: vw().showGap && !paneAt(x, x.timelineFrame).ended, thresholdCm: x.s ? readerThresholdCm(gapLimit(x.s.cv, typeById(x.tl.type))) : null }));
  if (cfg === x.measureSent) return;
  x.measureSent = cfg;
  try { x.frame.contentWindow.ibViewer.setMeasure(cfg); } catch (err) { x.canLine = false; }
}
const pairWords = (type) => (type === "hug" ? "the closest of the four wrist pairs" : "right wrist to right wrist");
// f: the shared timeline's frame; the caption names the pane's own frame at that time ("run ended" once the time is past the run's last recorded frame's time)
function paneCaption(cap) {
  const brief = h("span", { class: "small muted", text: "Loading replay…" });
  return { brief, node: h("div", { class: "pane-caption" }, brief, window.ResearchHelp.note("replay details", cap)) };
}
function briefCaption(x, at) {
  if (!x.brief) return;
  x.brief.textContent = (at.ended ? "Run ended at frame " + (x.c.n_frames - 1) : "Frame " + at.k + paneTime(x, at.k)) + " · " + x.c.n_frames + " frames";
}
function v3Caption(x, f) {
  const n = x.c.n_frames, at = paneAt(x, f), p = x.phys;
  briefCaption(x, at);
  x.cap.textContent = (tileRun(x.tl) ? tileRun(x.tl) + " · " : "") + x.c.kind + " · " + n + " frames at " + (isRate(x.c.fps) ? x.c.fps.toFixed(2) : "?") + " fps · " + (at.ended ? "run ended at frame " + (n - 1) : "frame " + at.k + paneTime(x, at.k))
    + (x.ready ? " · the viewer shows frame " + x.reported : "") + (x.meas.point === null ? " · no distance line: the report measured at the " + x.meas.short : x.canLine === false ? " · this viewer build has no distance line" : x.canLine && vw().showGap ? " · distance line: " + pairWords(x.tl.type) + " at the " + x.meas.short : "")
    + (x.fallFrame !== null && x.fallFrame !== undefined ? " · first fall " + fmt(p.fall.first_fall_time_s) + " s = frame " + x.fallFrame : "");
}
// The hand-gap value of this frame, with the same flagged / worst / past-the-limit wording as the line on the JPEG panes; a physics pane adds AFTER A FALL.
// Past the time of the run's last recorded frame (paneAt: ended) the pane holds its last picture and says the run ended: no value, flag or fall mark of its last frame
// is read as the current one (the shared readout says "no data" there too).
function v3Gap(x, f) {
  const at = paneAt(x, f), k = at.k, sk = seriesAt(x, k), v = x.s && !at.ended ? sampleAt(x.s.vals, sk) : null;   // k: the pane's own frame; sk: the series' frame at its time
  if (at.ended) { const last = x.c.n_frames - 1; x.gap.textContent = x.s && x.lim ? "Hand gap now: no data, the run ended at frame " + last + paneTime(x, last) : ""; return; }
  if (v === null || !x.lim) { x.gap.textContent = x.s && x.lim ? "Hand gap now: no data at frame " + k : ""; return; }
  const hard = x.lim.hard != null && v > x.lim.hard && sk >= x.s.from && sk < x.s.to;
  x.gap.textContent = "Hand gap now: " + fmt(v) + " cm" + (hard ? " (past the hard limit)" : sk === x.stats.worst ? " (worst frame)" : x.stats.flags.includes(sk) ? " (flagged)" : "")
    + (x.fallFrame !== null && x.fallFrame !== undefined && k >= x.fallFrame ? " · AFTER A FALL" : "");
}
// The physics numbers of one of Brian's runs (DEMO.physics[clip][method][controller], from the report's physics_ib block): fall times, tracking error, contact force.
// Values measured after the first fall are marked. One card per shown physics viewer (the same run once).
const physTiles = (r) => { const seen = new Set(); return r.tiles.slice(0, r.count).filter((tl) => { const b = isPhysicsTile(tl) && physBlock(tl), k = b && tl.clip + "|" + tl.method + "|" + tl.mode; if (!b || seen.has(k)) return false; seen.add(k); return true; }); };
function physicsCards(r) { return physTiles(r).map((tl) => physicsCard(tl)); }
const numNA = (v) => (v === null || v === undefined ? "n/a" : fmt(v));   // a value the outcome does not have is "n/a", never 0
// joint effort: a measurement only when the simulation declared per-tick receipts; otherwise the reason
const effortText = (je) => (!je ? "not reported" : je.status === "available" ? "clamped share " + numNA(je.clamped_fraction[0]) + " / " + numNA(je.clamped_fraction[1]) + "; peak measured " + numNA(je.peak_measured_nm[0]) + " / " + numNA(je.peak_measured_nm[1]) + " N m"
  : "not available: " + je.reason);
// where the robot's hand gap is measured ("wrist origin", "palm point", ...), from the run's own report; "point not recorded" for an older report
const gapPoint = (g) => (g && g.measurement_point) || "point not recorded";
const gapPoints = (blocks) => { const s = [...new Set(blocks.map((b) => gapPoint(b.interaction.hand_gap_cm)))]; return s.length === 1 ? s[0] : "mixed: " + s.join(" / "); };
// the thresholds behind a block's numbers, each with its basis and origin chips (the block's own `thresholds`; "basis not recorded" for an older block)
const thrLine = (b, keys) => h("p", { class: "small" }, "Thresholds: ", ...keys.flatMap((k) => [k.replace(/^fall\./, "") + " " + (b.thresholds && b.thresholds[k] ? thrValue(b.thresholds[k]) : "?") + " ", basisChips(b.thresholds && b.thresholds[k]), "  "]));
// the fall rule in force beside the default rule A's fall time (the default is always computed, so a reader's own rule can be read against it)
const fallRuleLine = (b) => { const sel = b.fall.rule_selected, d = b.fall.default_rule;
  return !sel ? null : h("p", { class: "small" }, "Fall rule in force: " + sel.text + (sel.is_default ? " (the default rule)" : " (your rule)"),
    sel.is_default || !d ? null : " · first fall by the default rule A: " + (d.first_fall_time_s === null ? "none" : fmt(d.first_fall_time_s) + " s = frame " + d.first_fall_frame) + "; the numbers on this card use your rule"); };
function physicsCard(tl) {
  const b = physBlock(tl), s = b.source, f = b.fall, tr = b.tracking, cf = b.contact_force, g = b.interaction.hand_gap_cm, ft = f.first_fall_time_s, ff = f.first_fall_frame;
  const cov = s.coverage || {};
  const sec = (txt) => h("p", { class: "glabel", text: txt }), line = (txt) => h("p", { class: "small", text: txt });
  const fell = (k) => f[k].fell ? "fell at " + fmt(f[k].time_s) + " s" : "did not fall";
  const row = (cells, head) => h("tr", {}, cells.map((c) => h(head ? "th" : "td", { style: "text-align:right;padding:2px 8px", text: c })));
  const errRows = (blk, label) => ["robot1", "robot2"].map((k, i) => row([label + " · robot " + (i + 1), fmt(blk[k].mpjpe_m), fmt(blk[k].local_position_error_m), fmt(blk[k].global_position_error_m), fmt(blk[k].global_yaw_error_rad), fmt(blk[k].joint_angle_rms_rad)]));
  return h("div", { class: "wcard" }, h("h2", { text: (tileRun(tl) || "Physics run") + ((DEMO.text && DEMO.text.physicsCardSuffix) || ": simulator run") }),
    referenceNote(humanOf(tl, DEMO.viewer3d && DEMO.viewer3d.label)),
    helpNote("Run provenance", line("Run " + s.run_id + " · " + s.status + " · retargeter " + s.retargeter + " · controller " + s.controller + " " + JSON.stringify(s.controller_settings) + " · " + s.ticks + " ticks of " + (s.timestep_ns / 1e6) + " ms · root not pinned · reference " + s.reference_sha256.slice(0, 12) + " · outcome " + s.database_sha256.slice(0, 12))),
    cov.note ? h("p", { class: "small", style: "color:#b3261e;font-weight:600", text: cov.note }) : null,
    sec("Fall"), helpNote("Fall thresholds", thrLine(b, [...(b.fall.rule_selected && !(b.fall.rule_selected.rule === "A" && b.fall.rule_selected.is_default) ? ["fall.rule"] : []), "fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s", "fall.rule_a.torso_force_n", "fall.rule_c.height_error_m", "fall.rule_c.rotation_error_rad",
      ...Object.keys(b.thresholds || {}).filter((k) => k.startsWith("fall.custom."))])), helpNote("Fall rule in force", fallRuleLine(b)), line("Robot 1 " + fell("robot1") + "; robot 2 " + fell("robot2") + ". First fall: " + (ft === null ? "none" : fmt(ft) + " s = frame " + ff + " of " + s.kept_frames) + ". Rule: " + f.robot1.rule),
    helpNote("Pelvis height samples", line("Pelvis height of robot 1 at 0, 0.1 … 1.0 s (m): " + Object.values(f.robot1.pelvis_m_first_second).map(numNA).join(" ") + " · robot 2: " + Object.values(f.robot2.pelvis_m_first_second).map(numNA).join(" "))),
    sec("Interaction metric beside the fall time"),
    line("Hand gap, window mean (cm), robot measured at the " + gapPoint(g) + ": kinematic reference " +numNA(g.kinematic_reference_window_mean) + " · physics output " + numNA(g.physics_window_mean) + " · before the fall " + numNA(g.physics_window_mean_before_fall) + " · after the fall " + numNA(g.physics_window_mean_after_fall)),
    g.mark ? h("p", { class: "small", style: "color:#b3261e;font-weight:600", text: g.mark }) : null,
    g.not_observed_mark ? h("p", { class: "small", style: "color:#b3261e;font-weight:600", text: g.not_observed_mark }) : null,
    sec("Tracking error against the reference (m, rad)"), tr.all_frames_after_a_fall ? line(tr.all_frames_after_a_fall) : null,
    h("div", { class: "table-scroll", tabindex: "0", "aria-label": "Physics measurements, scroll for more columns" }, h("table", { class: "small" }, row(["", "MPJPE", "local position", "global position", "global yaw", "joint angle RMS"], true), ...errRows(tr.all_frames, "all frames"), ...(tr.before_first_fall && !tr.before_first_fall.status ? errRows(tr.before_first_fall, "before the first fall") : []))),
    sec("Contacts (counted from the contact rows) and net force (N)"), ...["robot1", "robot2"].map((k, i) => line("Robot " + (i + 1) + ": floor contact on " + cf[k].ticks_with_floor_contact + " of " + cf[k].ticks + " ticks; floor net force peak " + numNA(cf[k].floor_net_force_peak_n) + " at " + numNA(cf[k].floor_net_force_peak_time_s) + " s; mean vertical " + numNA(cf[k].floor_vertical_mean_before_fall_n) + " before the fall, " + numNA(cf[k].floor_vertical_mean_after_fall_n) + " after (measured after a fall); robot-robot net force peak " + numNA(cf[k].robot_robot_net_force_peak_n))),
    line("Robot-robot contact: " + cf.robot_robot.ticks_with_contact + " ticks (" + cf.robot_robot.contact_rows + " contact rows, counted even when the forces cancel) · contact force symmetry: " + cf.robot_robot.contact_force_symmetry.status.replace(/_/g, " ") + " (" + cf.robot_robot.contact_force_symmetry.reason + ")"),
    cf.count_resolution ? helpNote("Contact observation", "Contact observation " + cf.observation + ": " + cf.count_resolution) : null,
    line("Joint effort: " + effortText(cf.joint_effort)),
    sec("Not available"), ...Object.entries(b.not_available).map(([k, v]) => helpNote(k.replace(/_/g, " ") + ": not available", v.reason)),
    b.interaction.success.physics.status === "available"
      ? h("div", {}, line("Success on the physics output: " + Object.entries(b.interaction.success.physics.results).filter(([,v]) => v && typeof v.success === "boolean").map(([key,v]) => key + ": " + (v.success ? "yes" : "no")).join("; ")),
          b.interaction.success.mark ? line(b.interaction.success.mark) : null,
          helpNote("Success measurement", "Uses the same interaction criteria and fixed height ratio as the reference, measured on observed physics positions. It is separate from the fall verdict."))
      : helpNote("Success on the physics output: " + (b.interaction.success.physics.status === "partial" ? "unknown" : b.interaction.success.physics.status === "not_applicable" ? "not applicable" : "not available"), b.interaction.success.physics.reason));
}
// The Results tab: the physics runs of the shown viewers side by side, the fall time first (beside every number), then the interaction metric, tracking error and contact force.
// A value measured at or after the first fall carries the words "after the fall".
function physicsResults() {
  const tiles = physTiles(vw());
  const head = [h("h2", { text: (DEMO.text && DEMO.text.physicsTitle) || "Physics results (simulator runs)" }), referenceNote((DEMO.viewer3d && DEMO.viewer3d.label) || "")];
  if (!tiles.length) return [...head, h("p", { class: "small muted", text: "No viewer shows a physics run. Choose Physics PD or YAHMP on a viewer (Edit) to see its results here." })];
  const B = tiles.map(physBlock), th = (t) => h("th", { style: "text-align:left;padding:2px 10px", text: t }), td = (t, bold) => h("td", { style: "padding:2px 10px" + (bold ? ";font-weight:600" : ""), text: t });
  const after = (b, v) => (b.fall.first_fall_time_s !== null && b.interaction.window_frames_after_first_fall > 0 && v !== null ? " (after the fall)" : "");
  const row = (label, cell, bold) => h("tr", {}, th(label), ...B.map((b) => td(cell(b), bold)));
  const allFell = (b) => (b.tracking.frames_after_first_fall > 0 ? " (includes frames after the fall)" : "");
  const frames = (b) => { const s = b.source, c = s.coverage || {}; return (c.frames_observed === undefined ? s.kept_frames : c.frames_observed) + " of " + s.kept_frames + (c.note ? " — " + c.note : ""); };
  return [...head, h("div", { class: "wcard" }, h("div", { class: "table-scroll", tabindex: "0", "aria-label": "Physics measurements, scroll for more columns" }, h("table", { class: "small" },
    h("tr", {}, h("th"), ...tiles.map((tl) => th(tileRun(tl) || tl.method + " " + tl.mode))),
    row("Run, status", (b) => b.source.run_id + ", " + b.source.status),
    h("tr", {}, th("Human motion"), ...tiles.map((tl) => td(humanOf(tl, DEMO.viewer3d && DEMO.viewer3d.label) || "not stated"))),
    row("Frames with physics data", frames),
    row("First fall (either robot)", (b) => (b.fall.first_fall_time_s === null ? "none" : fmt(b.fall.first_fall_time_s) + " s = frame " + b.fall.first_fall_frame), true),
    row("First fall by the default rule A", (b) => (b.fall.default_rule ? (b.fall.default_rule.first_fall_time_s === null ? "none" : fmt(b.fall.default_rule.first_fall_time_s) + " s = frame " + b.fall.default_rule.first_fall_frame) : "not recorded")),
    row("Robot 1 falls at", (b) => (b.fall.robot1.fell ? fmt(b.fall.robot1.time_s) + " s" : "never")), row("Robot 2 falls at", (b) => (b.fall.robot2.fell ? fmt(b.fall.robot2.time_s) + " s" : "never")),
    row("Hand gap, window mean, kinematic reference (cm) [" + gapPoints(B) + "]", (b) => numNA(b.interaction.hand_gap_cm.kinematic_reference_window_mean)),
    row("Hand gap, window mean, physics output (cm) [" + gapPoints(B) + "]", (b) => numNA(b.interaction.hand_gap_cm.physics_window_mean) + after(b, b.interaction.hand_gap_cm.physics_window_mean) + (b.interaction.hand_gap_cm.mark ? " — " + b.interaction.hand_gap_cm.mark : "")),
    row("Hand gap before the fall (cm) [" + gapPoints(B) + "]", (b) => numNA(b.interaction.hand_gap_cm.physics_window_mean_before_fall)),
    row("MPJPE, all frames (m), robot 1 / robot 2", (b) => numNA(b.tracking.all_frames.robot1.mpjpe_m) + " / " + numNA(b.tracking.all_frames.robot2.mpjpe_m) + allFell(b)),
    row("MPJPE before the first fall (m), robot 1 / robot 2", (b) => (b.tracking.before_first_fall && !b.tracking.before_first_fall.status ? numNA(b.tracking.before_first_fall.robot1.mpjpe_m) + " / " + numNA(b.tracking.before_first_fall.robot2.mpjpe_m) : "n/a")),
    row("Global position error, all frames (m), robot 1 / robot 2", (b) => numNA(b.tracking.all_frames.robot1.global_position_error_m) + " / " + numNA(b.tracking.all_frames.robot2.global_position_error_m) + allFell(b)),
    row("Joint angle RMS, all frames (rad), robot 1 / robot 2", (b) => numNA(b.tracking.all_frames.robot1.joint_angle_rms_rad) + " / " + numNA(b.tracking.all_frames.robot2.joint_angle_rms_rad) + allFell(b)),
    row("Floor net force peak (N), robot 1 / robot 2", (b) => numNA(b.contact_force.robot1.floor_net_force_peak_n) + " / " + numNA(b.contact_force.robot2.floor_net_force_peak_n)),
    row("Robot-robot contact (counted from the contact rows)", (b) => b.contact_force.robot_robot.ticks_with_contact + " ticks; symmetry: " + b.contact_force.robot_robot.contact_force_symmetry.status.replace(/_/g, " ") + " (" + b.contact_force.robot_robot.contact_force_symmetry.reason + ")"),
    row("Joint effort", (b) => effortText(b.contact_force.joint_effort)))),
    h("p", { class: "small muted", text: "Contact force profile, terrain adaptation, object displacement and the success check on the physics output: not available (see the cards on the Viewer page for the reasons)." })), 
  ];
}
function demoFrames(f) {   // called by vsync with the shared timeline's frame: every viewer shows its own frame at that time (the same frame number when the rates agree)
  for (const x of ui.v3 || []) {
    const k = paneAt(x, f).k;
    if (x.ready && x.sent !== k) { x.sent = k; try { x.frame.contentWindow.ibViewer.seek(k); } catch (e) { x.ready = false; } }
    x.timelineFrame = f;
    v3Measure(x); v3Caption(x, f); v3Gap(x, f);
  }
  for (const x of ui.imgs || []) {
    const at = paneAt(x, f);
    x.img.src = frameUrl(x.tl, at.k);
    briefCaption(x, at);
    x.cap.textContent = x.c.kind + " · " + x.c.n_frames + " frames at " + x.c.fps + " fps · " + (at.ended ? "run ended at frame " + (x.c.n_frames - 1) : "frame " + at.k + paneTime(x, at.k));
    demoGap(x, at.k, at.ended);
  }
}

// ---- step 3: ready choices instead of typing -----------------------------------------------------------------------------------------
function framesChoice(s, edit, live) {
  const opts = [...new Set([...DEMO.hold_frames, s.min_frames])].sort((a, b) => a - b);
  return h("select", { "aria-label": "Frames in a row", onchange: (e) => { edit({ min_frames: Number(e.target.value) }); live(); } },
    opts.map((v) => h("option", { value: v, selected: v === s.min_frames }, v + " frames")));
}

// ---- step 6: the ready list of pass/fail lines ---------------------------------------------------------------------------------------
const LEVELS = [["off", "Off"], ["strict", "Example: strict"], ["medium", "Example: medium"], ["lenient", "Example: lenient"]];
function stepLinesDemo(ty, r, t, live) {
  const tab = rlTable(ty, r), choices = lineChoices(ty, r), doc = linesDoc(ty), obs = suggestCm(tab);
  const levelOf = (L) => {
    const x = doc.rules.find((y) => y.metric === L.metric);
    if (!x) return "off";
    if (x.value.source === "observed") return "observed";
    return ["strict", "medium", "lenient"].find((k) => L[k] === x.value.value) || "custom";
  };
  const set = (L, k) => {
    const rules = doc.rules.filter((x) => x.metric !== L.metric), old = doc.rules.find((x) => x.metric === L.metric);
    r.note = "";
    if (k !== "off") { let n = rules.length + 1; while (rules.some((x) => x.id === "r" + n)) n++;
      const rule = { id: "r" + n, metric: L.metric, must_be: L.must_be, value: { value: k === "observed" ? obs : L[k], unit: L.unit, source: k === "observed" ? "observed" : L.source } };
      if (old && old.hard_limit) {   // the hard limit stays only while it is still past the new target
        if (RulesCore.validate({ ...doc, rules: [{ ...rule, hard_limit: old.hard_limit }] }, rlTagged(ty)).ok) rule.hard_limit = old.hard_limit;
        else r.note = "The hard limit for " + L.metric + " was cleared: it must be past the target (at least " + rule.value.value + " " + L.unit + ").";
      }
      rules.push(rule); }
    const cand = { ...doc, rules }, v = RulesCore.validate(cand, rlTagged(ty));
    if (!v.ok) { r.errs = v.errors; return render(); }
    st.rules[ty.id] = cand; r.errs = []; render();
  };
  const setLimit = (L, val) => {   // the optional hard limit (automatic fail) of a line that has a target
    const rules = doc.rules.map((x) => { if (x.metric !== L.metric) return x; const y = { ...x }; if (val === "") delete y.hard_limit; else y.hard_limit = { value: Number(val), unit: L.unit, source: L.source }; return y; });
    const cand = { ...doc, rules }, v = RulesCore.validate(cand, rlTagged(ty));
    if (!v.ok) { r.errs = v.errors; return render(); }
    st.rules[ty.id] = cand; r.errs = []; r.note = ""; render();
  };
  const row = (L) => {
    const row0 = RulesCore.metricRows(tab)[L.metric], on = choices.some((x) => x.key === L.metric), cur = levelOf(L);
    const levels = [...LEVELS, ...(L.observed && obs !== null ? [["observed", "Observed on the human clip"]] : [])];
    const x = doc.rules.find((y) => y.metric === L.metric);
    return h("div", { class: "wcard" }, h("b", { text: row0 ? displayName(row0) : L.metric }),
      h("div", { class: "btns", role: "group", "aria-label": "Level of the line for " + L.metric },
        levels.map(([k, txt]) => h("button", { "aria-pressed": String(cur === k), disabled: !on, title: on ? null : "tick this metric in step 4 first", onclick: () => set(L, k) },
          txt + (k === "off" ? "" : " (" + (k === "observed" ? obs : L[k]) + " " + L.unit + ")")))),
      x ? h("p", { class: "small" }, tab ? ruleSentence(tab, x) : x.metric, " ", sourceTag(x.value.source)) : h("p", { class: "small muted", text: "No line: still measured and shown, without a verdict." }),
      L.limit_cm ? h("div", { class: "fld" }, h("label", { text: "Hard limit (automatic fail), optional: example values" }),
        h("select", { "aria-label": "Hard limit for " + L.metric, disabled: !x, title: x ? null : "choose a line first", onchange: (e) => setLimit(L, e.target.value) },
          h("option", { value: "", selected: !(x && x.hard_limit) }, "No limit"),
          L.limit_cm.map((v) => { const ok = x && (L.must_be === "at_most" ? v >= x.value.value : v <= x.value.value); return h("option", { value: v, selected: !!(x && x.hard_limit && x.hard_limit.value === v), disabled: !ok, title: ok ? null : "must be past the target" }, v + " " + L.unit + (ok ? "" : " (not past the target)")); })),
        x && x.hard_limit ? sourceTag(x.hard_limit.source) : null,
        h("span", { class: "small muted", text: "Past this value the clip fails, whatever the rest looks like." })) : null);
  };
  return card(6, "Your pass/fail lines", "A pass/fail line turns a measured number into \"met\" or \"not met\". You decide which lines are on and how strict each one is. The tool never decides for you.",
    h("p", { class: "small muted" }, "Example values, not recommendations: strict, medium and lenient ship with the tool (configs/demo.yaml) with the basis ", st_chip("guess", "guess", "a starting value we picked; not checked against anything"), "; \"observed\" is measured on the human clip. The hard-limit choices are examples too."),
    tab ? DEMO.lines[ty.id].map(row) : h("p", { class: "small muted", text: "No report for this type is loaded in the page, so a line cannot be checked yet." }),
    r.errs && r.errs.length ? h("ul", { class: "errs", role: "alert" }, r.errs.map((e) => h("li", { text: e }))) : null,
    r.note ? h("p", { class: "small", role: "status", text: r.note }) : null,
    h("p", { class: "glabel", text: "Where a number comes from" }),
    [["guess", "A starting value we picked. Not checked against anything."], ["reported", "A value taken from a paper or dataset, with the source named."],
     ["observed", "Measured on the human mocap clip, for example the largest hand gap a person showed."], ["calibrated", "Tuned using clips you marked as good or bad."]]
      .map(([k, txt]) => h("div", { class: "fld" }, st_chip(k, k), h("span", { class: "small", text: txt }))), fallRuleCard(ty));
}

// Demo build only (tools/build_demo.py appends this to demo.js, after window.EM_DEMO): narrows the menus to configs/demo.yaml and adds the footer label.
function applyDemoMenus(D, data, theme) {
  const ids = Object.keys(D.clips);
  // a type lists one clip (the demo menu) or several (`clips`, the results page); the results page keeps your own types too
  const keepClips = (t) => D.clips[t.id].clips || [D.clips[t.id].clip];
  data.library.types = data.library.types.filter((t) => ids.includes(t.id) || (D.mode === "results" && t.based_on)).map((t) => (ids.includes(t.id) ? { ...t, clips: t.clips.filter((c) => keepClips(t).includes(c.clip)) } : t));
  data.library.sources = [D.source];
  data.sources = data.sources.filter((s) => s.name === D.source);
  data.viewer = { methods: D.viewer.methods, modes: D.physics ? D.viewer.modes.map((id) => ({ id, name: (D.viewer.mode_names || {})[id] || id, available: true })) : data.viewer.modes.filter((m) => D.viewer.modes.includes(m.id)), policies: { none: data.viewer.policies.none, examples: [] } };
  Object.assign(theme.names, D.viewer.names || {}); Object.assign(theme.colors, D.viewer.colors || {});   // labels and colours of runs that are not in the shipped config (Brian's runs)
  data.tables.forEach((t) => {   // only the methods of the menu (clip 1137's report also holds partner / sticking-off variants)
    const keep = t.columns.map((c, i) => (D.viewer.methods.includes(c) ? i : -1)).filter((i) => i >= 0);
    if (keep.length === t.columns.length) return;
    t.columns = keep.map((i) => t.columns[i]);
    t.groups.forEach((g) => g.rows.forEach((r) => { r.cells = keep.map((i) => r.cells[i]); }));
    ["run_frames", "success_runs"].forEach((k) => { if (t[k]) t[k] = Object.fromEntries(Object.entries(t[k]).filter(([c]) => t.columns.includes(c))); });
  });
}
(() => {
  const D = window.EM_DEMO, data = window.EM_DATA.data;
  // data of another schema or a newer version is never changed or read (js/00_schemas.js); the page says why (90_main.js)
  if (!SchemaCore.pageProblem(data, D)) applyDemoMenus(D, data, window.EM_CONFIG.theme);
  if (D.banner) {   // a banner that stays on every page
    const bar = document.createElement("div");
    bar.id = "demo-banner";
    bar.setAttribute("role", "note");
    bar.style.cssText = "background:#fdecea;color:#7a1c14;border-bottom:1px solid #b3261e;padding:6px 16px;font-size:13px;text-align:center";
    bar.textContent = D.banner;
    document.body.prepend(bar);
  }
  const foot = document.createElement("footer");
  foot.id = "demo-footer";
  foot.className = "small muted";
  foot.style.cssText = "padding:12px 16px;text-align:center;opacity:.7";
  foot.textContent = D.footer;
  // a short walk-through for the presenter, collapsed by default (the five clicks that show the workflow), and the licence line
  const how = document.createElement("details");
  how.style.cssText = "max-width:760px;margin:6px auto 0;text-align:left;opacity:1";
  const sum = document.createElement("summary");
  sum.textContent = D.howtoTitle || "How to demo this";
  sum.style.cssText = "cursor:pointer;text-align:center";
  const ol = document.createElement("ol");
  (D.howto || [["Pick the clip.", " Library: Handshake is selected; click Hug to switch. Everything below follows that choice."],
   ["Pick the metrics.", " Rules, step 4: tick the metrics to measure. Step 6: pick a ready pass/fail line (Strict, Medium or Lenient)."],
   ["Open the Viewer.", " Press Play: the human, GMR and OmniRetarget replay together. The green line is the hand gap in cm; it turns orange when the frame is flagged."],
   ["Jump to the worst frame.", " \"Jump to worst frame\" (the line turns red) or \"Jump to the interaction\"; the readout shows the gap now and the worst gap."],
   ["Open Results and Export.", " The charts show exactly the chosen metrics with your line; Export downloads the numbers, the report and the scenario and rules files."]])
    .forEach(([b, t]) => { const li = document.createElement("li"), bold = document.createElement("b"); bold.textContent = b; li.append(bold, t); ol.append(li); });
  how.append(sum, ol);
  const lic = document.createElement("div");
  lic.textContent = (window.EM_CONFIG.theme || {}).licence || "";
  lic.style.cssText = "margin-top:6px";
  foot.append(how, lic);
  document.body.append(foot);
})();
