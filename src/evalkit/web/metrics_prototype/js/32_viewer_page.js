"use strict";
// Viewer tab: up to four viewers side by side, one shared timeline, a replay of one metric, and a collapsible metrics summary.
// The video / 3D panes are placeholders until the retargeting program is attached. Every number comes from the loaded reports and the exported gap curves.
const VIEWER_COUNTS = [1, 2, 3, 4];
const modeName = (id) => (DATA.viewer.modes.find((m) => m.id === id) || {}).name || id;
const policyName = (p) => p || DATA.viewer.policies.none;

function vw() {
  if (DEMO && st.vw && st.vw.type !== st.type) st.vw = null;   // the demo follows the type picked on Library / Rules
  if (!st.vw) {
    const t0 = (DEMO && st.type && shown().find((x) => x.header.scenario === baseOf(typeById(st.type)))) || shown()[0], cols = t0 ? t0.columns : [];
    const tile = (kind, o) => ({ kind, editing: false, src: DATA.library.sources[0], type: t0 ? t0.header.scenario : "", clip: t0 ? t0.clip_id : "", method: cols[0] || "", mode: "kinematic", policy: "", ...o });
    st.vw = { type: st.type, count: (DEMO && DEMO.viewer.count) || 3, panel: false, frame: 0, play: false, speed: 1, only: !DEMO, showGap: true, loop: false, replay: "hand_gap", from: 2,
              tiles: DEMO ? [...DEMO.viewer.defaults.map((d) => (d === "human" ? tile("human") : tile("robot", { method: d.split(":")[0], mode: d.split(":")[1] || "kinematic" }))), tile(null)] : [tile("human"), tile("robot"), tile("robot", { method: cols[1] || cols[0] || "" }), tile(null)] };   // 1 human reference, 2 and 3 the two kinematic runs of the first clip
  }
  return st.vw;
}
const tileTable = (tl) => shown().find((x) => x.clip_id === tl.clip && typeById(tl.type) && x.header.scenario === baseOf(typeById(tl.type))) || null;
const runOf = (tl) => {   // {t, col} when this viewer is a kinematic robot run that a loaded report holds, else null: "no data"
  const t = tl.kind === "robot" && tl.mode === "kinematic" ? tileTable(tl) : null, col = t ? t.columns.indexOf(tl.method) : -1;
  return col < 0 ? null : { t, col };
};
// A physics viewer (Brian's simulator run, DEMO.physics[clip][method][controller]): the same table column and frames as the kinematic run, its own hand-gap candidate
// "<method>_physics_<controller>" in the curves. The tile's mode is the controller's id; "kinematic" means no physics.
// After Apply, a clip's physics runs are the ones the server computed again with the applied scenario (st.applied.physics[method][mode]); a run it did not
// compute again has no block, so an old measurement is never shown as an applied one.
const physBlock = (tl) => {
  const A = st.applied && st.applied.clip === tl.clip && st.applied.physics;
  if (A) return (A[tl.method] && A[tl.method][tl.mode]) || null;
  return (DEMO && DEMO.physics && DEMO.physics[tl.clip] && DEMO.physics[tl.clip][tl.method] && DEMO.physics[tl.clip][tl.method][tl.mode]) || null;
};
const physicsOf = (tl) => {
  const t = tl.kind === "robot" && tl.mode !== "kinematic" && physBlock(tl) ? tileTable(tl) : null, col = t ? t.columns.indexOf(tl.method) : -1;
  return col < 0 ? null : { t, col, physics: true, mode: tl.mode };
};
const anyRun = (tl) => runOf(tl) || physicsOf(tl);
const runThresholds = (run) => run && ((run.t.thresholds_by_column || {})[run.t.columns[run.col]] || run.t.thresholds);
const candKey = (run) => run.t.columns[run.col] + (run.physics ? "_physics_" + run.mode : "");
// the words for one run, read from the build's labels (names that came from the runs' saved metadata): "Brian GMR, physics PD"
const tileRun = (tl) => (DEMO && DEMO.labels ? DEMO.labels[tl.method + (tl.mode === "kinematic" ? "" : "_physics_" + tl.mode)] || null : null);
// why a choice has no data (null when it has): Retargeting or Physics of a viewer on its clip
const choiceWhy = (tl, method, mode) => { const c = DEMO && DEMO.choices && DEMO.choices[tl.clip] && DEMO.choices[tl.clip][method]; return c ? c[mode || "kinematic"] || null : null; };
const isPhysicsTile = (tl) => !!(DEMO && DEMO.physics && tl.kind === "robot" && tl.mode !== "kinematic");
const methodLabel = (m) => (DEMO && DEMO.viewer.method_names ? DEMO.viewer.method_names[m] || m : candName(m) + (liveTables().some((t) => t.columns.includes(m)) ? "" : " (no results loaded)"));
const methodOptions = () => DATA.viewer.methods;
const tileSummary = (tl) => [tl.src, (typeById(tl.type) || { name: tl.type }).name, "clip " + tl.clip, ...(tl.kind === "robot" ? (tileRun(tl) ? [tileRun(tl)] : [candName(tl.method), modeName(tl.mode), policyName(tl.policy)]) : [])].join(" · ");
const shownTiles = (r) => r.tiles.slice(0, r.count);

// A run's own frame count, rate and interaction window [from, to): runs of one clip can differ (clip 377: GMR 141 frames at 29.97 fps, window [68, 141);
// OmniRetarget 142 frames at 30.0 fps, window [68, 142)), so flags and the worst frame use the run's own window, not the first viewer's.
// A run without its own entry (a report without a window for it) takes the header's window in seconds at its own rate: the rate and frame count of its
// own gap curve when the curves carry them (an evaluation set), else the header's (the first run's).
const runWin = (run) => {
  const col = run.t.columns[run.col], rf = (run.t.run_frames || {})[col], hd = run.t.header, w = hd.windows[0];
  if (rf) return { n: rf.n_frames, fps: rf.fps, from: rf.window[0], to: rf.window[1] };
  const c = run.t.curves && run.t.curves.candidates[col], own = c && isRate(c.fps) && Number.isInteger(c.n_frames);
  const fps = own ? c.fps : hd.fps, n = own ? c.n_frames : hd.n_frames, from = w ? Math.round(w.start_s * fps) : 0;
  return { n, fps, last: last === null ? n - 1 : last, from, to: w ? Math.min(n, from + (sameRate(fps, hd.fps) ? w.frames : Math.round(w.frames * (fps / hd.fps)))) : 0 };
};
// The timing of what one viewer shows, {fps, n}: its pane's own frames when the page has them (demo_page.js paneTiming: a 3D replay's own rate and frame
// count, rendered frames), else its run's report (a kinematic run's own entry, a physics run its column's), else, for a human viewer, the report header.
function tileTiming(tl) {
  if (!tl || !tl.kind) return null;
  const pane = DEMO && typeof paneTiming === "function" ? paneTiming(tl) : null;
  if (pane) return pane;
  const run = anyRun(tl);
  if (run) { const w = runWin(run); return { fps: w.fps, n: w.n }; }
  const t = tl.kind === "human" ? tileTable(tl) : null;
  return t ? { fps: t.header.fps, n: t.header.n_frames } : null;
}
// The shared timeline covers the longest shown run, at the highest frame rate of the shown viewers (00_core.js sharedTimeline: each viewer shows its own
// recorded frame nearest the timeline's time); the band covers the windows of all shown runs, each converted from its own frames. With one rate (every
// clip evaluated at one rate) this is the frame timeline it always was.
function geometry(r) {
  const per = shownTiles(r).map((tl, i) => ({ tl, i, run: runOf(tl) })).filter((x) => x.run).map((x) => ({ i: x.i, tl: x.tl, w: runWin(x.run), t: x.run.t }));
  const timings = [...per.map((x) => ({ fps: x.w.fps, n: x.w.n })), ...shownTiles(r).filter((tl) => !runOf(tl)).map(tileTiming)];
  const timed = sharedTimeline(timings), last = timed ? Math.max(...timings.filter((x) => x && isRate(x.fps) && x.n > 0).map((x) => lastShown(timed.fps, x.fps, x.n))) : null;
  if (per.length) {
    const ws = per.map((x) => x.w), fps = timed ? timed.fps : ws[0].fps, n = timed ? timed.n : Math.max(...ws.map((w) => w.n)), at = (k, w) => timelineFrame(k, w.fps, fps, n + 1);
    return { n, fps, last: last === null ? n - 1 : last, from: Math.min(...ws.map((w) => at(w.from, w))), to: Math.max(...ws.map((w) => at(w.to, w))), t: per[0].t, per, mixed: !!(timed && timed.mixed) };
  }
  const t = shownTiles(r).map(tileTable).find(Boolean), w = t && t.header.windows[0];   // human or physics viewers only: the report header's window, on their own timeline
  if (!t) return { n: 0, fps: CONFIG.fps, from: 0, to: 0, per: [] };
  const fps = timed ? timed.fps : t.header.fps, n = timed ? timed.n : t.header.n_frames, from = w ? Math.round(w.start_s * fps) : 0;
  return { n, fps, last: last === null ? n - 1 : last, from, to: w ? Math.min(n, sameRate(fps, t.header.fps) ? from + w.frames : Math.round(w.end_s * fps)) : 0, t, per: [], mixed: !!(timed && timed.mixed) };
}
// timeline frame f (rate g.fps) as frame of a series or pane at rate fps: unclamped (a value past a run's end is "no data", never its last one)
const ownAt = (g, f, fps) => ownFrameAt(f, g && g.fps, fps);
// the same for a series of n samples, null once the timeline is past its last sample (00_core.js ownSampleAt): what a readout or a flag reads at f
const ownSample = (g, f, fps, n) => ownSampleAt(f, g && g.fps, fps, n);
// a run's own frame k (rate fps) as the nearest timeline frame
const atTimeline = (g, k, fps) => timelineFrame(k, fps, g.fps, g.n);
const timelineEnd = (g) => Number.isFinite(g.last) ? g.last : Math.max(0, g.n - 1);
const curGeometry = (r) => (ui.v && ui.v.g) || geometry(r);
const winText = (w) => (w.from / w.fps).toFixed(2) + " to " + (w.to / w.fps).toFixed(2) + " s, " + (w.to - w.from) + " frames";
function windowNote(g) {
  if (!g.n) return "No viewer has a loaded report, so there is no timeline.";
  const same = g.per.every((x) => x.w.n === g.per[0].w.n && x.w.from === g.per[0].w.from && x.w.to === g.per[0].w.to && sameRate(x.w.fps, g.per[0].w.fps));
  const base = g.per.length && !same ? "Interaction window per viewer: " + g.per.map((x) => "Viewer " + (x.i + 1) + " (" + candName(x.tl.method) + ") " + winText(x.w) + (g.mixed ? " at " + fmt(x.w.fps) + " fps" : "")).join("; ") + "." + (g.mixed ? "" : " The runs have different frame counts, so the timeline covers the longest.")
    : "The band is the interaction window (" + winText(g.per.length ? g.per[0].w : { from: g.from, to: g.to, fps: g.fps }) + ").";
  const rates = g.mixed ? " The viewers were evaluated at different frame rates: the timeline is in time, at " + fmt(g.fps) + " frames per second, covering the longest run, and each viewer shows its own recorded frame nearest that time (frame numbers in a viewer's caption and readout are its own)." : "";
  return base + rates + " Orange ticks are the frames the replayed metric flags. One timeline drives every viewer.";
}

// flagged frames and the worst frame of the picked viewer for the picked replay, inside that run's own window; only the hand gap has per-frame values (tools/export_gap_curves.py)
// The flag distance of the hand gap: your passing target when you set one for it (at most, in cm), else the curve's own default (the stored success distance on
// handshake; on hug the shipped hug default, a guess, because the hug success rule is to the torso).
function gapLimit(cv, ty) {
  const rule = ty && cv.metric && linesDoc(ty).rules.find((x) => x.metric === cv.metric && x.must_be === "at_most");
  if (rule) return { cm: rule.value.value, src: "your passing target", hard: rule.hard_limit ? rule.hard_limit.value : null };
  return { cm: cv.threshold_cm, src: cv.rule && cv.rule.dist_m ? "stored default: the scenario's success distance, basis reported" : "stored default, basis guess", hard: null };
}
// the hand-gap series of one viewer: values per frame in cm, which wrist pair defines the gap at each frame, its frame rate (frame i at i / fps: the human
// series at the curves' rate, a run's at its own), the interaction window [from, to) in its own frames and hs, the scaled human that run is compared with
// (its own: humanScaledOf in 30_viewer.js, frame for frame at the same rate)
function gapSeries(tl) {
  const t = tileTable(tl), cv = t && t.curves;
  if (!cv) return null;
  if (tl.kind === "human") {
    const w = t.header.windows[0], fps = isRate(cv.fps) ? cv.fps : t.header.fps, from = w ? Math.round(w.start_s * fps) : 0;
    return { cv, t, vals: cv.human_raw, pair: cv.human_pair_idx, fps, from, to: w ? (sameRate(fps, t.header.fps) ? from + w.frames : Math.round(w.end_s * fps)) : cv.human_raw.length, hs: cv.human_scaled };
  }
  const run = anyRun(tl), key = run && candKey(run), c = run && cv.candidates[key];
  if (!c) return null;
  const w = runWin(run), fps = isRate(c.fps) ? c.fps : w.fps;
  // a physics run kept from another evaluation of the column, at another rate: its own window, in its own frames
  const own = Array.isArray(c.windows) ? (c.windows[0] || [0, 0]) : [w.from, w.to];
  const ownCv = { ...cv, ...Object.fromEntries(["threshold_cm", "threshold_source", "rule", "metric"].filter((k) => k in c).map((k) => [k, c[k]])) };
  return { cv: ownCv, t, vals: c.values, pair: c.pair_idx, fps, from: own[0], to: own[1], hs: humanScaledOf(cv, key) };
}
// flagged frames (gap above the limit, inside the window) and the worst frame (largest gap in the window) of a series
function gapStats(s, lim) {
  const frames = Array.from({ length: Math.max(0, Math.min(s.to, s.vals.length) - s.from) }, (_, k) => s.from + k);
  return { flags: frames.filter((f) => s.vals[f] > lim), worst: frames.reduce((b, f) => (b === null || s.vals[f] > s.vals[b] ? f : b), null) };
}
// The "Show me where" list: the metrics chosen for this type on Rules step 4. The hand gap (and how far it is from the human's) have per-frame values; every other
// chosen metric is listed too and says "no per-frame values". Before anything is chosen the config list is shown.
function replayOptions(r) {
  const rob = r.tiles.find((x) => x.kind === "robot"), ty = rob && typeById(rob.type), ticked = ty ? tickedFor(ty) : [], cfg = CONFIG.viewer.replay, out = [];
  CONFIG.bank.metrics.filter((m) => !m.physical && !m.unavailable && ticked.includes(m.scope)).forEach((m) => {
    if (m.scope === "hand_gap") { out.push(cfg.find((x) => x.id === "hand_gap"), cfg.find((x) => x.id === "far_human")); return; }
    const id = CONFIG.viewer.replayOf[m.key] || "m:" + m.key, known = cfg.find((x) => x.id === id);
    out.push(known ? { ...known, perFrame: false } : { id, label: keyName(m.key) + " is flagged", perFrame: false });
  });
  return out.length ? out : cfg;
}
const replaySpec = (r) => replayOptions(r).find((x) => x.id === r.replay) || { id: r.replay, perFrame: false };
// Switch the clip: the scenarios that have a report (handshake clip 377, hug clip 1137 in the demo). The choice is the page-wide type, so Rules, the Viewer and Results follow it.
function clipSwitch() {
  const opts = DATA.library.types.filter((ty) => ty.doc && shown().some((t) => t.header.scenario === baseOf(ty))).flatMap((ty) => ty.clips.map((c) => [ty.id, ty.name + " · clip " + c.clip, c.clip]));
  return h("div", { class: "fld" }, h("label", { text: "Clip" }), h("select", { "aria-label": "Switch clip", onchange: (e) => { const o = opts.find((x) => x[0] === e.target.value); st.type = o[0]; st.clip = o[2]; st.vw = null; st.rs = null; render(); } },
    opts.map(([id, txt]) => h("option", { value: id, selected: id === st.type }, txt))));
}
// flags, worst and best are frames of the picked run's own series (fps: its rate, n: its length), as the readouts and exports name them; the timeline
// places them by time (flagTimeline)
function flagsOf(r) {
  const tl = r.tiles[r.from - 1] || {}, run = anyRun(tl), spec = replaySpec(r);
  if (!spec.perFrame) return { flags: [], worst: null, best: null, note: "No per-frame values for this metric in the demo." };
  if (!run || !run.t.curves) return { flags: [], worst: null, best: null, note: "No per-frame gap curve is loaded for that viewer's clip." };
  const cv = run.t.curves, key = candKey(run), vals = cv.candidates[key] && cv.candidates[key].values, human = humanScaledOf(cv, key).values;   // the run's own scaled human
  if (!vals) return { flags: [], worst: null, best: null, note: "No gap curve for that method." };
  const s = gapSeries(tl), frames = Array.from({ length: Math.max(0, Math.min(s.to, vals.length) - s.from) }, (_, k) => s.from + k), lim = gapLimit(s.cv, typeById(tl.type));
  const score = r.replay === "hand_gap" ? (f) => vals[f] : (f) => Math.abs(vals[f] - human[f]);
  const worst = frames.reduce((b, f) => (b === null || score(f) > score(b) ? f : b), null), best = frames.reduce((b, f) => (b === null || score(f) < score(b) ? f : b), null);   // best = the smallest value in the window
  return { lim, flags: r.replay === "hand_gap" ? frames.filter((f) => vals[f] > lim.cm) : [], worst, best, fps: s.fps, n: vals.length, note: r.replay === "hand_gap" ? "Flagged: " + flagText(lim) + "." : "Worst: the robot's hand gap differs most from the scaled human's. Best: it differs least." };
}
// the flags of flagsOf on the shared timeline g: each flagged frame at its time (ticks, previous / next), the worst and best frames, and every timeline
// frame whose nearest frame of the run is flagged (what "Only play flagged frames" plays), never a timeline frame past the run's last sample. With one rate
// these are the run's own frames.
function flagTimeline(g, fl) {
  const at = (k) => (k === null || k === undefined ? null : atTimeline(g, k, fl.fps));
  const flags = [...new Set(fl.flags.map(at))].sort((a, b) => a - b), set = new Set(fl.flags);
  const play = !fl.flags.length || sameRate(g.fps, fl.fps) ? flags : [...new Set([...flags, ...Array.from({ length: g.n }, (_, f) => f).filter((f) => set.has(ownSample(g, f, fl.fps, fl.n)))])].sort((a, b) => a - b);
  return { flags, play, worst: at(fl.worst), best: at(fl.best) };
}
// "frame N" of a run, with its own time when the timeline mixes frame rates
const frameTime = (g, k, fps) => (g && g.mixed && isRate(fps) && Number.isFinite(k) ? " (" + (k / fps).toFixed(2) + " s)" : "");
const frameText = (g, k, fps) => "frame " + k + frameTime(g, k, fps);

// Every chosen metric (a passing target that has a hard limit) that FAILS on a shown robot run: {i, tl, name, value, unit, frame (null for a whole-clip metric), limit}.
function viewerFailures(r) {
  const out = [];
  shownTiles(r).forEach((tl, i) => {
    const run = tl.kind === "robot" ? runOf(tl) : null, ty = typeById(tl.type);
    if (!run || !ty) return;
    const doc = linesDoc(ty);
    if (!doc.rules.some((x) => x.hard_limit)) return;
    const res = RulesCore.evaluate(doc, ty.id === run.t.header.scenario ? run.t : { ...run.t, header: { ...run.t.header, scenario: ty.id } }), rows = RulesCore.metricRows(run.t);
    res.rows.forEach((row) => {
      const c = row.cells[run.col];
      if (c.status === "fails") out.push({ i, tl, name: rows[row.rule.metric] ? displayName(rows[row.rule.metric]).toLowerCase() : row.rule.metric, value: c.value, unit: row.rule.value.unit, frame: c.worst_frame === undefined ? null : c.worst_frame, fps: runWin(run).fps, limit: row.rule.hard_limit.value });
    });
  });
  return out;
}
// g: the shared timeline; when it mixes frame rates the run's own frame is named with its own time
const failText = (f, g) => "Fails: " + f.name + (f.frame !== null ? " reached " + fmt(f.value) + " " + f.unit + " at " + frameText(g, f.frame, f.fps) : " is " + fmt(f.value) + " " + f.unit) + ". Limit " + fmt(f.limit) + " " + f.unit + ".";
function failBanner(r, g) {
  const fs = viewerFailures(r);
  if (!fs.length) return null;
  // the worst frame is the run's own; the timeline goes to its time
  return h("div", { class: "failmsg", role: "alert" }, fs.map((f) => h("div", {}, h("b", { text: failText(f, g) }), " (" + candName(f.tl.method) + ", Viewer " + (f.i + 1) + ") ",
    f.frame !== null ? h("button", { class: "small", onclick: () => { r.frame = atTimeline(curGeometry(r), f.frame, f.fps); vsync(); } }, "Jump to frame " + f.frame) : null)));
}

// ---- the viewers ------------------------------------------------------------------------------------------------------------------
function tileView(r, i) {
  const tl = r.tiles[i], color = CONFIG.viewer.colors[i];
  const set = (k) => (e) => { tl[k] = e.target.value; if (DEMO && DEMO.choices && tl.kind === "robot" && choiceWhy(tl, tl.method, tl.mode)) tl.mode = "kinematic"; if (DEMO && DEMO.choices) render(); };
  const sel = (label, k, opts) => h("div", { class: "fld" }, h("label", { text: label }), h("select", { "aria-label": label + " of viewer " + (i + 1), onchange: set(k) }, opts.map(([v, txt, why]) => h("option", { value: v, selected: v === tl[k], disabled: !!why, title: why || null }, txt + (why ? " (disabled: " + why + ")" : "")))));
  const types = DATA.library.types.filter((x) => x.doc), ty = typeById(tl.type);
  const head = h("div", { class: "thead" }, h("span", { class: "dotc", style: "background:" + color }), h("b", { text: "Viewer " + (i + 1) }),
    tl.kind ? h("span", { class: "chip st-todo", text: tl.kind === "human" ? "Human mocap" : "Retargeted robot" }) : null,
    tl.kind && !tl.editing ? h("button", { class: "small", onclick: () => { tl.editing = true; render(); } }, "Edit") : null);
  let body;
  if (!tl.kind) {
    body = h("div", { class: "vpick" }, h("p", { class: "sq", text: "What do you want to watch here?" }),
      h("button", { onclick: () => { tl.kind = "human"; tl.editing = true; render(); } }, "Human mocap: the reference clip"),
      h("button", { onclick: () => { tl.kind = "robot"; tl.editing = true; render(); } }, "Retargeted robot: one method"));
  } else if (tl.editing) {
    const clips = ty ? ty.clips.map((c) => [c.clip, "Clip " + c.clip]) : [];
    body = h("div", {}, sel("Motion capture source", "src", DATA.library.sources.map((s) => [s, s])),
      h("div", { class: "fld" }, h("label", { text: "Interaction type" }), h("select", { "aria-label": "Interaction type of viewer " + (i + 1), onchange: (e) => { tl.type = e.target.value; const c = typeById(tl.type).clips; tl.clip = c.length ? c[0].clip : ""; if (DEMO) r.tiles.forEach((x) => { x.type = tl.type; x.clip = tl.clip; }); render(); } },
        types.map((x) => h("option", { value: x.id, selected: x.id === tl.type }, x.name)))),
      sel("Clip", "clip", clips),
      tl.kind === "robot" && DEMO && DEMO.choices ? [sel((DEMO.viewer.method_label || "Retargeting method"), "method", methodOptions().map((m) => [m, methodLabel(m), choiceWhy(tl, m, "kinematic")])),
        sel((DEMO.viewer.mode_label || "Mode"), "mode", DATA.viewer.modes.map((m) => [m.id, m.name, choiceWhy(tl, tl.method, m.id)]))]
      : tl.kind === "robot" ? [sel("Retargeting method", "method", methodOptions().map((m) => [m, methodLabel(m)])),
        sel("Mode", "mode", DATA.viewer.modes.map((m) => [m.id, m.name + (m.available ? "" : " (no results yet)")])),
        sel("Policy", "policy", [["", DATA.viewer.policies.none], ...DATA.viewer.policies.examples.map((p) => [p, p + " (example name)"])])] : null,
      h("div", { class: "btns" }, h("button", { onclick: () => { tl.editing = false; render(); } }, "Done"), h("button", { onclick: () => { tl.kind = null; tl.editing = false; render(); } }, "Change type")));
  } else {
    const run = runOf(tl);
    body = h("div", {}, h("p", { class: "small muted", text: tileSummary(tl) }),
      DEMO && demoPane(tl, i, color) || h("div", { class: "vpane", style: "background:" + color }, tl.kind === "human" ? ["Human mocap (the reference)", h("br"), "video placeholder"]
        : ["Viewer " + (i + 1), h("br"), candName(tl.method) + " · " + modeName(tl.mode).toLowerCase(), h("br"), run ? "video placeholder" : "no data for this run"]),
      helpNote("Reference and robot", h("p", { class: "small muted", text: tl.kind === "human" ? "What the people actually did." + (DEMO ? "" : " Placeholder.") : "What the robots did, same moment." + (DEMO ? "" : " Placeholder.") })));
  }
  return h("div", { class: "wcard" }, head, body);
}

// ---- the shared timeline ----------------------------------------------------------------------------------------------------------
function timeline(r, g, fl) {
  const pct = (f) => (g.n > 1 ? (100 * f) / timelineEnd(g) : 0) + "%", ft = flagTimeline(g, fl);   // the run's flagged frames, placed at their times
  const strip = h("div", { class: "strip", role: "img", "aria-label": "Interaction window and flagged frames" },
    g.to > g.from ? h("div", { class: "win", title: "interaction window", style: "left:" + pct(g.from) + ";width:" + (100 * (Math.min(g.to, g.n) - 1 - g.from) / (g.n - 1)) + "%" }) : null,
    fl.flags.map((k) => h("div", { class: "flag", title: "flagged " + frameText(g, k, fl.fps), style: "left:" + pct(atTimeline(g, k, fl.fps)) })));
  const head = h("div", { class: "head" }); strip.append(head);
  const scrub = h("input", { type: "range", min: 0, max: timelineEnd(g), step: g.mixed ? "any" : 1, value: Math.round(r.frame), "aria-label": "Pause at a frame", oninput: (e) => { r.frame = Number(e.target.value); vsync(); } });
  const text = h("span", { class: "small muted" }), play = h("button", { onclick: () => { r.play = !r.play; if (r.play) { if (r.frame >= timelineEnd(g)) r.frame = 0; vstart(); } else vstop(); vsync(); } }, "Play");
  const near = (dir) => { const f = r.frame, epsilon = 1e-6 * Math.max(1, Math.abs(f)), c = ft.flags.filter((x) => (dir > 0 ? x > f + epsilon : x < f - epsilon)); return c.length ? (dir > 0 ? c[0] : c[c.length - 1]) : null; };
  const go = (f) => () => { if (f() !== null) { r.frame = f(); vsync(); } };
  const speed = h("select", { "aria-label": "Speed", onchange: (e) => { r.speed = Number(e.target.value); } }, CONFIG.viewer.speeds.map((s) => h("option", { value: s, selected: s === r.speed }, s + "x")));
  const previous = h("button", { disabled: near(-1) === null, onclick: go(() => near(-1)) }, "Previous flagged frame");
  const next = h("button", { disabled: near(1) === null, onclick: go(() => near(1)) }, "Next flagged frame");
  ui.v = { scrub, text, play, head, g, pct, previous, next, near };
  const toWindow = h("button", { disabled: !(g.to > g.from), title: "move every viewer to the first frame of the interaction window", onclick: () => { r.frame = g.from; vsync(); } }, "Jump to the interaction");
  return h("div", {}, strip, scrub, text, h("div", { class: "btns" }, play, toWindow,
    previous, next,
    h("button", { disabled: ft.worst === null, onclick: go(() => ft.worst) }, "Jump to worst frame"), h("label", { class: "small", text: "Speed " }, speed)),
    helpNote("Timeline legend", h("p", { class: "small muted", text: windowNote(g) })));
}
function vsync() {   // update the moving parts without redrawing, so the slider keeps its focus
  const r = vw(), v = ui.v; if (!v) return;
  r.frame = clampFrame(r.frame, timelineEnd(v.g) + 1);   // every frame number below is one of the timeline's frames
  const f = r.frame;
  if (DEMO) demoFrames(f);
  v.scrub.value = String(f); v.play.textContent = r.play ? "Pause" : "Play"; v.head.style.left = v.pct(f);
  v.text.textContent = v.g.n ? "Frame " + Math.round(f) + " of " + v.g.n + " frames · " + (f / v.g.fps).toFixed(2) + " s" + gapReadout(r, f, v.g) : "";
  if (v.previous) v.previous.disabled = v.near(-1) === null;
  if (v.next) v.next.disabled = v.near(1) === null;
  if (ui.gapNow) ui.gapNow.textContent = gapNow(r, f, v.g);
  if (ui.chartHead && ui.chartAt && v.g.t && v.g.t.curves) { const x = ui.chartAt(f / v.g.fps); ui.chartHead.setAttribute("x1", x); ui.chartHead.setAttribute("x2", x); }   // the chart's axis is time
}
// Playing is one animation loop at a time: starting cancels a loop still queued (a quick Pause then Play), and the loop's first frame only takes its
// timestamp (last = null), so a timestamp from before Play never moves the timeline backwards.
function vstart() { cancelAnimationFrame(raf); last = null; raf = requestAnimationFrame(vtick); }
function vstop() { cancelAnimationFrame(raf); last = null; }
function vtick(ts) {
  const r = vw(); if (!r.play || !ui.v) return;
  const g = ui.v.g, fl = flagTimeline(g, flagsOf(r)).play;   // the timeline frames that show a flagged frame of the run
  r.frame = clampFrame(r.frame + frameStep(last, ts, g.fps, r.speed), timelineEnd(g) + 1);
  if (Number.isFinite(ts)) last = last === null ? ts : Math.max(last, ts);
  if (r.only && fl.length) { if (!fl.includes(Math.floor(r.frame))) { const nx = fl.find((f) => f > r.frame); if (nx !== undefined) r.frame = nx; else if (r.loop) r.frame = fl[0]; else { r.frame = fl[fl.length - 1]; r.play = false; } } }
  else if (r.frame >= timelineEnd(g)) { if (r.loop) r.frame = 0; else { r.frame = timelineEnd(g); r.play = false; } }
  vsync();
  if (r.play) raf = requestAnimationFrame(vtick);
}
// f: a frame of the shared timeline g; a series is read at ITS OWN frame nearest that time (ownSample), so a run at another rate is never read at the wrong
// time, and past its last sample it has no value
const gapNow = (r, f, g) => {
  const s = gapSeries(r.tiles[r.from - 1] || {}) || gapSeries(shownTiles(r).find((tl) => gapSeries(tl)) || {}), v = s ? sampleAt(s.vals, ownSample(g || curGeometry(r), f, s.fps, s.vals.length)) : null;
  return v === null ? "no data" : fmt(v) + " cm";
};
// "Hand gap now: X cm · Worst: Y cm at frame N" for the viewer chosen in "Jump using the flags of"; empty when there is no per-frame gap for it. N is the
// run's own frame; when the viewers run at different rates, the run's own frame now is named too.
// A frame outside a series, or a frame without a finite value, reads "no data": a value is never taken from another frame. Past the series' last sample in
// time it reads "no data" too, and says where its values end.
function gapReadout(r, f, g0) {
  const spec = replaySpec(r), s = spec.perFrame ? gapSeries(r.tiles[r.from - 1] || {}) : null;
  if (!s) return "";   // a metric without per-frame values has no readout
  const g = g0 || curGeometry(r), k = ownAt(g, f, s.fps), mine = g.mixed ? " (Viewer " + r.from + ": its frame " + k + ", " + (k / s.fps).toFixed(2) + " s)" : "";
  const at = ownSample(g, f, s.fps, s.vals.length), last = s.vals.length - 1, past = at === null && k >= 0 && last >= 0 ? ", past its last value at frame " + last + frameTime(g, last, s.fps) : "";
  if (r.replay === "far_human") {
    const d = (i) => { const a = sampleAt(s.vals, i), b = sampleAt(s.hs.values, i); return a === null || b === null ? null : Math.abs(a - b); }, fl = flagsOf(r), now = d(at), worst = fl.worst === null ? null : d(fl.worst);
    return " · Difference from the human now" + mine + ": " + (now === null ? "no data" + past : fmt(now) + " cm") + " · Worst: " + (worst === null ? "no data" : fmt(worst) + " cm at " + frameText(g, fl.worst, s.fps));
  }
  const lim = gapLimit(s.cv, typeById(r.tiles[r.from - 1].type)), w = gapStats(s, lim.cm).worst, now = sampleAt(s.vals, at), worst = w === null ? null : sampleAt(s.vals, w);
  return " · Hand gap now" + mine + ": " + (now === null ? "no data" + past : fmt(now) + " cm") + " · Worst: " + (worst === null ? "no data" : fmt(worst) + " cm at " + frameText(g, w, s.fps));
}

// ---- replay one metric ------------------------------------------------------------------------------------------------------------
function replayCard(r, fl, g0) {
  const g = g0 || curGeometry(r), robots = shownTiles(r).map((tl, i) => [tl, i]).filter(([tl]) => tl.kind === "robot"), ft = flagTimeline(g, fl);
  const jumpTo = (f) => () => { if (f !== null) { r.frame = f; vsync(); } };   // worst / best frame of the focused metric for the viewer chosen below, at its time on the timeline
  // the difference-from-the-human view: each run's curve minus ITS OWN scaled human (runs of one clip may use different height ratios), frame for frame at the run's own rate
  const spec = replaySpec(r), per = spec.perFrame, cvFar = (cv) => ({ ...cv, human_raw: [], human_scaled: { ...cv.human_scaled, values: [] },
    candidates: Object.fromEntries(Object.entries(cv.candidates).map(([k, c]) => { const hs = humanScaledOf(cv, k); return [k, { ...c, human_scaled: { ...hs, values: [] }, values: c.values.map((v, i) => Math.abs(v - hs.values[i])) }]; })) });
  ui.gapNow = h("p", { class: "mono", text: gapNow(r, r.frame, g) });
  const box = (label, k, off) => h("label", { class: "small" }, h("input", { type: "checkbox", checked: r[k], disabled: !!off, title: off || null, onchange: (e) => { r[k] = e.target.checked; vsync(); } }), " " + label);
  const run = anyRun(r.tiles[r.from - 1] || {});
  return h("div", { class: "wcard" }, h("h2", { text: "2 · Replay one metric" }), h("div", { class: "line" }, clipSwitch(),
    h("div", { class: "fld" }, h("label", { text: "Show me where" }), h("select", { "aria-label": "Show me where", onchange: (e) => { r.replay = e.target.value; render(); } },
      replayOptions(r).map((x) => h("option", { value: x.id, selected: x.id === r.replay }, x.label + (x.perFrame ? "" : " (no per-frame values)"))))),
    h("div", { class: "fld" }, h("label", { text: "Jump using the flags of" }), h("select", { "aria-label": "Jump using the flags of", disabled: !robots.length, onchange: (e) => { r.from = Number(e.target.value); render(); } },
      robots.map(([, i]) => h("option", { value: i + 1, selected: i + 1 === r.from }, "Viewer " + (i + 1))))),
    h("button", { disabled: fl.worst === null, onclick: jumpTo(ft.worst) }, "Jump to worst frame"), h("button", { disabled: fl.best === null, onclick: jumpTo(ft.best) }, "Jump to best frame")),
    helpNote("Flagged frames", h("p", { class: "small muted", text: fl.note + (fl.worst !== null ? " Worst frame: " + fl.worst + frameTime(g, fl.worst, fl.fps) + ". Best frame: " + fl.best + frameTime(g, fl.best, fl.fps) + "." : "") })),
    h("div", {}, box("Only play flagged frames", "only"), " ", box("Loop", "loop"), " ", DEMO ? box("Show hand gap on the clip", "showGap") : box("Draw a line between the two wrists", "line", "needs the video panes, which are placeholders")),
    r.replay === "hand_gap" ? h("div", { class: "line" }, h("div", {}, h("span", { class: "small muted", text: "Hand gap now (first robot viewer)" }), ui.gapNow)) : null,
    !per ? h("div", { class: "wcard" }, h("h3", { text: "Per-frame chart" }), h("p", { class: "small muted", text: "No per-frame values for this metric in the demo." }))   // never the hand-gap curve under another metric's name
      : run && run.t.curves ? (st.frame = Math.round(r.frame), st.method = run.col, curveCard(r.replay === "far_human" ? { ...run.t, curves: cvFar(run.t.curves) } : run.t, gapLimit(gapSeries(r.tiles[r.from - 1]).cv, typeById(r.tiles[r.from - 1].type)), r.replay, candKey(run), isRate(g.fps) ? r.frame / g.fps : undefined)) : null);   // the chart marks the viewer's method, its own scaled human and the current frame's time
}

// ---- the metrics summary ----------------------------------------------------------------------------------------------------------
// One column per robot viewer: the value, and met / not met / no line against the lines set on the Rules page. Human viewers are not scored.
function summary(r, ticks) {
  const robots = shownTiles(r).map((tl, i) => ({ tl, i, run: runOf(tl) })).filter((x) => x.tl.kind === "robot" && !isPhysicsTile(x.tl));
  const first = robots.find((x) => x.run), ty = first && typeById(first.tl.type), ticked = ticks || (ty ? tickedFor(ty) : []);
  const res = new Map();   // evaluated once per report: the lines of this type against that report's runs
  const evalFor = (run) => { if (!res.has(run.t)) { const doc = linesDoc(ty), tt = ty.id === run.t.header.scenario ? run.t : { ...run.t, header: { ...run.t.header, scenario: ty.id } }; res.set(run.t, RulesCore.evaluate(doc, tt)); } return res.get(run.t); };
  const tally = (x) => { if (!x.run) return "no data"; const k = evalFor(x.run).counts[x.run.col]; return k.evaluated || k.not_evaluated ? k.met + " of " + k.evaluated + " met" + (k.fails ? ", " + k.fails + " fails" : "") + (k.not_evaluated ? " (" + k.not_evaluated + " not evaluated)" : "") : "no lines"; };
  const groups = CONFIG.bank.groups.filter(([g]) => g !== "physical").map(([gid, title]) => ({ title, rows: ty ? CONFIG.bank.metrics.filter((m) => m.group === gid && ticked.includes(m.scope)).flatMap((m) => rowsFor(m, first.run.t)) : [] })).filter((g) => g.rows.length);
  const cell = (x, row) => {
    if (!x.run) return { v: "no data", n: null, chip: ["todo", "no data"] };
    const mine = allRows(x.run.t).find((y) => y.r.key === row.key), c = mine && mine.r.cells[x.run.col];
    if (!c || !isNum(c)) return { v: c && c.status === "ran" ? "ran" : "no data", n: null, chip: ["todo", "no data"] };
    const line = evalFor(x.run).rows.find((y) => y.rule.metric === row.key), lc = line && line.cells[x.run.col], st0 = lc && lc.status;
    // a line that cannot be evaluated (a share without its complete stored curve) says so with its reason, never "no line"
    return { v: fmt(c.value) + (unitText(row) ? " " + unitText(row) : ""), n: c.value, chip: st0 === "met" ? ["met", "Meets target", "Meets target"] : st0 === "not met" ? ["notmet", "Does not meet target", "Does not meet target"] : st0 === "fails" ? ["fails", "Fails", "Fails: past the hard limit"]
      : st0 === "not evaluated" ? ["todo", "not evaluated", "Not evaluated: " + lc.reason] : ["todo", "no line"] };
  };
  // the whole line as it is judged: its target, the share of the window it must hold for and its hard limit
  const lineText = (row) => { const rule = ty && linesDoc(ty).rules.find((x) => x.metric === row.key); return rule ? RulesCore.WORDS[rule.must_be] + " " + fmt(rule.value.value) + " " + rule.value.unit
    + (rule.share_of_window ? ", for at least " + fmt(rule.share_of_window.value) + "% of the window" : "") + (rule.hard_limit ? "; fails past " + fmt(rule.hard_limit.value) + " " + rule.hard_limit.unit : "") : "no line"; };
  return { robots, groups, tally, cell, ty, evalFor, lineText };
}
// a bank metric's rows in this report: the hand gap is one row per scenario (the type's headline rows that hold numbers), the rest are one row each
function rowsFor(m, t) {
  const rows = allRows(t).filter((y) => y.g !== "success").map((y) => y.r);
  if (m.scope !== "hand_gap") return rows.filter((r) => r.key === m.key);
  const gap = rows.filter((r) => r.key.startsWith("hand_gap") && (HEADLINE[t.header.scenario] || []).includes(r.key));
  return gap.some((r) => r.cells.some(isNum)) ? gap.filter((r) => r.cells.some(isNum)) : gap.slice(0, 1);
}
function summaryPanel(r) {
  const s = summary(r), badge = s.robots.map((x) => s.tally(x).replace(" met", "").replace(/, \d+ fails/, "")).join(" · ") || "no robots";
  if (!r.panel) return h("button", { class: "sidetab", "aria-label": "Open the metrics summary", onclick: () => { r.panel = true; render(); } }, h("b", { text: "Metrics summary" }), h("span", { class: "small muted", text: badge }));
  const style = "grid-template-columns:minmax(0,1.4fr)" + " minmax(0,1fr)".repeat(Math.max(1, s.robots.length));
  return h("div", { class: "wcard" }, h("div", { class: "step" }, h("h2", { text: "3 · Metrics summary" }), h("button", { "aria-label": "Collapse the metrics summary", onclick: () => { r.panel = false; render(); } }, "Collapse")),
    helpNote("Metrics summary", h("p", { class: "small muted", text: "Each viewer's values next to the lines you set on the Rules page. Human mocap viewers are the reference and are not scored." })),
    s.robots.length ? null : h("p", { class: "small", text: "No retargeted robot viewer yet. Choose \"Retargeted robot\" in a viewer to see its metrics here." }),
    s.robots.length ? h("div", { class: "grid small", style }, h("span"), s.robots.map((x) => h("span", {}, h("b", { text: "Viewer " + (x.i + 1) }), h("br"), candName(x.tl.method) + " · " + modeName(x.tl.mode).toLowerCase(), h("br"), s.tally(x)))) : null,
    s.groups.flatMap((g) => [h("p", { class: "glabel", text: g.title }), ...g.rows.map((row) => h("button", { class: "grid row clickable", style, title: "replay this metric", onclick: () => { const id = /^hand_gap/.test(row.metric || row.key) ? "hand_gap" : CONFIG.viewer.replayOf[row.key] || "m:" + (row.metric || row.key); if (replayOptions(r).some((x) => x.id === id)) { r.replay = id; render(); } } },
      h("span", {}, displayName(row), h("br"), h("span", { class: "small muted", text: s.lineText(row) })),
      s.robots.map((x) => { const c = s.cell(x, row); return h("span", {}, h("span", { class: "mono", text: c.v }), " ", st_chip(...c.chip)); })))]),
    h("p", { class: "glabel", text: "Physical (physics runs only)" }), h("p", { class: "small muted", text: DEMO && DEMO.physics ? "Physics runs are scored in their own cards below the replay: fall, tracking error, contacts and effort." : "Placeholder: no physics results exist yet, so nothing is shown here." }));
}

// ---- the tab ----------------------------------------------------------------------------------------------------------------------
function renderViewer() {
  const r = vw(); { const o = replayOptions(r); if (!o.some((x) => x.id === r.replay)) r.replay = o[0].id; }
  const g = geometry(r), fl = flagsOf(r);
  ui = {};
  const setup = h("div", { class: "wcard" }, h("div", { class: "line" },
    h("div", { class: "fld" }, h("span", { text: "How many viewers" }), h("div", { class: "btns", role: "group", "aria-label": "How many viewers" }, VIEWER_COUNTS.map((n) => h("button", { "aria-pressed": String(r.count === n), onclick: () => { r.count = n; if (r.from > n) r.from = 2; render(); } }, String(n))))),
    h("label", { class: "small" }, h("input", { type: "checkbox", checked: true, disabled: true, title: "one timeline drives every viewer for now" }), " Keep all viewers on the same frame")),
    helpNote("Viewer setup", h("p", { class: "small muted", text: DEMO && DEMO.physics ? ((DEMO.text && DEMO.text.viewerIntro) || "Saved runs in the InteractionBench viewer") + " (" + DEMO.viewer3d.label + "): the kinematic reference and the simulator runs. Choose Retargeting and Physics for a viewer with Edit; a choice without data is disabled and says why." : "Start each viewer by choosing its type. Methods: GMR and OmniRetarget for now. Modes: only kinematic replay has results. Policy names are examples: no policy list exists in the repo." })));
  const watch = h("div", { class: "wcard" }, h("h2", { text: "1 · Watch" }), h("div", { class: "vgrid" }, shownTiles(r).map((_, i) => tileView(r, i))), timeline(r, g, fl));
  const t = (shownTiles(r).map(runOf).find(Boolean) || {}).t;
  const out = h("div", {}, h("h1", { text: "Viewer" }), failBanner(r, g), helpNote("Viewer", h("p", { class: "small muted", text: "Watch one or more runs side by side, then compare their metrics. Each viewer has its own source, type, clip, retargeting method, mode and policy." })),
    setup, h("div", { class: "vlayout" }, watch, summaryPanel(r)), replayCard(r, fl, g), ...(DEMO && DEMO.physics ? physicsCards(r) : []),
    t ? h("details", { class: "card" }, h("summary", { text: "Report details (from report.json)" }), headerBlock(t), checksLine(t), warningsBlock(t)) : null,
    h("div", { class: "nav" }, h("button", { onclick: () => { location.hash = "#rules"; } }, "Back"), h("button", { class: "primary", onclick: () => { location.hash = "#results"; } }, "Next: see results")));
  vsync();
  if (r.play) vstart();
  return out;
}
