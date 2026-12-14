"use strict";
// Pure state and helpers: no DOM. Config and data come from config.js / data.js (built by tools/build_metrics_page.py).
const CONFIG = Object.assign({}, window.EM_CONFIG.theme, window.EM_CONFIG.tabs, window.EM_CONFIG.metrics, { viewer: window.EM_CONFIG.viewer });
const HEADLINE = CONFIG.headline;   // page-side headline rows (registry keys) per interaction type: config/metrics.json
// The versions of the data before any script reads it (js/00_schemas.js, evalkit/schemas.py): data of another schema or a newer version is not read;
// the page says why instead (90_main.js). A page without data has nothing to check.
const DATA_PROBLEM = window.EM_DATA.data == null ? null : SchemaCore.pageProblem(window.EM_DATA.data, window.EM_DEMO || null);
const DATA = DATA_PROBLEM ? null : window.EM_DATA.data;
const DEMO = window.EM_DEMO || null;   // set only in the demo build (demo.js): the menus are narrowed to configs/demo.yaml
// The results page of `interactionbench results` sets DEMO.mode = "results": its runs come from saved outcomes, and the Library and
// Rules keep their full menus (your interaction types, your metrics file, the full pass/fail editor) instead of the demo's narrowed ones.
const DEMO_MENUS = !!(DEMO && DEMO.mode !== "results");
// The results page is the one page whose server computes evaluations again (Rules: Apply); everywhere else the Rules tab writes files only.
const RESULTS_PAGE = !!(DEMO && DEMO.mode === "results");
const BUILDER_SPEC = window.EM_DATA.spec;
const PRESETS = window.EM_DATA.presets;   // web/presets/*.json, embedded at build time

const st = { fall: { rule: "A", pelvis: "", min: "", force: "" }, rules: {}, rulesErr: [], rulesNote: "", clip: null, method: 0, frame: 0, play: false, speed: 1, all: false, focus: null, applied: null, applying: false, type: null, add: null };
const CURVE_KEYS = CONFIG.curveKeys;   // rows that have an exported per-frame curve (handshake hand gap)
let ui = {}, raf = 0, last = 0;

// ---- pure helpers (also exported for the node test) -------------------------------------------------
const liveTables = () => (DATA ? DATA.tables.map((t) => (st.applied && st.applied.clip === t.clip_id ? st.applied.table : t)) : []);
const shown = () => liveTables().filter((t) => CONFIG.scenarios[t.header && t.header.scenario]);
const tableOf = (id) => shown().find((t) => t.clip_id === id);
const cur = () => tableOf(st.clip);
const headlineKeys = (t) => HEADLINE[t.header.scenario] || [];
const candName = (c) => CONFIG.names[c] || c;
const candColor = (c) => CONFIG.colors[c] || CONFIG.colors.other;
const candidateList = (cs) => cs.map(candName).join(", ");
const allRows = (t) => t.groups.flatMap((g) => g.rows.map((r) => ({ g: g.group, r })));
const rowId = (r) => r.key + "|" + r.name;
const displayName = (r) => (DATA && DATA.labels && DATA.labels[r.key]) || r.label || r.name;
function fmt(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "n/a";   // a missing or non-finite value is never formatted as a number (and never throws)
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a >= 1e5 || a < 1e-3 ? v.toPrecision(3) : String(Number(v.toPrecision(3)));
}
const dirText = (r) => (r.better === "lower" || r.better === "higher" ? "registry convention: " + r.better + " reads as closer to the human; your line decides" : "");
const unitText = (r) => (r.unit && r.unit !== "bool" ? r.unit : "");
const isNum = (c) => c.status === "ok" && typeof c.value === "number";
// the thresholds that decide the fall time of a physics block, by the rule in force (an older block without rule_selected used rule A at the shipped numbers)
function fallKeysFor(b) {
  const sel = b.fall && b.fall.rule_selected, T = b.thresholds || {};
  if (!sel || (sel.rule === "A" && sel.is_default)) return ["fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s"];
  if (sel.rule === "C") return ["fall.rule", "fall.rule_c.height_error_m", "fall.rule_c.rotation_error_rad"];
  if (sel.rule === "custom") return ["fall.rule", ...["fall.custom.pelvis_z_m", "fall.custom.min_duration_s", "fall.custom.torso_force_n"].filter((k) => k in T)];
  return ["fall.rule", "fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s"];
}

// ---- the viewer's distance line: what the page tells the Godot viewer (window.ibViewer.setMeasure), pure so a test can run it ----------------------------------
// The point is the one the report measured at (meta.hand_gap_point): "wrist origin" -> wrist, "palm point" -> palm, anything else (a hand body) has no line. The reader's target is
// drawn as a neutral tick; only the reader's own target is ever used, never the tool's default verdict. The label is rounded the way the chart's stored series is.
const measurePointOf = (short) => (short === "wrist origin" ? "wrist" : short === "palm point" ? "palm" : null);
const seriesDecimals = (vals) => Math.min(6, Math.max(0, ...(vals || []).map((v) => { const s = String(v), i = s.indexOf("."); return i < 0 || /e/i.test(s) ? 0 : s.length - i - 1; })));
const readerThresholdCm = (lim) => (lim && lim.src === "your passing target" ? lim.cm : null);
const nn = (v) => (v === undefined || v === null ? null : v);
function measureConfig(o) {
  return { show: !!o.show && nn(o.point) !== null, scenario: o.scenario === "hug" ? "hug" : "handshake", point: o.point || "wrist", threshold_cm: nn(o.thresholdCm), fall_frame: nn(o.fallFrame),
    round_decimals: seriesDecimals(o.vals) };
}

// ---- thresholds: the basis and the origin the report recorded for each threshold (meta.thresholds, attached to the table as table.thresholds by evalkit/page_data.py) ----
// A value is shown the way evalkit.thresholds.format_value writes it (30.0 -> "30"); the metric -> thresholds table is DATA.threshold_map, the one in evalkit.thresholds.
const fmtThr = (v) => (Array.isArray(v) ? "[" + v.map(fmtThr).join(", ") + "]" : typeof v === "number" && Number.isInteger(v) ? String(v) : String(v));
const thrValue = (e) => fmtThr(e.value) + (e.unit ? " " + e.unit : "");
const originText = (o) => (!o ? "origin not recorded"
  : o.kind === "default" ? "shipped default: " + o.file + " (sha256 " + String(o.sha256).slice(0, 12) + ")"
  : "user value: " + o.from + (o.file ? " (" + o.file + ")" : "") + (o.equals_shipped_default === true ? "; equals the shipped default" : ""));
function thresholdKeysFor(metricKey, thresholds, map) {
  const out = [];
  for (const k of (map || {})[metricKey] || []) {
    if (k === "window") out.push("trigger.tau_m", "trigger.k_frames", "trigger.margin_m");
    else if (k === "success.*") out.push(...Object.keys(thresholds).filter((x) => x.startsWith("success.")));
    else out.push(k);
  }
  return out.filter((k) => thresholds && k in thresholds);
}
// [threshold, basis, origin] texts for one metric, item by item, as the CSV exports write them (same as evalkit.thresholds.describe_for_metric)
function describeThresholds(metricKey, thresholds, map) {
  if (!(metricKey in (map || {}))) return ["", "", ""];
  if (!thresholds) return ["not recorded", "not recorded", "not recorded"];
  const ks = thresholdKeysFor(metricKey, thresholds, map);
  return [ks.map((k) => k + "=" + thrValue(thresholds[k])).join("; "), ks.map((k) => thresholds[k].basis).join("; "), ks.map((k) => thresholds[k].origin.kind).join("; ")];
}
// One chart panel per metric: bars scaled from zero to the larger value in THIS panel only.
function panelOf(t, r, sel, dup) {
  const vmax = Math.max(0, ...r.cells.filter(isNum).map((c) => Math.abs(c.value)));
  const bars = r.cells.map((c, i) => {
    const cand = t.columns[i], base = { cand, selected: i === sel, degenerate: !!c.degenerate };
    if (isNum(c)) {
      return { ...base, kind: c.value === 0 ? "dot" : "bar", value: c.value, frac: vmax ? Math.abs(c.value) / vmax : 0,
               title: r.key + ": " + String(c.value) };
    }
    return { ...base, kind: c.status === "ran" ? "ran" : "na", value: null, reason: c.reason || "", title: r.key + ": " + (c.status === "ran" ? "ran" : "n/a") + (c.reason ? " (" + c.reason + ")" : "") };
  });
  return { key: r.key, name: displayName(r), unit: unitText(r), better: dirText(r), dupOf: dup[rowId(r)] || null,
           headline: headlineKeys(t).includes(r.key), degenerate: bars.some((b) => b.degenerate), bars };
}
function phaseAt(t, wins) {
  for (const w of wins) {
    if (t >= w.start_s && t < w.end_s) {
      if (w.hold_start_s != null && t >= w.hold_end_s) return "release";
      if (w.hold_start_s != null && t >= w.hold_start_s) return "hold";
      return "contact";
    }
  }
  return !wins.length || wins.some((w) => t < w.start_s) ? "approach" : "release";
}
const sharedFrames = (share, W) => Math.floor((share * W + 99) / 100);   // rounded UP: "at least" the share
// The shared timeline's frame: a finite number from 0 to the last frame (n - 1), whatever moved it (a stale animation timestamp, a jump, a speed of 0).
const clampFrame = (f, n) => { const top = Number.isFinite(n) && n > 1 ? n - 1 : 0; return Number.isFinite(f) ? Math.min(Math.max(0, f), top) : 0; };
// The sample of a per-frame series at frame f, or null when the series has no finite value there (before 0, past its end, a gap): never a neighbour's value.
const sampleAt = (vals, f) => (vals && Number.isInteger(f) && f >= 0 && f < vals.length && typeof vals[f] === "number" && Number.isFinite(vals[f]) ? vals[f] : null);
// How far the timeline moves between two animation frames: never backwards (an animation timestamp can be older than the moment Play was pressed),
// nothing on the first frame of a loop (prev === null), nothing when a timestamp or the rate is not a finite number.
const frameStep = (prev, ts, fps, speed) => { if (prev === null || !Number.isFinite(prev) || !Number.isFinite(ts)) return 0; const d = (Math.max(0, ts - prev) / 1000) * fps * speed; return Number.isFinite(d) && d > 0 ? d : 0; };
// ---- one shared timeline for runs at their own frame rates ----------------------------------------
// Frame k of a run is at time k / fps (its own rate: evaluations of one clip may be made at different rates, and each keeps its own). The shared timeline is
// a grid of frames at one rate (`tf`, the highest rate of the shown runs, so no shown run skips a recorded frame); a run shows its own RECORDED frame
// nearest the timeline's time, round(t * fps): no frame is made up, and no value is interpolated. With equal rates every mapping is the identity.
const isRate = (v) => typeof v === "number" && Number.isFinite(v) && v > 0;
// Two rates are one rate when they agree to the precision a rate is stored with: a run's report keeps 29.99999940000001 where its rendered-frame index keeps
// 29.999999 (6 decimals), and that difference is how the number was written, not another rate. Rates that really differ (30 and 29.97, 30 and 15) do not
// agree to a millionth. An unknown rate (not a number) is no evidence of another rate.
const RATE_TOLERANCE = 1e-6;
const sameRate = (a, b) => !isRate(a) || !isRate(b) || Math.abs(a - b) <= RATE_TOLERANCE * Math.max(1, a, b);
// the run's own frame nearest timeline frame f, unclamped: below 0 or past the run's last frame there is no sample (a value reads "no data")
const ownFrameAt = (f, tf, fps) => { const g = Number.isFinite(f) ? f : 0; return sameRate(tf, fps) ? Math.round(g) : Math.round((g / tf) * fps); };
// Coverage ends at the exact time of the final native sample. Only floating-point noise is tolerated;
// a nearby shared tick after the endpoint is not another recorded measurement.
const lastShown = (tf, fps, n) => { const top = Math.max(0, (Number.isFinite(n) ? n : 1) - 1); return sameRate(tf, fps) ? top : (top / fps) * tf; };
// the same for a picture: {k: the frame to show (0 to n - 1; a run that ended keeps its last frame), raw: unclamped, ended: the time is past its last sample}
const ownFrame = (f, tf, fps, n) => {
  const g = Number.isFinite(f) ? f : 0, raw = ownFrameAt(f, tf, fps), top = Math.max(0, (Number.isFinite(n) ? n : 1) - 1);
  return { k: Math.min(Math.max(0, raw), top), raw, ended: g > lastShown(tf, fps, n) + 1e-6 * Math.max(1, Math.abs(g)) };
};
// timeline frame f as the frame of a series of n samples at rate fps, or null where the series has no sample at that time (before it, or past its last one):
// a value there reads "no data", never the nearest sample's
const ownSampleAt = (f, tf, fps, n) => { const o = ownFrame(f, tf, fps, n); return o.ended || o.raw < 0 ? null : o.raw; };
// a run's own frame k (rate fps) as the nearest frame of a timeline at rate tf with n frames
const timelineFrame = (k, fps, tf, n) => { const t = sameRate(tf, fps) ? k : (k / fps) * tf, near = Math.round(t); return clampFrame(Math.abs(t - near) <= 1e-6 * Math.max(1, Math.abs(t)) ? near : t, n); };
// the timeline that shows runs of {fps, n} timings: its rate (the highest; of timings at that one rate, the first listed, so a run's report comes before a
// pane's rounded index) and its frame count (it covers the longest run, last frame at (n - 1) / fps). mixed: the timings are not all at one rate.
function sharedTimeline(timings) {
  const ok = timings.filter((x) => x && isRate(x.fps) && Number.isInteger(x.n) && x.n > 0);
  if (!ok.length) return null;
  const tf = ok.reduce((b, x) => (b === null || (x.fps > b && !sameRate(x.fps, b)) ? x.fps : b), null);
  return { fps: tf, n: Math.max(...ok.map((x) => (sameRate(x.fps, tf) ? x.n : Math.ceil(((x.n - 1) / x.fps) * tf - 1e-6) + 1))), mixed: ok.some((x) => !sameRate(x.fps, tf)) };
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = { panelOf, phaseAt, fmt, HEADLINE, CONFIG, sharedFrames, clampFrame, sampleAt, frameStep, isRate, sameRate, ownFrameAt, ownFrame, timelineFrame, sharedTimeline, lastShown, ownSampleAt, describeThresholds, thrValue, originText, measureConfig, measurePointOf, seriesDecimals, readerThresholdCm };
}
