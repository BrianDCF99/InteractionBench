"use strict";
// Pure state and helpers: no DOM. Config and data come from config.js / data.js (built by tools/build_metrics_page.py).
const CONFIG = Object.assign({}, window.EM_CONFIG.theme, window.EM_CONFIG.tabs, window.EM_CONFIG.metrics, { viewer: window.EM_CONFIG.viewer });
const HEADLINE = CONFIG.headline;   // page-side headline rows (registry keys) per interaction type: config/metrics.json
const DATA = window.EM_DATA.data;
const DEMO = window.EM_DEMO || null;   // set only in the demo build (demo.js): the menus are narrowed to configs/demo.yaml
// The results page of `interactionbench results` sets DEMO.mode = "results": its runs come from saved outcomes, and the Library and
// Rules keep their full menus (your interaction types, your metrics file, the full pass/fail editor) instead of the demo's narrowed ones.
const DEMO_MENUS = !!(DEMO && DEMO.mode !== "results");
// The results page is the one page whose server computes evaluations again (Rules: Apply); everywhere else the Rules tab writes files only.
const RESULTS_PAGE = !!(DEMO && DEMO.mode === "results");
const BUILDER_SPEC = window.EM_DATA.spec;
const PRESETS = window.EM_DATA.presets;   // web/presets/*.json, embedded at build time

const st = { rules: {}, rulesErr: [], rulesNote: "", clip: null, method: 0, frame: 0, play: false, speed: 1, all: false, focus: null, applied: null, applying: false, type: null, add: null };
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
const dirText = (r) => (r.better === "lower" || r.better === "higher" ? r.better + " is better" : "");
const unitText = (r) => (r.unit && r.unit !== "bool" ? r.unit : "");
const isNum = (c) => c.status === "ok" && typeof c.value === "number";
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
const ownFrameAt = (f, tf, fps) => { const g = Number.isFinite(f) ? Math.round(f) : 0; return sameRate(tf, fps) ? g : Math.round((g / tf) * fps); };
// A run of n frames at rate fps covers the timeline up to the time of its last sample, (n - 1) / fps, and no further. The timeline shows that last sample at its
// own frame nearest that time, round((n - 1) / fps * tf) (as sharedTimeline sizes the timeline and timelineFrame places every frame of a run); every later
// timeline frame is past the run's end, however the run's nearest frame rounds there. So a 16-frame 15 fps run (last sample 1.0 s) on a 60 fps timeline ends
// after timeline frame 60: at frame 61 (1.0167 s) it is past its end although round(1.0167 × 15) is its last frame 15, and it never reads that frame's
// measurement for another half of its own frame. With one rate this is the run's last frame itself.
const lastShown = (tf, fps, n) => { const top = Math.max(0, (Number.isFinite(n) ? n : 1) - 1); return sameRate(tf, fps) ? top : Math.round((top / fps) * tf); };
// the same for a picture: {k: the frame to show (0 to n - 1; a run that ended keeps its last frame), raw: unclamped, ended: the time is past its last sample}
const ownFrame = (f, tf, fps, n) => {
  const g = Number.isFinite(f) ? Math.round(f) : 0, raw = ownFrameAt(f, tf, fps), top = Math.max(0, (Number.isFinite(n) ? n : 1) - 1);
  return { k: Math.min(Math.max(0, raw), top), raw, ended: g > lastShown(tf, fps, n) };
};
// timeline frame f as the frame of a series of n samples at rate fps, or null where the series has no sample at that time (before it, or past its last one):
// a value there reads "no data", never the nearest sample's
const ownSampleAt = (f, tf, fps, n) => { const o = ownFrame(f, tf, fps, n); return o.ended || o.raw < 0 ? null : o.raw; };
// a run's own frame k (rate fps) as the nearest frame of a timeline at rate tf with n frames
const timelineFrame = (k, fps, tf, n) => clampFrame(sameRate(tf, fps) ? Math.round(k) : Math.round((k / fps) * tf), n);
// the timeline that shows runs of {fps, n} timings: its rate (the highest; of timings at that one rate, the first listed, so a run's report comes before a
// pane's rounded index) and its frame count (it covers the longest run, last frame at (n - 1) / fps). mixed: the timings are not all at one rate.
function sharedTimeline(timings) {
  const ok = timings.filter((x) => x && isRate(x.fps) && Number.isInteger(x.n) && x.n > 0);
  if (!ok.length) return null;
  const tf = ok.reduce((b, x) => (b === null || (x.fps > b && !sameRate(x.fps, b)) ? x.fps : b), null);
  return { fps: tf, n: Math.max(...ok.map((x) => (sameRate(x.fps, tf) ? x.n : Math.round(((x.n - 1) / x.fps) * tf) + 1))), mixed: ok.some((x) => !sameRate(x.fps, tf)) };
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = { panelOf, phaseAt, fmt, HEADLINE, CONFIG, sharedFrames, clampFrame, sampleAt, frameStep, isRate, sameRate, ownFrameAt, ownFrame, timelineFrame, sharedTimeline, lastShown, ownSampleAt };
}
