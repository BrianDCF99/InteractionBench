"use strict";
// ---- viewer ----------------------------------------------------------------------------------------
function bands(head) {
  const T = head.n_frames / head.fps, s = h("div", { class: "strip", role: "img", "aria-label": "Scored window and hold" });
  for (const w of head.windows) {
    s.append(h("div", { class: "win", title: "scored window", style: "left:" + (100 * w.start_s / T) + "%;width:" + (100 * (w.end_s - w.start_s) / T) + "%" }));
    if (w.hold_start_s != null) s.append(h("div", { class: "hold", title: "hold", style: "left:" + (100 * w.hold_start_s / T) + "%;width:" + (100 * (w.hold_end_s - w.hold_start_s) / T) + "%" }));
  }
  return s;
}
// ---- focus mode: the exported gap curves as an inline-SVG line chart -------------------------------------
// The candidates the chart draws. Brian's build: the kinematic curve of the method of every shown viewer of this clip, and for every shown physics viewer its own
// physics curve ("<method>_physics_<controller>") with its first fall; everything else is left out, so a choice on the viewers changes the chart. Other builds: every method with a curve.
const candLabels = (t) => {
  const cv = t.curves, cols = t.columns.filter((c) => cv.candidates[c]);
  if (!(DEMO && DEMO.physics)) return cols;
  const tiles = shownTiles(vw()).filter((tl) => tl.kind === "robot" && tl.clip === t.clip_id), keys = [];
  tiles.forEach((tl) => { if (!keys.includes(tl.method)) keys.push(tl.method); });
  tiles.filter((tl) => tl.mode !== "kinematic").forEach((tl) => { const k = tl.method + "_physics_" + tl.mode; if (!keys.includes(k)) keys.push(k); });
  const got = keys.filter((k) => cv.candidates[k]);
  return got.length ? got : cols;
};
const CH = { W: 640, H: 236, L: (window.EM_DEMO && window.EM_DEMO.viewer && window.EM_DEMO.viewer.chartLeft) || 84, R: 10, T: 14, B: 34, ROW: 10 };   // L: room for the full method names in the rows; B: the time labels sit below the rows
// The scaled human a run is compared with: the run's own when its candidate carries one (an InteractionBench evaluation set combines evaluations that may use
// different height ratios, so each candidate keeps its evaluation's series: interactionbench/evaluation/curves.py), else the curves' shared one (a single export).
const humanScaledOf = (cv, key) => (key && cv.candidates[key] && cv.candidates[key].human_scaled) || cv.human_scaled;
// The frame rate of one series of the curves. A candidate keeps its own evaluation's rate (`fps`, added when an evaluation set combines evaluations made at
// different rates: interactionbench/evaluation/curves.py); a candidate without one, the human series and a single export are at the curves' own rate.
const curveFps = (cv, key) => { const c = key && cv.candidates[key]; return c && isRate(c.fps) ? c.fps : cv.fps; };
// the rate of the scaled human a run is compared with: its candidate's own series is at that candidate's rate, the shared one at the curves' rate
const humanScaledFps = (cv, key) => (key && cv.candidates[key] && cv.candidates[key].human_scaled ? curveFps(cv, key) : cv.fps);
// thr: the flag distance to keep on the plot (undefined = the curve's own, null = none, as for the difference-from-the-human view). hs: the scaled human drawn (default: the shared one), at rate hsFps.
// The horizontal axis is time: every series is drawn at its own frame rate (frame i at i / fps), so runs evaluated at different rates line up; with one rate it
// is the frame axis it always was. The vertical axis fits the interaction window (the first window start to the last window end of the shown runs, in seconds):
// before it the people are far apart and the curve would squash the part that matters.
function chartScale(t, thr, hard, hs, hsFps) {
  const cv = t.curves, labels = candLabels(t), scaled = (hs || cv.human_scaled).values, sf = isRate(hsFps) ? hsFps : cv.fps;
  const series = [[cv.human_raw, cv.fps], [scaled, sf], ...labels.map((c) => [cv.candidates[c].values, curveFps(cv, c)])], drawn = [series[0], ...series.slice(2)];
  const N = Math.max(cv.human_raw.length, ...labels.map((c) => cv.candidates[c].values.length));
  const T = Math.max(0, ...drawn.map(([v, fps]) => (v.length - 1) / fps)), end = Math.max(0, ...drawn.map(([v, fps]) => v.length / fps));
  const win = labels.flatMap((c) => (cv.candidates[c].windows || []).map((w) => [w[0], w[1], curveFps(cv, c)]));
  const a = win.length ? Math.min(...win.map((w) => w[0] / w[2])) : 0, b = win.length ? Math.max(...win.map((w) => w[1] / w[2])) : end;
  const top = (fit) => { const s = (arr, fps) => (fit ? arr.filter((_, i) => i / fps >= a && i / fps < b) : arr); return Math.max(...(thr === null ? [] : [thr === undefined ? cv.threshold_cm : thr]), ...(hard == null ? [] : [hard]), ...series.flatMap(([v, fps]) => s(v, fps))); };
  // the distinct rates of the drawn series (00_core.js sameRate: one rate written with more or fewer decimals is one rate)
  const full = top(false), fit = top(true), whole = a === 0 && b >= end, rates = series.filter(([v]) => v.length).map(([, fps]) => fps).reduce((u, r) => (u.some((x) => sameRate(x, r)) ? u : [...u, r]), []);
  // one rate: the window in frames, as before; runs at different rates: in seconds
  const frames = rates.length <= 1 ? [Math.round(a * (rates[0] || cv.fps)), Math.round(b * (rates[0] || cv.fps))] : null;
  return { labels, N, T, fps: rates.length === 1 ? rates[0] : cv.fps, ymax: (whole ? full : fit) * 1.08, plotH: CH.H - CH.T - CH.B - labels.length * CH.ROW, fitted: !whole && fit < full * 0.98, win: frames, winS: [a, b], mixed: rates.length > 1 };
}
// the x of time s (seconds) on a chart of scale sc
const chartXt = (sc, s) => CH.L + (CH.W - CH.L - CH.R) * s / (sc.T > 0 ? sc.T : 1 / sc.fps);
// the x of frame f of a series at rate fps (default: the curves' own rate)
const chartX = (t, f, fps) => chartXt(chartScale(t), f / (isRate(fps) ? fps : t.curves.fps));
function poly(t, vals, style, sc0, from, fps) {   // sc0: the scale the card was drawn with (so the curves and the lines share one axis); from: index of vals[0]; fps: the series' own rate
  const sc = sc0 || chartScale(t), r = isRate(fps) ? fps : t.curves.fps, pts = vals.map((v, i) => chartXt(sc, (i + (from || 0)) / r).toFixed(1) + "," + (CH.T + sc.plotH * (1 - v / sc.ymax)).toFixed(1)).join(" ");
  return sv("polyline", { points: pts, fill: "none", style });
}
// The styles of the chart: the plot AND its legend draw from these, so the two cannot drift apart.
const GAP_STYLE = {
  humanRaw: "stroke:var(--muted);stroke-width:1.5;stroke-dasharray:6 4", humanScaled: "stroke:var(--muted);stroke-width:1.5;stroke-dasharray:1 4;stroke-linecap:round",
  threshold: "stroke:var(--amber-fg);stroke-width:1.5;stroke-dasharray:2 3", cursor: "stroke:var(--fg);stroke-width:1.5",
  limit: "stroke:#b3261e;stroke-width:1.5;stroke-dasharray:7 3", fall: "stroke:#b3261e;stroke-width:1.5;stroke-dasharray:3 3", fallFill: "rgba(179,38,30,.07)", failSeg: "stroke:#b3261e;stroke-width:3.5;stroke-linecap:round",
  windowFill: "rgba(55,138,221,.18)", holdFill: "rgba(216,90,48,.2)", robot: (col, selected) => "stroke:" + col + ";stroke-width:2" + (selected ? "" : ";opacity:.6"),
};
// the one sentence for what is flagged; the replay panel's "Flagged:" line and the chart legend both use it
const flagText = (lim) => "the hand gap is above " + fmt(lim.cm) + " cm (" + lim.src + ")";
function runsOf(bools) {   // [start, end) runs of true
  const out = []; let a = null;
  bools.forEach((b, i) => { if (b && a === null) a = i; if ((!b || i === bools.length - 1) && a !== null) { out.push([a, b ? i + 1 : i]); a = null; } });
  return out;
}
function runsUnder(vals, thr) {
  const out = []; let a = null;
  vals.forEach((v, i) => { if (v < thr && a === null) a = i; if ((v >= thr || i === vals.length - 1) && a !== null) { out.push([a, v < thr ? i + 1 : i]); a = null; } });
  return out;
}
// lim: {cm, src} the flag distance in use (gapLimit in 32_viewer_page.js): your passing target when you set one, else the curve's own default. The curve values are
// precomputed (tools/export_gap_curves.py); the line, its label, the rows under the plot and the flags are drawn from those values in the page.
// key: the candidate of the run the chart is for (the viewer chosen for the flags); its own scaled human is drawn and named in the legend.
// at: the time of the shared timeline's current frame, in seconds (default: frame st.frame at the curves' rate).
function curveCard(t, lim, mode, key, at) {
  const own = key && t.curves.candidates[key];
  if (own) t = { ...t, thresholds: (t.thresholds_by_column || {})[key] || t.thresholds, curves: { ...t.curves, ...Object.fromEntries(["threshold_cm", "threshold_source", "rule", "metric"].filter((k) => k in own).map((k) => [k, own[k]])) } };
  const far = mode === "far_human";   // the difference-from-the-human view: no threshold, no human curves
  const cv = t.curves, hs = humanScaledOf(cv, key), hsFps = humanScaledFps(cv, key), thr = lim ? lim.cm : cv.threshold_cm, srcWord = lim ? lim.src : "stored default", hard = !far && lim && lim.hard != null ? lim.hard : null, sc = chartScale(t, far ? null : thr, hard, hs, hsFps), y = (v) => CH.T + sc.plotH * (1 - v / sc.ymax), xs = (s) => chartXt(sc, s);
  const svg = sv("svg", { viewBox: "0 0 " + CH.W + " " + CH.H, role: "img", "aria-label": far ? "Difference from the human's hand gap per frame, cm" : "Hand gap per frame, cm", style: "width:100%;height:auto" });
  const plot = sv("g", { "clip-path": "url(#gapclip)" });   // curves above the fitted axis are cut off at the top of the plot
  svg.append(sv("defs", {}, sv("clipPath", { id: "gapclip" }, sv("rect", { x: CH.L, y: CH.T, width: CH.W - CH.L - CH.R, height: sc.plotH }))));
  const sel = t.columns[st.method], selKey = cv.candidates[sel] ? sel : Object.keys(cv.candidates)[0], selWin = cv.candidates[selKey].windows, selFps = curveFps(cv, selKey);
  selWin.forEach((w) => svg.append(sv("rect", { x: xs(w[0] / selFps), y: CH.T, width: xs(w[1] / selFps) - xs(w[0] / selFps), height: sc.plotH, fill: GAP_STYLE.windowFill }, sv("title", { text: "scored window" }))));
  t.header.windows.forEach((w) => { if (w.hold_start_s != null) svg.append(sv("rect", { x: xs(w.hold_start_s), y: CH.T, width: xs(w.hold_end_s) - xs(w.hold_start_s), height: sc.plotH, fill: GAP_STYLE.holdFill }, sv("title", { text: "hold" }))); });
  const falls = sc.labels.filter((c) => cv.candidates[c].fall_s != null).map((c) => ({ c, x: xs(cv.candidates[c].fall_s) }));   // a physics run that fell: the first fall time (either robot), in seconds
  falls.forEach(({ c, x }) => svg.append(sv("rect", { x, y: CH.T, width: Math.max(0, CH.W - CH.R - x), height: sc.plotH, fill: GAP_STYLE.fallFill }, sv("title", { text: "after the first fall of the physics run" })),
    sv("line", { x1: x, x2: x, y1: CH.T, y2: CH.T + sc.plotH, style: GAP_STYLE.fall }, sv("title", { text: "first fall " + fmt(cv.candidates[c].fall_s) + " s" })),
    sv("text", { class: "cand", x: x + 4, y: CH.T + 22, fill: "#b3261e", text: "first fall " + fmt(cv.candidates[c].fall_s) + " s (" + candName(c) + ")" })));
  svg.append(sv("line", { class: "axis", x1: CH.L, x2: CH.W - CH.R, y1: y(0), y2: y(0) }), sv("line", { class: "axis", x1: CH.L, x2: CH.L, y1: CH.T, y2: y(0) }),
    sv("text", { class: "cand", x: CH.L - 4, y: y(0) + 3, "text-anchor": "end", text: "0" }), sv("text", { class: "cand", x: CH.L - 4, y: CH.T + 8, "text-anchor": "end", text: fmt(sc.ymax) + " cm" }),
    sv("text", { class: "cand", x: CH.L, y: CH.H - 6, text: "0 s" }), sv("text", { class: "cand", x: CH.W - CH.R, y: CH.H - 6, "text-anchor": "end", text: sc.T.toFixed(2) + " s" }));
  if (!far) svg.append(sv("line", { x1: CH.L, x2: CH.W - CH.R, y1: y(thr), y2: y(thr), style: GAP_STYLE.threshold }, sv("title", { text: "threshold " + fmt(thr) + " cm: " + (lim && lim.src === "your passing target" ? "your passing target" : cv.threshold_source) })),
    sv("text", { class: "cand", x: CH.L + 6, y: y(thr) - 3, text: "threshold " + fmt(thr) + " cm" + (lim && lim.src === "your passing target" ? " (your target)" : "") }));   // short on the plot; the legend says where it comes from
  if (hard !== null) svg.append(sv("line", { x1: CH.L, x2: CH.W - CH.R, y1: y(hard), y2: y(hard), style: GAP_STYLE.limit }, sv("title", { text: "hard limit " + fmt(hard) + " cm: past it the clip fails" })),
    sv("text", { class: "cand", x: CH.W - CH.R - 2, y: y(hard) - 3, "text-anchor": "end", fill: "#b3261e", text: "hard limit " + fmt(hard) + " cm (fails past this)" }));
  if (!far) plot.append(poly(t, cv.human_raw, GAP_STYLE.humanRaw, sc, 0, cv.fps), poly(t, hs.values, GAP_STYLE.humanScaled, sc, 0, hsFps));
  sc.labels.forEach((c, k) => {
    const cd = cv.candidates[c], col = candColor(c), vals = cd.values, fc = curveFps(cv, c);   // every frame number of this candidate is its own, at its own rate
    plot.append(poly(t, vals, GAP_STYLE.robot(col, c === sel), sc, 0, fc));
    if (hard !== null) runsOf(vals.map((v, f) => v > hard && cd.windows.some((w) => f >= w[0] && f < w[1]))).forEach(([a, b]) => plot.append(poly(t, vals.slice(Math.max(0, a - 1), b), GAP_STYLE.failSeg, sc, Math.max(0, a - 1), fc)));   // the frames past the hard limit, in red on the curve
    let best = null;
    cd.windows.forEach((w) => { for (let i = w[0]; i < Math.min(w[1], vals.length); i++) { if (best === null || vals[i] < vals[best]) best = i; } });
    if (best !== null) svg.append(sv("circle", { cx: xs(best / fc), cy: y(vals[best]), r: 4, fill: col, stroke: "var(--card)", "stroke-width": 1.5 }, sv("title", { text: candName(c) + " closest frame " + best + (sc.mixed ? " (" + (best / fc).toFixed(2) + " s)" : "") + ": " + String(vals[best]) + " cm" })));
    const ry = CH.T + sc.plotH + 6 + k * CH.ROW;     // this candidate's own row: the frames the rule flags (above the limit, inside its window) are shaded
    if (!far) svg.append(sv("text", { class: "cand", x: CH.L - 4, y: ry + 8, "text-anchor": "end", text: candName(c) }));
    if (!far) runsOf(vals.map((v, f) => v > thr && cd.windows.some((w) => f >= w[0] && f < w[1]))).forEach(([a, b]) => svg.append(sv("rect", { x: xs(a / fc), y: ry, width: Math.max(1.5, xs(b / fc) - xs(a / fc)), height: CH.ROW - 3, fill: col }, sv("title", { text: candName(c) + " flagged, frames " + a + " to " + (b - 1) + (sc.mixed ? " (" + (a / fc).toFixed(2) + " to " + ((b - 1) / fc).toFixed(2) + " s)" : "") }))));
  });
  svg.append(plot);
  const now = Number.isFinite(at) ? at : st.frame / cv.fps;
  ui.chartHead = sv("line", { x1: xs(now), x2: xs(now), y1: CH.T, y2: CH.T + sc.plotH, style: GAP_STYLE.cursor });
  ui.chartAt = xs;   // the timeline moves the cursor to its time (vsync)
  svg.append(ui.chartHead);
  const r = cv.rule || {}, ratio = hs.ratio, holdDrawn = t.header.windows.some((w) => w.hold_start_s != null);
  // the legend lists only what is drawn above: robots, human curves, threshold, band(s), dots, cursor and the flagged bars, in the plot's own styles
  const sw = (...kids) => sv("svg", { width: 30, height: 12, viewBox: "0 0 30 12", "aria-hidden": "true" }, ...kids);
  const swLine = (style) => sw(sv("line", { x1: 1, x2: 29, y1: 6, y2: 6, style })), swBox = (fill) => sw(sv("rect", { x: 1, y: 1, width: 28, height: 10, fill }));
  const swDots = (cols) => sw(...cols.map((col, k) => sv("circle", { cx: 8 + k * 14, cy: 6, r: 4, fill: col, stroke: "var(--card)", "stroke-width": 1.5 })));
  const swBars = (cols) => sw(...cols.map((col, k) => sv("rect", { x: 3, y: 1 + k * 5.5, width: 24, height: 4, fill: col })));
  const li = (swatch, text) => h("span", { class: "gleg-i" }, swatch, h("span", { text }));
  const w0 = selWin[0], cols = sc.labels.map((c) => candColor(c));
  const legend = h("div", { class: "gleg", role: "list", "aria-label": "Chart legend" },
    ...sc.labels.map((c) => li(swLine(GAP_STYLE.robot(candColor(c), c === sel)), candName(c) + (far ? " robot: difference from the scaled human" : " robot"))),
    far ? null : li(swLine(GAP_STYLE.humanRaw), "human, raw"),
    far || !hs.values.length ? null : li(swLine(GAP_STYLE.humanScaled), "human scaled to the robot's size (× " + ratio.toFixed(3) + (hs !== cv.human_scaled ? ", " + candName(key) : "") + ")"),
    far ? null : li(swLine(GAP_STYLE.threshold), "threshold " + fmt(thr) + " cm (" + srcWord + ")"),
    hard === null ? null : li(swLine(GAP_STYLE.limit), "hard limit " + fmt(hard) + " cm (automatic fail)"),
    hard === null ? null : li(swLine(GAP_STYLE.failSeg), "red on a curve: frames past the hard limit"),
    w0 ? li(swBox(GAP_STYLE.windowFill), "interaction window (frames " + w0[0] + " to " + (w0[1] - 1) + ", " + candName(sel) + ")") : null,
    holdDrawn ? li(swBox(GAP_STYLE.holdFill), "hold phase") : null,
    li(swDots(cols), far ? "closest to the human (dot on a curve)" : "closest frame (dot on a curve)"),
    ...falls.map(({ c }) => li(swLine(GAP_STYLE.fall), "first fall of " + candName(c) + ", " + fmt(cv.candidates[c].fall_s) + " s: the shaded part after it is measured after a fall")),
    li(swLine(GAP_STYLE.cursor), "current frame"),
    far ? null : li(swBars(cols), "bars under the plot, one row per robot. Flagged: " + flagText(lim || { cm: thr, src: srcWord }) + "."));
  return h("div", { class: "wcard" }, h("h3", { text: far ? "Difference from the human's hand gap per frame (cm)" : "Hand gap per frame (cm)" }), legend, svg,
    DEMO && DEMO.viewer3d && DEMO.viewer3d.label ? h("div", { class: "legend", style: "color:#b3261e", text: DEMO.viewer3d.label + "." }) : null,
    sc.fitted ? h("div", { class: "legend", text: "The vertical axis fits the interaction window (" + (sc.win ? "frames " + sc.win[0] + " to " + (sc.win[1] - 1) : sc.winS[0].toFixed(2) + " to " + sc.winS[1].toFixed(2) + " s") + "); the curve above it, where the people are far apart, is cut off." }) : null,
    sc.mixed ? h("div", { class: "legend", text: "The runs were evaluated at different frame rates: the horizontal axis is time, and each curve is drawn at its own run's rate (frame numbers are each run's own)." }) : null,
    !far && r.min_frames && !(lim && lim.src === "your passing target") ? h("div", { class: "legend" }, "Stored success rule: under " + fmt(r.dist_m * 100) + " cm for at least " + r.min_frames + " consecutive window frames. ", basisChips(tableThr(t, "success.dist_m"))) : null,
    h("div", { class: "legend", text: "Robot and human frames are aligned by an assumption (frame 0)." }));
}
