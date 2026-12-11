"use strict";
// Results export, the pure part: CSV text and a ZIP file. No DOM: tests/test_results_page.py runs this file under node and opens the zip with Python's zipfile.
// A run is {viewer, source, type, clip, method, mode, policy}; a row is {group, metric, unit, line, cells: [{value, status}]} with one cell per run.
// CSV files start with one "# Viewer n: ..." line per run, so every file says where its numbers come from (read with a "#" comment option, e.g. pandas comment="#").
const csvCell = (x) => { const s = x === null || x === undefined ? "" : String(x); return /[",\n#]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
const csvLine = (cells) => cells.map(csvCell).join(",") + "\n";
// a physics run (Brian's simulator output) also records which run and controller its numbers come from
const RUN_IDS = [["run_id", "run_id"], ["retargeter", "retargeter"], ["controller", "controller"], ["status", "execution_status"], ["applied", "applied_scenario"]];
const runLine = (r) => "# Viewer " + r.viewer + ": source=" + r.source + "; type=" + r.type + "; clip=" + r.clip + "; method=" + r.method + "; mode=" + r.mode + "; policy=" + (r.policy || "none")
  + RUN_IDS.filter(([k]) => r[k] !== undefined && r[k] !== null).map(([k, label]) => "; " + label + "=" + r[k]).join("") + "\n";
const runsHeader = (runs) => runs.map(runLine).join("");

// like the table: one column pair (value, status) per run
function tableCsv(runs, rows) {
  const varies = (w) => w.cells.some((c) => c.thr && JSON.stringify(c.thr) !== JSON.stringify(w.thr || ["", "", ""]));
  const varied = rows.some(varies);
  const headers = ["thresholds used", "threshold basis", "threshold origin"];
  return runsHeader(runs) + csvLine(["group", "metric", "unit", "your line", ...headers, "tool default threshold (basis)",
      ...runs.flatMap((r) => ["Viewer " + r.viewer + " value", "Viewer " + r.viewer + " status", "Viewer " + r.viewer + " yours (closest, window frames, margin)", "Viewer " + r.viewer + " tool default verdict", ...(varied ? headers.map((h) => "Viewer " + r.viewer + " " + h) : [])])])
    + rows.map((w) => csvLine([w.group, w.metric, w.unit, w.line, ...(varies(w) ? headers.map(() => "varies by viewer") : w.thr || ["", "", ""]), w.defThr || "", ...w.cells.flatMap((c) => [c.value, c.status, c.yours || "", c.def || "", ...(varied ? c.thr || w.thr || ["", "", ""] : [])])])).join("");
}
// easier for scripts: one row per metric per run, with the run's settings in the row
function longCsv(runs, rows) {
  return runsHeader(runs) + csvLine(["group", "metric", "unit", "your line", "thresholds used", "threshold basis", "threshold origin", "viewer", "source", "type", "clip", "method", "mode", "policy", "value", "status",
      "your closest", "your frames meeting it", "your margin", "tool default verdict", "tool default threshold (basis)", "default closest", "default frames under", "default margin"])
    + rows.flatMap((w) => runs.map((r, i) => csvLine([w.group, w.metric, w.unit, w.line, ...(w.cells[i].thr || w.thr || ["", "", ""]), "Viewer " + r.viewer, r.source, r.type, r.clip, r.method, r.mode, r.policy || "none", w.cells[i].value, w.cells[i].status,
      ...(w.cells[i].long || ["", "", "", "", "", "", "", ""])]))).join("");
}
// flags: [{run, metric, frame, time_s, value}]
const flaggedCsv = (runs, flags) => runsHeader(runs) + csvLine(["viewer", "metric", "frame", "time_s", "value", "flag threshold (cm)", "flag threshold source"])
  + flags.map((f) => csvLine(["Viewer " + f.run.viewer, f.metric, f.frame, f.time_s, f.value, f.threshold_cm === undefined ? "" : f.threshold_cm, f.threshold_source || ""])).join("");
// physics results: one row per measurement per physics run, with the run's identity in every row. rows: [{run, metric, unit, value, note}];
// value null = not available (the note says why), never 0
const physicsCsv = (runs, rows) => runsHeader(runs) + csvLine(["viewer", "run_id", "retargeter", "controller", "execution_status", "clip", "method", "metric", "unit", "value", "note", "threshold", "threshold_basis", "threshold_origin"])
  + rows.map((w) => csvLine(["Viewer " + w.run.viewer, w.run.run_id, w.run.retargeter, w.run.controller, w.run.status, w.run.clip, w.run.method, w.metric, w.unit, w.value, w.note, ...(w.thr || ["", "", ""])])).join("");

// ---- ZIP, "stored" (no compression): enough for a handful of CSV / PNG / JSON files ----------------------------------------------------------
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
const crc32 = (b) => { let c = 0xFFFFFFFF; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
// files: [{name, data: string | Uint8Array}] -> Uint8Array
function zipStore(files) {
  const enc = new TextEncoder(), parts = [], central = [];
  let off = 0;
  const u16 = (v) => [v & 255, (v >>> 8) & 255], u32 = (v) => [v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255];
  for (const f of files) {
    const name = enc.encode(f.name), data = typeof f.data === "string" ? enc.encode(f.data) : f.data, crc = crc32(data);
    const head = Uint8Array.from([...u32(0x04034b50), ...u16(20), ...u16(0x0800), ...u16(0), ...u16(0), ...u16(0x21), ...u32(crc), ...u32(data.length), ...u32(data.length), ...u16(name.length), ...u16(0)]);   // 0x0800: names are UTF-8; date 1980-01-01
    parts.push(head, name, data);
    central.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...u16(20), ...u16(0x0800), ...u16(0), ...u16(0), ...u16(0x21), ...u32(crc), ...u32(data.length), ...u32(data.length), ...u16(name.length), ...u16(0), ...u16(0), ...u16(0), ...u16(0), ...u32(0), ...u32(off)]), name);
    off += head.length + name.length + data.length;
  }
  const cd = central.reduce((a, b) => a + b.length, 0);
  const end = Uint8Array.from([...u32(0x06054b50), ...u16(0), ...u16(0), ...u16(files.length), ...u16(files.length), ...u32(cd), ...u32(off), ...u16(0)]);
  const all = [...parts, ...central, end], out = new Uint8Array(all.reduce((a, b) => a + b.length, 0));
  let p = 0; for (const a of all) { out.set(a, p); p += a.length; }
  return out;
}

if (typeof module !== "undefined" && module.exports) module.exports = { tableCsv, longCsv, flaggedCsv, physicsCsv, zipStore, crc32 };
