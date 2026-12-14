/* Rules core for the metrics page: validate, evaluate, read and write rules file v1. No DOM, no network. Mirrors evalkit/rules.py
   (same key paths in errors, same met / not met / not evaluated); tests/test_rules.py runs both on the same cases. */
(function (root) {
  "use strict";
  const MUST_BE = ["at_most", "at_least"], SOURCES = ["guess", "model_guess", "reported", "observed", "calibrated"];
  const SHARE_METRICS = ["hand_gap_wrist_rr_handshake"], SHARE_UNIT = "percent";
  const TOP = ["rules_version", "interaction_type", "rules"], RULE = ["id", "metric", "must_be", "value", "share_of_window", "hard_limit"], VAL = ["value", "unit", "source"];
  const NAME_RE = /^[A-Za-z0-9_.-]+$/, WORDS = { at_most: "at most", at_least: "at least" };
  const isNum = (x) => typeof x === "number" && isFinite(x);
  const isObj = (x) => x !== null && typeof x === "object" && !Array.isArray(x);

  function metricRows(t) { const m = {}; for (const g of t.groups) if (g.group !== "success") for (const r of g.rows) m[r.key] = r; return m; }

  function valueBlock(v, path, errs) {
    if (!isObj(v)) { errs.push(path + ": must be a mapping with value, unit, source"); return null; }
    for (const k of Object.keys(v)) if (!VAL.includes(k)) errs.push(path + "." + k + ": unknown key");
    for (const k of VAL) if (!(k in v)) errs.push(path + "." + k + ": missing");
    if ("value" in v && !isNum(v.value)) errs.push(path + ".value: must be a finite number");
    if ("unit" in v && typeof v.unit !== "string") errs.push(path + ".unit: must be text");
    if ("source" in v && !SOURCES.includes(v.source)) errs.push(path + ".source: must be one of " + SOURCES.join(", "));
    return v;
  }
  /* tables: the page's tables. -> {ok, errors, doc} */
  function validate(doc, tables) {
    const errs = [];
    if (!isObj(doc)) return { ok: false, errors: ["file: top level must be a mapping"] };
    for (const k of Object.keys(doc)) if (!TOP.includes(k)) errs.push(k + ": unknown key");
    if (doc.rules_version !== 1) errs.push("rules_version: must be 1");
    const itype = doc.interaction_type;
    if (typeof itype !== "string" || !itype) errs.push("interaction_type: must be text such as handshake");
    let rules = doc.rules;
    if (!Array.isArray(rules)) { errs.push("rules: must be a list"); rules = []; }
    const same = tables.filter((t) => t.header && t.header.scenario === itype);
    if (typeof itype === "string" && itype && !same.length) {
      const found = [...new Set(tables.map((t) => t.header && t.header.scenario).filter(Boolean))].sort();
      errs.push("interaction_type: no clip of type " + itype + " in these reports (found: " + (found.join(", ") || "none") + ")");
    }
    const keys = {};
    for (const t of same) { const m = metricRows(t); for (const k of Object.keys(m)) (keys[k] = keys[k] || new Set()).add(m[k].unit); }
    const seen = new Set();
    rules.forEach((r, i) => {
      const p = "rules[" + i + "]";
      if (!isObj(r)) { errs.push(p + ": must be a mapping"); return; }
      for (const k of Object.keys(r)) if (!RULE.includes(k)) errs.push(p + "." + k + ": unknown key");
      if (typeof r.id !== "string" || !NAME_RE.test(r.id)) errs.push(p + ".id: must be letters, digits, _ . - only");
      else if (seen.has(r.id)) errs.push(p + ".id: duplicate id " + r.id); else seen.add(r.id);
      if (!MUST_BE.includes(r.must_be)) errs.push(p + ".must_be: must be one of " + MUST_BE.join(", "));
      let v = null;
      if ("value" in r) v = valueBlock(r.value, p + ".value", errs); else errs.push(p + ".value: missing");
      const m = r.metric;
      if (typeof m !== "string" || !m) errs.push(p + ".metric: missing");
      else if (same.length && !(m in keys)) errs.push(p + ".metric: " + m + " is not a metric in the data");
      else if (same.length && isObj(v) && typeof v.unit === "string" && !keys[m].has(v.unit))
        errs.push(p + ".value.unit: '" + v.unit + "' differs from the unit of " + m + " in the data (" + [...keys[m]].sort().map((u) => "'" + u + "'").join(", ") + ")");
      if ("hard_limit" in r) {   // the automatic-fail value: same unit as the target, and PAST it (above for at_most, below for at_least)
        const hl = valueBlock(r.hard_limit, p + ".hard_limit", errs);
        if (isObj(hl) && isObj(v) && isNum(hl.value) && isNum(v.value)) {
          if (hl.unit !== v.unit) errs.push(p + ".hard_limit.unit: must equal the unit of the target ('" + v.unit + "')");
          if (r.must_be === "at_most" ? hl.value < v.value : hl.value > v.value) errs.push(p + ".hard_limit.value: must be " + (r.must_be === "at_most" ? "at least" : "at most") + " the target (past it the clip fails)");
        }
      }
      if ("share_of_window" in r) {
        const s = valueBlock(r.share_of_window, p + ".share_of_window", errs);
        if (isObj(s)) {
          if (s.unit !== SHARE_UNIT) errs.push(p + ".share_of_window.unit: must be " + SHARE_UNIT);
          if (isNum(s.value) && !(s.value > 0 && s.value <= 100)) errs.push(p + ".share_of_window.value: must be above 0 and at most 100");
        }
        if (typeof m === "string" && !SHARE_METRICS.includes(m)) errs.push(p + ".share_of_window: only offered for " + SHARE_METRICS.join(", ") + " (the only metric with a per-frame curve)");
      }
    });
    return errs.length ? { ok: false, errors: errs } : { ok: true, errors: [], doc };
  }

  const NA_WORD = { na: "n/a: ", not_run: "not run: ", ran: "" };
  /* The stored per-frame curve of one candidate for `metric`, when it gives a complete, valid window: finite values, and [start, end) frame pairs that are integers,
     in order, not overlapping and inside the values. null otherwise (missing, malformed or incomplete coverage): nothing is padded or clipped. evalkit/rules.py
     `_window_values` accepts exactly the same curves; the verdicts and the closeness readout both read this. */
  function windowSeries(t, cand, metric) {
    const cv = t && t.curves, c = cv && isObj(cv.candidates) ? cv.candidates[cand] : null;
    if (!cv || cv.metric !== metric || !isObj(c) || !Array.isArray(c.values) || !Array.isArray(c.windows) || !c.values.every(Number.isFinite)) return null;
    let previous = 0;
    for (const w of c.windows) {
      if (!Array.isArray(w) || w.length !== 2 || !w.every(Number.isInteger) || w[0] < previous || w[1] < w[0] || w[1] > c.values.length) return null;
      previous = w[1];
    }
    return c;
  }
  /* The window frames of a valid series, in order. */
  function windowFrames(ser) {
    const out = [];
    for (const w of ser.windows) for (let i = w[0]; i < w[1]; i++) out.push(i);
    return out;
  }
  /* x as the shortest decimal that reads back as x (what a rules file or the page wrote): [BigInt digits, power of ten]. */
  function decimal(x) {
    const m = /^(\d+)(?:\.(\d+))?(?:e([+-]?\d+))?$/i.exec(String(x));
    if (!m) throw new Error("not a non-negative finite number: " + x);
    return [BigInt(m[1] + (m[2] || "")), (m[3] ? Number(m[3]) : 0) - (m[2] ? m[2].length : 0)];
  }
  /* hits / frames is at least `share` percent, reading `share` as the decimal written in the rules file, so no floating-point rounding decides a frame count:
     2 of 3 frames do not meet 66.66666666666667%, and 1 of 1000 frames meets 0.1%. evalkit/rules.py `share_met` is the same comparison. */
  function shareMet(hits, frames, share) {
    const [digits, power] = decimal(share), left = BigInt(100 * hits), right = digits * BigInt(frames);
    return power < 0 ? left * 10n ** BigInt(-power) >= right : left >= right * 10n ** BigInt(power);
  }
  /* The worst window frame (largest for at_most, smallest for at_least; the first of equal ones), or null when the windows hold no frame. */
  function worstFrame(ser, must) {
    let wf = null;
    for (const k of windowFrames(ser)) if (wf === null || (must === "at_most" ? ser.values[k] > ser.values[wf] : ser.values[k] < ser.values[wf])) wf = k;
    return wf;
  }
  /* Three verdicts per target: "met", "not met", and "fails" (past the optional hard limit). A target includes its own value. A share target counts the window frames of
     the column's complete, valid stored curve and is not evaluated without one. The worst window frame comes from that same curve; a hard limit fails on a value strictly
     past it: the worst frame when the curve is valid, otherwise the whole-clip number. counts gets a `fails` key only when some target has a hard limit, so the older
     shape is unchanged. evalkit/rules.py `evaluate` is the same, field for field.
     -> {clip_id, columns, rows:[{rule, cells:[{status, value, reason, share?, worst_frame?, worst_value?, limit?}]}], counts:[{met, evaluated, not_evaluated, fails?}]} */
  function evaluate(doc, t) {
    const rows = metricRows(t), withLimit = doc.rules.some((r) => r.hard_limit), counts = t.columns.map(() => (withLimit ? { met: 0, evaluated: 0, not_evaluated: 0, fails: 0 } : { met: 0, evaluated: 0, not_evaluated: 0 }));
    const out = doc.rules.map((rule) => {
      const row = rows[rule.metric];
      const cells = t.columns.map((col, i) => {
        let c;
        if (!row) c = { status: "not evaluated", value: null, reason: rule.metric + " is not in this report" };
        else {
          const cell = row.cells[i];
          if (cell.status !== "ok" || typeof cell.value !== "number") c = { status: "not evaluated", value: null, reason: (NA_WORD[cell.status] || "") + (cell.reason || "no value computed") };
          else {
            const lim = rule.value.value, meets = (x) => (rule.must_be === "at_most" ? x <= lim : x >= lim), ser = windowSeries(t, col, rule.metric);
            if (rule.share_of_window) {
              const frames = ser ? windowFrames(ser) : [], hits = frames.filter((k) => meets(ser.values[k])).length;
              c = !frames.length ? { status: "not evaluated", value: null, reason: "share of window needs a complete valid per-frame curve for " + col + "; report.json alone does not hold it" }
                : { status: shareMet(hits, frames.length, rule.share_of_window.value) ? "met" : "not met", value: 100 * hits / frames.length, reason: "", share: true };
            } else c = { status: meets(cell.value) ? "met" : "not met", value: cell.value, reason: "" };
            if (c.status !== "not evaluated") {
              const wf = ser ? worstFrame(ser, rule.must_be) : null;
              if (wf !== null) { c.worst_frame = wf; c.worst_value = ser.values[wf]; }
              if (rule.hard_limit) {
                const hl = rule.hard_limit.value, probe = c.worst_value !== undefined ? c.worst_value : c.value;
                if (rule.must_be === "at_most" ? probe > hl : probe < hl) { c.status = "fails"; c.value = probe; c.limit = hl; delete c.share; }   // the failing value is in the metric's units
              }
            }
          }
        }
        const k = counts[i];
        if (c.status === "not evaluated") k.not_evaluated++; else { k.evaluated++; if (c.status === "met") k.met++; if (c.status === "fails") k.fails++; }
        return c;
      });
      return { rule, cells };
    });
    return { clip_id: t.clip_id, columns: t.columns, rows: out, counts };
  }
  const STATE = { met: "meets target", "not met": "does not meet target", fails: "fails", "not evaluated": "not evaluated" };
  /* One entry per column: every target with its state, value, target, hard limit and (per-frame metrics) worst frame, and a count of each state. This is what the export adds
     to a report.json record as the new key `passing_targets`; nothing existing is touched. */
  function verdicts(doc, t) {
    const res = evaluate(doc, t);
    return t.columns.map((column, i) => {
      const targets = res.rows.map((r) => { const c = r.cells[i], v = r.rule.value;
        return { id: r.rule.id, metric: r.rule.metric, must_be: r.rule.must_be, target: v.value, unit: v.unit, hard_limit: r.rule.hard_limit ? r.rule.hard_limit.value : null, state: STATE[c.status],
                 value: c.value === undefined ? null : c.value, worst_frame: c.worst_frame === undefined ? null : c.worst_frame, worst_value: c.worst_value === undefined ? null : c.worst_value,
                 ...(r.rule.share_of_window ? { share_of_window: { ...r.rule.share_of_window }, value_unit: c.status === "fails" ? v.unit : SHARE_UNIT } : {}) }; });
      const n = (s) => targets.filter((x) => x.state === s).length;
      return { column, targets, counts: { meets_target: n("meets target"), does_not_meet_target: n("does not meet target"), fails: n("fails"), not_evaluated: n("not evaluated") } };
    });
  }
  const evaluateAll = (doc, tables) => tables.filter((t) => t.header.scenario === doc.interaction_type).map((t) => evaluate(doc, t));
  const countText = (k) => "rules met " + k.met + " of " + k.evaluated + (k.not_evaluated ? " (" + k.not_evaluated + " not evaluated)" : "");
  const num = (x) => { const s = String(x); return /e/i.test(s) ? Number(x).toFixed(12).replace(/0+$/, "").replace(/\.$/, "") : s; };
  const vtext = (v) => "{value: " + num(v.value) + ", unit: " + (v.unit === "" ? "''" : v.unit) + ", source: " + v.source + "}";
  function dump(doc) {
    const L = ["rules_version: " + doc.rules_version, "interaction_type: " + doc.interaction_type, doc.rules.length ? "rules:" : "rules: []"];
    for (const r of doc.rules) {
      L.push("  - id: " + r.id, "    metric: " + r.metric, "    must_be: " + r.must_be, "    value: " + vtext(r.value));
      if (r.hard_limit) L.push("    hard_limit: " + vtext(r.hard_limit));
      if (r.share_of_window) L.push("    share_of_window: " + vtext(r.share_of_window));
    }
    return L.join("\n") + "\n";
  }

  /* The YAML subset dump() writes (block mappings, a block list of mappings, inline {a: b} maps, numbers, plain text, '' ) or JSON. */
  function scalar(s) {
    s = s.trim();
    if (s === "''" || s === '""') return "";
    if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(s)) return Number(s);
    if (/^'.*'$|^".*"$/.test(s)) return s.slice(1, -1);
    return s;
  }
  function inline(s, ln, errs) {
    s = s.trim();
    if (s === "[]") return [];
    if (s[0] !== "{") return scalar(s);
    if (s[s.length - 1] !== "}") { errs.push("line " + ln + ": unclosed {"); return null; }
    const o = {};
    for (const part of s.slice(1, -1).split(",")) {
      if (!part.trim()) continue;
      const i = part.indexOf(":");
      if (i < 0) { errs.push("line " + ln + ": expected key: value inside { }"); return null; }
      o[part.slice(0, i).trim()] = scalar(part.slice(i + 1));
    }
    return o;
  }
  /* -> {ok, doc, errors} (syntax only; validate() checks the content) */
  function parse(text) {
    const errs = [], t = String(text).trim();
    if (t[0] === "{") { try { return { ok: true, doc: JSON.parse(t), errors: [] }; } catch (e) { return { ok: false, errors: ["file: not valid JSON (" + e.message + ")"] }; } }
    const doc = {}; let cur = null, inRules = false;
    String(text).split(/\r?\n/).forEach((raw, idx) => {
      const ln = idx + 1, line = raw.replace(/(^|\s)#.*$/, "").replace(/\s+$/, "");
      if (!line.trim()) return;
      const ind = line.length - line.trimStart().length, body = line.trim();
      if (ind === 0) {
        const m = /^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$/.exec(body);
        if (!m) { errs.push("line " + ln + ": expected key: value"); return; }
        inRules = m[1] === "rules" && m[2] === ""; cur = null;
        doc[m[1]] = inRules ? [] : inline(m[2], ln, errs);
        return;
      }
      if (!inRules) { errs.push("line " + ln + ": unexpected indentation"); return; }
      let b = body;
      if (b.startsWith("- ")) { cur = {}; doc.rules.push(cur); b = b.slice(2); }
      if (!cur) { errs.push("line " + ln + ": expected a list item starting with '- '"); return; }
      const m = /^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$/.exec(b);
      if (!m) { errs.push("line " + ln + ": expected key: value"); return; }
      cur[m[1]] = inline(m[2], ln, errs);
    });
    return errs.length ? { ok: false, errors: errs } : { ok: true, doc, errors: [] };
  }

  const api = { validate, evaluate, verdicts, evaluateAll, countText, dump, parse, metricRows, windowSeries, windowFrames, shareMet, MUST_BE, SOURCES, SHARE_METRICS, SHARE_UNIT, WORDS };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.RulesCore = api;
})(typeof self !== "undefined" ? self : this);
