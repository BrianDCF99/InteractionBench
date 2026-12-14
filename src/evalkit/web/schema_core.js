/* Versions of the evaluator's data in the page: the check of evalkit/schemas.py, message for message (tests/evaluator/test_schema_version_parity.py
   runs both on the same cases). Unstamped data is legacy data and is read as before; another schema, a malformed stamp or a newer version is
   refused. No DOM, no network. Loaded first, so the page checks its data before any script reads it. */
(function (root) {
  "use strict";
  const FAMILIES = {
    report: ["interaction-eval.report", 1],
    physics_ib: ["interaction-eval.physics-ib", 1],
    gap_curves: ["interaction-eval.gap-curves", 1],
    page_data: ["interaction-eval.page-data", 1],
  };
  const isObj = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const shown = (id) => (typeof id === "string" && id.length <= 100 && /^[\x20-\x7e]*$/.test(id) ? '"' + id + '"' : "(not readable text)");

  /* null when `doc` is a version of `family` this page reads, else the message evalkit.schemas.check raises */
  function check(doc, family, where) {
    if (!isObj(doc)) return where + ": " + family + " data must be an object";
    if (!has(doc, "schema") && !has(doc, "schema_version")) return null;
    const name = FAMILIES[family][0], supported = FAMILIES[family][1], id = doc.schema, v = doc.schema_version;
    if (!has(doc, "schema")) return where + ": " + family + " data has schema_version but no schema";
    if (typeof id !== "string" || !id.startsWith(name + ".v")) return where + ": " + family + " data has schema " + shown(id) + ", not " + name + ".vN";
    if (typeof v !== "number" || !Number.isInteger(v) || v < 1) return where + ": " + family + " data has a schema_version that is not a positive whole number";
    if (id !== name + ".v" + v) return where + ": " + family + " data has schema " + shown(id) + " but schema_version " + v;
    if (v > supported) return where + ": " + family + " data is schema version " + v + "; this evaluator reads up to version " + supported;
    return null;
  }
  /* a report.json record and its physics blocks (evalkit.schemas.check_report_record) */
  function recordProblem(rec, where) {
    const own = check(rec, "report", where);
    if (own) return own;
    const result = has(rec, "result") ? rec.result : {};
    if (!isObj(result)) return where + ": result must be an object";
    const blocks = has(result, "physics_ib") ? result.physics_ib : {};
    if (!isObj(blocks)) return where + ": physics_ib must be an object";
    for (const ctl of Object.keys(blocks)) { const p = check(blocks[ctl], "physics_ib", where + ": physics_ib " + ctl); if (p) return p; }
    return null;
  }
  /* the records of one report (evalkit.schemas.check_records) */
  function recordsProblem(recs, where) {
    if (!Array.isArray(recs)) return where + ": a report must be a list of run records";
    for (const rec of recs) { const p = recordProblem(rec, where); if (p) return p; }
    return null;
  }
  const first = (checks) => { for (const f of checks) { const p = f(); if (p) return p; } return null; };
  const tableCurves = (tables, where) => first((Array.isArray(tables) ? tables : []).filter((t) => isObj(t) && t.curves != null)
    .map((t) => () => check(t.curves, "gap_curves", where + ": curves of clip " + t.clip_id)));
  const evaluationDocs = (evals, where) => first((Array.isArray(evals) ? evals : []).filter(isObj).flatMap((e) => [
    () => (e.records !== undefined ? recordsProblem(e.records, where + ": records of evaluation " + e.id) : null),
    () => (isObj(e.table) && e.table.curves != null ? check(e.table.curves, "gap_curves", where + ": curves of evaluation " + e.id) : null),
  ]));
  /* physics blocks by column and mode ({column: {mode: block}}) */
  const physicsBlocks = (byColumn, where) => first(Object.entries(isObj(byColumn) ? byColumn : {}).flatMap(([col, modes]) =>
    Object.entries(isObj(modes) ? modes : {}).map(([mode, b]) => () => check(b, "physics_ib", where + ": " + col + " " + mode))));

  /* The page's data (data.js) and the physics it shows (demo.js: physics[clip][column][mode]): the page data, its report records, every table's curves,
     every evaluation's records and curves, every physics block. null when the page reads all of them. */
  function pageProblem(data, demo) {
    if (data === null || data === undefined) return null;   // a page built without reports
    return first([
      () => check(data, "page_data", "page data"),
      () => (data.reports !== undefined ? recordsProblem(data.reports, "page data: report records") : null),
      () => tableCurves(data.tables, "page data"),
      () => evaluationDocs(data.evaluations, "page data"),
      () => first(Object.entries(isObj(demo) && isObj(demo.physics) ? demo.physics : {}).map(([clip, byColumn]) => () => physicsBlocks(byColumn, "page physics of clip " + clip))),
    ]);
  }
  /* A POST /api/apply answer: its page data (and tables' curves), report records, every evaluation's records and curves, every physics block. */
  function appliedProblem(body) {
    if (!isObj(body)) return "Apply: the answer is not an object";
    return first([
      () => (body.data !== undefined ? check(body.data, "page_data", "Apply: page data") : null),
      () => (isObj(body.data) ? tableCurves(body.data.tables, "Apply: page data") : null),
      () => (body.reports !== undefined ? recordsProblem(body.reports, "Apply: report records") : null),
      () => evaluationDocs(body.evaluations, "Apply"),
      () => physicsBlocks(body.physics, "Apply: physics"),
    ]);
  }

  const api = { FAMILIES, check, recordProblem, recordsProblem, pageProblem, appliedProblem };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SchemaCore = api;
})(typeof self !== "undefined" ? self : this);
