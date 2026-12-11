"use strict";
// Side panel: a terminal-style report, text only, no bars.
function sourceChip(t) {
  const bs = t.header.basis_summary ? " (" + t.header.basis_summary + ")" : "";
  if (t.header.tuned === true) return st_chip("calibrated", "calibrated", "every threshold of this scenario is marked calibrated" + bs);
  if (t.header.tuned === false) return st_chip("guess", "untuned", "no threshold of this scenario is calibrated" + bs + "; the basis of each is on the Results tab");
  return null;
}
function headerBlock(t) {
  const hd = t.header, d = h("dl", { class: "kv mono wcard" });
  const add = (k, ...v) => d.append(h("dt", { text: k }), h("dd", {}, ...v));
  add("scenario", hd.scenario, hd.tuned === false ? h("span", { class: "chip st-guess", text: "untuned", style: "margin-left:8px" }) : null);
  add("reference", "human reference stored in the clip file");
  add("candidates", ...t.columns.flatMap((c, i) => [candSpan(t, i, candName(c), "cn"), " "]), h("span", { class: "muted", text: [hd.robot, hd.source ? "source " + hd.source : ""].filter(Boolean).join(", ") }));
  const same = new Set(hd.scale.map((x) => x.ratio.toFixed(3))).size === 1;
  add("scale", h("span", { title: hd.scale.map((x) => candName(x.candidate) + ": " + x.source).join("\n"),
    text: "Robot / human height " + (same ? hd.scale[0].ratio.toFixed(2) : hd.scale.map((x) => candName(x.candidate) + " " + x.ratio.toFixed(2)).join(", ")) }));
  if (!hd.windows.length) add("window", "none");
  hd.windows.forEach((w) => add("window", w.start_s.toFixed(2) + " to " + w.end_s.toFixed(2) + " s (" + w.frames + " frames)"
    + (w.hold_start_s != null ? "   hold " + w.hold_start_s.toFixed(2) + " to " + w.hold_end_s.toFixed(2) + " s" : ""),
    w.cut_off_by_clip_end ? h("span", { class: "muted", text: "   cut off by clip end" }) : null));
  return d;
}
function checksLine(t) {   // built-in checks stored in the report, plain text
  const c = t.checks || {}, one = (k, name) => h("span", { class: "mono", title: typeof c[k] === "boolean" ? "from the report" : "the report holds no result for this check",
    text: name + ": " + (typeof c[k] === "boolean" ? (c[k] ? "yes" : "no") : "todo") });
  return h("div", { class: "wcard" }, h("h3", { text: "Built-in checks (not your rules)" }), h("div", { class: "btns" }, one("human_passes", "human passes"), one("mismatched_pair_fails", "mismatched pair fails")));
}
function warningsBlock(t) {
  const ws = t.header.warnings || [], kinds = new Map();
  for (const w of ws) {
    const head = w.text.split(": ")[0], kind = head.length <= CONFIG.warnKindMax ? head : head.slice(0, CONFIG.warnKindMax) + "...";
    const k = kinds.get(kind) || { n: 0, c: [], texts: [] };
    k.n += 1; w.candidates.forEach((c) => { if (!k.c.includes(c)) k.c.push(c); }); k.texts.push(w); kinds.set(kind, k);
  }
  const d = h("details", { class: "card" }, h("summary", { text: "Warnings (" + ws.length + ")" }));
  if (!ws.length) d.append(h("p", { class: "small muted", text: "No warnings in this report." }));
  for (const [kind, k] of kinds) {
    d.append(h("details", {}, h("summary", { class: "small" }, kind + "  ·  " + candidateList(k.c) + (k.n > 1 ? "  ·  x" + k.n : "")),
      k.texts.map((w) => h("p", { class: "small muted", text: "(" + candidateList(w.candidates) + ") " + w.text }))));
  }
  return d;
}
