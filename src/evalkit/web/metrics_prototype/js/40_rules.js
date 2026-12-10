"use strict";
// ---- rules: the user's pass/fail rules, evaluated in the page from the embedded values -------------------
const ruleDoc = (t) => st.rules[t.header.scenario] || (st.rules[t.header.scenario] = { rules_version: 1, interaction_type: t.header.scenario, rules: [] });
const metricChoices = (t) => Object.values(RulesCore.metricRows(t)).filter((r) => r.cells.some(isNum));
const ruleSentence = (t, r) => {
  const row = RulesCore.metricRows(t)[r.metric], v = r.value, name = row ? displayName(row) : r.metric;
  return name + " " + RulesCore.WORDS[r.must_be] + " " + fmt(v.value) + (v.unit ? " " + v.unit : "")
    + (r.share_of_window ? ", for at least " + fmt(r.share_of_window.value) + "% of the window" : "");
};
const sourceTag = (src, title) => st_chip(src === "guess" || src === "model_guess" ? "guess" : "todo", src.replace("_", " "), title || "where this number comes from");
function cellText(c) {
  if (c.status === "not evaluated") return null;
  return c.share ? fmt(c.value) + "% of window" : fmt(c.value);
}
const statusChip = (c) => c.status === "met" ? st_chip("met", "Meets target", "Meets target") : c.status === "not met" ? st_chip("notmet", "Does not meet target", "Does not meet target") : c.status === "fails" ? st_chip("fails", "Fails", "Fails: past the hard limit") : st_chip("todo", "not evaluated", c.reason);
// rules x candidates; below it "rules met N of M" per candidate and one reason line per distinct not-evaluated reason
function rulesResultTable(t, res) {
  const n = t.columns.length, style = colsStyle(n), out = h("div", {});
  out.append(h("div", { class: "grid small muted", style }, h("span", { text: "" }), ...t.columns.map((c, i) => candSpan(t, i, candName(c), "cn"))));
  res.rows.forEach((r) => out.append(h("div", { class: "grid row", style, title: r.rule.id + ": " + r.rule.metric },
    h("span", {}, ruleSentence(t, r.rule) + " ", sourceTag(r.rule.value.source), r.rule.share_of_window ? sourceTag(r.rule.share_of_window.source, "source of the share") : null),
    ...r.cells.map((c) => h("span", {}, statusChip(c), cellText(c) ? h("span", { class: "small muted mono", text: " " + cellText(c) }) : null)))));
  out.append(h("div", { class: "grid row", style }, h("b", { text: "Rules met" }), ...res.counts.map((k) => h("b", { text: RulesCore.countText(k).replace("rules met ", "") }))));
  const why = new Map();
  res.rows.forEach((r) => r.cells.forEach((c, i) => { if (c.status === "not evaluated") { const k = r.rule.id + ": " + c.reason; why.set(k, [...(why.get(k) || []), candName(t.columns[i])]); } }));
  for (const [reason, who] of why) out.append(h("div", { class: "small muted", text: "not evaluated (" + who.join(", ") + ") " + reason }));
  return out;
}
function builtinBlock(t) {
  const sRows = t.groups.filter((g) => g.group === "success").flatMap((g) => g.rows), n = t.columns.length, style = colsStyle(n);
  const out = h("div", { class: "wcard" }, h("h3", { text: "Built-in v1 rule (guessed thresholds)" }),
    h("div", { class: "small muted", text: "Not your rules and not counted in “rules met”. Plain text, no verdict." }),
    h("div", { class: "grid small muted", style }, h("span", { text: "" }), ...t.columns.map((c, i) => candSpan(t, i, candName(c), "cn"))));
  const chip = sourceChip(t);
  sRows.forEach((r) => out.append(h("div", { class: "grid", style, title: r.key },
    h("span", {}, "built-in v1 rule (guessed thresholds) ", chip),
    ...r.cells.map((c) => c.status === "ok" ? h("span", { class: "mono", text: c.value ? "pass" : "miss" }) : h("span", { class: "muted", title: c.reason, text: "n/a" })))));
  if (!sRows.length) out.append(h("p", { class: "small muted", text: "No success result in this report." }));
  const runs = t.success_runs || {}, wf = t.header.windows.reduce((a, w) => a + w.frames, 0);
  if (t.columns.some((c) => runs[c])) {
    out.append(h("div", { class: "grid", style, title: "read from report.json, not computed here" }, h("span", { text: "Longest run in window (frames)" }),
      ...t.columns.map((c) => runs[c] ? h("span", { title: "rule: " + runs[c].rule + ", needs " + runs[c].min_frames + " frames", text: runs[c].frames + " of " + wf }) : h("span", { class: "muted", text: "n/a" }))));
  }
  return out;
}
