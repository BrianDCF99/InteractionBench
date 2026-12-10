"use strict";
// Rules tab: say what the interaction is, which metrics to measure and what counts as success. It edits a working copy (r.doc) of the chosen type's
// scenario and shows the file it would write. Steps 1-3 live here, 4-5 in 43_rules_metrics.js, step 6 and the right column in 44_rules_lines.js.
// "live" functions refresh the text that depends on a control, so a slider keeps its focus while it is dragged.
const STEPS = ["Applies to", "When it happens", "How long it holds", "Metrics", "Your metrics", "Pass/fail lines"];
const HIDDEN_STEPS = [5];   // "Your metrics" now sits below "Which metrics to measure" (step 4); its step stays in the code and is skipped in the stepper and the Next / Back buttons
const PREVIEW_CHIP = "preview only: not applied yet";   // a page without the results server does not rerun the report with these choices
// steps 2 and 3 on the results page: Apply computes the evaluations again with these settings (44_rules_lines.js applyCard)
const stepChip = () => !RESULTS_PAGE ? st_chip("todo", PREVIEW_CHIP) : st.applied && st.applied.kind === "rules" ? st_chip("met", "applied to clip " + st.applied.clip) : st_chip("todo", "not applied yet: use Apply");
const partLabel = (p) => p.charAt(0).toUpperCase() + p.slice(1).replace(/_/g, " ");
const near = (a, b) => Math.abs(a - b) < 1e-9;
const deep = (x) => JSON.parse(JSON.stringify(x));

// the working copy for the chosen type; rebuilt when the type changes
function rl() {
  const ty = typeById(st.type), use = ty && ty.doc ? ty : DATA.library.types.find((x) => x.doc);
  if (!st.rl || st.rl.type !== use.id) {
    st.rl = { type: use.id, step: 1, source: "", clip: "", base: deep(use.doc), doc: deep(use.doc), how: "share", share: 80, own: [], msg: "", f: { metric: "", must_be: "at_most", value: "" }, ticked: defaultTicked(use) };
  }
  return st.rl;
}
// the metrics a type measures by default (its headline rows); st.rl.ticked once Rules has been opened for that type
const defaultTicked = (ty) => { const head = HEADLINE[baseOf(ty)] || []; return CONFIG.bank.metrics.filter((m) => inScope(ty.doc, m) && head.some((k) => k === m.key || (m.scope === "hand_gap" && k.startsWith("hand_gap")))).map((m) => m.scope); };
const tickedFor = (ty) => (st.rl && st.rl.type === ty.id ? st.rl.ticked : defaultTicked(ty));
const inScope = (doc, m) => [...(doc.metric_scope.whole_clip || []), ...(doc.metric_scope.in_window || [])].includes(m.scope);
const rlTables = (ty) => shown().filter((t) => t.header.scenario === baseOf(ty));
const rlTable = (ty, r) => { const ts = rlTables(ty); return ts.find((t) => t.clip_id === r.clip) || ts.find((t) => t.clip_id === st.clip) || ts[0] || null; };
const rlTagged = (ty) => rlTables(ty).map((t) => (t.header.scenario === ty.id ? t : { ...t, header: { ...t.header, scenario: ty.id } }));   // a user type reads the reports of the type it is based on
const successOn = (r) => r.doc.success.type !== "none";
const noContact = (r) => r.doc.expect_contact === false;     // reach: no interaction window, so steps 2 and 3 do not apply
// the passing targets that carry a hard limit, as the scenario file lists them (hard_limits: new optional key; the targets themselves stay in the rules file)
const hardLimits = (type) => ((st.rules[type] || {}).rules || []).filter((x) => x.hard_limit).map((x) => ({ metric: x.metric, must_be: x.must_be, value: x.hard_limit.value, unit: x.hard_limit.unit, source: x.hard_limit.source }));
const outDoc = (r) => { const d = { ...r.doc, name: r.type, metric_scope: scopeFor(r.base.metric_scope, r.ticked, CONFIG.bank.metrics.map((m) => m.scope), successOn(r)) }, hl = hardLimits(r.type); delete d.hard_limits; if (hl.length) d.hard_limits = hl; return d; };

// a slider that shows its value while dragged and stores it on release
function slider(label, min, max, value, show, set, live) {
  const out = h("span", { class: "sv", text: show(value) });
  const inp = h("input", { type: "range", min, max, step: 1, value, "aria-label": label,
    oninput: (e) => { out.textContent = show(Number(e.target.value)); }, onchange: (e) => { set(Number(e.target.value)); out.textContent = show(Number(e.target.value)); live(); } });
  return h("div", { class: "sl" }, inp, out);
}
const card = (n, title, why, ...kids) => h("div", { class: "wcard" }, h("div", { class: "step" }, n === null ? null : h("span", { class: "num", text: n > 5 ? n - 1 : n }), h("h2", { text: title }), n === 2 || n === 3 ? stepChip() : null),
  why ? h("p", { class: "small muted", text: why }) : null, ...kids);
const notApplicable = (n, title) => card(n, title, "Reach expects no contact, so there is no interaction window and no success task to set here.");

// ---- step 1: which clips this applies to ------------------------------------------------------------------------------------------
function stepApplies(ty, r, t, live) {
  const types = DATA.library.types.filter((x) => x.doc), clips = ty.clips.filter((c) => !r.source || c.source === r.source);
  const hit = clips.filter((c) => !r.clip || c.clip === r.clip);
  const count = h("p", { class: "small", text: hit.length ? "Applies to " + clipsText(hit.length) + ": " + hit.map((c) => c.clip + " (" + c.source + ")").join(", ") + "." : "Applies to no clips yet." });
  const pick = (e) => { const v = e.target.value.trim().toLowerCase(), m = types.find((x) => x.name.toLowerCase() === v || x.id === v); if (m) { st.type = m.id; st.rl = null; } r.msg = m ? "" : "Pick a type from the list."; render(); };
  return card(1, "Applies to", "Everything on the next steps belongs to an interaction type. Narrow it to one data source or one clip only if you need to.",
    h("div", { class: "line" },
      h("div", { class: "fld" }, h("label", { text: "Motion capture source" }), h("select", { "aria-label": "Motion capture source", onchange: (e) => { r.source = e.target.value; r.clip = ""; render(); } },
        h("option", { value: "" }, "Any source"), DATA.library.sources.map((s) => h("option", { value: s, selected: s === r.source }, s)))),
      h("div", { class: "fld" }, h("label", { text: "Interaction type" }), DEMO_MENUS ? h("select", { "aria-label": "Interaction type", onchange: (e) => { st.type = e.target.value; st.rl = null; render(); } }, types.map((x) => h("option", { value: x.id, selected: x.id === ty.id }, x.name)))
        : h("input", { type: "text", list: "rl-types", value: ty.name, placeholder: "Search or choose", "aria-label": "Interaction type", onchange: pick }),
        h("datalist", { id: "rl-types" }, types.map((x) => h("option", { value: x.name })))),
      h("div", { class: "fld" }, h("label", { text: "Clip" }), h("select", { "aria-label": "Clip", onchange: (e) => { r.clip = e.target.value; render(); } },
        h("option", { value: "" }, "All matching clips"), clips.map((c) => h("option", { value: c.clip, selected: c.clip === r.clip }, "Clip " + c.clip))))),
    r.msg ? h("p", { class: "small", role: "alert", text: r.msg }) : null, count);
}

// ---- step 2: when the interaction is happening ------------------------------------------------------------------------------------
// "Suggest": the largest gap between the human wrists inside the window the report found, rounded up to a whole cm. It is an observed number, not a rule.
function suggestCm(t) {
  const w = t && t.curves && t.header.windows[0];
  if (!w) return null;
  const fps = t.curves.fps, vals = t.curves.human_raw.slice(Math.round(w.start_s * fps), Math.round(w.end_s * fps));
  return vals.length ? Math.ceil(Math.max(...vals)) : null;
}
function stepWhen(ty, r, t, live) {
  if (noContact(r)) return notApplicable(2, "When the interaction is happening");
  const d = r.doc, pairs = d.contact_pairs, fps = (t && t.header.fps) || CONFIG.fps, roles = DATA.library.roles;
  const part = (p, k, i) => h("select", { "aria-label": "Body part " + (k === "a" ? "A" : "B") + (pairs.length > 1 ? " of pair " + (i + 1) : ""), onchange: (e) => { p[k] = e.target.value; live(); } },
    (k === "a" ? roles.filter((x) => x !== "torso") : roles).map((x) => h("option", { value: x, selected: x === p[k] }, partLabel(x))));
  const len = CONFIG.leniencyCm.reduce((b, c, i) => (Math.abs(c - d.trigger.margin_m * 100) < Math.abs(CONFIG.leniencyCm[b] - d.trigger.margin_m * 100) ? i : b), 0);   // nearest of strict / medium / lenient
  const win = h("div", { class: "callout" }), cm = suggestCm(t);
  live.add(() => {
    const w = t && t.header.windows[0], same = t && t.trigger && ["tau_m", "k_frames", "margin_m"].every((k) => near(t.trigger[k], d.trigger[k]));
    win.textContent = !t ? "No report is loaded for this type, so there is no human clip to find the window on."
      : !w ? "No window was found on the human clip."
      : "Window found on the human clip: " + w.start_s.toFixed(2) + " to " + w.end_s.toFixed(2) + " s (" + w.frames + " frames)." + (w.cut_off_by_clip_end ? " It is cut off by the end of the clip." : "")
        + (same ? "" : RESULTS_PAGE ? " That is the window report.json found with its own settings; Apply (right) finds it again with yours and computes every evaluation of the clip again."
          : " That is the window report.json found with its own settings; finding it again with yours needs a rerun, which is not connected yet.");
  });
  return card(2, "When the interaction is happening", "The tool watches the human clip to find the stretch where this interaction happens. That stretch is the window all robots are scored on. Starting values are guesses.",
    pairs.map((p, i) => h("div", { class: "line" }, h("div", { class: "fld" }, h("label", { text: "Body part A" }), part(p, "a", i)), h("span", { class: "muted", text: "meets" }),
      h("div", { class: "fld" }, h("label", { text: "Body part B" }), part(p, "b", i)),
      pairs.length > 1 ? h("button", { "aria-label": "Remove pair " + (i + 1), onclick: () => { pairs.splice(i, 1); render(); } }, "Remove") : null)),
    h("div", { class: "btns" }, h("button", { onclick: () => { pairs.push({ a: "right_wrist", b: "right_wrist", symmetric: true }); render(); } }, "Add another pair")),
    h("p", { class: "sq", text: "How close do they have to get?" }),
    slider("How close", 1, 60, Math.round(d.trigger.tau_m * 100), (v) => v + " cm", (v) => { d.trigger.tau_m = v / 100; }, live),
    h("div", { class: "btns" }, h("button", { disabled: cm === null, title: cm === null ? "needs the exported gap curve of this clip (tools/export_gap_curves.py)" : null,
      onclick: () => { d.trigger.tau_m = cm / 100; render(); } }, "Suggest from the human clip"),
      cm === null ? null : h("span", { class: "small muted", text: "Sets " + cm + " cm: the largest gap between the human wrists inside the window. GUESS: this rule is not confirmed." })),
    h("p", { class: "sq", text: "How long must they stay that close before it counts?" }),
    slider("How long", 1, 90, d.trigger.k_frames, (v) => (v / fps).toFixed(2) + " s (" + v + " frames)", (v) => { d.trigger.k_frames = v; }, live),
    h("p", { class: "sq", text: "How forgiving should the end be?" }),
    slider("Leniency at the end", 0, 2, len, (v) => CONFIG.leniencyNames[v] + " (" + CONFIG.leniencyCm[v] + " cm of slack)", (v) => { d.trigger.margin_m = CONFIG.leniencyCm[v] / 100; }, live),
    h("p", { class: "small muted", text: "Strict ends the moment the hands part. Lenient lets them drift a little first. GUESS: only 5 cm matches the shipped scenarios; 0 and 10 cm are placeholders." }),
    h("p", { class: "sq", text: "Ignore the edges of the window" }),
    slider("Trim", 0, 40, Math.round(d.phases.hold_trim_frac * 100), (v) => v + "%", (v) => { d.phases.hold_trim_frac = v / 100; }, live),
    h("p", { class: "small muted", text: "Skips the first and last part of the window so the scored part is the steady middle." }), win);
}

// ---- step 3: how long it holds ----------------------------------------------------------------------------------------------------
function stepHolds(ty, r, t, live) {
  if (noContact(r)) return notApplicable(3, "How long it holds");
  const d = r.doc, s = d.success, fps = (t && t.header.fps) || CONFIG.fps, W = t ? t.header.windows.reduce((a, w) => a + w.frames, 0) : 0;
  if (s.type === "none") return card(3, "How long it holds", "This type has no success task, and this page cannot add one yet.");
  // the scenario format keeps one success rule: a distance held for a number of frames in a row. Editing turns the type's rule into that one.
  const edit = (patch) => { const keep = { dist_m: s.dist_m, min_frames: s.min_frames }; for (const k of Object.keys(s)) delete s[k]; Object.assign(s, { type: "distance_duration", pairs: "any", agents: "any", ...keep, ...patch }); };
  const secs = h("span", { class: "small muted" }), frames = h("span", { class: "small muted" });
  live.add(() => { secs.textContent = s.min_frames + " frames is about " + (s.min_frames / fps).toFixed(2) + " s"; frames.textContent = W ? "about " + sharedFrames(r.share, W) + " of " + W + " frames, not counted in a row (rounded up)" : ""; });
  return card(3, "How long it holds", "What counts as the interaction succeeding on the robots, inside the window.",
    h("div", { class: "btns" }, [["any", "At any moment"], ["share", "At least a share of the window"]].map(([k, txt]) => h("button", { "aria-pressed": String(r.how === k), onclick: () => { r.how = k; render(); } }, txt))),
    r.how === "share" ? h("div", {}, st_chip("notmet", "not saved yet"), slider("Share of window", 1, 100, r.share, (v) => v + "%", (v) => { r.share = v; }, live), frames,
      h("p", { class: "small muted", text: "The scenario format has no share-of-window field yet, so this choice is not written to the file. evalkit would need a success.share_of_window value and the check that uses it." })) : null,
    h("div", { class: "fld" }, h("label", { text: "Frames in a row" }), DEMO_MENUS ? framesChoice(s, edit, live) : null, h("input", { hidden: DEMO_MENUS, type: "number", min: 1, step: 1, value: s.min_frames, "aria-label": "Frames in a row",
      oninput: (e) => { const v = Number(e.target.value); if (Number.isInteger(v) && v >= 1) { edit({ min_frames: v }); live(); } } }), secs),
    h("p", { class: "sq", text: "How close must the hands stay?" }),
    slider("Success distance", 1, 100, Math.round(s.dist_m * 100), (v) => v + " cm", (v) => { edit({ dist_m: v / 100 }); }, live),
    s.type === "distance_duration" ? null : h("p", { class: "small muted", text: "Changing these turns this type's success rule into a distance held for a number of frames, the rule this page writes." }));
}
