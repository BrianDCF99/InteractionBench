/* Scenario builder core: choices -> YAML text + sentence. No DOM. Mirrors evalkit/scenarios/builder.py and reads the SAME
   builder_spec.json (templates, option tables, limits). tests/test_builder_js.py checks the two give identical text. */
(function (root) {
  "use strict";
  const NAME_RE = /^[a-z][a-z0-9_]{0,40}$/;
  const fmtNum = x => String(Number(x));                       // 35 -> "35", 0.35 -> "0.35" (same text as Python fmt_num in these ranges)
  const isNum = v => typeof v === "number" && isFinite(v);
  const inRange = (v, lim) => isNum(v) && v >= lim[0] && v <= lim[1];

  function numIn(obj, key, lim, what, errs) {
    const v = obj ? obj[key] : undefined;
    if (!inRange(v, lim)) { errs.push(`${what} must be a number between ${lim[0]} and ${lim[1]}, got ${JSON.stringify(v)}`); return null; }
    return v;
  }
  /* -> {ok, errors, choices}; same rules as validate_choices() in Python */
  function validate(spec, ch) {
    const errs = [], lim = spec.limits, out = {};
    if (!ch || typeof ch !== "object" || Array.isArray(ch)) return { ok: false, errors: ["choices must be a JSON object"] };
    const inter = ch.interaction;
    if (!(inter in spec.interactions)) errs.push(`interaction must be one of ${Object.keys(spec.interactions).sort().join(", ")}`);
    if (typeof ch.name !== "string" || !NAME_RE.test(ch.name)) errs.push("name must be lowercase letters, digits and underscores, starting with a letter");
    const pair = ch.contact_pair !== undefined ? ch.contact_pair : (spec.interactions[inter] || {}).default_pair;
    if (!(pair in spec.pairs)) errs.push(`contact_pair must be one of ${Object.keys(spec.pairs).sort().join(", ")}`);
    out.name = ch.name; out.interaction = inter; out.contact_pair = pair;
    out.trigger_cm = numIn(ch, "trigger_cm", lim.trigger_cm, "trigger_cm", errs);
    out.trigger_min_frames = numIn(ch, "trigger_min_frames", lim.trigger_min_frames, "trigger_min_frames", errs);
    if (out.trigger_min_frames !== null && !Number.isInteger(out.trigger_min_frames)) errs.push("trigger_min_frames must be a whole number of frames");
    const forb = ch.forbidden_pairs || [];
    if (!Array.isArray(forb) || forb.some(f => !(f in spec.pairs))) errs.push(`forbidden_pairs must be a list of ${Object.keys(spec.pairs).sort().join(", ")}`);
    out.forbidden_pairs = Array.isArray(forb) ? [...new Set(forb)] : [];
    const succ = ch.success;
    if (inter !== "reach") out.forbidden_cm = numIn({ forbidden_cm: ch.forbidden_cm === undefined ? 20 : ch.forbidden_cm }, "forbidden_cm", lim.forbidden_cm, "forbidden_cm", errs);
    if (inter === "reach") {
      if (succ) errs.push("reach has no success rule (it expects no contact); remove 'success'");
      out.success = null;
      out.forbidden_cm = numIn(ch, "forbidden_cm", lim.forbidden_cm, "forbidden_cm", errs);
    } else if (succ === null || succ === undefined) {
      out.success = null;
    } else {
      const s = { cm: numIn(succ, "cm", lim.success_cm, "success.cm", errs), min_frames: numIn(succ, "min_frames", lim.success_min_frames, "success.min_frames", errs),
                  pairs: succ.pairs === undefined ? "any" : succ.pairs, agents: succ.agents === undefined ? "any" : succ.agents };
      if (s.min_frames !== null && !Number.isInteger(s.min_frames)) errs.push("success.min_frames must be a whole number of frames");
      for (const k of ["pairs", "agents"]) if (!spec.enums.any_all.includes(s[k])) errs.push(`success.${k} must be 'any' or 'all'`);
      out.success = s;
    }
    return { ok: errs.length === 0, errors: errs, choices: out };
  }

  function tokens(spec, c) {
    const inter = spec.interactions[c.interaction], pair = spec.pairs[c.contact_pair], reach = c.interaction === "reach";
    const t = { title: inter.title, tuned_note: inter.tuned_note, name: c.name, tau_m: fmtNum(c.trigger_cm / 100), k_frames: fmtNum(c.trigger_min_frames),
      expect_contact_lines: reach ? ["expect_contact: false"] : [],
      contact_pairs_lines: reach ? ["contact_pairs: []"] : ["contact_pairs:"].concat(pair.yaml),
      torso_box_lines: pair.torso && !reach ? ["torso_box:", "  depth_m: 0.20         # front-back thickness on the human; scaled by height ratio for robots"] : [] };
    const forb = [...new Set((reach ? [c.contact_pair] : []).concat(c.forbidden_pairs))];
    t.sanity_lines = forb.length ? ["sanity:", `  tau_m: ${fmtNum(c.forbidden_cm / 100)}`, "  forbidden_pairs:"].concat(...forb.map(k => spec.pairs[k].flow.map(f => "    - " + f))) : [];
    const s = c.success;
    t.success_lines = s === null ? ["success: {type: none}"] :
      ["success:", "  type: distance_duration", `  dist_m: ${fmtNum(s.cm / 100)}`, `  min_frames: ${fmtNum(s.min_frames)}`, `  pairs: ${s.pairs}`, `  agents: ${s.agents}`];
    const ms = spec.metric_scope;
    t.whole_clip = reach ? ms.whole_clip_reach : ms.whole_clip;
    const inw = reach ? [] : [ms.in_window_base[0]].concat(s ? [ms.in_window_success] : [], pair.torso ? [ms.in_window_torso] : [], ms.in_window_base.slice(1));
    t.in_window = "[" + inw.join(", ") + "]";
    return t;
  }

  function render(template, toks) {
    const out = [];
    for (const line of template) {
      const m = /^\{\{(\w+)\}\}$/.exec(line);
      if (m && Array.isArray(toks[m[1]])) out.push(...toks[m[1]]);
      else out.push(line.replace(/\{\{(\w+)\}\}/g, (_, k) => String(toks[k])));
    }
    return out.join("\n") + "\n";
  }

  /* -> {ok, errors, yaml, sentence} */
  function build(spec, choices) {
    const v = validate(spec, choices);
    if (!v.ok) return { ok: false, errors: v.errors, yaml: "", sentence: "" };
    const c = v.choices;
    return { ok: true, errors: [], yaml: render(spec.yaml_template, tokens(spec, c)), sentence: sentence(spec, c) };
  }

  function sentence(spec, c) {
    const st = spec.sentence_template, w = spec.words, base = { phrase: spec.pairs[c.contact_pair].phrase, fps: fmtNum(spec.fps_for_seconds) };
    if (c.interaction === "reach") return render([st.reach], Object.assign({}, base, { cm: fmtNum(c.forbidden_cm) })).trim();
    const win = render([st.window], Object.assign({}, base, { trigger_cm: fmtNum(c.trigger_cm), trigger_n: fmtNum(c.trigger_min_frames), release_cm: fmtNum(c.trigger_cm + 5) })).trim();
    const s = c.success;
    if (s === null) return win + " " + st.none;
    const secs = (s.min_frames / spec.fps_for_seconds).toFixed(2);
    return win + " " + render([st.success], Object.assign({}, base, { agents_word: w.agents[s.agents], pairs_word: w.pairs[s.pairs], cm: fmtNum(s.cm), n: fmtNum(s.min_frames), secs })).trim();
  }

  const api = { validate, build, render, tokens, sentence, fmtNum };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.BuilderCore = api;
})(typeof window !== "undefined" ? window : globalThis);
