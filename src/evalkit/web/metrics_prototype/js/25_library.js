"use strict";
// Library tab: the interaction types and what each one measures. DATA.library (configs/interaction_types.yaml, configs/user/, configs/clips.yaml) + HEADLINE.
// "Add interaction type" copies a shipped type's scenario: saved by evalkit serve (POST /api/types), downloaded as two files from file://.
const keyName = (k) => (DATA.labels && DATA.labels[k]) || k.replace(/_/g, " ");
const clipsText = (n) => (n ? n + (n === 1 ? " clip" : " clips") : "No clips yet");
const baseOf = (ty) => ty.based_on || ty.id;
const typeById = (id) => DATA.library.types.find((x) => x.id === id);

// same rules and file text as evalkit/library.py (tests/test_library.py checks they agree)
const MAX_ID = 40, MAX_NAME = 60;
const typeId = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
const copyScenario = (text, id, base) => "# Copied from " + base + " by the Library page. Edit freely: the shipped " + base + ".yaml is unchanged.\n" + text.replace(/^name:.*$/m, "name: " + id);
const USER_HEADER = "# Your interaction types, written by the Library page. Local to this machine (configs/user/ is gitignored).\nuser_types:\n";
const userFileText = (users) => USER_HEADER + users.map((u) => "  - " + JSON.stringify(u) + "\n").join("");
const shippedTypes = () => DATA.library.types.filter((x) => x.scenario);
function addError(f) {
  const name = f.name.trim(), id = typeId(name);
  if (!name) return "Enter a name.";
  if (!id) return "The name needs a letter or a digit.";
  if (name.length > MAX_NAME || id.length > MAX_ID) return "The name is too long (at most " + MAX_NAME + " characters).";
  return typeById(id) ? id + " is already an interaction type." : "";
}
async function saveType(f) {
  const err = addError(f), name = f.name.trim(), id = typeId(name);
  if (err) { f.msg = err; return render(); }
  if (!SERVED) {   // file://: a page cannot write into the repo, so the two files are downloaded
    const users = DATA.library.types.filter((x) => x.based_on).map((x) => ({ id: x.id, name: x.name, based_on: x.based_on }));
    download(id + ".yaml", copyScenario(typeById(f.base).scenario, id, f.base));
    download("interaction_types.yaml", userFileText([...users, { id, name, based_on: f.base }]));
    f.msg = "Nothing was saved. Put " + id + ".yaml in configs/user/scenarios/ and interaction_types.yaml in configs/user/, then rebuild the page. Or open the page through evalkit serve to save directly.";
    return render();
  }
  try {
    const resp = await fetch("/api/types", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, based_on: f.base }) });
    const body = await resp.json();
    if (!resp.ok || body.error) throw new Error(body.error || "the request failed");
    DATA.library.types = body.types; st.type = body.added; st.add = null; render();
  } catch (e) { f.msg = "Not saved: " + e.message; render(); }
}
async function refreshLibrary() {   // a built page holds the types of build time; the server knows the saved ones
  try {
    const resp = await fetch("/api/types");
    if (resp.ok) { DATA.library.types = (await resp.json()).types; render(); }
  } catch (e) { /* keep the types of build time */ }
}

function addForm() {
  const f = st.add, idText = h("span", { class: "mono", text: typeId(f.name) || "(made from the name)" });
  return h("div", {},
    h("div", { class: "fld" }, h("label", { text: "Name" }), h("input", { type: "text", value: f.name, "aria-label": "Name", oninput: (e) => { f.name = e.target.value; f.msg = ""; idText.textContent = typeId(f.name) || "(made from the name)"; } })),
    h("div", { class: "fld" }, h("label", { text: "Identifier" }), idText),
    h("div", { class: "fld" }, h("label", { text: "Copy from" }), h("select", { "aria-label": "Copy from", onchange: (e) => { f.base = e.target.value; } },
      shippedTypes().filter((x) => !x.based_on).map((x) => h("option", { value: x.id, selected: x.id === f.base }, x.name)))),
    h("div", { class: "btns" }, h("button", { onclick: () => saveType(f) }, "Save"), h("button", { onclick: () => { st.add = null; render(); } }, "Cancel")),
    f.msg ? h("div", { class: "small", role: "status", text: f.msg }) : null);
}

function libraryRow(ty) {
  const on = ty.id === st.type;
  return h("button", { class: "lib-row" + (on ? " on" : ""), "aria-pressed": String(on), onclick: () => { st.type = ty.id; render(); } },
    h("b", { text: ty.name }), h("span", { class: "small muted", text: (ty.based_on ? "Based on " + typeById(ty.based_on).name + " · " : "") + clipsText(ty.clips.length) }));
}

function libraryDetail(ty) {
  const keys = ty.stub ? [] : HEADLINE[baseOf(ty)] || [];
  const t = shown().find((x) => x.header.scenario === baseOf(ty));     // the page only holds reports for the types in CONFIG.scenarios
  const lines = ((st.rules[ty.id] || {}).rules || []).map((r) => h("div", { text: t ? ruleSentence(t, r) : r.metric }));
  const edit = () => { if (t) st.clip = t.clip_id; location.hash = "#rules"; };   // Rules opens on st.type, the type selected here
  return h("div", { class: "wcard" }, h("h2", { text: ty.name }), h("dl", { class: "kv" },
    h("dt", { text: "Identifier" }), h("dd", { class: "mono", text: ty.id }),
    h("dt", { text: "Also known as" }), h("dd", { text: ty.also_known_as.join(", ") || "none" }),
    h("dt", { text: "Metrics it measures (" + keys.length + ")" }), h("dd", {}, keys.length ? keys.map((k) => h("span", { class: "mpill", text: keyName(k) })) : "none"),
    h("dt", { text: "Your pass/fail lines" }), h("dd", {}, lines.length ? lines : "None yet."),
    h("dt", { text: "Clips of this type" }), h("dd", {}, ty.clips.length ? ty.clips.map((c) => h("div", { text: "Clip " + c.clip + " · " + c.source })) : "No clips yet")),
    h("div", { class: "btns" }, h("button", { disabled: !ty.doc, title: ty.doc ? null : "this type has no scenario yet", onclick: edit }, "Edit interactions")),
    helpNote("Editing this type", h("p", { class: "small muted", text: "Edit interactions opens the Rules page, where you can overwrite this type's defaults." })));
}

const libNav = () => h("div", { class: "btns", role: "group", "aria-label": "Library" }, [["types", "Interaction types"], ["sources", "Data sources"]].map(([k, txt]) =>
  h("button", { "aria-pressed": String((st.libView || "types") === k), onclick: () => { st.libView = k; render(); } }, txt)));
function renderLibrary() {
  if (st.libView === "sources") return h("div", {}, libNav(), h("h1", { text: "Data sources" }), helpNote("Data sources", h("p", { class: "small muted", text: "Say where your clips come from. For well-known sources the skeleton and frame rate are filled in." })), renderSources());
  const types = DATA.library.types, mine = types.filter((x) => x.based_on);
  st.type = st.type || types[0].id;
  const ty = typeById(st.type);
  return h("div", {}, libNav(), h("h1", { text: "Interaction types" }),
    helpNote("Interaction types", h("p", { class: "small muted", text: "Every clip belongs to one interaction type. Browse the defaults, add your own, and edit what each type measures." })),
    h("div", { class: "dgrid" }, h("div", { class: "panel" },
      h("div", { class: "wcard" }, h("h3", { text: "Default interaction types" }), types.filter((x) => !x.based_on).map(libraryRow)),
      DEMO_MENUS ? h("p", { class: "small muted", text: "Not in this demo: " + DEMO.not_in_demo.join(", ") + "." }) : h("div", { class: "wcard" }, h("h3", { text: "Your interaction types" }), mine.length ? mine.map(libraryRow) : h("p", { class: "small muted", text: "None yet." }),
        st.add ? addForm() : h("button", { onclick: () => { st.add = { name: "", base: shippedTypes()[0].id, msg: "" }; render(); } }, "Add interaction type"))),
      h("div", { class: "panel" }, libraryDetail(ty))));
}
