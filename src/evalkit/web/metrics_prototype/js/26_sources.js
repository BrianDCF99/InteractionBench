"use strict";
// Library, "Data sources" view: the sources the repo lists and the clips from each. Read-only for now. Self-contained (it reads DATA.sources and
// DATA.library.types only) so it can move out of the Library when it is decided where sources and clips are added.
const OTHER = "Other";
const sourceClips = (src) => DATA.library.types.flatMap((ty) => ty.clips.filter((c) => c.source === src).map((c) => ({ clip: c.clip, type: ty })));

function renderSources() {
  const s = st.srcView = st.srcView || { source: DATA.sources[0] ? DATA.sources[0].name : OTHER, q: "", type: "" };
  const info = DATA.sources.find((x) => x.name === s.source);
  const body = h("tbody", {});
  const fill = () => {   // the clip table follows the search and the type filter without redrawing the page
    const q = s.q.trim().toLowerCase();
    const rows = sourceClips(s.source).filter((c) => (!s.type || c.type.id === s.type) && (!q || c.clip.toLowerCase().includes(q) || c.type.name.toLowerCase().includes(q) || c.type.id.includes(q)));
    body.replaceChildren(...(rows.length ? rows.map((c) => h("tr", {}, h("td", { text: c.clip }), h("td", { text: c.type.name }))) : [h("tr", {}, h("td", { text: "No clips match.", colspan: "2" }))]));
  };
  fill();
  return h("div", { class: "dgrid" }, h("div", { class: "panel" },
    h("div", { class: "wcard" }, h("div", { class: "fld" }, h("label", { text: "Motion capture source" }), h("select", { "aria-label": "Motion capture source", onchange: (e) => { s.source = e.target.value; render(); } },
      DATA.sources.map((x) => h("option", { value: x.name, selected: x.name === s.source }, x.name)), DEMO ? null : h("option", { value: OTHER, selected: s.source === OTHER }, OTHER))),
      info ? h("div", { class: "callout" }, h("b", { text: "Filled in for " + info.name }), h("br"), info.skeleton + " · " + info.fps + " frames per second", h("br"), h("span", { class: "small muted", text: info.basis }))
        : h("p", { class: "small muted", text: "Not listed in the repo: choose \"Other\" below to describe it." }),
      h("p", { class: "small muted", text: "Read-only: the sources come from configs/data_sources.yaml. Adding or editing a source is not built yet." })),
    DEMO ? null : h("div", { class: "wcard" }, h("h3", { text: "If you choose \"Other\"" }),
      h("div", { class: "fld" }, h("label", { text: "What is this source?" }), h("input", { type: "text", placeholder: "e.g. Lab capture, Oct 2026", "aria-label": "What is this source?" })),
      h("div", { class: "fld" }, h("label", { text: "Skeleton" }), h("select", { "aria-label": "Skeleton" }, ["22-joint body", "SMPL", "SMPL-X", "Other"].map((x) => h("option", { value: x }, x)))),
      h("div", { class: "fld" }, h("label", { text: "Frames per second" }), h("input", { type: "number", min: 1, step: "any", placeholder: "e.g. 30", "aria-label": "Frames per second" })),
      h("p", { class: "small", role: "note", text: "Nothing is saved: this form only shows what a source needs. The skeleton names are examples from the design." }))),
    h("div", { class: "panel" }, h("div", { class: "wcard" }, h("h3", { text: "Clips from this source" }), h("div", { class: "line" },
      h("div", { class: "fld" }, h("label", { text: "Search clips" }), h("input", { type: "search", placeholder: "Clip number or interaction type", "aria-label": "Search clips", oninput: (e) => { s.q = e.target.value; fill(); } })),
      h("div", { class: "fld" }, h("label", { text: "Filter by type" }), h("select", { "aria-label": "Filter by type", onchange: (e) => { s.type = e.target.value; fill(); } },
        h("option", { value: "" }, "All types"), DATA.library.types.filter((t) => t.clips.length).map((t) => h("option", { value: t.id, selected: t.id === s.type }, t.name))))),
      h("table", { class: "own" }, h("thead", {}, h("tr", {}, h("th", { text: "Clip" }), h("th", { text: "Interaction type" }))), body),
      h("div", { class: "btns" }, h("button", { disabled: true, title: "to do: design later" }, "Add your own clip"), st_chip("todo", "to do: design later")),
      h("p", { class: "small muted", text: "Showing the clips that already belong to " + s.source + ". Use the search to find one." }))));
}
