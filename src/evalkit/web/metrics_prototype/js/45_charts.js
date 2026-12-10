"use strict";
// ---- one chart panel (used by the Results tab) ------------------------------------------------------------------------------------
function panelSvg(p) {
  const n = p.bars.length, sw = 56, bw = 34, W = 24 + n * sw, base = 100, top = 22, plot = base - top;
  const svg = sv("svg", { viewBox: "0 0 " + W + " 122", role: "img", "aria-label": p.name }, sv("line", { class: "axis", x1: 8, x2: W - 8, y1: base, y2: base }));
  p.bars.forEach((b, i) => {
    const cx = 12 + i * sw + sw / 2, g = sv("g", { title: b.title, opacity: b.degenerate ? 0.4 : (b.selected ? 1 : CONFIG.mutedOpacity) }, sv("title", { text: b.title }));
    if (b.kind === "bar") {
      const hgt = Math.max(2, b.frac * plot);
      g.append(sv("rect", { x: cx - bw / 2, y: base - hgt, width: bw, height: hgt, fill: b.color || candColor(b.cand), rx: 2 }),
               sv("text", { class: "lbl", x: cx, y: base - hgt - 4, "text-anchor": "middle", text: fmt(b.value) }));
    } else if (b.kind === "dot") {
      g.append(sv("circle", { cx, cy: base - 4, r: 4, fill: b.color || candColor(b.cand) }), sv("text", { class: "lbl", x: cx, y: base - 12, "text-anchor": "middle", text: "0" }));
    } else {
      g.append(sv("text", { class: "na", x: cx, y: base - 10, "text-anchor": "middle", text: b.kind === "ran" ? "ran" : "n/a" }));
    }
    const nm = b.label || candName(b.cand), short = nm.length > 9 ? nm.slice(0, 8) + "…" : nm;
    g.append(sv("text", { class: "cand", x: cx, y: base + 13, "text-anchor": "middle", text: short }));
    svg.append(g);
  });
  if (p.line) svg.append(sv("line", { class: "thr", x1: 8, x2: W - 8, y1: base - p.line.frac * plot, y2: base - p.line.frac * plot }), sv("text", { class: "cand", x: W - 8, y: base - p.line.frac * plot - 3, "text-anchor": "end", text: "your line " + fmt(p.line.value) }));
  return svg;
}
function panelNode(p) {
  const reasons = new Map();
  p.bars.filter((b) => b.kind === "na" || b.kind === "ran").forEach((b) => { const k = (b.kind === "ran" ? "ran" : "n/a") + (b.reason ? ": " + b.reason : ""); reasons.set(k, [...(reasons.get(k) || []), candName(b.cand)]); });
  return h("div", { class: "cpanel" + (p.dupOf ? " dup" : ""), title: p.key },
    panelSvg(p),
    h("div", {}, h("b", { text: p.name }), p.unit ? h("span", { class: "small muted", text: " (" + p.unit + ")" }) : null),
    p.better ? h("div", { class: "small muted", text: p.better }) : null,
    p.dupOf ? h("span", { class: "badge", text: "same as " + p.dupOf }) : null,
    p.degenerate ? h("span", { class: "badge", text: "near ceiling or nothing to find" }) : null,
    [...reasons].map(([why, who]) => h("div", { class: "small muted", text: who.join(", ") + " " + why })));
}
