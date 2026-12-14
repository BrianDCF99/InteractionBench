"""The metrics prototype builder on a synthetic report.json (no dataset or clip files)."""

import importlib.util
import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import REPO
from test_summary import _run

B = importlib.import_module("evalkit.tools.build_metrics_page")


@pytest.fixture
def report(tmp_path):
    d = tmp_path / "reports"
    d.mkdir()
    runs = [
        _run("gmr", 0.294, 10.2, 14.3, success=False),
        _run("omni", 0.154, 0.0, 0.0665, awd=0.0991),
    ]
    p = d / "report.json"
    p.write_text(json.dumps(runs, indent=2))
    return p


def _data(index):
    """The data the built page embeds (data.js next to index.html): (decoded, raw JSON text)."""
    m = re.search(
        r"window\.EM_DATA\.data = (.*?);\n", (Path(index).parent / "data.js").read_text(), re.S
    )
    return json.loads(m.group(1)), m.group(1)


def page_js(index, mutate=None):
    """What a browser runs for the built page: its <script defer src> files in order as one string
    (config.js, data.js, js/*.js).
    mutate(data) edits the embedded data first."""
    index = Path(index)
    srcs = re.findall(r'<script defer src="([^"]+)"', index.read_text())
    texts = {s: (index.parent / s).read_text() for s in srcs}
    if mutate:
        data, raw = _data(index)
        mutate(data)
        texts["data.js"] = texts["data.js"].replace(raw, B.embed(data))
    return "\n".join(texts[s] for s in srcs)


SRC = Path(B.TEMPLATE).parent
JS_SOURCES = [
    *sorted((SRC / "js").glob("*.js")),
    B.SCHEMA_CORE,
    B.CORE,
    B.RULES_CORE,
]  # B.SCHEMA_CORE / B.CORE / B.RULES_CORE are copied into js/ by the builder
SOURCES = [
    Path(B.TEMPLATE),
    SRC / "css" / "page.css",
    SRC / "css" / "help.css",
    *JS_SOURCES,
    *sorted((SRC / "config").glob("*.json")),
]


def _all(files):
    return "\n".join(Path(f).read_text() for f in files)


def test_builder_leaves_the_input_byte_identical_and_writes_a_new_folder(report, tmp_path):
    before = report.read_bytes()
    out = B.build_page([report], tmp_path / "out" / "page")
    assert (
        report.read_bytes() == before
        and out.name == "index.html"
        and (out.parent / "data.js").read_text().count("EM_DATA.data =") == 1
    )
    assert sorted(
        f.relative_to(out.parent).as_posix() for f in out.parent.rglob("*") if f.is_file()
    ) == sorted(
        [
            "index.html",
            "config.js",
            "data.js",
            "css/page.css",
            "css/help.css",
            *(f"js/{f.name}" for f in sorted((SRC / "js").glob("*.js"))),
            "js/00_schemas.js",
            "js/05_builder.js",
            "js/10_rules.js",
        ]
    )


def test_refuses_to_overwrite_and_to_write_next_to_the_report(report, tmp_path):
    B.build_page([report], tmp_path / "page")
    with pytest.raises(FileExistsError):
        B.build_page([report], tmp_path / "page")
    with pytest.raises(ValueError):
        B.build_page([report], report.parent / "page2")
    assert not (report.parent / "page2").exists()


def test_default_out_is_inside_the_gitignored_site_folder(report):
    out = B.default_out([report])
    assert out.parent.name == "site" and out.name == "metrics_prototype_377"
    ignored = (REPO / ".gitignore").read_text().split()
    assert "site/" in ignored


def test_embedded_data_has_every_cell_status_shape_and_no_raw_markup(tmp_path, report):
    runs = json.loads(report.read_text())
    runs[0]["variant"] = "gmr</script><img src=x onerror=alert(1)>"
    bad = tmp_path / "evil" / "report.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps(runs))
    idx = B.build_page([bad], tmp_path / "page")
    html = "".join(f.read_text() for f in idx.parent.rglob("*") if f.is_file())
    data, raw = _data(idx)
    assert "<" not in raw and ">" not in raw and "&" not in raw
    assert "</script><img" not in html and "onerror=alert(1)>" not in html
    assert data["tables"][0]["columns"][0] == runs[0]["variant"]  # decoded back unchanged
    statuses = {
        c["status"]
        for t in data["tables"]
        for g in t["groups"]
        for r in g["rows"]
        for c in r["cells"]
    }
    assert {"ok", "na", "not_run"} <= statuses <= {"ok", "na", "not_run", "ran"}
    na = next(
        c
        for t in data["tables"]
        for g in t["groups"]
        for r in g["rows"]
        for c in r["cells"]
        if c["status"] == "na"
    )
    assert na["value"] is None and na["reason"]  # n/a carries a reason and no number
    assert (
        data["labels"]["awd"] == "Average workspace distance" and "clips" not in data
    )  # plain names from metric_groups.yaml


def test_template_has_no_network_storage_or_html_injection_paths():
    src = _all(SOURCES)  # index.html, css, js, config, and the two files the builder copies
    for banned in (
        "XMLHttpRequest",
        "localStorage",
        "sessionStorage",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "https://",
        "WebSocket",
        "document.write",
        "#report",
        "Full report",
    ):
        assert banned not in src, banned
    for banned in (
        "<link",
        'src="',
    ):  # only the shell index.html loads files, and only its own folder's
        assert banned not in _all(SOURCES[1:]), banned
    assert re.findall(r'(?:src|href)="([^"]+)"', Path(B.TEMPLATE).read_text()) and not re.search(
        r'(?:src|href)="(?:[a-z]+:|/)', Path(B.TEMPLATE).read_text()
    )
    assert (
        src.count("fetch(") == 3
        and src.count('fetch("/api/apply", ') == 1
        and src.count('fetch("/api/types"') == 2
    )  # the only requests: same-origin /api/apply and /api/types
    assert (
        src.count("http://") == 1 and 'SVGNS = "http://www.w3.org/2000/svg"' in src
    )  # an XML namespace name, not a request
    for word in (
        'role="tablist"',
        'role: "tab"',
        '["viewer", "Viewer"]',
        "ArrowRight",
        "same as",
        "near ceiling or nothing to find",
        "prefers-color-scheme",
        "prefers-reduced-motion",
        "focus-visible",
        "#D85A30",
        "#378ADD",
        "Rules met",
        "Longest run in window (frames)",
    ):
        assert word in src, word


def test_headline_keys_per_scenario_are_registry_keys():
    from evalkit.registry import load_registry

    head = json.loads((SRC / "config" / "metrics.json").read_text())["headline"]
    assert len(head["handshake"]) == 6 and head["hug"][:6] == head["handshake"]
    assert head["hug"][6:] == [
        "wrist_in_torso_share",
        "hand_gap_wrist_min4_hug",
        "hand_gap_handbody_min4_hug",
    ]
    assert {k for v in head.values() for k in v} <= set(load_registry())


# ---- the Charts tab, run under node with a tiny DOM stand-in
# --------------------------------------------------------------------------------------------------

STUB = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  focus() {} value = '';
}
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') };
const docL = {};
const document = { createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener: (k, f) => { docL[k] = f; } };
const sb = { document, location: { hash: process.argv[3] || '' }, window: { addEventListener() {} }, performance: { now: () => 0 },
  requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout() {}, console };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const root = byId.root, cls = (e, c) => (e.className || '').split(' ').includes(c);
function snap() {
  const panels = root.all((e) => cls(e, 'cpanel'));
  return {
    panels: panels.map((p) => ({ key: p.attrs.title, circles: p.all((e) => e.tagName === 'circle').length, rects: p.all((e) => e.tagName === 'rect').length,
                                 naText: p.all((e) => e.tagName === 'text' && e._text === 'n/a').length, gTitles: p.all((e) => e.tagName === 'g').map((g) => g.attrs.title), text: p.textContent })),
    headings: root.all((e) => e.tagName === 'h2').map((e) => e.textContent),
    tabs: byId.tabs.children.map((c) => [c.attrs.role, c.attrs['aria-selected'], c.textContent]),
    rootText: root.textContent, rowCount: root.all((e) => cls(e, 'row')).length,
    barClass: root.all((e) => cls(e, 'bar')).length, role: root.attrs.role,
    rowTitles: root.all((e) => cls(e, 'row')).map((e) => e.attrs.title), f1lines: root.all((e) => cls(e, 'f1line')).map((e) => e.textContent),
    rowsInfo: root.all((e) => cls(e, 'clickable')).map((e) => ({ title: e.attrs.title, disabled: e.attrs['aria-disabled'], pressed: e.attrs['aria-pressed'] })),
    inputs: root.all((e) => e.tagName === 'input').map((e) => e.attrs), buttons: root.all((e) => e.tagName === 'button').map((e) => e.textContent),
    polylines: root.all((e) => e.tagName === 'polyline').length, markers: root.all((e) => e.tagName === 'circle').length,
    underRects: root.all((e) => e.tagName === 'rect' && e.attrs.height === '7').length, svgs: root.all((e) => e.tagName === 'svg').length,
  };
}
const out = snap();
if ((process.argv[4] || '').includes('focus')) {
  const row = root.all((e) => cls(e, 'clickable') && (e.attrs.title || '').startsWith('hand_gap_wrist_rr_handshake'))[0];
  if (row && row.listeners.click) row.listeners.click();
  out.focus = snap();
  if (process.argv[4].includes('esc') && docL.keydown) { docL.keydown({ key: 'Escape' }); out.afterEsc = snap(); }
}
console.log(JSON.stringify(out));
"""  # noqa: E501 (embedded fixture source kept verbatim)
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run_page(tmp_path, report, hash_="#charts", mutate=None, mode="", curves=()):
    index = B.build_page(
        [report], tmp_path / f"page{len(list(tmp_path.glob('page*')))}", curves=curves
    )
    (tmp_path / "page.js").write_text(page_js(index, mutate))
    (tmp_path / "stub.js").write_text(STUB)
    out = subprocess.run(
        ["node", str(tmp_path / "stub.js"), str(tmp_path / "page.js"), hash_, mode],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_charts_tab_one_panel_per_headline_row_dot_for_zero_and_na_for_not_run(tmp_path, report):
    def to_not_run(data):
        awd = next(r for g in data["tables"][0]["groups"] for r in g["rows"] if r["key"] == "awd")
        awd["cells"][0] = {"value": None, "status": "not_run", "reason": "needs a thing <b>"}

    res = _run_page(tmp_path, report, hash_="#results", mutate=to_not_run)
    head = json.loads((SRC / "config" / "metrics.json").read_text())["headline"]["handshake"]
    assert sorted(p["key"] for p in res["panels"]) == sorted(
        head
    )  # one panel per headline row, nothing else
    assert res["headings"] == [
        "What each viewer is showing",
        "Matches the human",
        "Contact cost",
        "Motion quality",
        "Physical (physics runs only)",
    ]
    over = next(p for p in res["panels"] if p["key"] == "sphere_inter_robot_penetration")
    assert over["circles"] == 1 and over["rects"] == 1  # omni 0 -> a dot, gmr 10.2 -> a bar
    awd = next(p for p in res["panels"] if p["key"] == "awd")
    assert (
        awd["naText"] == 1 and awd["rects"] == 1 and "n/a: needs a thing <b>" in awd["text"]
    )  # not_run: n/a text and the reason, no bar, never 0
    assert all(
        any(t and p["key"] in t for t in p["gTitles"]) for p in res["panels"]
    )  # every bar carries the metric key
    assert (
        res["barClass"] == 0
        and "Placeholder: no physics results exist yet" in res["rootText"]
        and "Viewer 2" in res["rootText"]
    )


@needs_node
def test_viewer_tab_starts_with_a_human_and_two_robot_viewers_and_a_collapsed_summary(
    tmp_path, report
):
    res = _run_page(tmp_path, report, hash_="#viewer")
    assert res["barClass"] == 0 and res["role"] == "tabpanel"
    assert [x[0] for x in res["tabs"]] == ["tab"] * 4 and [x[2] for x in res["tabs"]] == [
        "Library",
        "Rules",
        "Viewer",
        "Results",
    ]  # Define success is hidden (config/tabs.json hiddenTabs)
    assert [x[1] for x in res["tabs"]] == ["false", "false", "true", "false"]
    txt = res["rootText"]
    for s_ in (
        "Viewer 1",
        "Human mocap",
        "Viewer 2",
        "Viewer 3",
        "Retargeted robot",
        "InterHuman · Handshake · clip 377 · GMR · Kinematic replay · No policy (kinematic replay)",
        "InterHuman · Handshake · clip 377 · OmniRetarget",
        "2 · Replay one metric",
        "Report details",
    ):
        assert s_ in txt, s_
    assert (
        "Viewer 4" not in txt and "3 · Metrics summary" not in txt and "Metrics summary" in txt
    )  # three viewers, the summary is a thin tab
    assert (
        re.search(r"Frame 0 of \d+ frames · 0.00 s", txt) and "video placeholder" in txt
    )  # the real clip says "of 141 frames" (checked in the browser)


@needs_node
def test_define_success_tab_is_a_preview_with_no_hand_width_no_cm_tolerance_and_four_share_steps(
    tmp_path, report
):
    res = _run_page(tmp_path, report, hash_="#define")
    txt = res["rootText"]
    assert "Preview: does not save or change any scenario file" in txt
    assert "hand width" not in txt.lower() and not re.search(
        r"\d\s*cm", txt
    )  # no cm tolerance, no hand width
    assert "forearm" in txt and "length not measured yet" in txt and "0.25" in txt
    rng = [i for i in res["inputs"] if i.get("type") == "range"]
    assert len(rng) == 1 and (rng[0]["min"], rng[0]["max"], rng[0]["step"], rng[0]["value"]) == (
        "60",
        "90",
        "10",
        "80",
    )
    assert "60  70  80  90" in txt and not re.search(
        r"\b(50|55|75|85|95|100)%", txt
    )  # only 60, 70, 80, 90 are offered
    assert re.search(
        r"about 58 of 72 frames, not counted in a row", txt
    )  # 72 = the fixture's window frames; 80% of 72 = 57.6, rounded up
    assert (
        "schema_version: 2" in txt
        and "Preview only: not validated against the code schema" in txt
        and "source: guess" in txt
    )
    assert (
        "Reference passes: pending" in txt
        and "Mismatched pair fails: pending" in txt
        and "guess = picked by us, no source" in txt
    )
    assert "start line" not in txt and "end line" not in txt
    assert not re.search(
        r"\b(saved|written|wrote|created|exported)\b", txt, re.I
    )  # nothing claims a file was written
    assert "interaction type" in txt.lower() and "(not scored yet)" in txt


def test_share_rounding_is_up_and_the_share_steps_are_fixed():
    assert '"shares": [60, 70, 80, 90]' in (SRC / "config" / "metrics.json").read_text()
    assert (
        "Math.floor((share * W + 99) / 100)" in (SRC / "js" / "00_core.js").read_text()
    )  # integer ceil: 80% of 73 -> 59


# ---- the gap-curve exporter and the focus mode (synthetic clip: no dataset files)
# --------------------------------------------------------------------------------------------------

X = importlib.import_module("evalkit.tools.export_gap_curves")

T_SYN, WIN = 60, [20, 50]


def _fake_clip(variant):
    from evalkit.keypoints import DEFAULT_HUMAN_KEYPOINTS
    from evalkit.robot_config import find_robot_config

    cfg = find_robot_config("g1")
    names = tuple(dict.fromkeys(cfg.keypoints.values()))
    rng = np.random.default_rng(7 if variant == "gmr" else 8)
    Jh = max(DEFAULT_HUMAN_KEYPOINTS.values()) + 1
    h1, h2 = rng.normal(size=(T_SYN, Jh, 3)), rng.normal(size=(T_SYN, Jh, 3))
    r1, r2 = rng.normal(size=(T_SYN, len(names), 3)), rng.normal(size=(T_SYN, len(names), 3))
    t = np.arange(T_SYN)
    k = DEFAULT_HUMAN_KEYPOINTS["right_wrist"]
    h1[:, k] = [0, 0, 1]
    h2[:, k] = np.stack([0.6 - 0.005 * t, 0 * t, 0 * t + 1], axis=1)
    i = names.index(cfg.keypoints["right_wrist"])
    gap = (
        0.45 if variant == "gmr" else 0.2
    ) - 0.004 * t  # metres, falls below 0.3 m for the second candidate early
    r1[:, i] = [0, 0, 1]
    r2[:, i] = np.stack([gap, 0 * t, 0 * t + 1], axis=1)
    return (
        types.SimpleNamespace(
            fps=30.0, n_frames=T_SYN, link_names=names, pos_h1=h1, pos_h2=h2, pos_r1=r1, pos_r2=r2
        ),
        names.index(cfg.keypoints["right_wrist"]),
        cfg,
    )


def _syn_report(tmp_path, wrong_cm=0.0):
    from evalkit.scenarios.scenario import scenario_for_clip

    scn = scenario_for_clip("377")[0]
    runs, clips = [], {}
    for v in ("gmr", "omni"):
        clip, i, cfg = _fake_clip(v)
        clips[v] = clip
        mean_m = float(
            np.linalg.norm(
                clip.pos_r1[WIN[0] : WIN[1], i] - clip.pos_r2[WIN[0] : WIN[1], i], axis=-1
            ).mean()
        )  # plain numpy, independent of the tool
        meta = {
            "clip_id": "377",
            "method": v,
            "robot": "g1",
            "source": "reference",
            "fps": 30.0,
            "n_frames": T_SYN,
            "scenario": "handshake",
            "height_ratio_robot_over_human": 0.8,
            "height_ratio_source": "fixed: synthetic",
            "hand_offset_m": {k: [float(x) for x in o] for k, o in cfg.hand_offset_m.items()},
        }
        sc = {
            "tau_m": scn.tau_m,
            "k_frames": scn.k_frames,
            "margin_m": scn.margin_m,
            "windows": [WIN],
            "tuned": True,
            "success": {
                "type": "handshake",
                "dist_m": 0.3,
                "min_frames": 10,
                "max_std_m": 0.15,
                "std_of": "distance",
            },
        }
        runs.append(
            {
                "clip_id": "377",
                "variant": v,
                "keypoint_profile": "anatomical",
                "tags": {},
                "origin": {},
                "verified": {},
                "result": {
                    "meta": meta,
                    "scenario": sc,
                    "in_window": {
                        "hand_gap": {"in_window": {"robot_mean_m": mean_m + wrong_cm / 100.0}}
                    },
                    "warnings": [],
                },
            }
        )
    p = tmp_path / "in" / "report.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(runs))
    return p, clips


def _loader(clips):
    return lambda path: clips[Path(path).stem.split("_", 1)[1]]


def test_exporter_is_read_only_and_checks_the_series_against_the_report(tmp_path):
    p, clips = _syn_report(tmp_path)
    before, site = p.read_bytes(), tmp_path / "site"
    msgs = []
    out = X.export(p, out=site / "gaps", load=_loader(clips), site=site, echo=msgs.append)
    assert p.read_bytes() == before and out.parent.parent == site
    data = json.loads(out.read_text())
    assert list(data)[:2] == ["schema", "schema_version"]  # read from a legacy report
    assert (data["schema"], data["schema_version"]) == ("interaction-eval.gap-curves.v1", 1)
    assert (
        data["unit"] == "cm"
        and data["threshold_cm"] == 30.0
        and data["rule"]["min_frames"] == 10
        and set(data["candidates"]) == {"gmr", "omni"}
    )
    assert (
        len(data["human_raw"]) == T_SYN
        and abs(data["human_scaled"]["values"][0] - data["human_raw"][0] * 0.8) < 1e-3
    )
    assert (
        all(
            abs(c["mean_over_window_cm"] - c["stored_in_report_cm"]) < 0.05
            for c in data["self_check"].values()
        )
        and len(msgs) == 2
    )
    with pytest.raises(X.ExportError, match="refusing to overwrite"):
        X.export(p, out=site / "gaps", load=_loader(clips), site=site, echo=msgs.append)


def test_exporter_refuses_to_write_outside_site_or_next_to_the_report(tmp_path):
    p, clips = _syn_report(tmp_path)
    site = tmp_path / "site"
    for bad in (tmp_path / "elsewhere", tmp_path / "data" / "x", p.parent / "gaps"):
        with pytest.raises(X.ExportError):
            X.export(p, out=bad, load=_loader(clips), site=site, echo=lambda s: None)
        assert not bad.exists()


def test_exporter_writes_nothing_and_prints_both_numbers_on_a_mismatch(tmp_path):
    p, clips = _syn_report(tmp_path, wrong_cm=1.0)
    site, msgs = tmp_path / "site", []
    with pytest.raises(X.ExportError, match="nothing was written"):
        X.export(p, out=site / "gaps", load=_loader(clips), site=site, echo=msgs.append)
    assert not (site / "gaps").exists() and any(
        "MISMATCH" in m and "stored in report" in m and "mean over window frames" in m for m in msgs
    )


@needs_node
def test_replay_uses_the_exported_gap_curve_for_flags_and_the_worst_frame(tmp_path):
    p, clips = _syn_report(tmp_path)
    site = tmp_path / "site"
    curves = X.export(p, out=site / "gaps", load=_loader(clips), site=site, echo=lambda s: None)
    # the page builder needs a full report for the summary, so the page uses the summary fixture
    # report (same clip id and window)
    rep = tmp_path / "rep" / "report.json"
    rep.parent.mkdir()
    import test_summary

    full = [
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0.0, 0.0665),
    ]
    for r in full:
        r["result"]["scenario"]["windows"] = [WIN]
    rep.write_text(json.dumps(full))
    plain = _run_page(tmp_path, rep, hash_="#viewer")
    assert (
        "No per-frame gap curve is loaded for that viewer's clip." in plain["rootText"]
        and plain["polylines"] == 0
    )
    res = _run_page(tmp_path, rep, hash_="#viewer", curves=[curves])
    assert (
        res["polylines"] == 4 and res["markers"] == 4 and res["underRects"] >= 1
    )  # human raw, scaled human, gmr, omni; one marker each, plus the two dots of the legend swatch
    assert (
        "Flagged: the hand gap is above 30 cm" in res["rootText"]
        and "Worst frame: " in res["rootText"]
    )
    assert (
        "Robot and human frames are aligned by an assumption (frame 0)." in res["rootText"]
        and "threshold 30 cm" in res["rootText"]
    )


def _two_length_runs(tmp_path):
    """The synthetic clip, but the way clip 377 really is: the second run has one more frame (and a
    window that reaches it), and its gap is largest there."""
    p, clips = _syn_report(tmp_path)
    site = tmp_path / "site"
    curves = X.export(p, out=site / "gaps", load=_loader(clips), site=site, echo=lambda s: None)
    cv = json.loads(Path(curves).read_text())
    cv["candidates"]["omni"]["values"] = cv["candidates"]["omni"]["values"] + [99.0]
    cv["candidates"]["omni"]["windows"] = [[WIN[0], T_SYN + 1]]
    Path(curves).write_text(json.dumps(cv))
    import test_summary

    full = [
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0.0, 0.0665),
    ]
    for r, n in zip(full, (T_SYN, T_SYN + 1), strict=False):
        r["result"]["meta"]["n_frames"] = n
        r["result"]["scenario"]["windows"] = [[WIN[0], n if n > T_SYN else WIN[1]]]
    rep = tmp_path / "rep" / "report.json"
    rep.parent.mkdir()
    rep.write_text(json.dumps(full))
    return rep, curves


def test_page_data_keeps_each_runs_own_frame_count_rate_and_window(tmp_path):
    rep, _ = _two_length_runs(tmp_path)
    from evalkit.page_data import page_data

    rf = page_data([rep])["tables"][0]["run_frames"]
    assert (
        rf["gmr"]["n_frames"] == T_SYN
        and rf["omni"]["n_frames"] == T_SYN + 1
        and rf["gmr"]["window"] == list(WIN)
        and rf["omni"]["window"] == [WIN[0], T_SYN + 1]
    )


@needs_node
def test_each_viewers_flags_and_worst_frame_use_that_runs_own_window(tmp_path):
    rep, curves = _two_length_runs(tmp_path)
    from test_apply import _page_run

    res = _page_run(
        tmp_path,
        rep,
        {
            "actions": [
                {"hash": "#viewer"},
                {"change": "Jump using the flags of", "target": {"value": "3"}},
                {"change": "Jump using the flags of", "target": {"value": "2"}},
            ]
        },
        curves=[curves],
    )["snaps"]
    omni, gmr = res[1]["rootText"], res[2]["rootText"]
    assert (
        f"Worst frame: {T_SYN}." in omni and f"of {T_SYN + 1} frames" in omni
    )  # the extra last frame is inside Omni's window and is its worst frame
    assert (
        f"Worst frame: {T_SYN}." not in gmr and "Worst frame: " in gmr
    )  # GMR's window stops at its own end
    assert (
        "Interaction window per viewer: Viewer 2 (GMR)" in omni and "different frame counts" in omni
    )


@needs_node
def test_define_success_tab_has_a_continue_button(tmp_path, report):
    res = _run_page(tmp_path, report, hash_="#define")
    assert [x[2] for x in res["tabs"]] == ["Library", "Rules", "Viewer", "Results"] and [
        x[1] for x in res["tabs"]
    ] == ["false"] * 4  # hidden tab: still routable by its #hash, no tab selected
    for s in (
        "Preview: does not save or change any scenario file",
        "Choices do not change the report numbers yet.",
        "Use defaults and continue to Viewer",
    ):
        assert s in res["rootText"]


# ---- the split page: every js file is a classic script (no modules, no storage, no innerHTML), and
# the rules engine has no DOM ----

BAN = {
    "import/export": r"^\s*(import|export)\b|\bimport\s*\(",
    "innerHTML": r"innerHTML|outerHTML|insertAdjacentHTML",
    "storage": r"localStorage|sessionStorage|indexedDB",
    "module script": r"type\s*=\s*[\"']module",
    "external url": r"https?://(?!www\.w3\.org/2000/svg\")",
}
DOM = (
    r"\b(document|navigator|location|createElement\w*|getElementById|querySelector\w*"
    r"|addEventListener|innerHTML|textContent)\b|\bwindow\s*[.\[)]|typeof "
    r"window"
)


def _scan(name, text):
    for what, rx in BAN.items():
        assert not re.search(rx, text, re.M), f"{name}: {what}"
    calls, urls = (
        re.findall(r"\bfetch\s*\(", text),
        re.findall(r'\bfetch\("(/api/[a-z]+)"', text),
    )  # only same-origin calls to evalkit serve, from these two files
    assert len(calls) == len(urls) and set(urls) <= {
        "50_define.js": {"/api/apply"},
        "25_library.js": {"/api/types"},
    }.get(Path(name).name, set()), f"{name}: fetch"


@pytest.mark.parametrize("f", SOURCES, ids=lambda f: f.name)
def test_each_source_file_has_no_modules_storage_innerhtml_or_stray_requests(f):
    _scan(f.name, f.read_text())


def test_each_built_file_has_no_modules_storage_innerhtml_or_stray_requests_and_the_rules_engine_has_no_dom(  # noqa: E501 (original test name)
    report, tmp_path
):
    out = B.build_page([report], tmp_path / "page").parent
    built = sorted(f for f in out.rglob("*") if f.is_file())
    assert len(built) == 26  # shared help script and stylesheet are exported too
    for f in built:
        _scan(str(f.relative_to(out)), f.read_text())
    for f in (
        B.RULES_CORE,
        out / "js" / "10_rules.js",
        B.SCHEMA_CORE,
        out / "js" / "00_schemas.js",
    ):
        assert not re.search(DOM, f.read_text()), (
            f"{f.name}: the rules engine and the version check must not touch the DOM"
        )
    assert (out / "js" / "10_rules.js").read_text() == B.RULES_CORE.read_text() and (
        out / "js" / "05_builder.js"
    ).read_text() == B.CORE.read_text()
    assert (out / "js" / "00_schemas.js").read_text() == B.SCHEMA_CORE.read_text()
