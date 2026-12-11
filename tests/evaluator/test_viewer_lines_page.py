"""What the page tells the viewer about the distance line (web/metrics_prototype/js/00_core.js
measureConfig & co, run under node), and the page code that sends it.

The point is the one the report measured at; the reader's target is the only target ever drawn
(never the tool's default); the label is rounded the way the chart's
stored series is; the toggle hides the line."""

import json
import re
import subprocess

from evaluator_paths import PKG
from test_metrics_page import needs_node

WEB = PKG / "web"
CORE = WEB / "metrics_prototype" / "js" / "00_core.js"
JS = r"""
global.window = { EM_CONFIG: { theme: {}, tabs: {}, metrics: { headline: {}, curveKeys: [] }, viewer: {} }, EM_DATA: { data: null, spec: null, presets: null } };
const C = require(process.argv[1]), job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify({ cfg: job.cfgs.map((c) => C.measureConfig(c)), pts: job.points.map(C.measurePointOf), dec: job.series.map(C.seriesDecimals), thr: job.lims.map(C.readerThresholdCm) }));
"""  # noqa: E501 (retained literal/expectation)


def run(**job):
    o = subprocess.run(
        ["node", "-e", JS, str(CORE)],
        input=json.dumps({"cfgs": [], "points": [], "series": [], "lims": [], **job}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    return json.loads(o.stdout)


@needs_node
def test_the_point_follows_what_the_report_measured():
    r = run(points=["wrist origin", "palm point", "hand body origin", "point not recorded", None])
    assert r["pts"] == [
        "wrist",
        "palm",
        None,
        None,
        None,
    ]  # a hand body origin or an unrecorded point has no line


@needs_node
def test_only_the_readers_own_target_is_ever_drawn_never_the_tools_default():
    lims = [
        {"cm": 25, "src": "your passing target", "hard": None},
        {
            "cm": 30,
            "src": "stored default: the scenario's success distance, basis reported",
            "hard": None,
        },
        {"cm": 20, "src": "stored default, basis guess", "hard": None},
        None,
    ]
    assert run(lims=lims)["thr"] == [25, None, None, None]


@needs_node
def test_the_label_is_rounded_the_way_the_stored_series_is():
    r = run(
        series=[[1.5, 2.25, 35.1], [35.123, 9.5, 12.34], [5.57462, 13.549984], [10, 20], [1e-7], []]
    )
    assert r["dec"] == [2, 3, 6, 0, 0, 0]


@needs_node
def test_the_config_has_everything_the_viewer_needs_and_the_toggle_hides_the_line():
    base = {
        "scenario": "hug",
        "point": "palm",
        "thresholdCm": 25,
        "fallFrame": 8,
        "vals": [1.234, 5.6],
    }
    on, off, none_point, hs = run(
        cfgs=[
            {**base, "show": True},
            {**base, "show": False},
            {**base, "show": True, "point": None},
            {"scenario": "handshake", "point": "wrist", "show": True, "vals": []},
        ]
    )["cfg"]
    assert on == {
        "show": True,
        "scenario": "hug",
        "point": "palm",
        "threshold_cm": 25,
        "fall_frame": 8,
        "round_decimals": 3,
    }
    assert (
        off["show"] is False and off["point"] == "palm"
    )  # hidden, everything else kept so the toggle is instant
    assert (
        none_point["show"] is False
    )  # a point the viewer cannot draw: no line, whatever the toggle says
    assert hs == {
        "show": True,
        "scenario": "handshake",
        "point": "wrist",
        "threshold_cm": None,
        "fall_frame": None,
        "round_decimals": 0,
    }


def test_the_page_sends_the_config_to_the_viewer_and_keeps_the_fallback_panes():
    src = (WEB / "demo_page.js").read_text()
    assert (
        "ibViewer.setMeasure(cfg)" in src
        and "measureConfig({ ...x.meas, show: vw().showGap" in src
        and "readerThresholdCm(gapLimit(" in src
    )
    assert (
        'x.canLine === false ? " · this viewer build has no distance line"' in src
    )  # an older build keeps working, and says so
    assert (
        "x.frame.contentWindow.ibViewer.measureInfo()" in src
        and "catch (err) { x.canLine = false; }" in src
    )
    assert (
        "framesPane(tl, i, color)" in src
        and "The 3D viewer did not start" in src
        and "function demoGap" in src
    )  # the JPEG fallback and the note are still there
    assert re.search(
        r"v3Measure\(x\); v3Caption\(x, f\); v3Gap\(x, f\);", src
    )  # sent with every frame, only when it changed (measureSent)
    assert "if (cfg === x.measureSent) return;" in src
    shown = (WEB / "metrics_prototype" / "js" / "32_viewer_page.js").read_text()
    assert (
        'box("Show hand gap on the clip", "showGap")' in shown
    )  # the one toggle, for the JPEG overlay and the 3D line


def test_the_page_tells_the_viewer_nothing_about_a_verdict():
    seg = (WEB / "demo_page.js").read_text()
    seg = seg[seg.index("function v3Measure") : seg.index("const pairWords")]
    for word in ("defaultVerdict", "lineDetails", "success", "verdict", "statusChip", "GAP_COLORS"):
        assert word not in seg, word
