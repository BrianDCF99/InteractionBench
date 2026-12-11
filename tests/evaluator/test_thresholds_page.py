"""Threshold ownership, part 2 (the page and its exports, run under node with the DOM stand-ins of
the other page tests): a chip with the basis and the origin
beside each threshold, the "Thresholds used" card, the built-in row named by its basis, the
threshold columns of the CSV exports, the reworded
recommendation-like places (item 10), and the JavaScript and Python descriptions of a metric's
thresholds agreeing."""

import csv
import io
import json
import re
import subprocess

import yaml
from evaluator_paths import PKG
from test_apply import _page_run
from test_library import user_dir  # noqa: F401  (autouse fixture: an empty configs/user/)
from test_metrics_page import needs_node
from test_physics_export_page import EXPORT, demo, rows_of, run
from test_thresholds import result

from evalkit import thresholds as TH
from evalkit.scenarios.scenario import scenario_from_dict

ROOT = PKG
WEB = ROOT / "web" / "metrics_prototype"
KIN = json.loads(json.dumps(result("handshake")["meta"]["thresholds"]))
SUCCESS_BLOCK = {
    "success": False,
    "dist_m": 0.3,
    "closest_gap_m": 0.3019,
    "n_window_frames": 74,
    "n_frames_under_threshold": 0,
    "margin_m": -0.0019,
    "threshold_label": "at default threshold 0.3 m",
}


def with_thresholds(data):
    """The report the page loads, as if it had been made with this change: meta.thresholds on the
    table, the basis summary, the metric map and the success block."""
    t = data["tables"][0]
    t["thresholds"] = KIN
    t["header"]["tuned"] = False
    t["header"]["basis_summary"] = "guess: 6, reported: 3, observed: 0, calibrated: 0"
    data["threshold_map"] = {k: list(v) for k, v in TH.METRIC_THRESHOLDS.items()}
    for rec in data["reports"]:
        rec["result"].setdefault("meta", {})["thresholds"] = KIN
        rec["result"].setdefault("in_window", {}).setdefault("success", {})["distance_std"] = dict(
            SUCCESS_BLOCK
        )
    from evalkit.page_data import page_data_from_records

    refreshed = page_data_from_records(data["reports"])["tables"][0]
    t["success_details"] = refreshed["success_details"]
    t["thresholds_by_column"] = refreshed["thresholds_by_column"]
    t["curves"] = {
        "fps": t["header"]["fps"],
        "human_raw": [1.0] * 70 + [12.3] * 10 + [1.0] * 100,
    }  # cm; the window of the fixture starts at frame 68


def page(tmp_path, page_report, acts, mutate=with_thresholds):
    return _page_run(tmp_path, page_report, {"actions": acts}, mutate)


WALK = [{"hash": "#rules"}, {"button": "Next: When it happens"}]


# ================================================================================================
# chips beside the thresholds
@needs_node
def test_each_window_threshold_has_its_basis_and_origin_chip_and_a_changed_value_becomes_your_guess(
    tmp_path, page_report
):
    res = page(
        tmp_path,
        page_report,
        [
            *WALK,
            {"change": "How close", "target": {"value": "40"}},
            {"button": "Next: How long it holds"},
        ],
    )
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        s[1].count("guess") >= 4 and s[1].count("default") >= 4 and "basis not recorded" not in s[1]
    )  # tau, k, margin and trim: guess, shipped default
    assert (
        "your value" in s[2]
        and "reported" in s[3]
        and "default" in s[3]
        and "basis not recorded" not in s[3]
    )  # tau was changed; the success distance is reported, default
    for k in ("distance_std",):
        assert k not in s[3]


@needs_node
def test_a_threshold_you_edit_is_written_as_your_guess_and_the_file_says_the_rules_page_wrote_it(
    tmp_path, page_report
):
    acts = [
        *WALK,
        {"change": "How close", "target": {"value": "40"}},
        {"button": "Next: How long it holds"},
        {"input": "Frames in a row", "value": "12"},
        {"change": "Success distance", "target": {"value": "25"}},
        {"button": "Export scenario and rules"},
    ]
    res = page(tmp_path, page_report, acts)
    doc = yaml.safe_load(res["blobs"][res["downloads"].index("handshake.yaml")])
    mine = {"basis": "guess", "source": "set by the user on the Rules page; no source given"}
    assert doc["provenance"] == {"created_by": "rules_page"}
    assert (
        doc["basis"]["trigger.tau_m"] == mine
        and doc["basis"]["success.dist_m"] == mine
        and doc["basis"]["success.min_frames"] == mine
    )
    assert (
        doc["basis"]["trigger.k_frames"]["basis"] == "guess"
        and "our own choice" in doc["basis"]["trigger.k_frames"]["source"]
    )  # untouched values keep their shipped basis
    assert (
        "success.max_std_m" not in doc["basis"]
    )  # the paper's std rule no longer exists in the file
    scn = scenario_from_dict(doc)
    assert scn.tau_m == 0.4 and scn.tuned is False and set(scn.threshold_values()) <= set(scn.basis)


@needs_node
def test_the_page_alone_without_a_basis_in_the_report_says_basis_not_recorded(
    tmp_path, page_report
):
    res = _page_run(
        tmp_path, page_report, {"actions": [*WALK, {"button": "Next: How long it holds"}]}
    )  # no mutate: a report from before this change
    s = [x["rootText"] for x in res["snaps"]]
    assert "basis not recorded" in s[1] and "basis not recorded" in s[2]


@needs_node
def test_show_the_human_gap_shows_a_number_and_changes_nothing(tmp_path, page_report):
    acts = [
        *WALK,
        {"button": "Show the human's largest gap"},
        {"button": "Next: How long it holds"},
        {"button": "Export scenario and rules"},
    ]
    res = page(tmp_path, page_report, acts)
    s = [x["rootText"] for x in res["snaps"]]
    assert "Suggest from the human clip" not in s[1]
    assert (
        "Observed on the human clip: the largest gap between the human wrists inside the window is 13 cm. Nothing was changed; it is a measurement, not a recommended value."  # noqa: E501 (retained literal/expectation)
        in s[2]
    )
    assert "observed" in s[2] and "35 cm" in s[2]  # the slider still shows 35 cm
    doc = yaml.safe_load(res["blobs"][res["downloads"].index("handshake.yaml")])
    assert (
        doc["trigger"]["tau_m"] == 0.35
        and "provenance" not in doc
        and doc["basis"]["trigger.tau_m"]["source"].startswith("our own choice")
    )


# ================================================================================================
# results tab and the built-in row
@needs_node
def test_results_tab_lists_every_threshold_with_value_basis_origin_and_source(
    tmp_path, page_report
):
    res = page(tmp_path, page_report, [{"hash": "#results"}])
    t = res["snaps"][0]["rootText"] if res.get("snaps") else res["rootText"]
    assert "Thresholds used" in t
    for name, val in (
        ("Foot skating speed threshold", "0.2 m/s"),
        ("Near-ground foot height", "0.05 m"),
        ("Floor height for penetration and skating", "0 m"),
        ("Inter-robot intended-contact tolerance", "2 cm"),
        ("Contact distance thresholds of precision / recall / F1", "[0.2, 0.35, 0.5] m"),
        ("trigger.tau_m", "0.35 m"),
        ("trigger.k_frames", "5 frames"),
        ("success.dist_m", "0.3 m"),
        ("success.min_frames", "10 frames"),
    ):
        assert name in t and val in t, name
    assert (
        "reported" in t
        and "guess" in t
        and "default" in t
        and "docs/metrics.pdf" in t
        and "shipped default: " in t
    )


@needs_node
def test_the_builtin_row_is_named_by_the_basis_of_its_thresholds_and_the_cells_say_yes_or_no(
    tmp_path, page_report
):
    res = page(tmp_path, page_report, [{"hash": "#rules"}])
    t = res["rootText"] if "rootText" in res else res["snaps"][0]["rootText"]
    assert "Built-in rule (thresholds: reported 3)" in t and "built-in rule (reported 3)" in t
    assert "guessed thresholds" not in t and "Built-in v1 rule" not in t
    assert not re.search(
        r"(?<![/\w])(pass|miss)(?![/\w])", t
    )  # the cells are yes / no; "pass/fail lines" (your lines) stays
    assert (
        "at default threshold 0.3 m; closest 30.19 cm, 0 of 74 window frames under, margin -0.19 cm"
        in t
    )
    assert (
        "success.dist_m 0.3 m" in t
        and "success.min_frames 10 frames" in t
        and "success.max_std_m 0.15 m" in t
    )


@needs_node
def test_the_physics_card_shows_the_fall_rules_with_their_basis(tmp_path, page_report, blocks):  # noqa: F811
    res = run(
        tmp_path,
        page_report,
        demo(blocks, ["gmr:pd", "gmr:yahmp"]),
        [{"hash": "#viewer"}, {"hash": "#results"}],
    )
    card, results = res["snaps"][0]["rootText"], res["snaps"][1]["rootText"]
    for s in (
        "rule_a.pelvis_z_m 0.45 m",
        "rule_a.min_duration_s 0.2 s",
        "rule_a.torso_force_n 0.01 N",
        "rule_c.height_error_m 0.25 m",
        "rule_c.rotation_error_rad 0.8 rad",
    ):
        assert s in card, s  # on the physics card of the Viewer page
    assert "reported" in card and "guess" in card and "default" in card
    assert (
        "Thresholds used" in results and "docs/scope.md" in results and "our own choice" in results
    )  # and in the Results tab's list


# ================================================================================================
# exports
@needs_node
def test_the_physics_export_names_the_fall_rule_thresholds_with_basis_and_origin(
    tmp_path, page_report, blocks
):  # noqa: F811
    res = run(tmp_path, page_report, demo(blocks, ["gmr:pd", "gmr:yahmp"]), EXPORT)
    text = res["blobs"][-1]
    assert next(ln for ln in text.splitlines() if not ln.startswith("#")).endswith(
        ",note,threshold,threshold_basis,threshold_origin"
    )
    rows = rows_of(text)
    first = {(r["controller"], r["metric"]): r for r in rows}
    f = first[("pd", "First fall (either robot)")]
    assert (
        f["threshold"] == "fall.rule_a.pelvis_z_m=0.45 m; fall.rule_a.min_duration_s=0.2 s"
        and f["threshold_basis"] == "reported; reported"
        and f["threshold_origin"] == "default; default"
    )
    assert first[("pd", "Robot 1 falls at")]["threshold"] == f["threshold"]
    assert (
        first[("pd", "Ticks with robot-robot contact")]["threshold"] == ""
    )  # a value no threshold decides has none


@needs_node
def test_the_kinematic_exports_have_the_threshold_columns(tmp_path, page_report):
    res = page(
        tmp_path, page_report, [{"hash": "#results"}, {"button": "Export"}, {"button": "Download"}]
    )
    text = res["blobs"][-1]
    head = next(
        csv.reader(io.StringIO("\n".join(ln for ln in text.splitlines() if not ln.startswith("#"))))
    )
    assert head[:7] == [
        "group",
        "metric",
        "unit",
        "your line",
        "thresholds used",
        "threshold basis",
        "threshold origin",
    ]
    rows = list(
        csv.DictReader(
            io.StringIO("\n".join(ln for ln in text.splitlines() if not ln.startswith("#")))
        )
    )
    assert rows and all(
        set(("thresholds used", "threshold basis", "threshold origin")) <= set(r) for r in rows
    )


# ================================================================================================
# item 10: wording
@needs_node
def test_recommendation_like_wording_is_gone_from_the_rules_page(tmp_path, page_report):
    res = page(
        tmp_path,
        page_report,
        [
            {"hash": "#rules"},
            *[
                {"button": "Next: " + n}
                for n in ("When it happens", "How long it holds", "Metrics", "Pass/fail lines")
            ],
        ],
    )
    everything = "\n".join(x["rootText"] for x in res["snaps"])
    for old in (
        "Suggested starting points",
        "Where a suggested number comes from",
        "smaller is better",
        "bigger is better",
        "Suggest from the human clip",
        "guessed thresholds",
    ):
        assert old not in everything, old
    last = res["snaps"][-1]["rootText"]
    assert (
        "Shipped example values for" in last
        and "Examples, not recommendations" in last
        and "Which direction is good is your decision" in last
        and "Where a number comes from" in last
    )


@needs_node
def test_the_demo_levels_and_hard_limits_are_labelled_as_example_values_with_their_basis(
    tmp_path, page_report, blocks
):  # noqa: F811
    acts = [
        {"hash": "#rules"},
        *[
            {"button": "Next: " + n}
            for n in ("When it happens", "How long it holds", "Metrics", "Pass/fail lines")
        ],
    ]
    res = run(tmp_path, page_report, demo(blocks, ["gmr:kinematic"]), acts)
    t = res["snaps"][-1]["rootText"]
    for s in (
        "Example: strict",
        "Example: medium",
        "Example: lenient",
        "Example values, not recommendations",
        "The hard-limit choices are examples too",
        "Hard limit (automatic fail), optional: example values",
    ):
        assert s in t, s
    assert (
        "Strict (" not in t and "Not recommendations. Strict, medium and lenient are GUESS" not in t
    )


def test_no_lower_is_better_claim_is_left_in_the_page_sources():
    text = (
        "\n".join(p.read_text() for p in sorted((WEB / "js").glob("*.js")))
        + (ROOT / "web" / "demo_page.js").read_text()
    )
    assert (
        '" is better"' not in text
        and "smaller is better" not in text
        and "guessed thresholds" not in text
        and "Built-in v1 rule" not in text
    )
    assert "registry convention" in text


# ================================================================================================
# JavaScript and Python describe the thresholds the same way
@needs_node
def test_js_and_python_describe_a_metrics_thresholds_identically():
    th = json.loads(json.dumps({**result("handshake")["meta"]["thresholds"]}))
    metrics = sorted(TH.METRIC_THRESHOLDS) + ["awd", "jerk"]
    js = r"""
global.window = { EM_CONFIG: { theme: {}, tabs: {}, metrics: { headline: {}, curveKeys: [] }, viewer: {} }, EM_DATA: { data: null, spec: null, presets: null } };
const C = require(process.argv[1]); const job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(job.metrics.map((m) => C.describeThresholds(m, job.th, job.map))));
"""  # noqa: E501 (retained literal/expectation)
    o = subprocess.run(
        ["node", "-e", js, str(WEB / "js" / "00_core.js")],
        input=json.dumps(
            {
                "metrics": metrics,
                "th": th,
                "map": {k: list(v) for k, v in TH.METRIC_THRESHOLDS.items()},
            }
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    got = json.loads(o.stdout)
    for m, g in zip(metrics, got, strict=False):
        assert g == list(TH.describe_for_metric(m, th)), m
    assert got[metrics.index("awd")] == ["", "", ""] and got[metrics.index("task_success")][
        1
    ].startswith("reported")
