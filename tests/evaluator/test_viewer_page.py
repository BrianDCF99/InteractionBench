"""The Viewer tab's behaviour: viewers, the collapsed and open metrics summary, and what a viewer
set to a physics run shows. Same DOM stand-ins as the other page tests."""

from evaluator_paths import PKG as ROOT_PKG
from test_apply import _page_run
from test_metrics_page import needs_node

TO_LINES = [
    {"hash": "#rules"},
    *[
        {"button": "Next: " + n}
        for n in ("When it happens", "How long it holds", "Metrics", "Pass/fail lines")
    ],
]


@needs_node
def test_viewer_type_choice_done_change_type_and_count(tmp_path, page_report):
    acts = [
        {"hash": "#viewer"},
        {"button": "Edit"},
        {"button": "Change type"},
        {"button": "2"},
        {"button": "4"},
    ]
    s = [x["rootText"] for x in _page_run(tmp_path, page_report, {"actions": acts})["snaps"]]
    assert (
        "Motion capture source" in s[1]
        and "Interaction type" in s[1]
        and "Retargeting method" not in s[1]
    )  # a human viewer needs source, type and clip only
    assert "What do you want to watch here?" in s[2]  # Change type empties the viewer
    assert (
        "Viewer 3" not in s[3] and "Viewer 2" in s[3] and "Viewer 4" in s[4]
    )  # 2 viewers drop viewers 3 and 4; 4 brings back an empty fourth


@needs_node
def test_a_robot_viewer_asks_for_method_mode_and_policy_and_a_physics_run_has_no_data(
    tmp_path, page_report
):
    acts = [
        {"hash": "#viewer"},
        {"button": "4"},
        {"button": "Retargeted robot: one method"},
        {"change": "Mode of viewer 4", "target": {"value": "physics"}},
        {"button": "Done"},
        {"button": "Metrics summary"},
    ]
    s = [x["rootText"] for x in _page_run(tmp_path, page_report, {"actions": acts})["snaps"]]
    for w in (
        "Retargeting method",
        "Mode",
        "Policy",
        "Kinematic replay",
        "Physics (PD) (no results yet)",
        "No policy (kinematic replay)",
        "Policy 1 (example name)",
    ):
        assert w in s[2], w
    assert (
        "InterHuman · Handshake · clip 377 · GMR · Physics (PD)" in s[4]
        and "no data for this run" in s[4]
    )
    assert "Viewer 4" in s[5] and "no data" in s[5]  # its column in the summary has no numbers


@needs_node
def test_metrics_summary_is_collapsed_by_default_then_shows_values_lines_and_tallies(
    tmp_path, page_report
):
    acts = [
        *TO_LINES,
        {"change": "Metric", "target": {"value": "awd"}},
        {"input": "Value", "value": "0.2"},
        {"button": "Add line"},
        {"hash": "#viewer"},
        {"button": "Metrics summary"},
        {"button": "Collapse"},
    ]
    s = [x["rootText"] for x in _page_run(tmp_path, page_report, {"actions": acts})["snaps"]]
    shut, opened, again = s[-3], s[-2], s[-1]
    assert (
        "3 · Metrics summary" not in shut and "Metrics summary1 of 1 · 1 of 1" in shut
    )  # a thin tab showing one tally per robot viewer
    for w in (
        "3 · Metrics summary",
        "Matches the human",
        "Average workspace distance",
        "at most 0.2",
        "Physical (physics runs only)",
        "1 of 1 met",
        "no line",
    ):
        assert w in opened, w
    assert "Human mocap viewers are the reference and are not scored." in opened
    assert "3 · Metrics summary" not in again


def test_the_viewer_offers_only_gmr_and_omni_and_their_colours_stay_orange_and_blue():
    import json

    from evalkit.viewer_options import viewer_options

    assert viewer_options()["methods"] == ["gmr", "omni"]
    web = ROOT_PKG / "web" / "metrics_prototype" / "config"
    colors, theme = (
        json.loads((web / "viewer.json").read_text())["colors"],
        json.loads((web / "theme.json").read_text())["colors"],
    )
    assert (colors[1], colors[2]) == ("#D85A30", "#378ADD") and (theme["gmr"], theme["omni"]) == (
        "#D85A30",
        "#378ADD",
    )  # viewer 2 and 3 (GMR, Omni by default); the old method colours agree


@needs_node
def test_method_choice_lists_only_gmr_and_omni_and_viewers_2_and_3_start_as_gmr_and_omni(
    tmp_path, page_report
):
    res = _page_run(
        tmp_path,
        page_report,
        {
            "actions": [
                {"hash": "#viewer"},
                {"button": "4"},
                {"button": "Retargeted robot: one method"},
            ]
        },
    )
    s = res["snaps"]
    assert (
        "GMR · Kinematic replay" in s[0]["rootText"]
        and "OmniRetarget · Kinematic replay" in s[0]["rootText"]
    )  # the two default robot viewers
    form = s[2]["rootText"]
    assert (
        "GMR" in form
        and "OmniRetarget" in form
        and "gmr_partner" not in form
        and "omni_shifted" not in form
    )


@needs_node
def test_full_results_exports_the_embedded_report_records_of_the_chosen_runs(tmp_path, page_report):
    import json as js

    records = js.loads(page_report.read_text())
    acts = [
        {"hash": "#results"},
        {"button": "Export"},
        {"change": "Metrics summary (CSV)", "target": {"checked": False}},
        {"change": "Full results (report.json)", "target": {"checked": True}},
        {"change": "Viewer 3", "target": {"checked": False}},
        {"button": "Download"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    assert res["downloads"] == ["interactionbench_handshake_377_report.json"]
    got = js.loads(res["blobs"][0])
    assert (
        got == [r for r in records if r["variant"] == "gmr"] and got
    )  # exactly the records of the ticked run, as stored in report.json
