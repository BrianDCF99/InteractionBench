"""The demo workflow: ready targets are possible values, and the Viewer's "Show me where" list
follows the metrics chosen on Rules."""

import yaml
from evaluator_paths import PKG as ROOT
from test_apply import _page_run
from test_metrics_page import needs_node


def test_ready_targets_in_the_manifest_are_possible_values():
    cfg = yaml.safe_load((ROOT / "configs" / "demo.yaml").read_text())
    for typ, lines in cfg["lines"].items():
        for ln in lines:
            assert ln["unit"] == "cm" and ln["must_be"] in (
                "at_most",
                "at_least",
            )  # distances and depths only: a fraction would need 0 to 1
            assert 0 < ln["strict"] <= ln["medium"] <= ln["lenient"], (
                typ,
                ln["metric"],
            )  # never negative, never zero, ordered
            assert ln["source"] == "guess"  # shown as a guess, not a recommendation


@needs_node
def test_show_me_where_lists_the_chosen_metrics_and_says_when_there_are_no_per_frame_values(
    tmp_path, page_report
):
    res = _page_run(tmp_path, page_report, {"actions": [{"hash": "#viewer"}]})
    txt = res["snaps"][-1]["rootText"]
    assert (
        "Hand gap is large" in txt and "Hand is far from the human's" in txt
    )  # the hand gap has per-frame values
    assert (
        "Robot overlap is large (no per-frame values)" in txt
        and "Foot is skating (no per-frame values)" in txt
    )  # chosen, but no per-frame values
    assert (
        "Average workspace distance is flagged (no per-frame values)" in txt
    )  # any other chosen metric is listed too


@needs_node
def test_your_metrics_sits_below_the_metric_bank_and_its_step_is_skipped(tmp_path, page_report):
    acts = [
        {"hash": "#rules"},
        {"button": "Next: When it happens"},
        {"button": "Next: How long it holds"},
        {"button": "Next: Metrics"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    last = res["snaps"][-1]
    assert (
        "Which metrics to measure" in last["rootText"]
        and "Your metrics (optional)" in last["rootText"]
    )  # both on one page, the second below the first
    labels = [b[0] for b in last["buttons"]]
    assert "Next: Pass/fail lines" in labels and not any(
        ln.endswith("Your metrics") for ln in labels
    )  # the old step is out of the stepper and of Next


@needs_node
def test_a_metric_without_per_frame_values_gets_no_curve_and_no_jump_buttons(tmp_path, page_report):
    res = _page_run(
        tmp_path,
        page_report,
        {
            "actions": [
                {"hash": "#viewer"},
                {"change": "Show me where", "target": {"value": "overlap"}},
            ]
        },
    )
    last = res["snaps"][-1]
    assert "No per-frame values for this metric in the demo." in last["rootText"]
    assert ["Jump to worst frame", True] in last["buttons"] and [
        "Jump to best frame",
        True,
    ] in last["buttons"]  # disabled, never the hand-gap curve under another name
