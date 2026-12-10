"""The hard limit (automatic fail) next to a passing target: validation, saving, and that both
rules engines agree."""

import json
import subprocess

import pytest
import yaml
from evaluator_paths import PKG as ROOT
from test_metrics_page import needs_node

from evalkit import rules as R
from evalkit.scenarios.scenario import scenario_from_dict

CORE = ROOT / "web" / "rules_core.js"
TABLE = {
    "clip_id": "1",
    "columns": ["a"],
    "header": {"scenario": "handshake"},
    "groups": [
        {
            "group": "g",
            "rows": [
                {"key": "hand_gap", "unit": "cm", "cells": [{"status": "ok", "value": 29.4}]},
                {"key": "kept", "unit": "fraction", "cells": [{"status": "ok", "value": 0.9}]},
            ],
        }
    ],
}


def doc(metric, must_be, value, unit, limit=None, limit_unit=None):
    r = {
        "id": "r1",
        "metric": metric,
        "must_be": must_be,
        "value": {"value": value, "unit": unit, "source": "guess"},
    }
    if limit is not None:
        r["hard_limit"] = {"value": limit, "unit": limit_unit or unit, "source": "guess"}
    return {"rules_version": 1, "interaction_type": "handshake", "rules": [r]}


CASES = [
    (doc("hand_gap", "at_most", 30, "cm", 40), True),
    (doc("hand_gap", "at_most", 30, "cm", 30), True),  # past the target, or equal: fine
    (
        doc("hand_gap", "at_most", 30, "cm", 25),
        False,
    ),  # below the target: it would fail before it misses
    (doc("kept", "at_least", 0.8, "fraction", 0.5), True),
    (doc("kept", "at_least", 0.8, "fraction", 0.9), False),
    (doc("hand_gap", "at_most", 30, "cm", 40, "m"), False),
    (doc("hand_gap", "at_most", 30, "cm"), True),
]  # unit must equal the target's


def py(d):
    """(ok, errors) of evalkit.rules.validate, which raises RulesError for a bad file."""
    try:
        R.validate(d, [TABLE])
        return True, []
    except R.RulesError as e:
        return False, list(e.errors)


def js(expr, payload):
    code = (
        f"const R=require({json.dumps(str(CORE))}); const "
        f"p=JSON.parse(require('fs').readFileSync(0,'utf8')); console.log(JSON.stringify({expr}));"
    )
    out = subprocess.run(
        ["node", "-e", code], input=json.dumps(payload), capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_limit_must_be_past_the_target_and_both_engines_agree():
    got_js = js(
        "p.cases.map((d) => R.validate(d, [p.table]).ok)",
        {"cases": [c for c, _ in CASES], "table": TABLE},
    )
    got_py = [py(c)[0] for c, _ in CASES]
    assert got_js == got_py == [ok for _, ok in CASES]
    bad = py(CASES[2][0])[1]
    assert any("hard_limit.value: must be at least the target" in e for e in bad)
    assert any("must be at most the target" in e for e in py(CASES[4][0])[1])
    assert any("hard_limit.unit" in e for e in py(CASES[5][0])[1])


@needs_node
def test_hard_limit_is_written_to_the_rules_file_and_read_back():
    d = CASES[0][0]
    text_js = js("R.dump(p)", d)
    assert text_js == R.dump(d) and "hard_limit: {value: 40, unit: cm, source: guess}" in text_js
    back = js("R.parse(p)", text_js)
    assert back["ok"] and back["doc"]["rules"][0]["hard_limit"] == {
        "value": 40,
        "unit": "cm",
        "source": "guess",
    }
    assert (
        R.load_text(text_js)["rules"][0]["hard_limit"]["value"] == 40
    )  # evalkit's own reader loads what the page writes


def test_a_scenario_file_with_hard_limits_still_loads_in_evalkit():
    d = yaml.safe_load((ROOT / "scenarios" / "handshake.yaml").read_text())
    d["hard_limits"] = [
        {
            "metric": "hand_gap_wrist_rr_handshake",
            "must_be": "at_most",
            "value": 40,
            "unit": "cm",
            "source": "guess",
        }
    ]
    assert (
        scenario_from_dict(d).name == "handshake"
    )  # a new optional key; the loader ignores what it does not know


def test_demo_hard_limit_choices_are_possible_values_for_their_line():
    cfg = yaml.safe_load((ROOT / "configs" / "demo.yaml").read_text())
    n = 0
    for typ, lines in cfg["lines"].items():
        for ln in lines:
            for v in ln.get("limit_cm", []):
                n += 1
                assert v >= ln["strict"] and ln["must_be"] == "at_most" and ln["unit"] == "cm", (
                    typ,
                    ln["metric"],
                    v,
                    # past at least the strict target (the page disables a choice that is not past
                    # the
                    # chosen target)
                )
    assert n >= 6


# ---- the three verdicts
# --------------------------------------------------------------------------------------------------

GAP = "hand_gap_wrist_rr_handshake"
TABLE3 = {
    "clip_id": "1",
    "columns": ["a"],
    "header": {"scenario": "handshake"},
    "groups": [
        {
            "group": "g",
            "rows": [
                {"key": GAP, "unit": "cm", "cells": [{"status": "ok", "value": 29.4}]},
                {"key": "overlap", "unit": "cm", "cells": [{"status": "ok", "value": 10.2}]},
            ],
        }
    ],
    "curves": {
        "metric": GAP,
        "candidates": {"a": {"values": [10, 20, 45.4, 30], "windows": [[0, 4]]}},
    },
}


def rule(metric, target, limit=None, must="at_most"):
    r = {
        "id": "r1",
        "metric": metric,
        "must_be": must,
        "value": {"value": target, "unit": "cm", "source": "guess"},
    }
    if limit is not None:
        r["hard_limit"] = {"value": limit, "unit": "cm", "source": "guess"}
    return {"rules_version": 1, "interaction_type": "handshake", "rules": [r]}


@needs_node
@pytest.mark.parametrize(
    "metric,target,limit,state",
    [
        (
            GAP,
            30,
            40,
            "fails",
            # per-frame: the mean (29.4) meets 30, but one frame (45.4) is past the limit, so it
            # fails
        ),
        (GAP, 30, 50, "met"),  # no frame is past 50
        (GAP, 20, 50, "not met"),  # past the target, not past the limit
        (GAP, 30, None, "met"),  # no limit: the old two-state behaviour
        ("overlap", 5, 10, "fails"),  # whole-clip: the number 10.2 is past 10
        ("overlap", 5, 15, "not met"),
        ("overlap", 11, 15, "met"),
        ("overlap", 5, None, "not met"),
    ],
)
def test_three_states_for_per_frame_and_whole_clip_metrics(metric, target, limit, state):
    d = rule(metric, target, limit)
    res = js("R.evaluate(p.d, p.t)", {"d": d, "t": TABLE3})
    assert res["rows"][0]["cells"][0]["status"] == state
    if (
        metric == "overlap"
    ):  # the Python engine reads whole-clip numbers the same way (it has no per-frame curve)
        t = {k: v for k, v in TABLE3.items() if k != "curves"}
        assert R.evaluate(d, t)["rows"][0]["cells"][0]["status"] == state
    if limit is None:
        assert (
            "fails" not in res["counts"][0]
        )  # the counts keep their older shape unless a target has a hard limit
    else:
        assert res["counts"][0]["fails"] == (state == "fails")


@needs_node
def test_a_failing_per_frame_metric_reports_its_worst_frame_and_value():
    c = js("R.evaluate(p.d, p.t)", {"d": rule(GAP, 30, 40), "t": TABLE3})["rows"][0]["cells"][0]
    assert (c["worst_frame"], c["worst_value"], c["value"], c["limit"]) == (2, 45.4, 45.4, 40)


@needs_node
def test_report_json_gains_only_the_new_key_passing_targets():
    d = {
        "rules_version": 1,
        "interaction_type": "handshake",
        "rules": [
            rule(GAP, 30, 40)["rules"][0],
            {**rule("overlap", 5, 15)["rules"][0], "id": "r2"},
        ],
    }
    v = js("R.verdicts(p.d, p.t)[0]", {"d": d, "t": TABLE3})
    assert v["column"] == "a" and v["counts"] == {
        "meets_target": 0,
        "does_not_meet_target": 1,
        "fails": 1,
        "not_evaluated": 0,
    }
    assert [(x["metric"], x["state"], x["worst_frame"]) for x in v["targets"]] == [
        (GAP, "fails", 2),
        ("overlap", "does not meet target", None),
    ]
    rec = {"clip_id": "377", "variant": "gmr", "result": {"meta": {"n_frames": 141}}, "tags": {}}
    new = {**rec, "passing_targets": v}  # what the export writes (see 47_results_page.js)
    assert all(new[k] == rec[k] for k in rec) and set(new) - set(rec) == {
        "passing_targets"
    }  # every existing key is unchanged


# ---- the Viewer's message
# --------------------------------------------------------------------------------------------------


@needs_node
def test_the_viewer_says_which_metric_fails_where_and_by_how_much(tmp_path):
    import test_metrics_page as M
    import test_summary
    from test_apply import _page_run
    from test_viewer_page import TO_LINES

    p, clips = M._syn_report(tmp_path)
    site = tmp_path / "site"
    curves = M.X.export(p, out=site / "gaps", load=M._loader(clips), site=site, echo=lambda s: None)
    rep = tmp_path / "rep" / "report.json"
    rep.parent.mkdir()
    full = [
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0.0, 0.0665),
    ]
    for r in full:
        r["result"]["scenario"]["windows"] = [M.WIN]
    rep.write_text(json.dumps(full))
    acts = [
        *TO_LINES,
        {"change": "Metric", "target": {"value": GAP}},
        {"input": "Value", "value": "20"},
        {"input": "Hard limit", "value": "30"},
        {"button": "Add line"},
        {"hash": "#viewer"},
    ]
    res = _page_run(tmp_path, rep, {"actions": acts}, curves=[curves])
    txt = res["snaps"][-1]["rootText"]
    assert (
        "Fails: hand gap reached 37 cm at frame 20. Limit 30 cm." in txt and "GMR" in txt
    )  # the metric, the amount, the worst frame, the limit
    assert "hard limit 30 cm" in txt  # its own line on the chart, and in the legend
    bad = _page_run(
        tmp_path,
        rep,
        {
            "actions": [
                *TO_LINES,
                {"change": "Metric", "target": {"value": GAP}},
                {"input": "Value", "value": "20"},
                {"input": "Hard limit", "value": "10"},
                {"button": "Add line"},
                {"hash": "#viewer"},
            ]
        },
        curves=[curves],
    )
    assert (
        "The hard limit must be at least the target" in bad["snaps"][-2]["rootText"]
        and "Fails:" not in bad["snaps"][-1]["rootText"]
    )  # refused, so nothing fails


@needs_node
def test_results_lists_each_target_with_state_value_limit_and_a_worst_frame_link(tmp_path):
    import test_metrics_page as M
    import test_summary
    from test_apply import _page_run
    from test_viewer_page import TO_LINES

    p, clips = M._syn_report(tmp_path)
    site = tmp_path / "site"
    curves = M.X.export(p, out=site / "gaps", load=M._loader(clips), site=site, echo=lambda s: None)
    rep = tmp_path / "rep" / "report.json"
    rep.parent.mkdir()
    full = [
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0.0, 0.0665),
    ]
    for r in full:
        r["result"]["scenario"]["windows"] = [M.WIN]
    rep.write_text(json.dumps(full))
    acts = [
        *TO_LINES,
        {"change": "Metric", "target": {"value": GAP}},
        {"input": "Value", "value": "20"},
        {"input": "Hard limit", "value": "30"},
        {"button": "Add line"},
        {"hash": "#results"},
    ]
    txt = _page_run(tmp_path, rep, {"actions": acts}, curves=[curves])["snaps"][-1]["rootText"]
    assert (
        "Your passing targets" in txt
        and "1 fail" in txt
        and "fails past 30 cm" in txt
        and "Fails" in txt
        and "Open at frame 20" in txt
    )
