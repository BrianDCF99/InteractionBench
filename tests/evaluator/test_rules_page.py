"""The Rules tab: its pure logic (web/metrics_prototype/js/41_scenario.js, run under node and
checked against evalkit's own scenario loader)
and its page, run with the same DOM stand-ins as the other page tests."""

import json
import subprocess
from copy import deepcopy

import pytest
import yaml
from evaluator_paths import PKG as ROOT_PKG
from test_apply import _page_run
from test_metrics_page import needs_node

from evalkit.library import library_data
from evalkit.scenarios.scenario import scenario_from_dict

WEB = ROOT_PKG / "web" / "metrics_prototype"
LOGIC = r"""
const C = require(process.argv[1]), job = JSON.parse(require('fs').readFileSync(0, 'utf8')), cfg = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));   // node -e: argv[1] is the first argument
const cands = cfg.bank.metrics.map((m) => ({ scope: m.scope, words: [m.key, m.scope, ...m.aliases] }));
console.log(JSON.stringify({
  text: job.docs.map((d) => C.scenarioText(d, 'note')), back: job.docs.map((d) => C.parseScenario(C.scenarioText(d, 'note'), job.roles)),
  errs: job.cases.map((d) => C.scenarioErrors(d, job.roles)), parse: job.bad.map((t) => C.parseScenario(t, job.roles).ok),
  scope: C.scopeFor(job.base, job.ticked, job.bank, job.success), match: job.names.map((n) => C.matchOwn(n, cands)),
  own: [C.parseOwn(C.OWN_TEMPLATE), C.parseOwn(JSON.stringify({ metrics_version: 1, metrics: [{ name: 'a' }] })), C.parseOwn('metrics_version: 2\nmetrics:\n  - name: x'), C.parseOwn('metrics_version: 1\nmetrics:\n  - name: x\n  - name: x'),
        C.parseOwn('metrics_version: 1\nmetrics:\n  - name: x\n    better: sideways'), C.parseOwn('{nope')].map((p) => [p.ok, p.errors.length]),
  ownText: C.ownFileText([{ name: 'a', unit: 'cm', maps_to: 'hand_gap' }, { name: 'b', maps_to: 'own' }]) }));
"""  # noqa: E501 (embedded fixture source kept verbatim)


def _logic(**job):
    lib = library_data()
    job = {
        "docs": [t["doc"] for t in lib["types"] if t["doc"]],
        "roles": lib["roles"],
        "cases": [],
        "bad": [],
        "base": {},
        "ticked": [],
        "bank": [],
        "success": True,
        "names": [],
        **job,
    }
    out = subprocess.run(
        [
            "node",
            "-e",
            LOGIC,
            str(WEB / "js" / "41_scenario.js"),
            str(WEB / "config" / "metrics.json"),
        ],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_scenario_file_loads_in_evalkit_and_reads_back_to_the_same_values_for_every_type():
    docs = [t["doc"] for t in library_data()["types"] if t["doc"]]
    r = _logic()
    for doc, text, back in zip(docs, r["text"], r["back"], strict=False):
        assert (
            yaml.safe_load(text) == doc
            and scenario_from_dict(yaml.safe_load(text)).name == doc["name"]
        )  # evalkit's loader accepts it, nothing lost
        assert back["ok"] and back["doc"] == doc  # and the page reads its own file back


@needs_node
def test_page_checks_agree_with_evalkit_loader_for_what_the_page_can_write():
    lib = library_data()
    hs = lib["types"][0]["doc"]
    mk = lambda **kw: {**json.loads(json.dumps(hs)), **kw}  # noqa: E731
    cases = [
        mk(),
        mk(trigger={"tau_m": 0, "k_frames": 5}),
        mk(trigger={"tau_m": 0.3, "k_frames": 0}),
        mk(trigger={"tau_m": 0.3, "k_frames": 5, "margin_m": -1}),
        mk(phases={"hold_trim_frac": 0.5}),
        mk(
            success={
                "type": "distance_duration",
                "dist_m": 0.3,
                "min_frames": 10,
                "pairs": "any",
                "agents": "any",
            }
        ),
        mk(success={"type": "distance_duration", "dist_m": 0, "min_frames": 10}),
        mk(success={"type": "distance_duration", "dist_m": 0.3, "min_frames": 1.5}),
        mk(success={"type": "nope"}),
        mk(contact_pairs=[{"a": "nose", "b": "right_wrist"}]),
        mk(contact_pairs=[{"a": "right_wrist", "b": "torso", "symmetric": True}]),
    ]
    js = _logic(cases=cases)["errs"]
    for case, errs in zip(cases, js, strict=False):
        try:
            scenario_from_dict(json.loads(json.dumps(case)))
            py_ok = True
        except (ValueError, KeyError):
            py_ok = False
        assert not errs or not py_ok, (case, errs)  # the page never accepts what evalkit refuses
        assert bool(errs) == (not py_ok) or py_ok, case  # and refuses at least what evalkit would
    assert js[0] == [] and all(js[i] for i in (1, 2, 3, 4, 6, 7, 8, 9))


@needs_node
def test_metric_scope_follows_the_ticks_and_keeps_what_the_bank_does_not_cover():
    hug = next(t for t in library_data()["types"] if t["id"] == "hug")["doc"]["metric_scope"]
    bank = [
        "awd",
        "jpe",
        "hand_gap",
        "contact_preservation",
        "f1_whole_clip",
        "inter_robot_penetration",
        "foot_skating",
        "foot_floor_penetration",
        "jerk",
    ]
    on = _logic(base=hug, ticked=["awd", "hand_gap"], bank=bank, success=True)["scope"]
    assert on == {
        "whole_clip": ["f1_wrist_pdf", "awd"],
        "in_window": ["hand_gap", "success", "wrist_in_torso", "f1_in_window"],
    }  # f1_wrist_pdf, wrist_in_torso, f1_in_window are not in the bank: kept
    off = _logic(base=hug, ticked=bank, bank=bank, success=False)["scope"]
    assert "success" not in off["in_window"] and off["whole_clip"] == hug["whole_clip"]


@needs_node
def test_own_metrics_are_matched_by_name_and_the_file_format_is_checked():
    r = _logic(
        names=["wrist_dist_cm", "interpenetration", "sliding", "naturalness_score"],
        bad=["name: x", "trigger: {nope", "hello"],
    )
    assert (
        [m["level"] for m in r["match"]] == ["matched", "matched", "confirm", "needs"]
        and r["match"][0]["scope"] == "hand_gap"
        and r["match"][3]["scope"] is None
    )
    assert r["own"] == [[True, 0], [True, 0], [False, 1], [False, 1], [False, 1], [False, 1]] and r[
        "parse"
    ] == [False, False, False]
    assert r["ownText"].count("    maps_to:") == 2 and "unit: cm" in r["ownText"]


# ---- the page
# --------------------------------------------------------------------------------------------------


def _scenario_blob(res, name):
    return res["blobs"][res["downloads"].index(name)]


@needs_node
def test_share_choice_is_written_as_a_loadable_scored_scenario(tmp_path, page_report):
    result = _page_run(
        tmp_path,
        page_report,
        {
            "actions": [
                {"hash": "#rules"},
                {"button": "Next: When it happens"},
                {"button": "Next: How long it holds"},
                {"button": "At least a share of the window"},
                {"change": "Share of window", "target": {"value": "70"}},
                {"change": "Success distance", "target": {"value": "25"}},
                {"button": "Export scenario and rules"},
            ]
        },
    )
    document = yaml.safe_load(_scenario_blob(result, "handshake.yaml"))
    assert document["success"] == {
        "type": "distance_share",
        "dist_m": 0.25,
        "share_of_window": 0.7,
        "pairs": "any",
        "agents": "any",
    }
    assert scenario_from_dict(document).success["share_of_window"] == 0.7
    assert "not saved yet" not in result["snaps"][-1]["rootText"]


@needs_node
def test_share_scenario_round_trip_and_invalid_fields_match_the_python_loader():
    document = deepcopy(next(t["doc"] for t in library_data()["types"] if t["id"] == "handshake"))
    document["success"] = {
        "type": "distance_share",
        "dist_m": 0.25,
        "share_of_window": 0.333333123,
        "pairs": "any",
        "agents": "any",
    }
    cases = []
    for patch in (
        {"share_of_window": 0},
        {"share_of_window": 1.1},
        {"share_of_window": True},
        {"share_of_window": "0.8"},
        {"dist_m": True},
        {"dist_m": "0.25"},
        {"min_frames": 3},
        {"pairs": "both"},
        {"agents": "both"},
    ):
        bad = deepcopy(document)
        bad["success"].update(patch)
        cases.append(bad)
        with pytest.raises(ValueError):
            scenario_from_dict(bad)
    result = _logic(docs=[document], cases=cases)
    assert result["back"][0]["ok"] is True
    assert result["back"][0]["doc"] == document
    assert all(result["errs"])
    assert scenario_from_dict(document).success["share_of_window"] == 0.333333123


@needs_node
def test_page_walks_the_steps_and_the_exported_file_carries_the_choices_and_loads_in_evalkit(
    tmp_path, page_report
):
    acts = [
        {"hash": "#rules"},
        {"button": "Next: When it happens"},
        {"change": "How close", "target": {"value": "40"}},
        {"change": "How long", "target": {"value": "8"}},
        {"change": "Leniency at the end", "target": {"value": "2"}},
        {"change": "Trim", "target": {"value": "30"}},
        {"button": "Next: How long it holds"},
        {"input": "Frames in a row", "value": "12"},
        {"change": "Success distance", "target": {"value": "25"}},
        {"button": "Export scenario and rules"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "Applies to 1 clip: 377 (InterHuman)." in s[0]
        and "preview only: not applied yet" in s[1]
        and "(8 frames)" in s[3]
        and "Lenient (10 cm of slack)" in s[4]
    )
    assert res["downloads"] == ["handshake.yaml", "rules_handshake.yaml"] and not res["calls"]
    doc = yaml.safe_load(_scenario_blob(res, "handshake.yaml"))
    assert doc["trigger"] == {
        "tau_m": 0.4,
        "k_frames": 8,
        "margin_m": 0.1,
        "hysteresis": True,
    } and doc["phases"] == {"hold_trim_frac": 0.3}
    assert doc["success"] == {
        "type": "distance_duration",
        "dist_m": 0.25,
        "min_frames": 12,
        "pairs": "any",
        "agents": "any",
    }  # the type's own rule became the one the page writes
    assert scenario_from_dict(doc).name == "handshake" and "metric_scope" in doc
    assert (
        yaml.safe_load(_scenario_blob(res, "rules_handshake.yaml"))["interaction_type"]
        == "handshake"
    )


@needs_node
def test_page_metric_bank_pills_decide_the_scope_and_pairs_can_be_added(tmp_path, page_report):
    acts = [
        {"hash": "#rules"},
        {"button": "Next: When it happens"},
        {"button": "Add another pair"},
        {"change": "Body part B of pair 2", "target": {"value": "torso"}},
        {"button": "Next: How long it holds"},
        {"button": "Next: Metrics"},
        {"button": "Jerk"},
        {"button": "Joint position error"},
        {"button": "Export scenario and rules"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    assert (
        "Matches the human" in res["snaps"][5]["rootText"]
        and "Tracking error" in res["snaps"][5]["rootText"]
        and "needs physics runs" not in res["snaps"][5]["rootText"]
    )
    doc = yaml.safe_load(_scenario_blob(res, "handshake.yaml"))
    assert len(doc["contact_pairs"]) == 2 and doc["contact_pairs"][1]["b"] == "torso"
    assert (
        "jerk" in doc["metric_scope"]["whole_clip"]
        and "jpe" in doc["metric_scope"]["whole_clip"]
        and "awd" in doc["metric_scope"]["whole_clip"]
    )
    scenario_from_dict(doc)


@needs_node
def test_page_lines_are_added_checked_and_shown_in_the_preview(tmp_path, page_report):
    acts = [
        {"hash": "#rules"},
        *[
            {"button": "Next: " + n}
            for n in ("When it happens", "How long it holds", "Metrics", "Pass/fail lines")
        ],
        {"change": "Metric", "target": {"value": "awd"}},
        {"input": "Value", "value": "0.2"},
        {"button": "Add line"},
        {"input": "Value", "value": ""},
        {"button": "Add line"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "How a line works" in s[4]
        and "Reads as" in s[4]
        and "Rules met" in s[7]
        and "at most 0.2" in s[7]
    )
    assert (
        "must be a finite number" in s[9]
    )  # an empty value is refused by the rules engine, not added
