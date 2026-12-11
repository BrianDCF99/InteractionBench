"""Malformed retained definitions and threshold state do not break valid neighboring runs."""

import copy
import json
import shutil

from test_results_server import SET
from test_results_server import tree as _results_tree

from interactionbench.evaluation import artifacts
from interactionbench.evaluation.server import ResultsApp

tree = _results_tree


def test_saved_threshold_state_rejects_malformed_nested_values(tree):
    folder = next((tree["first"] / "evaluations").glob(f"{SET}-*"))
    original = json.loads((folder / "evaluation.json").read_text())
    assert artifacts.record_problems(original) == []
    for bad in ([1], {"entries": []}, {"entries": {}}, {"fall_rule": "invented"}):
        record = copy.deepcopy(original)
        record["results"]["thresholds"] = bad
        assert artifacts.record_problems(record), bad
    for key, bad in (
        ("value", True),
        ("basis", []),
        ("basis_source", {}),
        ("origin", {"kind": []}),
    ):
        record = copy.deepcopy(original)
        record["results"]["thresholds"]["entries"]["skating.theta_m_s"][key] = bad
        assert artifacts.record_problems(record), (key, bad)


def test_malformed_effective_scenario_is_visibly_isolated(tree, tmp_path):
    root = tmp_path / "inputs"
    shutil.copytree(tree["first"], root / "good")
    shutil.copytree(tree["second"], root / "bad")
    folder = next((root / "bad/evaluations").glob(f"{SET}-*"))
    name = "inputs/scenario-resolved.json"
    (folder / name).write_text(json.dumps({"name": "handshake"}))
    record = json.loads((folder / "evaluation.json").read_text())
    record["outputs"][name]["sha256"] = artifacts.file_digest(folder / name)
    (folder / "evaluation.json").write_text(json.dumps(record))
    app = ResultsApp([root], state=tmp_path / "state", web_viewer=None)
    try:
        page = app.page(SET)
        assert len(page.items) == 1 and page.items[0].entry.directory == root / "good"
        demo = page.snapshot["demo"]
        assert len(demo["left_out"]) == 1 and "malformed" in demo["left_out"][0]["reason"]
    finally:
        app.close()
