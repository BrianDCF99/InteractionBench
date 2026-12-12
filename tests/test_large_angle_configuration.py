"""An advertised physics threshold must change the measured result, not just its label."""

import json

import pytest
import yaml
from evaluation_fixtures import write_trial

from interactionbench.evaluation import evaluate
from interactionbench.execution import run_attempt


def test_large_angle_configuration_reaches_scoring_and_saved_definitions(tmp_path):
    paths = write_trial(tmp_path)
    config = yaml.safe_load(paths["config"].read_text())
    config["options"].update(plots=False, frames=False)
    paths["config"].write_text(yaml.safe_dump(config))
    outcome, execution = run_attempt(paths["setup"], "angle-study")
    assert execution["status"] == "completed"

    default = evaluate(outcome, paths["config"])
    assert default.status == "completed", default.reason
    original = json.loads((default.directory / "report.json").read_text())
    original_physics = original[0]["result"]["physics_ib"]["pd"]
    assert any(
        robot["large_angle_ratio"] > 0
        for robot in original_physics["tracking"]["all_frames"].values()
    )
    other_outcome, other_execution = run_attempt(paths["setup"], "other-default-angle")
    assert other_execution["status"] == "completed"
    other_default = evaluate(other_outcome, paths["config"])
    assert other_default.status == "completed", other_default.reason

    thresholds = tmp_path / "angle.yaml"
    thresholds.write_text(
        yaml.safe_dump({"thresholds_version": 1, "values": {"large_angle.threshold_rad": 100.0}})
    )
    config["thresholds"] = str(thresholds)
    paths["config"].write_text(yaml.safe_dump(config))
    changed = evaluate(outcome, paths["config"])
    assert changed.status == "completed", changed.reason
    assert changed.evaluation_id != default.evaluation_id
    records = json.loads((changed.directory / "report.json").read_text())
    physics = records[0]["result"]["physics_ib"]["pd"]
    assert physics["thresholds"]["large_angle.threshold_rad"]["value"] == 100.0
    assert physics["thresholds"]["large_angle.threshold_rad"]["origin"]["kind"] == "user"
    assert all(
        robot["large_angle_ratio"] == 0.0 for robot in physics["tracking"]["all_frames"].values()
    )
    snapshot = json.loads((changed.directory / "inputs/thresholds-state.json").read_text())
    assert snapshot["entries"]["large_angle.threshold_rad"]["value"] == 100.0
    again = evaluate(outcome, paths["config"])
    assert again.reused and again.evaluation_id == changed.evaluation_id

    from test_results_server import Client

    from interactionbench.evaluation.server import ResultsApp

    client = Client(
        ResultsApp(
            [paths["runs"]],
            evaluation_configs=[paths["config"]],
            state=tmp_path / "server-state",
            web_viewer=None,
        )
    )
    try:
        # An unchanged Apply must keep each evaluation's own scored angle limit,
        # including a default evaluation of another outcome. A set intentionally
        # uses the newest evaluation of each outcome, not superseded versions.
        scenario = yaml.safe_load((changed.directory / "inputs/scenario.yaml").read_text())
        status, applied = client.post(
            f"/sets/{config['name']}/api/apply", {"clip": config["clip"], "scenario": scenario}
        )
        assert status == 200, applied
        assert {unit["evaluation_id"] for unit in applied["evaluations"]} == {
            other_default.evaluation_id,
            changed.evaluation_id,
        }
        for unit in applied["evaluations"]:
            expected = 100.0 if unit["evaluation_id"] == changed.evaluation_id else 0.5
            exported = yaml.safe_load(unit["settings"]["thresholds_yaml"])
            assert exported["values"]["large_angle.threshold_rad"]["value"] == expected
            assert unit["thresholds"]["entries"]["large_angle.threshold_rad"]["value"] == expected
            own_records = (
                [r for r in applied["reports"] if r["variant"] == unit["column"]]
                if unit.get("records_in") == "reports"
                else unit["records"]
            )
            assert own_records
            for record in own_records:
                for block in record["result"]["physics_ib"].values():
                    assert block["thresholds"]["large_angle.threshold_rad"]["value"] == expected
                    ratios = [
                        robot["large_angle_ratio"]
                        for robot in block["tracking"]["all_frames"].values()
                    ]
                    assert all(ratio == 0 for ratio in ratios) if expected == 100 else any(ratios)
    finally:
        client.close()


def test_old_threshold_snapshots_remain_readable_without_the_new_optional_entry():
    from evalkit.thresholds import ThresholdSettings
    from interactionbench.evaluation.threshold_state import problem

    state = ThresholdSettings().snapshot()
    assert problem(state) is None
    state["entries"].pop("large_angle.threshold_rad")
    assert problem(state) is None
    restored = ThresholdSettings.from_snapshot(state)
    assert restored.value("large_angle.threshold_rad") == 0.5
    state["entries"].pop("skating.theta_m_s")
    assert problem(state) is not None
    with pytest.raises(ValueError, match="incomplete"):
        ThresholdSettings.from_snapshot(state)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, None])
def test_invalid_large_angle_thresholds_are_rejected_before_scoring(tmp_path, value):
    from evalkit.metrics.physics import large_angle_stats
    from evalkit.thresholds import ThresholdSettings
    from interactionbench.evaluation.threshold_state import problem

    source = tmp_path / "invalid.yaml"
    source.write_text(yaml.safe_dump({"values": {"large_angle.threshold_rad": value}}))
    with pytest.raises(ValueError, match="large_angle.threshold_rad"):
        ThresholdSettings.load(source)
    with pytest.raises(ValueError, match="large_angle.threshold_rad"):
        large_angle_stats([[0.1]], threshold_rad=value)
    state = ThresholdSettings().snapshot()
    state["entries"]["large_angle.threshold_rad"]["value"] = value
    assert problem(state) is not None
