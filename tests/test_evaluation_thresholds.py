"""Threshold definitions are kept with the evaluation and reach real physics scoring."""

import json

import yaml
from evaluation_fixtures import write_trial

from interactionbench.evaluation import evaluate
from interactionbench.execution import run_attempt


def test_threshold_file_drives_physics_is_kept_and_changes_evaluation_identity(tmp_path):
    paths = write_trial(tmp_path)
    outcome, execution = run_attempt(paths["setup"], "threshold-study")
    assert execution["status"] == "completed"
    threshold_file = tmp_path / "fall-study.yaml"
    definition = {
        "thresholds_version": 1,
        "fall_rule": "custom",
        "values": {
            "fall.custom.pelvis_z_m": 5.0,
            "fall.custom.min_duration_s": 0.01,
            "skating.near_ground_m": 0.06,
        },
    }
    threshold_file.write_text(yaml.safe_dump(definition))
    config = yaml.safe_load(paths["config"].read_text())
    config["thresholds"] = "../fall-study.yaml"
    config["options"].update(plots=False, frames=False)
    paths["config"].write_text(yaml.safe_dump(config))
    first = evaluate(outcome, paths["config"])
    assert first.status == "completed", first.reason
    records = json.loads((first.directory / "report.json").read_text())
    physics = records[0]["result"]["physics_ib"]["pd"]
    assert physics["fall"]["rule_selected"]["rule"] == "custom"
    assert physics["fall"]["first_fall_time_s"] == 0.0
    assert records[0]["result"]["meta"]["thresholds"]["skating.near_ground_m"]["value"] == 0.06
    assert (
        first.directory / "inputs" / "thresholds.yaml"
    ).read_bytes() == threshold_file.read_bytes()
    snapshot = json.loads((first.directory / "inputs" / "thresholds-state.json").read_text())
    from evalkit.thresholds import ThresholdSettings

    restored = ThresholdSettings.from_snapshot(snapshot)
    assert restored.fall_rule().rule == "custom"
    assert restored.entry("skating.near_ground_m")["origin"]["kind"] == "user"
    definition["values"]["fall.custom.min_duration_s"] = 0.02
    threshold_file.write_text(yaml.safe_dump(definition))
    second = evaluate(outcome, paths["config"])
    assert second.status == "completed", second.reason
    assert second.evaluation_id != first.evaluation_id


def test_threshold_file_and_cli_can_jointly_define_a_custom_rule(tmp_path):
    from evalkit.thresholds import ThresholdSettings

    source = tmp_path / "selection.yaml"
    source.write_text("thresholds_version: 1\nfall_rule: custom\n")
    settings = ThresholdSettings.load(
        source,
        cli={
            "fall.custom.pelvis_z_m": (0.4, "CLI flag --fall-pelvis-z"),
            "fall.custom.min_duration_s": (0.15, "CLI flag --fall-min-seconds"),
        },
    )
    assert settings.fall_rule().pelvis_z_m == 0.4
    assert settings.fall_rule().min_duration_s == 0.15
