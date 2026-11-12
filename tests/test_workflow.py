import json
import math
from pathlib import Path

import pytest

from interactionbench.api import Effort, ExperimentError
from interactionbench.config import load_experiment
from interactionbench.demo import make_demo
from interactionbench.experiment import execute, prepare
from interactionbench.recording import RunReader
from interactionbench.viewer import export_replay


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    return make_demo(tmp_path / "demo")


def test_two_controller_choices_keep_the_same_reference(experiment: Path) -> None:
    pytest.importorskip("mujoco")
    tracked, result = execute(prepare(experiment), "tracking")
    passive, passive_result = execute(prepare(experiment.with_name("zero.json")), "passive")
    assert (
        result
        == passive_result
        == {
            "status": "completed",
            "last_verified_tick": 1000,
            "task_result": "not_evaluated",
            "reason": None,
        }
    )
    assert (tracked / "reference.json").read_bytes() == (passive / "reference.json").read_bytes()
    tracked_reader = RunReader(tracked)
    manifest, stored_result = tracked_reader.metadata()
    assert stored_result == result
    assert manifest["models"]["left"]["joints"] == {"shoulder": {"qpos": 0, "qvel": 0}}
    intervals = list(tracked_reader.intervals())
    assert [row["tick"] for row in intervals] == list(range(1001))
    assert sum(row["state"] is not None for row in intervals) == 101
    assert {row["commands"]["left"]["tick"] for row in intervals[1:6]} == {0, 3}
    assert all(set(row["efforts"]) == {"left", "right"} for row in intervals[1:])
    at_midpoint = intervals[250]["state"]["actors"]["left"]["configuration"][0]
    passive_intervals = list(RunReader(passive).intervals())
    passive_midpoint = passive_intervals[250]["state"]["actors"]["left"]["configuration"][0]
    assert abs(0.65 - at_midpoint) < abs(0.65 - passive_midpoint)
    assert all(row["efforts"]["left"]["shoulder"]["measured"] == 0 for row in passive_intervals[1:])

    replay = experiment.parent / "replay.json"
    export_replay(tracked, replay)
    frames = json.loads(replay.read_text())["frames"]
    assert frames[0]["tick"] == 0
    assert frames[-1]["tick"] == 1000
    assert "velocity" not in frames[-1]["actors"]["left"]
    with pytest.raises(FileExistsError):
        export_replay(tracked, replay)
    with pytest.raises(FileExistsError):
        execute(prepare(experiment), "tracking")
    assert tracked_reader.metadata()[1] == result


def test_physics_rejects_a_bad_batch_before_stepping(experiment: Path) -> None:
    pytest.importorskip("mujoco")
    backend = prepare(experiment).backend
    start = backend.reset({})
    assert start.tick == 0
    with pytest.raises(ExperimentError, match="Nonfinite"):
        backend.advance({"left": {"shoulder": Effort(2)}, "right": {"shoulder": Effort(math.nan)}})
    interval = backend.advance(
        {"left": {"shoulder": Effort(100)}, "right": {"shoulder": Effort(0)}}
    )
    assert interval.state.tick == 1
    assert interval.efforts["left"]["shoulder"].accepted == 10
    assert interval.efforts["left"]["shoulder"].measured == 10
    assert interval.efforts["right"]["shoulder"].measured == 0


def test_model_changes_invalidate_a_reference(experiment: Path) -> None:
    pytest.importorskip("mujoco")
    model = experiment.parent / "robot" / "arm.xml"
    model.write_text(model.read_text() + "\n<!-- Different bundle contents -->\n")
    with pytest.raises(ExperimentError, match="different model"):
        prepare(experiment)


def test_configuration_rejects_duplicate_keys_and_escaping_assets(
    experiment: Path, tmp_path: Path
) -> None:
    config = json.loads(experiment.read_text())
    config["actors"]["left"]["model"] = "../outside.xml"
    (tmp_path / "outside.xml").write_text("<mujoco/>")
    experiment.write_text(json.dumps(config))
    with pytest.raises(ExperimentError, match="stay within"):
        load_experiment(experiment)
    experiment.write_text('{"schema": "one", "schema": "two"}')
    with pytest.raises(ExperimentError, match="duplicate key"):
        load_experiment(experiment)
