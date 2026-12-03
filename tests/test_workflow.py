import json
import math
from pathlib import Path

import pytest

from interactionbench.api import Effort, InteractionBenchError
from interactionbench.execution import execute, prepare
from interactionbench.files import read_json, write_json
from interactionbench.outcomes import OutcomeReader
from interactionbench.setup import load_setup
from interactionbench.viewer import export_replay


def test_pd_settings_keep_the_same_reference(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    document = read_json(setup_file)
    document["controller"]["settings"] = {"kp": 0, "kd": 0}
    passive_setup = setup_file.with_name("passive.json")
    write_json(passive_setup, document)
    with prepare(setup_file) as prepared:
        tracked, result = execute(prepared, "tracking")
    with prepare(passive_setup) as prepared:
        passive, passive_result = execute(prepared, "passive")
    assert (
        result
        == passive_result
        == {
            "status": "completed",
            "last_verified_tick": 1000,
            "task_result": "not_evaluated",
            "reason": None,
            "cleanup": {"status": "closed"},
        }
    )
    assert (tracked / "reference.json").read_bytes() == (passive / "reference.json").read_bytes()
    tracked_reader = OutcomeReader(tracked)
    manifest, stored_result = tracked_reader.metadata()
    assert stored_result == result
    assert manifest["models"]["a"]["joints"] == {
        "hinge": {"qpos": 0, "qvel": 0, "effort_limit": [-10.0, 10.0]}
    }
    assert manifest["schema"] == "interactionbench.outcome.sqlite.v3"
    assert manifest["setup"] == read_json(setup_file)
    intervals = list(tracked_reader.intervals())
    assert [row["tick"] for row in intervals] == list(range(1001))
    assert sum(row["state"] is not None for row in intervals) == 101
    assert {row["commands"]["a"]["tick"] for row in intervals[1:6]} == {0, 3}
    assert all(set(row["efforts"]) == {"a", "b"} for row in intervals[1:])
    at_midpoint = intervals[250]["state"]["actors"]["a"]["configuration"][0]
    passive_intervals = list(OutcomeReader(passive).intervals())
    passive_midpoint = passive_intervals[250]["state"]["actors"]["a"]["configuration"][0]
    assert abs(0.65 - at_midpoint) < abs(0.65 - passive_midpoint)
    assert all(row["efforts"]["a"]["hinge"]["measured"] == 0 for row in passive_intervals[1:])

    replay = setup_file.parent / "replay.json"
    export_replay(tracked, replay)
    frames = json.loads(replay.read_text())["frames"]
    assert frames[0]["tick"] == 0
    assert frames[-1]["tick"] == 1000
    assert "velocity" not in frames[-1]["actors"]["a"]
    with pytest.raises(FileExistsError):
        export_replay(tracked, replay)
    with (
        prepare(setup_file) as prepared,
        pytest.raises(InteractionBenchError, match="already exists"),
    ):
        execute(prepared, "tracking")
    assert tracked_reader.metadata()[1] == result
    assert tracked_reader.timing()["ticks"] == 1000


def test_simulation_rejects_a_bad_batch_before_stepping(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    with prepare(setup_file) as prepared:
        simulation = prepared.simulation
        start = simulation.reset({})
        assert start.tick == 0
        with pytest.raises(InteractionBenchError, match="Nonfinite"):
            simulation.advance({"a": {"hinge": Effort(2)}, "b": {"hinge": Effort(math.nan)}})
        assert simulation.get_state() is start
        interval = simulation.advance({"a": {"hinge": Effort(100)}, "b": {"hinge": Effort(0)}})
        assert interval.state.tick == 1
        assert interval.efforts["a"]["hinge"].accepted == 10
        assert interval.efforts["a"]["hinge"].measured == 10
        assert interval.efforts["b"]["hinge"].measured == 0


def test_model_changes_invalidate_a_reference(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    model = setup_file.parent / read_json(setup_file)["actors"]["a"]["model"]
    model.write_text(model.read_text() + "\n<!-- Different bundle contents -->\n")
    with pytest.raises(InteractionBenchError, match="different model"):
        prepare(setup_file)


def test_mujoco_identifies_floating_base_quaternion(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    document = json.loads(setup_file.read_text())
    document.pop("reference")
    model_file = setup_file.parent / document["actors"]["a"]["model"]
    model_file.write_text(
        """
        <mujoco>
          <worldbody>
            <body name="base" pos="0 0 1">
              <freejoint name="root"/>
              <geom type="sphere" size="0.1"/>
              <body name="link" pos="0 0 0.2">
                <joint name="hinge" type="hinge"/>
                <geom type="sphere" size="0.1"/>
              </body>
            </body>
          </worldbody>
          <actuator><motor name="motor" joint="hinge"/></actuator>
        </mujoco>
        """
    )
    setup_file.write_text(json.dumps(document))
    with prepare(setup_file) as prepared:
        assert prepared.simulation.models["a"].quaternion_indices == (3,)


def test_setup_rejects_duplicate_keys_and_escaping_assets(setup_file: Path, tmp_path: Path) -> None:
    document = json.loads(setup_file.read_text())
    document["actors"]["a"]["model"] = "../outside.xml"
    (tmp_path / "outside.xml").write_text("<mujoco/>")
    setup_file.write_text(json.dumps(document))
    with pytest.raises(InteractionBenchError, match="stay within"):
        load_setup(setup_file)
    setup_file.write_text('{"schema": "one", "schema": "two"}')
    with pytest.raises(InteractionBenchError, match="duplicate key"):
        load_setup(setup_file)


def test_retargeting_rejects_a_source_changed_during_the_solve(
    setup_file: Path, monkeypatch: pytest.MonkeyPatch, mock_identity
) -> None:
    from interactionbench import execution
    from interactionbench.files import read_json
    from interactionbench.reference import read_reference

    root = setup_file.parent
    source = root / "source.json"
    source.write_text('{"version": 1}')
    document = read_json(setup_file)
    document.pop("reference")
    document.update(source="source.json", retargeter={"name": "changing"})
    setup_file.write_text(json.dumps(document))

    def changed(request, settings, directory):
        source.write_text('{"version": 2}')
        return read_reference(root / "reference.json", request.models)

    monkeypatch.setattr(execution, "retargeter", lambda plugin: changed)
    with pytest.raises(InteractionBenchError, match="source changed during retargeting"):
        execution.prepare(setup_file)
