from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from interactionbench.api import ExperimentError, Joint, Model, Target
from interactionbench.config import Plugin
from interactionbench.demo import make_demo
from interactionbench.experiment import execute, prepare
from interactionbench.files import read_json, write_json
from interactionbench.recording import RunReader
from interactionbench.reference import REFERENCE_SCHEMA, parse_reference


def test_floating_reference_interpolation_and_endpoint_hold() -> None:
    model = Model(Path("robot.xml"), "model", 4, 3, (), (), (1, 0, 0, 0), (0,))
    reference = parse_reference(
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": [0, 10],
            "actors": {
                "a": {
                    "model_sha256": "model",
                    "qpos": [[1, 0, 0, 0], [-1, 0, 0, 0]],
                    "qvel": [[0, 0, 0], [4, 0, 0]],
                },
            },
        },
        {"a": model},
    )
    assert reference.at(5, {"a": model})["a"] == Target((1, 0, 0, 0), (2, 0, 0))
    assert reference.at(10, {"a": model})["a"].qvel == (4, 0, 0)
    assert reference.at(11, {"a": model})["a"].qvel == (0, 0, 0)


def test_invalid_plugin_command_preserves_last_verified_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mujoco")
    experiment = make_demo(tmp_path / "experiment")
    config = read_json(experiment)
    config["grouping"] = "per_actor"
    config["controller"] = {"name": "probe"}
    path = experiment.with_name("probe.json")
    write_json(path, config)
    expected_groups = []

    def controller_factory(plugin: Plugin):
        assert plugin.name == "probe"

        def factory(context, settings):
            expected_groups.append(context.actor_ids)
            actor = context.actor_ids[0]

            def step(observation):
                if actor == "right" and observation.state.tick == 1:
                    return {}
                from interactionbench.api import Effort

                return {actor: {"shoulder": Effort(0)}}

            return SimpleNamespace(period_ticks=1, step=step, reset=lambda state: None)

        return factory

    monkeypatch.setattr("interactionbench.experiment.controller_factory", controller_factory)
    run, result = execute(prepare(path), "fault")
    assert expected_groups == [("left",), ("right",)]
    assert result["status"] == "failed"
    assert result["last_verified_tick"] == 1
    reader = RunReader(run)
    assert reader.metadata()[1] == result
    assert [row["tick"] for row in reader.intervals()] == [0, 1]


def test_installed_physics_terminates_successfully_on_unsampled_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench.api import ActorState, Effort, SceneState, Step, Termination
    from interactionbench.config import EXPERIMENT_SCHEMA

    (tmp_path / "robot.xml").write_text("<fake/>")
    path = tmp_path / "experiment.json"
    write_json(
        path,
        {
            "schema": EXPERIMENT_SCHEMA,
            "actors": {"solo": {"model": "robot.xml"}},
            "controller": {"name": "probe"},
            "simulation": {
                "timestep_ns": 1000,
                "ticks": 10,
                "sample_every": 2,
                "physics": {"name": "fake", "settings": {"goal": 1}},
            },
        },
    )
    model = Model(
        tmp_path / "robot.xml", "fake-model", 1, 1, (Joint("motor", 0, 0, None),), (), (0,)
    )
    events: list[str] = []
    observed: list[int] = []

    def scene(tick: int) -> SceneState:
        return SceneState(tick, tick * 1000, {"solo": ActorState((tick,), (0,), {})}, ())

    class FakePhysics:
        models = {"solo": model}
        metadata = {"engine": "fake", "version": "1.0"}

        def __init__(self, goal: int) -> None:
            self.goal = goal

        def reset(self, targets):
            return scene(0)

        def advance(self, commands):
            assert commands == {"solo": {"motor": Effort(0.0)}}
            done = Termination(True, "goal reached") if self.goal == 1 else None
            return Step(scene(1), {}, done)

        def close(self) -> None:
            events.append("closed")

    def physics_factory(plugin: Plugin):
        assert plugin.name == "fake"
        return lambda actors, timestep_ns, seed, settings, directory: FakePhysics(settings["goal"])

    def controller_factory(plugin: Plugin):
        def step(observation):
            observed.append(observation.state.tick)
            return {"solo": {"motor": Effort(0.0)}}

        return lambda context, settings: SimpleNamespace(
            period_ticks=1, step=step, reset=lambda state: None
        )

    monkeypatch.setattr("interactionbench.experiment.physics_factory", physics_factory)
    monkeypatch.setattr("interactionbench.experiment.controller_factory", controller_factory)
    with prepare(path) as prepared:
        run, result = execute(prepared, "early")
        assert events == []
    assert events == ["closed"]
    assert observed == [0]
    assert result["status"] == "terminated"
    assert result["last_verified_tick"] == 1
    assert result["termination"] == {"success": True, "reason": "goal reached"}
    reader = RunReader(run)
    manifest, stored = reader.metadata()
    assert manifest["physics"] == {"engine": "fake", "version": "1.0"}
    assert stored == result
    intervals = list(reader.intervals())
    assert [row["tick"] for row in intervals] == [0, 1]
    assert intervals[1]["state"]["tick"] == 1


def test_reject_nonfinite_json_number(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"gain": 1e400}')
    with pytest.raises(ExperimentError, match="finite float"):
        read_json(path)


def test_invalid_reference_quaternion() -> None:
    model = Model(Path("robot.xml"), "model", 4, 3, (), (), (1, 0, 0, 0), (0,))
    with pytest.raises(ExperimentError, match="nonunit"):
        parse_reference(
            {
                "schema": REFERENCE_SCHEMA,
                "times_ns": [0],
                "actors": {
                    "a": {
                        "model_sha256": "model",
                        "qpos": [np.zeros(4).tolist()],
                        "qvel": [[0] * 3],
                    },
                },
            },
            {"a": model},
        )
