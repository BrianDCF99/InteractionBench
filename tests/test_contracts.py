from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from interactionbench.api import ExperimentError, Model, Target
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
