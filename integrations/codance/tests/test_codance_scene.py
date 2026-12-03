"""CoDance realizes physical scenes through the same world assembly as built-in MuJoCo."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from codance_fixtures import TIMESTEP_NS, partner_frame, scene, write_pose_track, zero_commands

from interactionbench.api import Impedance
from interactionbench.files import write_json
from interactionbench.scenes import Material, PhysicalScene, Shape, StaticObject
from interactionbench.setup import SETUP_SCHEMA

mujoco = pytest.importorskip("mujoco")

from interactionbench_codance.simulation import CoDanceSimulation  # noqa: E402

PLATFORM = StaticObject(
    "platform", Shape("box", half_extents=(1.5, 1.5, 0.15)), "stage", (0.0, 0.0, 0.15)
)
STAGE = PhysicalScene({"floor": Material(1.0), "stage": Material(0.9)}, "floor", (PLATFORM,))
# The robot's floating sphere (radius 0.1 m) starts 0.6 m up; its elbow is at zero.
DROP = [0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0, 0.0]
PARTNER_AWAY = [partner_frame((3.0, 0.0, 0.1)), partner_frame((3.0, 0.0, 0.1))]
SPRING = {
    "effect_id": "wrist-event-0",
    "actor_id": "robot",
    "body_name": "elbow_link",
    "kp_lin": 50.0,
    "kd_lin": 0.0,
    "kp_rot": 0.0,
    "kd_rot": 0.0,
    "target_pose_track": {"data": "target.npz"},
    "capture_frame": {"reference_pose_track": {"data": "anchor.npz"}},
    "active_from_s": 0.0,
    "active_to_s": 0.04,
    "update_period_ticks": 4,
    "first_update_tick": 0,
}


def make(root: Path, physical: PhysicalScene | None, **settings: Any) -> CoDanceSimulation:
    actors, merged = scene(
        root, replay_frames=PARTNER_AWAY, settings={"robot_initial_q": DROP, **settings}
    )
    return CoDanceSimulation(actors, TIMESTEP_NS, 0, merged, root, physical_scene=physical)


def run(simulation: CoDanceSimulation, ticks: int) -> list[Any]:
    simulation.reset({})
    commands = zero_commands(simulation)
    return [simulation.advance(commands) for _ in range(ticks)]


def pelvis_height(step: Any) -> float:
    return float(step.state.actors["robot"].qpos[2])


def test_the_robot_lands_on_a_static_platform(tmp_path: Path) -> None:
    staged = run(make(tmp_path / "stage", STAGE), 100)
    heights = [pelvis_height(step) for step in staged]
    # Platform top at 0.30 m plus the 0.10 m pelvis radius.
    assert heights[-1] == pytest.approx(0.40, abs=0.03)
    assert min(heights) > 0.36
    pairs = {frozenset((c.body_a, c.body_b)) for step in staged for c in step.state.contacts}
    assert frozenset(("scene:platform", "robot/pelvis")) in pairs

    plain = run(make(tmp_path / "plain", None), 100)
    assert pelvis_height(plain[-1]) < 0.15, "without the platform it falls to the floor"


def test_without_a_scene_the_codance_floor_is_unchanged(tmp_path: Path) -> None:
    simulation = make(tmp_path, None)
    model = simulation._model
    floor = model.geom("floor").id
    assert np.allclose(model.geom_friction[floor], (1.0, 0.005, 0.0001))
    assert model.geom_priority[floor] == 0 and model.geom_condim[floor] == 3
    names = [model.body(index).name for index in range(model.nbody)]
    assert not any(name.startswith("scene:") for name in names)
    assert "static_scene" not in simulation.metadata


def test_a_scene_keeps_models_springs_and_free_flight_identical(tmp_path: Path) -> None:
    identity = [[1, 0, 0, 0]] * 2
    for root in (tmp_path / "stage", tmp_path / "plain"):
        root.mkdir()
        write_pose_track(root / "target.npz", [0.0, 1.0], [[0.2, 0.0, 0.5]] * 2, identity)
        write_pose_track(root / "anchor.npz", [0.0, 1.0], [[0.0, 0.0, 0.6]] * 2, identity)
    staged = make(tmp_path / "stage", STAGE, spring_effects=[SPRING])
    plain = make(tmp_path / "plain", None, spring_effects=[SPRING])
    assert staged.models.keys() == plain.models.keys()
    for actor, model in staged.models.items():
        assert replace(model, path=plain.models[actor].path) == plain.models[actor]
    assert staged.metadata["spring_effects"] == plain.metadata["spring_effects"]
    # Before the robot reaches the platform nothing differs: states, springs, and efforts.
    for a, b in zip(run(staged, 20), run(plain, 20), strict=True):
        for step in (a, b):
            assert not [c for c in step.state.contacts if "robot/" in c.body_a + c.body_b]
        assert np.allclose(a.state.actors["robot"].qpos, b.state.actors["robot"].qpos, atol=1e-12)
        assert a.efforts == b.efforts
        assert [e.force for e in a.effects] == [e.force for e in b.effects]


HINGE_XML = """
<mujoco>
  <worldbody>
    <body name="link" pos="0 0 0.3">
      <joint name="hinge" axis="0 0 1" damping="0.2"/>
      <geom type="box" size="0.15 0.08 0.04" mass="0.4"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="hinge" forcelimited="true" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""


def test_codance_and_builtin_mujoco_use_the_same_scene_mechanism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One physical scene file, selected the same way, in two unrelated simulations."""
    from interactionbench.execution import execute, prepare
    from interactionbench.outcomes import OutcomeReader
    from interactionbench.plugins import plugin_identity

    root = tmp_path / "setup"
    root.mkdir()
    write_json(root / "stage.json", STAGE.document())
    block = {"physical": {"name": "file", "settings": {"file": "stage.json"}}}
    _, settings = scene(root, replay_frames=PARTNER_AWAY, settings={"robot_initial_q": DROP})
    write_json(
        root / "codance.json",
        {
            "schema": SETUP_SCHEMA,
            "actors": {
                "robot": {"model": "robot/model.xml"},
                "partner": {"model": "partner/model.xml"},
            },
            "controller": {"name": "zero"},
            "simulation": {
                "timestep_ns": TIMESTEP_NS,
                "ticks": 60,
                "name": "codance-mujoco",
                "settings": settings,
            },
            "scene": block,
        },
    )
    (root / "joint_model").mkdir()
    (root / "joint_model" / "joint_model.xml").write_text(HINGE_XML)
    write_json(
        root / "joint_model.json",
        {
            "schema": SETUP_SCHEMA,
            "actors": {"a": {"model": "joint_model/joint_model.xml"}},
            "controller": {"name": "zero"},
            "simulation": {"timestep_ns": TIMESTEP_NS, "ticks": 10},
            "scene": block,
        },
    )

    def zero(context: Any, settings: Any) -> Any:
        commands = {
            actor: {joint.name: Impedance(0.0, 0.0, 0.0, 0.0) for joint in model.joints}
            for actor, model in context.models.items()
            if actor in context.actor_ids
        }
        return SimpleNamespace(period_ticks=1, reset=lambda state: None, step=lambda o: commands)

    monkeypatch.setattr("interactionbench.environment.controller_factory", lambda plugin: zero)
    monkeypatch.setattr(
        "interactionbench.execution.plugin_identity",
        lambda group, name: (
            {"name": name, "mocked": True}
            if group == "controllers"
            else plugin_identity(group, name)
        ),
    )
    manifests = {}
    for name in ("codance", "joint_model"):
        with prepare(root / f"{name}.json") as prepared:
            outcome, result = execute(prepared, name)
        assert result["status"] == "completed", result
        manifests[name] = OutcomeReader(outcome).metadata()[0]
        if name == "codance":
            touched = set()
            for row in OutcomeReader(outcome).intervals():
                for contact in row["contacts"]:
                    touched.update((contact["body_a"], contact["body_b"]))
            assert "scene:platform" in touched
    codance, joint_model = manifests["codance"], manifests["joint_model"]
    assert codance["plugins"]["simulation"]["package"] == "interactionbench_codance"
    assert joint_model["plugins"]["simulation"]["builtin"] is True
    assert codance["scene"]["physical_sha256"] == joint_model["scene"]["physical_sha256"]
    assert codance["plugins"]["physical_scene"]["name"] == "file"
    for manifest in (codance, joint_model):
        assert manifest["simulation"]["static_scene"]["static_bodies"] == ["scene:platform"]
