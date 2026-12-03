"""Integration tests for the CoDance simulation and policy plugins on the staged waltz.

External asset tests use directories configured via shell environment variables:

    CODANCE_DEMO_DIR   path to a staged demo directory (created by setup_demo)

Run from the repository root with:

    pytest integrations/codance/tests/test_codance.py -v

Tests are skipped automatically when mujoco or onnxruntime are unavailable,
or when the required environment variable is not set / the path is absent.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.external_assets

_demo_env = os.environ.get("CODANCE_DEMO_DIR")
DEMO = Path(_demo_env) if _demo_env else None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def demo_setup():
    """Path to the demo setup.json; skip if CODANCE_DEMO_DIR is not set or staged."""
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    if DEMO is None:
        pytest.skip("CODANCE_DEMO_DIR is not set; set it to a staged demo directory")
    path = DEMO / "setup.json"
    if not path.is_file():
        pytest.skip(f"Demo not staged; run setup_demo first (expected: {path})")
    return path


@pytest.fixture(scope="session")
def prepared(demo_setup):
    from interactionbench.execution import prepare

    with prepare(demo_setup) as p:
        yield p


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


def test_sample_reference_wired_when_reference_present(demo_setup):
    """The Environment must give CoDance a sample_reference when a reference is loaded."""
    from interactionbench.execution import prepare

    with prepare(demo_setup) as p:
        assert p.reference is not None, "demo must have a reference"
        with p.environment() as environment:
            groups = environment.groups
            assert groups, "must have at least one controller group"
            _, ctrl = groups[0]
            # CoDance stores sample_reference from its ControllerContext.
            assert hasattr(ctrl, "sample_reference"), "CoDance must store sample_reference"
            assert ctrl.sample_reference is not None, "sample_reference must not be None"
            assert callable(ctrl.sample_reference)
            # sample_reference(ns) must return targets for both actors.
            result = ctrl.sample_reference(0)
            assert set(result) == {"robot", "partner"}


# ---------------------------------------------------------------------------
# Model descriptor tests
# ---------------------------------------------------------------------------


def test_robot_model_descriptor(prepared):
    """Robot must have 29 motor-ordered joints with valid qpos/qvel indices."""
    robot = prepared.simulation.models["robot"]
    assert robot.nq == 36
    assert robot.nv == 35
    assert len(robot.joints) == 29
    for joint in robot.joints:
        assert 0 <= joint.qpos_index < robot.nq
        assert 0 <= joint.qvel_index < robot.nv
    # Quaternion index exists (floating root)
    assert len(robot.quaternion_indices) >= 1


def test_partner_model_descriptor(prepared):
    """Partner must have empty joints tuple (kinematic)."""
    partner = prepared.simulation.models["partner"]
    assert partner.nq == 36
    assert partner.nv == 35
    assert partner.joints == ()
    assert len(partner.bodies) >= 1


def test_simulation_validation_accepts_both_actors(prepared):
    """The CoDanceSimulation models and methods satisfy the Simulation contract."""
    from interactionbench.execution import _validate_simulation

    _validate_simulation(prepared.simulation, prepared.setup)


# ---------------------------------------------------------------------------
# Simulation runtime tests
# ---------------------------------------------------------------------------


def test_reset_returns_tick_zero(prepared):
    state = prepared.simulation.reset({})
    assert state.tick == 0
    assert state.time_ns == 0
    assert set(state.actors) == {"robot", "partner"}
    assert prepared.simulation.get_state() is state


def test_partner_state_in_scene(prepared):
    """After reset, partner must have a qpos and body poses."""
    state = prepared.simulation.reset({})
    partner = state.actors["partner"]
    assert len(partner.qpos) == 36
    assert len(partner.qvel) == 35
    assert "pelvis" in partner.poses


def test_advance_one_step(prepared):
    """advance() with zero-impedance commands must return tick=1."""
    from interactionbench.api import Impedance

    prepared.simulation.reset({})
    robot = prepared.simulation.models["robot"]
    cmds = {
        "robot": {j.name: Impedance(0.0, 0.0, 0.0, 0.0) for j in robot.joints},
        "partner": {},
    }
    step = prepared.simulation.advance(cmds)
    assert step.state.tick == 1
    assert step.state.time_ns == 5_000_000
    assert set(step.efforts) == {"robot", "partner"}
    assert step.efforts["partner"] == {}
    assert len(step.efforts["robot"]) == 29
    assert prepared.simulation.get_state() is step.state


def test_nonfinite_command_rejected(prepared):
    """advance() must reject non-finite impedance commands."""
    from interactionbench.api import Impedance, InteractionBenchError

    prepared.simulation.reset({})
    robot = prepared.simulation.models["robot"]
    cmds = {
        "robot": {j.name: Impedance(math.nan, 0.0, 0.0, 0.0) for j in robot.joints},
        "partner": {},
    }
    with pytest.raises(InteractionBenchError, match="Nonfinite"):
        prepared.simulation.advance(cmds)


def test_partner_commands_must_be_empty(prepared):
    """advance() must reject non-empty partner commands."""
    from interactionbench.api import Effort, Impedance, InteractionBenchError

    prepared.simulation.reset({})
    robot = prepared.simulation.models["robot"]
    cmds = {
        "robot": {j.name: Impedance(0.0, 0.0, 0.0, 0.0) for j in robot.joints},
        "partner": {"some_joint": Effort(0.0)},
    }
    with pytest.raises(InteractionBenchError):
        prepared.simulation.advance(cmds)


def test_metadata_has_required_keys(prepared):
    """Simulation metadata must carry engine and version strings."""
    meta = prepared.simulation.metadata
    assert isinstance(meta.get("engine"), str)
    assert isinstance(meta.get("version"), str)
    assert "mujoco" in meta["engine"].lower()


# ---------------------------------------------------------------------------
# Full 1940-tick episode test
# ---------------------------------------------------------------------------


def test_full_1940_tick_episode(demo_setup, tmp_path):
    """The staged waltz must complete with valid receipts and an upright G1.

    This is a release smoke check for the installed path. It does not compare against
    upstream CoDance traces; matched benchmark parity is outside this fixture.
    """
    import hashlib

    from interactionbench.execution import execute, prepare
    from interactionbench.outcomes import OutcomeReader, reserve_outcome

    with prepare(demo_setup) as p:
        directory = reserve_outcome(tmp_path, "codance-verify", p.setup.file)
        outcome, result = execute(p, "codance-verify", directory=directory)

    assert result["status"] == "completed", f"Episode failed: {result['reason']}"
    assert "termination" not in result
    assert result["cleanup"] == {"status": "closed"}
    assert result["last_verified_tick"] == 1940, (
        f"Did not reach 1940 ticks: {result['last_verified_tick']}"
    )
    reader = OutcomeReader(outcome)
    manifest, stored = reader.metadata()
    assert stored == result
    reference_bytes = (outcome / "reference.json").read_bytes()
    assert manifest["reference_sha256"] == hashlib.sha256(reference_bytes).hexdigest()
    assert manifest["simulation"]["capabilities"]["effort_receipts"] == "per_tick"
    # The released `decoupled` waltz policy; a different file must fail this gate.
    assert manifest["controllers"][0]["provenance"]["checkpoint_sha256"] == (
        "bee95a661f4bc47c68b8c5d94eae161d9c077e97d4a4b4ea967805ee73e39dc5"
    )
    limits = {
        name: joint["effort_limit"] for name, joint in manifest["models"]["robot"]["joints"].items()
    }
    rows = list(reader.intervals())
    assert [row["tick"] for row in rows] == list(range(1941))
    sampled = [row for row in rows if row["state"] is not None]
    assert len(sampled) == 486
    assert sampled[-1]["tick"] == 1940
    heights = []
    for row in sampled:
        state = row["state"]
        assert set(state["actors"]) == {"robot", "partner"}
        for actor in state["actors"].values():
            assert all(math.isfinite(v) for v in actor["configuration"] + actor["velocity"])
            assert all(math.isfinite(v) for pose in actor["body_poses"].values() for v in pose)
        heights.append(state["actors"]["robot"]["configuration"][2])
    assert min(heights) > 0.5 and heights[-1] > 0.5
    effect_rows = 0
    for row in rows[1:]:
        receipts = row["efforts"]["robot"]
        assert set(receipts) == set(limits) and len(receipts) == 29
        for name, receipt in receipts.items():
            assert all(math.isfinite(receipt[key]) for key in ("requested", "accepted", "measured"))
            lower, upper = limits[name]
            assert lower - 1e-9 <= receipt["accepted"] <= upper + 1e-9
        assert row["efforts"]["partner"] == {}
        assert set(row["commands"]) == {"robot", "partner"}
        for contact in row["contacts"]:
            assert all(math.isfinite(v) for v in contact["force_on_b"])
        effect_rows += bool(row["effects"])
    assert effect_rows > 0, "the released wrist springs must leave external-effect receipts"


# ---------------------------------------------------------------------------
# Policy unit tests
# ---------------------------------------------------------------------------


def test_policy_reset_builds_history(demo_setup):
    """The Environment resets the CoDance policy history and steps it from the reference."""
    from interactionbench.execution import prepare

    with prepare(demo_setup) as p, p.environment() as environment:
        state = environment.reset()
        (_, ctrl), *_ = environment.groups
        assert len(ctrl.history) == 9
        transition = environment.step()
        assert transition.controlled == ("robot", "partner")
        assert transition.commands["partner"] == {}
        assert set(transition.commands["robot"]) == {
            joint.name for joint in environment.models["robot"].joints
        }
        assert transition.state.tick == state.tick + 1


# ---------------------------------------------------------------------------
# Reference staging tests
# ---------------------------------------------------------------------------


def test_reference_json_loads_correctly(demo_setup):
    """reference.json must be readable by parse_reference with correct actors."""
    from interactionbench.execution import prepare

    with prepare(demo_setup) as p:
        ref = p.reference
    assert set(ref.tracks) == {"robot", "partner"}
    assert len(ref.times_ns) == 487
    assert ref.times_ns[0] == 0


# ---------------------------------------------------------------------------
# Static scenes with the released G1
# ---------------------------------------------------------------------------


def test_released_waltz_in_a_static_scene(demo_setup, tmp_path):
    """A walled floor with two visual rooms: models, reference, and controller selection
    are unchanged, the G1 stays upright, and the visual swap changes no interval."""
    import shutil

    from interactionbench.execution import execute, prepare
    from interactionbench.files import read_json, write_json
    from interactionbench.outcomes import OutcomeReader

    copy = tmp_path / "waltz"
    shutil.copytree(demo_setup.parent, copy, ignore=shutil.ignore_patterns("runs"))
    document = read_json(copy / "setup.json")
    document["simulation"]["ticks"] = 200
    walls = [
        {
            "id": name,
            "shape": {"kind": "box", "half_extents": half},
            "material": "plaster",
            "position": position,
        }
        for name, position, half in (
            ("north", [0, 5.1, 1.5], [5.2, 0.1, 1.5]),
            ("south", [0, -5.1, 1.5], [5.2, 0.1, 1.5]),
            ("east", [5.1, 0, 1.5], [0.1, 5.0, 1.5]),
            ("west", [-5.1, 0, 1.5], [0.1, 5.0, 1.5]),
        )
    ]
    materials = {"parquet": {"sliding_friction": 1.0}, "plaster": {"sliding_friction": 0.6}}
    write_json(
        copy / "scene" / "physical.json",
        {
            "schema": "interactionbench.physical_scene.v1",
            "materials": materials,
            "floor": {"material": "parquet"},
            "objects": walls,
        },
    )
    variants = {"plain": None}
    for name, color in (("room-a", "#9c6b3f"), ("room-b", "#e0e0e0")):
        write_json(
            copy / "scene" / f"{name}.json",
            {"schema": "interactionbench.visual_scene.v1", "floor": {"color": color}},
        )
        variants[name] = {
            "physical": {"name": "file", "settings": {"file": "scene/physical.json"}},
            "visual": {"name": "file", "settings": {"file": f"scene/{name}.json"}},
        }
    manifests, rows = {}, {}
    for name, block in variants.items():
        variant = dict(document)
        if block is not None:
            variant["scene"] = block
        write_json(copy / f"{name}.json", variant)
        with prepare(copy / f"{name}.json") as prepared:
            outcome, result = execute(prepared, name)
        assert result["status"] == "completed", result
        manifests[name], _ = OutcomeReader(outcome).metadata()
        rows[name] = list(OutcomeReader(outcome).intervals())
    for name in ("room-a", "room-b"):
        for key in ("models", "reference_sha256", "controllers"):
            assert manifests[name][key] == manifests["plain"][key], key
        plugins = dict(manifests[name]["plugins"])
        scene_plugins = (plugins.pop("physical_scene"), plugins.pop("visual_scene"))
        assert [plugin["name"] for plugin in scene_plugins] == ["file", "file"]
        assert plugins == manifests["plain"]["plugins"]
        static = manifests[name]["simulation"]["static_scene"]
        expected = [f"scene:{wall}" for wall in ("north", "south", "east", "west")]
        assert static["static_bodies"] == expected
    assert (
        manifests["room-a"]["scene"]["physical_sha256"]
        == (manifests["room-b"]["scene"]["physical_sha256"])
    )
    assert rows["room-a"] == rows["room-b"]
    final = rows["room-a"][-1]["state"]["actors"]["robot"]["body_poses"]["pelvis"]
    assert final[2] > 0.5, "the G1 must stay upright on the scene floor"
