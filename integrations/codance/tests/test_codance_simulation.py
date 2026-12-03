"""Behaviour tests for the CoDance simulation on generated scenes."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from codance_fixtures import (
    PARTNER_NQ,
    TIMESTEP_NS,
    partner_frame,
    robot_xml,
    scene,
    write_pose_track,
    write_replay,
    zero_commands,
)

from interactionbench.api import Effort, Impedance, InteractionBenchError, Target
from interactionbench.files import file_hash

mujoco = pytest.importorskip("mujoco")

from interactionbench_codance.replay import PartnerReplay  # noqa: E402
from interactionbench_codance.simulation import CoDanceSimulation  # noqa: E402


def make(root: Path, **kwargs: Any) -> CoDanceSimulation:
    actors, settings = scene(root, **kwargs)
    return CoDanceSimulation(actors, TIMESTEP_NS, 0, settings, root)


def contact_pairs(contacts) -> set[tuple[str, str]]:
    return {(c.body_a, c.body_b) for c in contacts}


# ---------------------------------------------------------------------------
# Contacts describe the completed interval
# ---------------------------------------------------------------------------


def test_codance_records_integrated_contact_force(tmp_path: Path) -> None:
    # The partner overlaps the robot until the 50 Hz update at tick 4 teleports it away.
    simulation = make(
        tmp_path,
        replay_times=[0.0, 0.02],
        replay_frames=[partner_frame((0.15, 0.0, 0.1)), partner_frame((5.0, 0.0, 0.1))],
    )
    simulation.reset({})
    commands = zero_commands(simulation)

    # Independent reference solve for the first interval from a copy of the engine state.
    model_copy, data_copy = copy.deepcopy(simulation._model), copy.deepcopy(simulation._data)
    model_copy.actuator_gainprm[:, 0] = 0.0
    model_copy.actuator_biasprm[:, :3] = 0.0
    mujoco.mj_step(model_copy, data_copy)
    from interactionbench.mujoco_simulation import contact_rows

    expected = contact_rows(mujoco, model_copy, data_copy)

    step = simulation.advance(commands)
    assert len(step.state.contacts) == len(expected) >= 2
    for got, want in zip(step.state.contacts, expected, strict=True):
        assert (got.body_a, got.body_b) == (want.body_a, want.body_b)
        assert np.allclose(got.force_on_b, want.force_on_b, rtol=1e-9, atol=1e-9)
        assert np.allclose(got.point, want.point, rtol=1e-9, atol=1e-9)
    assert ("robot/pelvis", "partner/pelvis") in contact_pairs(step.state.contacts) or (
        "partner/pelvis",
        "robot/pelvis",
    ) in contact_pairs(step.state.contacts)

    for _ in range(3):
        step = simulation.advance(commands)
    assert step.state.tick == 4
    pairs = contact_pairs(step.state.contacts)
    assert {"robot/pelvis", "partner/pelvis"} in [set(pair) for pair in pairs], (
        "the interval ending at tick 4 was solved with the partner still in contact"
    )
    # The sampled final pose already shows the moved partner: evidence and pose are separate.
    assert step.state.actors["partner"].poses["pelvis"][0] == pytest.approx(5.0)
    following = simulation.advance(commands)
    assert {"robot/pelvis", "partner/pelvis"} not in [
        set(pair) for pair in contact_pairs(following.state.contacts)
    ]


# ---------------------------------------------------------------------------
# get_state() is a side-effect-free read of the latest interval
# ---------------------------------------------------------------------------


def test_get_state_requires_reset_and_fails_after_close(tmp_path: Path) -> None:
    simulation = make(tmp_path)
    with pytest.raises(InteractionBenchError, match="Reset the CoDance simulation"):
        simulation.get_state()
    with pytest.raises(InteractionBenchError, match="Reset the CoDance simulation"):
        simulation.advance(zero_commands(simulation))
    state = simulation.reset({})
    assert simulation.get_state() is state
    step = simulation.advance(zero_commands(simulation))
    assert simulation.get_state() is step.state
    simulation.close()
    simulation.close()
    for call in (
        simulation.get_state,
        lambda: simulation.reset({}),
        lambda: simulation.advance(zero_commands(simulation)),
    ):
        with pytest.raises(InteractionBenchError, match="closed"):
            call()


def test_repeated_get_state_preserves_contact_effect_and_effort_evidence(tmp_path: Path) -> None:
    """Reading state between steps changes nothing: a twin that never reads stays identical."""
    twins = []
    for name in ("probed", "fresh"):
        root = tmp_path / name
        root.mkdir()
        _tracks(root)
        twins.append(
            make(
                root,
                replay_times=[0.0, 0.02],
                replay_frames=[partner_frame((0.15, 0.0, 0.1)), partner_frame((5.0, 0.0, 0.1))],
                settings={"spring_effects": [_spring()]},
            )
        )
    probed, fresh = twins
    probed.reset({})
    fresh.reset({})
    commands = zero_commands(probed)
    saw_contact = saw_effect = False
    for _ in range(9):
        step = probed.advance(commands)
        twin = fresh.advance(commands)
        clock = probed._data.time
        partner_bodies = probed._data.mocap_pos.copy()
        applied = probed._data.xfrc_applied.copy()
        contacts = probed._data.ncon
        for _ in range(3):
            assert probed.get_state() is step.state
        assert probed._data.time == clock
        assert np.array_equal(probed._data.mocap_pos, partner_bodies)
        assert np.array_equal(probed._data.xfrc_applied, applied)
        assert probed._data.ncon == contacts
        assert step.state == twin.state
        assert step.efforts == twin.efforts
        assert step.effects == twin.effects
        saw_contact = saw_contact or bool(step.state.contacts)
        saw_effect = saw_effect or bool(step.effects)
    assert saw_contact and saw_effect
    assert probed.get_state().tick == 9


# ---------------------------------------------------------------------------
# Servo position limits and torque limits
# ---------------------------------------------------------------------------


def _single(simulation: CoDanceSimulation, command: Impedance):
    step = simulation.advance({"robot": {"elbow": command}, "partner": {}})
    return step.efforts["robot"]["elbow"]


def test_position_servo_ctrlrange_is_not_effort_limit(tmp_path: Path) -> None:
    simulation = make(tmp_path, robot=robot_xml(ctrlrange=(-1.0, 1.0), forcerange=(-100.0, 100.0)))
    assert simulation.models["robot"].joints[0].effort_limit == (-100.0, 100.0)
    simulation.reset({})
    receipt = _single(simulation, Impedance(0.5, 0.0, 10.0, 0.0))
    assert (receipt.requested, receipt.accepted, receipt.measured) == (5.0, 5.0, 5.0)

    # Target saturation: the servo can only aim at +1 rad, so accepted and measured agree.
    simulation.reset({})
    receipt = _single(simulation, Impedance(2.0, 0.0, 10.0, 0.0))
    assert receipt.requested == pytest.approx(20.0)
    assert receipt.accepted == pytest.approx(10.0)
    assert receipt.measured == pytest.approx(10.0)


def test_force_limits_bound_accepted_and_measured_effort(tmp_path: Path) -> None:
    simulation = make(tmp_path, robot=robot_xml(ctrlrange=(-1.0, 1.0), forcerange=(-3.0, 8.0)))
    assert simulation.models["robot"].joints[0].effort_limit == (-3.0, 8.0)
    simulation.reset({})
    receipt = _single(simulation, Impedance(-0.5, 0.0, 10.0, 0.0))
    assert (receipt.requested, receipt.accepted, receipt.measured) == pytest.approx(
        (-5.0, -3.0, -3.0)
    )
    simulation.reset({})
    receipt = _single(simulation, Impedance(0.5, 0.0, 10.0, 0.0))
    assert (receipt.requested, receipt.accepted, receipt.measured) == pytest.approx((5.0, 5.0, 5.0))
    # Both limits at once: the target clips to 1 rad (10 Nm) and the force clips to 8 Nm.
    simulation.reset({})
    receipt = _single(simulation, Impedance(3.0, 0.0, 10.0, 0.0))
    assert (receipt.requested, receipt.accepted, receipt.measured) == pytest.approx(
        (30.0, 8.0, 8.0)
    )


def test_unlimited_servo_and_inconsistent_force_constraints(tmp_path: Path) -> None:
    simulation = make(tmp_path / "free", robot=robot_xml(ctrlrange=(-1.0, 1.0), forcerange=None))
    assert simulation.models["robot"].joints[0].effort_limit is None
    with pytest.raises(InteractionBenchError, match="Inconsistent"):
        make(
            tmp_path / "clash",
            robot=robot_xml(forcerange=(-5.0, 5.0), actfrcrange=(10.0, 20.0)),
        )
    narrow = make(
        tmp_path / "narrow", robot=robot_xml(forcerange=(-50.0, 50.0), actfrcrange=(-2.0, 2.0))
    )
    assert narrow.models["robot"].joints[0].effort_limit == (-2.0, 2.0)


# ---------------------------------------------------------------------------
# The actuator profile must express the command contract
# ---------------------------------------------------------------------------


def test_codance_rejects_bias_none_motor(tmp_path: Path) -> None:
    with pytest.raises(InteractionBenchError, match="affine-bias position servo"):
        make(tmp_path, robot=robot_xml(motor=True))


def test_impedance_terms_reach_the_actuator(tmp_path: Path) -> None:
    simulation = make(tmp_path)
    simulation.reset({})
    feedforward_and_velocity = _single(simulation, Impedance(0.0, 1.0, 10.0, 2.0, 3.0))
    assert feedforward_and_velocity.requested == pytest.approx(5.0)
    assert feedforward_and_velocity.measured == pytest.approx(5.0)
    simulation.reset({})
    position = _single(simulation, Impedance(0.5, 0.0, 10.0, 0.0))
    assert position.measured == pytest.approx(5.0)
    # Velocity error: start the joint moving at 1 rad/s with damping only.
    moving = make(
        tmp_path / "moving",
        settings={
            "robot_initial_q": [0, 0, 0.095, 1, 0, 0, 0, 0],
            "robot_initial_v": [0, 0, 0, 0, 0, 0, 1.0],
        },
    )
    moving.reset({})
    damping = _single(moving, Impedance(0.0, 0.0, 0.0, 2.0, 0.0))
    assert damping.requested == pytest.approx(-2.0)
    assert damping.measured == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# Placement is applied exactly once
# ---------------------------------------------------------------------------


def test_codance_translates_explicit_initial_state(tmp_path: Path) -> None:
    simulation = make(
        tmp_path,
        robot_translation=(2.0, 3.0, 0.0),
        partner_translation=(1.0, 0.0, 0.0),
        settings={"robot_initial_q": [0, 0, 1.0, 1, 0, 0, 0, 0]},
    )
    state = simulation.reset({})
    robot = state.actors["robot"]
    assert robot.qpos[:3] == pytest.approx((2.0, 3.0, 1.0))
    assert robot.poses["pelvis"][:3] == pytest.approx((2.0, 3.0, 1.0))
    partner = state.actors["partner"]
    assert partner.qpos[:3] == pytest.approx((2.0, 0.0, 0.1))
    assert partner.poses["pelvis"][:3] == pytest.approx(partner.qpos[:3])


def test_reference_and_default_resets_share_placement(tmp_path: Path) -> None:
    simulation = make(tmp_path, robot_translation=(2.0, 3.0, 0.0))
    referenced = simulation.reset({"robot": Target((0, 0, 1.0, 1, 0, 0, 0, 0), (0.0,) * 7)})
    assert referenced.actors["robot"].qpos[:3] == pytest.approx((2.0, 3.0, 1.0))
    assert referenced.actors["robot"].poses["pelvis"][:3] == pytest.approx((2.0, 3.0, 1.0))
    default = simulation.reset({})
    assert default.actors["robot"].qpos[:3] == pytest.approx((2.0, 3.0, 0.095))
    assert default.actors["robot"].poses["pelvis"][:3] == pytest.approx((2.0, 3.0, 0.095))
    assert simulation.metadata["placement"]["robot"] == (2.0, 3.0, 0.0)


# ---------------------------------------------------------------------------
# Replay orientations interpolate on the rotation manifold
# ---------------------------------------------------------------------------


def test_partner_replay_handles_antipodal_quaternions(tmp_path: Path) -> None:
    q = (1.0, 0.0, 0.0, 0.0)
    path = write_replay(
        tmp_path / "replay.npz",
        [0.0, 0.02],
        [partner_frame((0, 0, 0), q), partner_frame((0, 0, 0), tuple(-v for v in q))],
    )
    replay = PartnerReplay(path, PARTNER_NQ, 7, (3,))
    sampled, _ = replay.sample(0.01)
    assert np.linalg.norm(sampled[3:7]) == pytest.approx(1.0)
    assert abs(float(sampled[3])) == pytest.approx(1.0)


def test_partner_replay_midpoint_rotation_and_endpoints(tmp_path: Path) -> None:
    quarter = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    path = write_replay(
        tmp_path / "replay.npz",
        [0.0, 0.02],
        [partner_frame((0, 0, 0)), partner_frame((1, 0, 0), quarter)],
        velocities=[[0.0] * 7, [1.0] * 7],
    )
    replay = PartnerReplay(path, PARTNER_NQ, 7, (3,))
    sampled, velocity = replay.sample(0.01)
    assert sampled[3:7] == pytest.approx((math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)))
    assert sampled[0] == pytest.approx(0.5)
    assert velocity == pytest.approx([0.5] * 7)
    late, late_velocity = replay.sample(0.1)
    assert late[0] == pytest.approx(1.0) and late_velocity == pytest.approx([0.0] * 7)
    early, early_velocity = replay.sample(-1.0)
    assert early[0] == pytest.approx(0.0) and early_velocity == pytest.approx([0.0] * 7)


def test_partner_replay_rejects_nonunit_quaternions(tmp_path: Path) -> None:
    path = write_replay(
        tmp_path / "replay.npz", [0.0, 0.02], [partner_frame((0, 0, 0), (2.0, 0, 0, 0))] * 2
    )
    with pytest.raises(InteractionBenchError, match="not unit length"):
        PartnerReplay(path, PARTNER_NQ, 7, (3,))
    with pytest.raises(InteractionBenchError, match="not unit length"):
        make(
            tmp_path / "scene",
            replay_times=[0.0, 0.02],
            replay_frames=[partner_frame((0, 0, 0), (2.0, 0, 0, 0))] * 2,
        )


def test_simulation_samples_nonaligned_replay_times(tmp_path: Path) -> None:
    quarter = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    simulation = make(
        tmp_path,
        replay_times=[0.0, 0.03],
        replay_frames=[partner_frame((1.0, 0.0, 0.1)), partner_frame((4.0, 0.0, 0.1), quarter)],
    )
    simulation.reset({})
    commands = zero_commands(simulation)
    for _ in range(4):
        step = simulation.advance(commands)
    pelvis = step.state.actors["partner"].poses["pelvis"]
    assert pelvis[0] == pytest.approx(3.0)
    assert np.linalg.norm(pelvis[3:]) == pytest.approx(1.0)
    expected_angle = (2 / 3) * (math.pi / 2)
    assert pelvis[3:] == pytest.approx(
        (math.cos(expected_angle / 2), 0.0, 0.0, math.sin(expected_angle / 2))
    )
    assert step.state.actors["partner"].qpos[:3] == pytest.approx(pelvis[:3])


# ---------------------------------------------------------------------------
# Settings are rejected unless their meaning is implemented
# ---------------------------------------------------------------------------


def _spring(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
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
    spec.update(overrides)
    return spec


def _tracks(root: Path) -> None:
    write_pose_track(root / "target.npz", [0.0, 1.0], [[0.2, 0.0, 0.5]] * 2, [[1, 0, 0, 0]] * 2)
    write_pose_track(root / "anchor.npz", [0.0, 1.0], [[0.0, 0.0, 0.295]] * 2, [[1, 0, 0, 0]] * 2)


@pytest.mark.parametrize(
    ("label", "settings", "match"),
    [
        ("unknown_key", {"partner_relay": "x"}, "unknown"),
        ("options_unknown", {"mujoco_options": {"integratr": "euler"}}, "unknown"),
        ("options_bool_count", {"mujoco_options": {"solver_iterations": True}}, "positive integer"),
        ("options_gravity", {"mujoco_options": {"gravity": [0, 0, "down"]}}, "finite number"),
        ("options_impratio", {"mujoco_options": {"impratio": -1}}, "positive"),
        ("initial_q_length", {"robot_initial_q": [0, 0, 1]}, "list of 8"),
        ("initial_q_quat", {"robot_initial_q": [0, 0, 1, 2, 0, 0, 0, 0]}, "unit quaternion"),
        ("initial_v_alone", {"robot_initial_v": [0.0] * 7}, "requires robot_initial_q"),
        ("spring_unknown", {"spring_effects": [_spring(gain=1)]}, "unknown"),
        (
            "spring_missing_body",
            {"spring_effects": [_spring(body_name="hand")]},
            "not a robot body",
        ),
        ("spring_actor", {"spring_effects": [_spring(actor_id="partner")]}, "robot only"),
        ("spring_gain", {"spring_effects": [_spring(kp_lin=-1)]}, "at least 0"),
        ("spring_window", {"spring_effects": [_spring(active_from_s=1, active_to_s=1)]}, "earlier"),
        ("spring_period_bool", {"spring_effects": [_spring(update_period_ticks=True)]}, "integer"),
        (
            "spring_duplicate",
            {"spring_effects": [_spring(), _spring()]},
            "unique effect_id",
        ),
        (
            "spring_capture_mode",
            {
                "spring_effects": [
                    _spring(
                        capture_frame={
                            "rotation_mode": "full",
                            "reference_pose_track": {"data": "anchor.npz"},
                        }
                    )
                ]
            },
            "not implemented",
        ),
        (
            "spring_capture_body",
            {
                "spring_effects": [
                    _spring(
                        capture_frame={
                            "body_name": "nowhere",
                            "reference_pose_track": {"data": "anchor.npz"},
                        }
                    )
                ]
            },
            "not a robot body",
        ),
        (
            "spring_interpolation",
            {
                "spring_effects": [
                    _spring(target_pose_track={"data": "target.npz", "interpolation": "slerp"})
                ]
            },
            "not implemented",
        ),
        (
            "spring_missing_track",
            {"spring_effects": [_spring(target_pose_track={"data": "missing.npz"})]},
            "does not exist",
        ),
    ],
)
def test_codance_rejects_invalid_settings(
    tmp_path: Path, label: str, settings: dict[str, Any], match: str
) -> None:
    _tracks(tmp_path)
    with pytest.raises(InteractionBenchError, match=match):
        make(tmp_path, settings=settings)


def test_codance_rejects_wrong_actors_and_timestep(tmp_path: Path) -> None:
    actors, settings = scene(tmp_path)
    with pytest.raises(InteractionBenchError, match="timestep_ns=5000000"):
        CoDanceSimulation(actors, 4_000_000, 0, settings, tmp_path)
    with pytest.raises(InteractionBenchError, match="'robot' and 'partner'"):
        CoDanceSimulation(
            {"a": actors["robot"], "b": actors["partner"]}, TIMESTEP_NS, 0, settings, tmp_path
        )


def test_invalid_batch_does_not_mutate_accepted_state(tmp_path: Path) -> None:
    xml = robot_xml(joints=("elbow", "wrist"))
    probed = make(tmp_path / "probed", robot=xml)
    fresh = make(tmp_path / "fresh", robot=xml)
    probed.reset({})
    fresh.reset({})
    good = {
        "robot": {
            "elbow": Impedance(0.3, 0.0, 10.0, 1.0),
            "wrist": Impedance(-0.2, 0.0, 10.0, 1.0),
        },
        "partner": {},
    }
    bad_batches = [
        {
            "robot": {
                "elbow": Impedance(0.3, 0.0, 10.0, 1.0),
                "wrist": Impedance(math.nan, 0, 1, 1),
            },
            "partner": {},
        },
        {"robot": {"elbow": Impedance(0.3, 0.0, 10.0, 1.0), "wrist": Effort(1.0)}, "partner": {}},
        {"robot": good["robot"], "partner": {"wrist": Effort(0.0)}},
        {
            "robot": {"elbow": Impedance(0.3, 0.0, -10.0, 1.0), "wrist": good["robot"]["wrist"]},
            "partner": {},
        },
    ]
    for batch in bad_batches:
        with pytest.raises(InteractionBenchError):
            probed.advance(batch)
    after_bad = probed.advance(good)
    after_fresh = fresh.advance(good)
    assert after_bad.state.tick == after_fresh.state.tick == 1
    assert after_bad.state.actors["robot"].qpos == after_fresh.state.actors["robot"].qpos
    assert after_bad.state.actors["robot"].qvel == after_fresh.state.actors["robot"].qvel
    assert after_bad.efforts == after_fresh.efforts


# ---------------------------------------------------------------------------
# Prescribed spring forces are reported as external effects
# ---------------------------------------------------------------------------


def test_spring_effects_are_reported_and_match_applied_forces(tmp_path: Path) -> None:
    _tracks(tmp_path)
    simulation = make(tmp_path, settings={"spring_effects": [_spring()]})
    simulation.reset({})
    commands = zero_commands(simulation)
    body = simulation._model.body("robot/elbow_link").id
    steps = []
    for index in range(1, 11):
        step = simulation.advance(commands)
        steps.append(step)
        tick_from = index - 1
        active = tick_from * TIMESTEP_NS / 1e9 < 0.04
        if not active:
            assert step.effects == (), f"step {index} lies outside the active window"
            continue
        (effect,) = step.effects
        assert effect.effect_id == "wrist-event-0"
        assert effect.kind == "prescribed_wrench"
        assert (effect.actor, effect.body, effect.active) == ("robot", "elbow_link", True)
        assert effect.detail["held"] is (tick_from % 4 != 0)
        assert effect.detail["capture_tick"] == 0
        assert effect.detail["capture_body"] == "robot/torso_link"
        assert all(math.isfinite(v) for v in effect.force + effect.torque + effect.point)
        # The receipt equals the wrench the engine still holds from this interval.
        assert np.allclose(effect.force, simulation._data.xfrc_applied[body, :3])
        assert np.allclose(effect.torque, simulation._data.xfrc_applied[body, 3:])
    first, held = steps[0].effects[0], steps[1].effects[0]
    assert "target_position" in first.detail and "target_position" not in held.detail
    assert np.allclose(first.force, held.force) and np.linalg.norm(first.force) > 0
    simulation.reset({})
    again = simulation.advance(commands)
    assert again.effects[0].detail["capture_tick"] == 0 and again.effects[0].detail["held"] is False


# ---------------------------------------------------------------------------
# A real trial through the installed plugin records its inputs
# ---------------------------------------------------------------------------


def test_real_trial_records_codance_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("interactionbench_codance")
    from interactionbench.execution import execute, prepare
    from interactionbench.files import write_json
    from interactionbench.outcomes import OutcomeReader
    from interactionbench.setup import SETUP_SCHEMA

    root = tmp_path / "setup"
    root.mkdir()
    _tracks(root)
    actors, settings = scene(root, settings={"spring_effects": [_spring()]})
    write_json(
        root / "setup.json",
        {
            "schema": SETUP_SCHEMA,
            "actors": {
                "robot": {"model": "robot/model.xml"},
                "partner": {"model": "partner/model.xml"},
            },
            "controller": {"name": "probe"},
            "simulation": {
                "timestep_ns": TIMESTEP_NS,
                "ticks": 12,
                "sample_every": 4,
                "name": "codance-mujoco",
                "settings": settings,
            },
        },
    )

    def controller(context, settings):
        return SimpleNamespace(
            period_ticks=4,
            reset=lambda state: None,
            step=lambda observation: {
                "robot": {"elbow": Impedance(0.1, 0.0, 10.0, 0.5)},
                "partner": {},
            },
            provenance={"kind": "probe"},
        )

    from interactionbench.plugins import plugin_identity

    monkeypatch.setattr(
        "interactionbench.environment.controller_factory", lambda plugin: controller
    )
    monkeypatch.setattr(
        "interactionbench.execution.plugin_identity",
        lambda group, name: (
            {"name": name, "builtin": False, "mocked": True}
            if group == "controllers"
            else plugin_identity(group, name)
        ),
    )
    with prepare(root / "setup.json") as prepared:
        outcome, result = execute(prepared, "codance-probe")
    assert result["status"] == "completed", result
    assert result["cleanup"] == {"status": "closed"}
    manifest, _ = OutcomeReader(outcome).metadata()
    simulation = manifest["simulation"]
    assert simulation["capabilities"] == {
        "effort_receipts": "per_tick",
        "contact_observation": "solver_step",
        "external_effects": "per_tick",
    }
    assert simulation["partner_replay"]["sha256"] == file_hash(root / "partner-replay.npz")
    assert simulation["partner_replay"]["frames"] == 2
    (spring,) = simulation["spring_effects"]
    assert spring["target_track_sha256"] == file_hash(root / "target.npz")
    assert spring["anchor_track_sha256"] == file_hash(root / "anchor.npz")
    assert manifest["plugins"]["simulation"]["package"] == "interactionbench_codance"
    assert manifest["setup"]["simulation"]["name"] == "codance-mujoco"
    rows = list(OutcomeReader(outcome).intervals())
    assert len(rows) == 13
    assert all(set(row["efforts"]["robot"]) == {"elbow"} for row in rows[1:])
    assert all(row["efforts"]["partner"] == {} for row in rows[1:])
    assert sum(bool(row["effects"]) for row in rows[1:]) == 8
    assert rows[1]["effects"][0]["detail"]["held"] is False
    # Held commands: the controller runs every 4 ticks and the issuing tick is recorded.
    assert [row["commands"]["robot"]["tick"] for row in rows[1:9]] == [0, 0, 0, 0, 4, 4, 4, 4]

    # A different replay file at the same path changes the recorded identity.
    frames = [partner_frame((1.0, 0.0, 0.1)), partner_frame((1.5, 0.0, 0.1))]
    write_replay(root / "partner-replay.npz", [0.0, 1.0], frames)
    with prepare(root / "setup.json") as prepared:
        outcome2, _ = execute(prepared, "codance-probe-2")
    manifest2, _ = OutcomeReader(outcome2).metadata()
    assert (
        manifest2["simulation"]["partner_replay"]["sha256"]
        != simulation["partner_replay"]["sha256"]
    )
    write_pose_track(root / "target.npz", [0.0, 1.0], [[0.25, 0.0, 0.5]] * 2, [[1, 0, 0, 0]] * 2)
    with prepare(root / "setup.json") as prepared:
        outcome3, _ = execute(prepared, "codance-probe-3")
    manifest3, _ = OutcomeReader(outcome3).metadata()
    (spring3,) = manifest3["simulation"]["spring_effects"]
    assert spring3["target_track_sha256"] != spring["target_track_sha256"]
    assert spring3["anchor_track_sha256"] == spring["anchor_track_sha256"]
