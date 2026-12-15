"""Physical evidence for `assisted-mujoco` on generated floating models in real MuJoCo."""

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from assisted_pd_fixtures import (
    CRATE_XML,
    DT,
    IDENTITY,
    TIMESTEP_NS,
    WALKER_XML,
    axis_angle,
    buffer,
    build,
    by_id,
    disabled,
    holding,
    multiply,
    pose,
    start,
    still,
    write_model,
    write_reference,
    zero_effort,
)

from interactionbench.api import ExternalEffect, InteractionBenchError
from interactionbench.mujoco_simulation import MujocoSimulation
from interactionbench.setup import Actor

mujoco = pytest.importorskip("mujoco")

from interactionbench_assisted_pd.rotations import (  # noqa: E402
    limit_norm,
    matrix,
    rotation_error,
    to_world,
)

LYING = axis_angle((1.0, 0.0, 0.0), math.pi / 2)  # body +Z points along world -Y


def _walker(root: Path) -> Path:
    return write_model(root, "walker", WALKER_XML)


def _crate(root: Path) -> Path:
    return write_model(root, "crate", CRATE_XML)


def _com_velocity(simulation: Any, body: str) -> np.ndarray:
    """Linear velocity of the subtree centre of mass, computed on a copy of the data."""
    data = copy.deepcopy(simulation._data)
    mujoco.mj_subtreeVel(simulation._model, data)
    return np.array(data.subtree_linvel[simulation._model.body(body).id])


# ---------------------------------------------------------------------------
# Conventions of the rotation helpers, checked against MuJoCo's own functions
# ---------------------------------------------------------------------------


def test_rotation_helpers_use_world_axes_and_the_shortest_rotation() -> None:
    identity = np.array(IDENTITY)
    quarter = np.array(axis_angle((0.0, 0.0, 1.0), math.pi / 2))
    assert rotation_error(identity, quarter) == pytest.approx([0.0, 0.0, math.pi / 2])
    assert rotation_error(quarter, identity) == pytest.approx([0.0, 0.0, -math.pi / 2])
    # q and -q are one orientation; 270 degrees one way is 90 degrees the other way.
    assert rotation_error(quarter, -quarter) == pytest.approx([0.0, 0.0, 0.0], abs=1e-15)
    three_quarters = np.array(axis_angle((0.0, 0.0, 1.0), 1.5 * math.pi))
    assert rotation_error(identity, three_quarters) == pytest.approx([0.0, 0.0, -math.pi / 2])

    # For a body lying on its side, a turn about world +Z is reported about world +Z,
    # not about the body's own Z axis (world -Y).
    lying = np.array(LYING)
    turned = np.array(multiply(axis_angle((0.0, 0.0, 1.0), 0.2), LYING))
    assert matrix(lying) @ np.array([0.0, 0.0, 1.0]) == pytest.approx([0.0, -1.0, 0.0])
    assert rotation_error(lying, turned) == pytest.approx([0.0, 0.0, 0.2])
    assert to_world(lying, np.array([0.0, 0.0, 0.5])) == pytest.approx([0.0, -0.5, 0.0])

    random = np.random.default_rng(7)
    for _ in range(50):
        current, target = (random.normal(size=4) for _ in range(2))
        current, target = current / np.linalg.norm(current), target / np.linalg.norm(target)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, current)
        assert matrix(current) == pytest.approx(rotation.reshape(3, 3), abs=1e-12)
        # MuJoCo's body-axis difference (current * exp(local) = target) in world axes.
        local = np.zeros(3)
        mujoco.mju_subQuat(local, target, current)
        expected = rotation.reshape(3, 3) @ local
        assert rotation_error(current, target) == pytest.approx(expected, abs=1e-9)
        assert np.linalg.norm(rotation_error(current, target)) <= math.pi + 1e-12

    capped, norm, scaled = limit_norm(np.array([3.0, 4.0, 0.0]), 2.5)
    assert scaled and norm == 5.0 and capped == pytest.approx([1.5, 2.0, 0.0])
    kept, norm, scaled = limit_norm(np.array([0.3, 0.4, 0.0]), 2.5)
    assert not scaled and norm == pytest.approx(0.5) and list(kept) == [0.3, 0.4, 0.0]
    with pytest.raises(InteractionBenchError, match="nonzero quaternion"):
        matrix(np.zeros(4))


# ---------------------------------------------------------------------------
# Targets: placement, world velocities, and rotation sign in the engine
# ---------------------------------------------------------------------------


def test_translated_actors_receive_translated_root_targets(tmp_path: Path) -> None:
    walker, crate = _walker(tmp_path), _crate(tmp_path)
    path = write_reference(
        tmp_path / "reference.json",
        [0],
        {
            "a": (walker, [pose((0.0, 0.0, 1.2))], [still()]),
            "b": (crate, [pose((0.3, -0.2, 1.1))], [still()]),
        },
    )
    shifts = {"a": (1.5, -2.0, 0.25), "b": (-1.0, 3.0, 0.0)}
    actors = {"a": Actor(walker, shifts["a"]), "b": Actor(crate, shifts["b"])}
    simulation = build(tmp_path, actors)
    targets = start(simulation, path)
    state = simulation.reset(targets)
    placed = {}
    for actor, shift in shifts.items():
        # The built-in reset adds the translation to the floating root.
        placed[actor] = np.array(targets[actor].qpos[:3]) + np.array(shift)
        assert np.array_equal(state.actors[actor].qpos[:3], placed[actor])

    step = simulation.advance(zero_effort(simulation))
    roots = {"a": "pelvis", "b": "hips"}
    for actor, body in roots.items():
        effect = by_id(step.effects)[f"{actor}/root_assistance"]
        assert effect.actor == actor and effect.body == body and effect.active is True
        assert effect.kind == "prescribed_wrench"
        # The target is the reference root plus the translation, exactly as at reset, so
        # an actor that starts on its reference feels no root wrench at all.
        assert effect.detail["target_position"] == list(placed[actor])
        assert effect.detail["position_error"] == [0.0, 0.0, 0.0]
        assert effect.force == (0.0, 0.0, 0.0)
        assert effect.torque == (0.0, 0.0, 0.0)

    for _ in range(249):
        step = simulation.advance(zero_effort(simulation))
    for actor in shifts:
        root = np.array(step.state.actors[actor].qpos[:3])
        # Held within the sag of half the residual weight against 7000 N/m.
        assert np.linalg.norm(root - placed[actor]) < 0.02
        assert np.linalg.norm(root - np.array(targets[actor].qpos[:3])) > 2.0
        effect = by_id(step.effects)[f"{actor}/root_assistance"]
        assert effect.detail["target_position"] == list(placed[actor])


def test_root_velocities_are_compared_in_world_axes_like_mujoco(tmp_path: Path) -> None:
    walker = _walker(tmp_path)
    # Spinning about its own Z axis while lying on its side, and drifting along +X.
    velocity = still((0.1, 0.0, 0.0), (0.0, 0.0, 0.5))
    path = write_reference(
        tmp_path / "reference.json",
        [0],
        {"a": (walker, [pose((0.0, 0.0, 1.5), LYING)], [velocity])},
    )
    simulation = build(
        tmp_path, {"a": Actor(walker, (0.0, 0.0, 0.0))}, gravity_compensation_fraction=1.0
    )
    simulation.reset(start(simulation, path))
    model, data = simulation._model, simulation._data
    twist = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_XBODY, model.body("a/pelvis").id, twist, 0
    )

    effect = by_id(simulation.advance(zero_effort(simulation)).effects)["a/root_assistance"]
    # MuJoCo's world-axis twist of the root frame: rotation first, then translation.
    assert effect.detail["angular_velocity"] == pytest.approx(list(twist[:3]), abs=1e-12)
    assert effect.detail["linear_velocity"] == pytest.approx(list(twist[3:]), abs=1e-12)
    assert effect.detail["angular_velocity"] == pytest.approx([0.0, -0.5, 0.0], abs=1e-12)
    assert effect.detail["target_angular_velocity"] == pytest.approx([0.0, -0.5, 0.0], abs=1e-12)
    assert effect.detail["target_linear_velocity"] == [0.1, 0.0, 0.0]
    # State and target agree, so the wrench is zero up to rounding.
    assert np.allclose(effect.force, 0.0, atol=1e-9)
    assert np.allclose(effect.torque, 0.0, atol=1e-9)

    # After the reference's only frame the target holds still, so the assistance brakes
    # the spin and the drift: each wrench opposes its world velocity.
    effect = by_id(simulation.advance(zero_effort(simulation)).effects)["a/root_assistance"]
    assert effect.detail["target_angular_velocity"] == [0.0, 0.0, 0.0]
    assert effect.detail["target_linear_velocity"] == [0.0, 0.0, 0.0]
    assert np.dot(effect.torque, effect.detail["angular_velocity"]) < 0.0
    assert np.dot(effect.force, effect.detail["linear_velocity"]) < 0.0


def test_rotation_error_is_a_world_rotation_toward_the_target(tmp_path: Path) -> None:
    walker = _walker(tmp_path)
    turned = multiply(axis_angle((0.0, 0.0, 1.0), math.radians(30)), LYING)
    path = write_reference(
        tmp_path / "reference.json",
        [0, 200_000_000],
        {
            "a": (
                walker,
                [pose((0.0, 0.0, 1.5), LYING), pose((0.0, 0.0, 1.5), turned)],
                [still(), still()],
            )
        },
    )
    simulation = build(
        tmp_path, {"a": Actor(walker, (0.0, 0.0, 0.0))},
        gravity_compensation_fraction=1.0, root_rotation_kd=10.0,
    )
    # This tiny articulated fixture needs a damping gain compatible with its
    # rotational inertia and the explicit external-wrench update period.
    simulation.reset(start(simulation, path))
    effects = [
        by_id(simulation.advance(zero_effort(simulation)).effects)["a/root_assistance"]
        for _ in range(1000)
    ]

    # Tick 1: the target has turned 0.3 degrees about world +Z and the body is still at
    # rest, so the torque is the rotation stiffness times that angle about world +Z.
    first = effects[1]
    assert first.detail["reference_time_ns"] == TIMESTEP_NS
    assert first.torque[2] == pytest.approx(2000.0 * math.radians(0.3), rel=1e-6)
    assert abs(first.torque[0]) < 1e-9 and abs(first.torque[1]) < 1e-9
    # While the target turns, the error stays about world +Z; a body-axis error would lie
    # along the body's Z axis, which is world -Y here.
    for effect in effects[10:100]:
        error = effect.detail["rotation_error"]
        assert error[2] > 1e-3
        assert abs(error[0]) < 1e-6 and abs(error[1]) < 1e-6

    # The articulated passive hinge must settle as well as the guided root;
    # assess the final held target after 1.8 seconds of settling.
    final = np.array(simulation.get_state().actors["a"].qpos[3:7])
    assert np.linalg.norm(rotation_error(final, np.array(turned))) < 0.01
    heading = matrix(final)[:, 0]
    assert math.degrees(math.atan2(heading[1], heading[0])) == pytest.approx(30.0, abs=1.0)


# ---------------------------------------------------------------------------
# Limits and gravity compensation change the dynamics exactly as reported
# ---------------------------------------------------------------------------


def test_root_wrench_norms_are_capped_without_changing_direction(tmp_path: Path) -> None:
    walker = _walker(tmp_path)
    far = pose((1.0, 0.5, 1.5), axis_angle((0.0, 1.0, 1.0), math.pi / 2))
    path = write_reference(
        tmp_path / "reference.json",
        [0, 4_000_000],
        {"a": (walker, [pose((0.0, 0.0, 1.5)), far], [still(), still()])},
    )
    simulation = build(
        tmp_path,
        {"a": Actor(walker, (0.0, 0.0, 0.0))},
        root_translation_kp=100_000,
        root_rotation_kp=100_000,
        root_force_limit_n=10,
        root_torque_limit_nm=1,
        gravity_compensation_fraction=1.0,
    )
    simulation.reset(start(simulation, path))
    first = by_id(simulation.advance(zero_effort(simulation)).effects)["a/root_assistance"]
    assert first.detail["force_capped"] is False and first.detail["torque_capped"] is False

    before = _com_velocity(simulation, "a/pelvis")
    step = simulation.advance(zero_effort(simulation))
    capped = by_id(step.effects)["a/root_assistance"]
    requested_force = np.array(capped.detail["requested_force"])
    requested_torque = np.array(capped.detail["requested_torque"])
    assert capped.detail["force_capped"] is True and capped.detail["torque_capped"] is True
    assert capped.detail["requested_force_norm"] == pytest.approx(np.linalg.norm(requested_force))
    assert capped.detail["requested_force_norm"] > 1000.0
    assert capped.detail["requested_torque_norm"] > 1000.0
    assert (capped.detail["force_limit_n"], capped.detail["torque_limit_nm"]) == (10.0, 1.0)
    assert np.linalg.norm(capped.force) == pytest.approx(10.0, rel=1e-12)
    assert np.linalg.norm(capped.torque) == pytest.approx(1.0, rel=1e-12)
    direction = requested_force / np.linalg.norm(requested_force)
    assert np.allclose(capped.force, 10.0 * direction, rtol=0.0, atol=1e-12)
    assert np.allclose(
        capped.torque, requested_torque / np.linalg.norm(requested_torque), rtol=0.0, atol=1e-12
    )
    # The engine received the capped wrench: with the weight fully offset, the centre of
    # mass gains exactly the capped force's impulse, not the requested one.
    assert np.array_equal(simulation._data.xfrc_applied, buffer(simulation, step.effects))
    mass = float(simulation._model.body_subtreemass[simulation._model.body("a/pelvis").id])
    gained = _com_velocity(simulation, "a/pelvis") - before
    expected_impulse = np.array(capped.force) * DT / mass
    # Vector-relative accuracy avoids an artificial nanometre/s tolerance on
    # a zero component of an otherwise nonzero implicitfast impulse.
    assert np.linalg.norm(gained - expected_impulse) <= 1e-3 * np.linalg.norm(expected_impulse)


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_gravity_compensation_offsets_a_share_of_each_body_weight(
    tmp_path: Path, fraction: float
) -> None:
    walker = _walker(tmp_path)
    path = write_reference(
        tmp_path / "reference.json", [0], {"a": (walker, [pose((0.0, 0.0, 2.0))], [still()])}
    )
    settings = {**disabled(), "gravity_compensation_fraction": fraction}
    simulation = build(tmp_path, {"a": Actor(walker, (0.0, 0.0, 0.0))}, **settings)
    simulation.reset(start(simulation, path))
    model = simulation._model
    gravity = np.array(model.opt.gravity)
    ticks = 100
    for _ in range(ticks):
        centres = {
            name: tuple(map(float, simulation._data.xipos[model.body(f"a/{name}").id]))
            for name in ("pelvis", "thigh")
        }
        step = simulation.advance(zero_effort(simulation))
        assert np.array_equal(simulation._data.xfrc_applied, buffer(simulation, step.effects))
        if fraction == 0.0:
            assert step.effects == ()
            continue
        effects = by_id(step.effects)
        # The massless marker moves with the pelvis but has no weight to offset.
        assert set(effects) == {"a/gravity_compensation/pelvis", "a/gravity_compensation/thigh"}
        for name, centre in centres.items():
            effect = effects[f"a/gravity_compensation/{name}"]
            mass = float(model.body_mass[model.body(f"a/{name}").id])
            assert effect.force == tuple(-fraction * mass * gravity)
            assert effect.torque == (0.0, 0.0, 0.0)
            assert effect.point == centre
            assert effect.detail["mass_kg"] == mass
            assert effect.detail["fraction"] == fraction

    # Global gravity and MuJoCo's own gravity compensation are untouched.
    assert tuple(model.opt.gravity) == (0.0, 0.0, -9.81)
    assert not model.body_gravcomp.any()
    assert simulation.metadata["gravity_m_s2"] == (0.0, 0.0, -9.81)
    # Every body falls together with gravity reduced by the fraction.
    acceleration = (1.0 - fraction) * 9.81
    state = simulation.get_state().actors["a"]
    assert state.qvel[2] == pytest.approx(-acceleration * ticks * DT, rel=1e-6, abs=1e-12)
    drop = acceleration * DT**2 * ticks * (ticks + 1) / 2
    assert 2.0 - state.qpos[2] == pytest.approx(drop, rel=1e-6, abs=1e-12)
    assert state.qvel[6] == pytest.approx(0.0, abs=1e-9), "no swing: the field stays uniform"


# ---------------------------------------------------------------------------
# The built-in simulation underneath: identical when off, truthful when on
# ---------------------------------------------------------------------------


def _standing_pair(root: Path, moving: bool) -> tuple[dict[str, Actor], Path]:
    """A walker on one leg and a crate resting on the floor, both slightly sunk in."""
    walker, crate = _walker(root), _crate(root)
    goal = pose((0.1, 0.0, 0.6), axis_angle((0.0, 0.0, 1.0), 0.3)) if moving else None
    stand = pose((0.0, 0.0, 0.54))
    path = write_reference(
        root / "reference.json",
        [0, 300_000_000],
        {
            "a": (walker, [stand, goal or stand], [still(), still()]),
            "b": (crate, [pose((0.0, 0.0, 0.11))] * 2, [still(), still()]),
        },
    )
    return {"a": Actor(walker, (0.0, 0.0, 0.0)), "b": Actor(crate, (2.0, 0.0, 0.0))}, path


def test_disabled_assistance_reproduces_the_builtin_simulation_exactly(tmp_path: Path) -> None:
    actors, path = _standing_pair(tmp_path, moving=True)
    simulation = build(tmp_path, actors, **disabled())
    plain = MujocoSimulation(actors, TIMESTEP_NS)
    targets = start(simulation, path)
    assert simulation.reset(targets) == plain.reset(targets)
    contacted = 0
    for tick in range(300):
        commands = holding(simulation, tick)
        step, twin = simulation.advance(commands), plain.advance(commands)
        assert step.effects == () and twin.effects == ()
        assert not simulation._data.xfrc_applied.any()
        # Configurations, velocities, body poses, contacts, and effort receipts.
        assert step.state == twin.state
        assert step.efforts == twin.efforts
        contacted += bool(step.state.contacts)
    assert contacted >= 100, "the comparison covered contact-rich intervals"


class _Replay(MujocoSimulation):
    """The built-in simulation applying, through its hook, exactly the reported wrenches."""

    def __init__(self, actors: dict[str, Actor], reported: list[tuple[ExternalEffect, ...]]):
        super().__init__(actors, TIMESTEP_NS)
        self._reported = list(reported)

    def _before_step(self) -> tuple[ExternalEffect, ...]:
        self._data.xfrc_applied[:] = buffer(self, self._reported.pop(0))
        return ()


def test_reported_wrenches_are_exactly_what_the_engine_applied(tmp_path: Path) -> None:
    actors, path = _standing_pair(tmp_path, moving=True)
    simulation = build(tmp_path, actors)
    targets = start(simulation, path)
    simulation.reset(targets)
    steps = []
    for tick in range(200):
        step = simulation.advance(holding(simulation, tick))
        # The engine buffer holds this interval's reported wrenches and nothing else.
        assert np.array_equal(simulation._data.xfrc_applied, buffer(simulation, step.effects))
        steps.append(step)
    assert all(len(step.effects) == 6 for step in steps)
    assert sum(bool(step.state.contacts) for step in steps) >= 100

    # Replaying only the reported wrenches through the core reproduces every state,
    # contact row, and effort receipt bit for bit: nothing else acted, and the contact and
    # effort evidence is the built-in simulation's own.
    replay = _Replay(actors, [step.effects for step in steps])
    replay.reset(targets)
    for tick, step in enumerate(steps):
        twin = replay.advance(holding(replay, tick))
        assert step.state == twin.state
        assert step.efforts == twin.efforts


def test_each_actor_is_assisted_toward_its_own_reference_only(tmp_path: Path) -> None:
    walker, crate = _walker(tmp_path), _crate(tmp_path)
    hover = pose((0.0, 0.0, 1.2))
    track = {"b": (crate, [hover, hover], [still(), still()])}
    moving = [pose((0.0, 0.0, 1.5)), pose((0.3, 0.0, 1.5), axis_angle((0.0, 0.0, 1.0), 0.5))]
    times = [0, 200_000_000]
    write_reference(
        tmp_path / "pair.json", times, {"a": (walker, moving, [still(), still()]), **track}
    )
    write_reference(tmp_path / "solo.json", times, track)
    actors = {"a": Actor(walker, (0.0, 0.0, 0.0)), "b": Actor(crate, (3.0, 0.0, 0.0))}
    pair = build(tmp_path, actors, reference="pair.json")
    solo = build(tmp_path, {"b": actors["b"]}, reference="solo.json")
    pair.reset(start(pair, tmp_path / "pair.json"))
    solo.reset(start(solo, tmp_path / "solo.json"))
    for _ in range(300):
        step, alone = pair.advance(zero_effort(pair)), solo.advance(zero_effort(solo))
        for effect in step.effects:
            assert effect.effect_id.startswith(f"{effect.actor}/")
            assert effect.body in pair.models[effect.actor].bodies
        assert np.array_equal(pair._data.xfrc_applied, buffer(pair, step.effects))
        mine = {e.effect_id: e for e in step.effects if e.actor == "b"}
        theirs = by_id(alone.effects)
        assert mine.keys() == theirs.keys()
        for key, effect in theirs.items():
            assert np.allclose(mine[key].force, effect.force, rtol=0.0, atol=1e-9)
            assert np.allclose(mine[key].torque, effect.torque, rtol=0.0, atol=1e-9)
        together, apart = step.state.actors["b"], alone.state.actors["b"]
        assert np.allclose(together.qpos, apart.qpos, rtol=0.0, atol=1e-9)
        assert np.allclose(together.qvel, apart.qvel, rtol=0.0, atol=1e-9)
    # Meanwhile actor a followed its own moving reference.
    assert step.state.actors["a"].qpos[0] > 0.25


# ---------------------------------------------------------------------------
# Reset, repetition, and side-effect-free reads
# ---------------------------------------------------------------------------


def _moving_walker(root: Path) -> tuple[dict[str, Actor], Path]:
    walker = _walker(root)
    goal = pose((0.2, 0.0, 1.6), axis_angle((1.0, 0.0, 0.0), 0.4))
    path = write_reference(
        root / "reference.json",
        [0, 100_000_000],
        {"a": (walker, [pose((0.0, 0.0, 1.5)), goal], [still(), still()])},
    )
    return {"a": Actor(walker, (0.5, 0.0, 0.0))}, path


def test_reset_clears_wrenches_and_repeats_the_first_intervals_exactly(tmp_path: Path) -> None:
    actors, path = _moving_walker(tmp_path)
    simulation, fresh = build(tmp_path, actors), build(tmp_path, actors)
    targets = start(simulation, path)
    first = simulation.reset(targets)
    fresh.reset(targets)
    run = []
    for _ in range(40):
        step = simulation.advance(zero_effort(simulation))
        assert np.array_equal(simulation._data.xfrc_applied, buffer(simulation, step.effects))
        run.append(step)
    assert max(np.linalg.norm(by_id(s.effects)["a/root_assistance"].force) for s in run) > 100

    assert simulation.reset(targets) == first
    assert not simulation._data.xfrc_applied.any(), "reset leaves no wrench behind"
    for earlier in run:
        step = simulation.advance(zero_effort(simulation))
        twin = fresh.advance(zero_effort(fresh))
        assert step.effects == earlier.effects == twin.effects
        assert step.state == earlier.state == twin.state


def test_get_state_reads_the_cached_interval_without_touching_the_engine(tmp_path: Path) -> None:
    actors, path = _moving_walker(tmp_path)
    simulation = build(tmp_path, actors)
    with pytest.raises(InteractionBenchError, match="Reset the MuJoCo simulation"):
        simulation.get_state()
    targets = start(simulation, path)
    simulation.reset(targets)
    for _ in range(3):
        step = simulation.advance(zero_effort(simulation))
    data = simulation._data
    names = ("qpos", "qvel", "xpos", "xquat", "ctrl", "xfrc_applied", "actuator_force")
    snapshot = {name: getattr(data, name).copy() for name in names}
    clock, contacts, effects = data.time, data.ncon, step.effects
    for _ in range(3):
        assert simulation.get_state() is step.state
    assert data.time == clock and data.ncon == contacts and step.effects is effects
    for name, values in snapshot.items():
        assert np.array_equal(getattr(data, name), values), name

    simulation.close()
    simulation.close()
    commands = zero_effort(simulation)
    for call in (
        simulation.get_state,
        lambda: simulation.reset(targets),
        lambda: simulation.advance(commands),
    ):
        with pytest.raises(InteractionBenchError, match="closed"):
            call()
