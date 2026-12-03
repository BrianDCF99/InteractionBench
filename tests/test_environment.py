"""The Environment owns controllers, cadence, validation, and cleanup; setups select plugins.

Everything except the MuJoCo state-read test runs without a simulation engine.
"""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from core_fixtures import FAKE_CAPABILITIES, fake_model, fake_setup, scene

from interactionbench.api import Effort, InteractionBenchError, Step, Termination
from interactionbench.environment import Environment
from interactionbench.files import read_json, write_json
from interactionbench.setup import DEFAULT_SIMULATION, SETUP_SCHEMA, Plugin, load_setup

ACTORS = ("actor0", "actor1")


class LoggingSimulation:
    """A two-actor simulation that logs every engine call it receives."""

    def __init__(self, path: Path, events: list[str]) -> None:
        self.models = {actor: fake_model(path) for actor in ACTORS}
        self.metadata = {"engine": "fake", "version": "1.0", "capabilities": FAKE_CAPABILITIES}
        self.events = events
        self.batches: list[dict[str, dict[str, Any]]] = []
        self.tick = 0
        self.terminate_at: int | None = None
        self.fail_close: str | None = None

    def reset(self, targets):
        self.events.append("simulation.reset")
        self.tick = 0
        return scene(0, actors=ACTORS)

    def advance(self, commands):
        self.events.append("simulation.advance")
        self.batches.append({actor: dict(channels) for actor, channels in commands.items()})
        self.tick += 1
        termination = Termination(True, "done") if self.tick == self.terminate_at else None
        return Step(scene(self.tick, actors=ACTORS), {}, termination)

    def get_state(self):
        self.events.append("simulation.get_state")
        return scene(self.tick, actors=ACTORS)

    def close(self) -> None:
        self.events.append("simulation.close")
        if self.fail_close:
            raise RuntimeError(self.fail_close)


def _controllers(events: list[str], *, command: Any = None, fail_close: set[str] = frozenset()):
    """Per-actor controllers: actor0 runs every tick, actor1 every third tick."""
    seen: dict[str, list[int]] = {actor: [] for actor in ACTORS}

    def factory(context, settings):
        (actor,) = context.actor_ids
        period = 1 if actor == "actor0" else 3

        def reset(state):
            events.append(f"{actor}.reset@{state.tick}")
            seen[actor].clear()

        def step(observation):
            seen[actor].append(observation.state.tick)
            value = command if command is not None else Effort(float(observation.state.tick))
            return {actor: {"motor": value}}

        def close():
            events.append(f"{actor}.close")
            if actor in fail_close:
                raise RuntimeError(f"{actor} close exploded")

        events.append(f"{actor}.created")
        return SimpleNamespace(period_ticks=period, reset=reset, step=step, close=close)

    return factory, seen


def _environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[str], **options: Any
) -> tuple[Environment, LoggingSimulation, dict[str, list[int]]]:
    path = fake_setup(tmp_path, actors=2)
    document = read_json(path)
    document["grouping"] = "per_actor"
    path.unlink()
    write_json(path, document)
    simulation = LoggingSimulation(tmp_path / "robot.xml", events)
    factory, seen = _controllers(events, **options)
    monkeypatch.setattr("interactionbench.environment.controller_factory", lambda plugin: factory)
    return Environment(load_setup(path), simulation, None), simulation, seen


# ---------------------------------------------------------------------------
# Reset, cadence, held commands, and side-effect-free state reads
# ---------------------------------------------------------------------------


def test_environment_creates_resets_and_schedules_its_controllers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    environment, simulation, seen = _environment(tmp_path, monkeypatch, events)
    assert events == ["actor0.created", "actor1.created"]
    assert [group for group, _ in environment.groups] == [("actor0",), ("actor1",)]
    assert environment.controller_periods == {"actor0": 1, "actor1": 3}
    with pytest.raises(InteractionBenchError, match="Reset the environment"):
        environment.get_state()
    with pytest.raises(InteractionBenchError, match="Reset the environment"):
        environment.step()

    state = environment.reset(on_reset=lambda state: events.append(f"saved@{state.tick}"))
    assert state.tick == 0
    # The reset state is handed to the caller before any controller history is built.
    assert events[2:] == ["simulation.reset", "saved@0", "actor0.reset@0", "actor1.reset@0"]

    transitions = [environment.step() for _ in range(6)]
    assert [t.state.tick for t in transitions] == [1, 2, 3, 4, 5, 6]
    assert seen == {"actor0": [0, 1, 2, 3, 4, 5], "actor1": [0, 3]}
    assert [t.controlled for t in transitions] == [
        ("actor0", "actor1"),
        ("actor0",),
        ("actor0",),
        ("actor0", "actor1"),
        ("actor0",),
        ("actor0",),
    ]
    assert [t.command_ticks["actor1"] for t in transitions] == [0, 0, 0, 3, 3, 3]
    assert [t.command_ticks["actor0"] for t in transitions] == [0, 1, 2, 3, 4, 5]
    # Every advance receives one complete batch; actor1 holds its last command.
    assert len(simulation.batches) == 6
    assert [batch["actor1"]["motor"].torque for batch in simulation.batches] == [
        0.0,
        0.0,
        0.0,
        3.0,
        3.0,
        3.0,
    ]
    assert transitions[2].commands["actor1"]["motor"] == Effort(0.0)
    with pytest.raises(TypeError):
        transitions[0].commands["actor0"] = {}  # type: ignore[index]

    advances = events.count("simulation.advance")
    for _ in range(3):
        assert environment.get_state() is transitions[-1].state
    assert events.count("simulation.advance") == advances
    assert "simulation.get_state" not in events


def test_reset_clears_held_commands_and_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    environment, simulation, seen = _environment(tmp_path, monkeypatch, events)
    simulation.terminate_at = 2
    environment.reset()
    environment.step()
    final = environment.step()
    assert final.termination == Termination(True, "done")
    with pytest.raises(InteractionBenchError, match="already ended"):
        environment.step()
    environment.reset()
    assert environment.get_state().tick == 0
    first = environment.step()
    assert first.controlled == ACTORS and first.command_ticks == {"actor0": 0, "actor1": 0}
    assert seen == {"actor0": [0], "actor1": [0]}


@pytest.mark.parametrize(
    ("command", "match"),
    [
        (Effort(math.nan), "finite number"),
        (Effort(True), "finite number"),
        ("full speed", "Effort, Impedance, or JointOrientation"),
    ],
)
def test_commands_are_validated_before_the_simulation_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: Any, match: str
) -> None:
    events: list[str] = []
    environment, simulation, _ = _environment(tmp_path, monkeypatch, events, command=command)
    environment.reset()
    with pytest.raises(InteractionBenchError, match=match):
        environment.step()
    assert environment.phase == "controller"
    assert simulation.batches == []
    assert environment.get_state().tick == 0


def test_commands_must_name_exactly_the_group_and_its_joints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench.validation import validate_commands

    models = {actor: fake_model(tmp_path / "robot.xml") for actor in ACTORS}
    issued = validate_commands({"actor0": {"motor": Effort(1)}}, models, ("actor0",))
    assert dict(issued["actor0"]) == {"motor": Effort(1)}
    with pytest.raises(InteractionBenchError, match="must cover group"):
        validate_commands({"actor1": {"motor": Effort(1)}}, models, ("actor0",))
    with pytest.raises(InteractionBenchError, match="actuated joints exactly"):
        validate_commands({"actor0": {"elbow": Effort(1)}}, models, ("actor0",))
    with pytest.raises(InteractionBenchError, match="actuated joints exactly"):
        validate_commands({"actor0": {}}, models, ("actor0",))


# ---------------------------------------------------------------------------
# Deterministic cleanup ownership
# ---------------------------------------------------------------------------


def test_close_releases_controllers_then_the_simulation_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    environment, _, _ = _environment(tmp_path, monkeypatch, events)
    environment.reset()
    environment.close()
    environment.close()
    assert events[-3:] == ["actor1.close", "actor0.close", "simulation.close"]
    assert events.count("simulation.close") == 1
    assert environment.closed
    with pytest.raises(InteractionBenchError, match="closed"):
        environment.get_state()
    with pytest.raises(InteractionBenchError, match="closed"):
        environment.reset()


def test_close_attempts_every_resource_and_reports_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    environment, simulation, _ = _environment(tmp_path, monkeypatch, events, fail_close={"actor1"})
    simulation.fail_close = "simulation close exploded"
    with pytest.raises(RuntimeError, match="actor1 close exploded") as info:
        environment.close()
    assert events[-3:] == ["actor1.close", "actor0.close", "simulation.close"]
    assert any("simulation close exploded" in note for note in info.value.__notes__)


def test_error_in_flight_keeps_the_primary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    environment, simulation, _ = _environment(tmp_path, monkeypatch, events)
    simulation.fail_close = "simulation close exploded"
    with pytest.raises(ValueError, match="primary") as info, environment:
        raise ValueError("primary")
    assert any("simulation close exploded" in note for note in info.value.__notes__)
    assert events.count("simulation.close") == 1


def test_failed_construction_releases_created_controllers_and_leaves_the_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    path = fake_setup(tmp_path, actors=2)
    document = read_json(path)
    document["grouping"] = "per_actor"
    path.unlink()
    write_json(path, document)
    simulation = LoggingSimulation(tmp_path / "robot.xml", events)
    working, _ = _controllers(events)

    def factory(context, settings):
        if context.actor_ids == ("actor1",):
            raise InteractionBenchError("second controller is broken")
        return working(context, settings)

    monkeypatch.setattr("interactionbench.environment.controller_factory", lambda plugin: factory)
    with pytest.raises(InteractionBenchError, match="second controller is broken"):
        Environment(load_setup(path), simulation, None)
    assert events == ["actor0.created", "actor0.close"]


# ---------------------------------------------------------------------------
# Setup layout and simulation plugin selection
# ---------------------------------------------------------------------------


def test_setup_selects_the_simulation_in_its_clock_block(tmp_path: Path) -> None:
    path = fake_setup(tmp_path)
    setup = load_setup(path)
    assert setup.simulation == Plugin("fake", {})
    document = read_json(path)
    for key in ("name", "settings"):
        document["simulation"].pop(key)
    default = tmp_path / "default.json"
    write_json(default, document)
    assert load_setup(default).simulation == Plugin(DEFAULT_SIMULATION, {}) == Plugin("mujoco", {})
    assert load_setup(default).raw["schema"] == SETUP_SCHEMA

    for change, match in (
        ({"settings": []}, "simulation.settings must be an object"),
        ({"name": "has space"}, "simulation.name must be a short identifier"),
        ({"engine": "fake"}, "unknown"),
    ):
        broken = read_json(path)
        broken["simulation"].update(change)
        target = tmp_path / "broken.json"
        if target.exists():
            target.unlink()
        write_json(target, broken)
        with pytest.raises(InteractionBenchError, match=match):
            load_setup(target)
    document["schema"] = "interactionbench.unknown.v1"
    other = tmp_path / "other.json"
    write_json(other, document)
    with pytest.raises(InteractionBenchError, match="Expected setup schema"):
        load_setup(other)


def test_simulation_plugins_come_from_the_simulations_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from interactionbench import plugins

    groups: list[str] = []

    def entry_points(group: str, name: str) -> tuple[()]:
        groups.append(group)
        return ()

    monkeypatch.setattr(plugins, "entry_points", entry_points)
    assert plugins.simulation_factory(Plugin("mujoco", {})) is plugins._mujoco
    assert plugins.plugin_identity("simulations", "mujoco")["builtin"] is True
    with pytest.raises(InteractionBenchError, match="simulations plugin 'absent' is not installed"):
        plugins.simulation_factory(Plugin("absent", {}))
    assert groups == ["interactionbench.simulations"]
    with pytest.raises(InteractionBenchError, match="mujoco settings"):
        plugins._mujoco({}, 1000, 0, {"integrator": "rk4"}, Path("."))


# ---------------------------------------------------------------------------
# The built-in MuJoCo simulation caches state and never steps on read
# ---------------------------------------------------------------------------


def test_mujoco_get_state_is_a_pure_read(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    from interactionbench.mujoco_simulation import MujocoSimulation

    setup = load_setup(setup_file)
    probed = MujocoSimulation(setup.actors, setup.timestep_ns)
    fresh = MujocoSimulation(setup.actors, setup.timestep_ns)
    try:
        with pytest.raises(InteractionBenchError, match="Reset the MuJoCo simulation"):
            probed.get_state()
        commands = {"a": {"hinge": Effort(25.0)}, "b": {"hinge": Effort(-3.0)}}
        with pytest.raises(InteractionBenchError, match="Reset the MuJoCo simulation"):
            probed.advance(commands)
        assert probed.reset({}) is probed.get_state()
        fresh.reset({})
        for _ in range(5):
            step = probed.advance(commands)
            twin = fresh.advance(commands)
            clock, qpos, contacts = probed._data.time, probed._data.qpos.copy(), probed._data.ncon
            for _ in range(3):
                assert probed.get_state() is step.state
            assert probed._data.time == clock and probed._data.ncon == contacts
            assert (probed._data.qpos == qpos).all()
            assert step.state == twin.state
            assert step.efforts == twin.efforts
            assert step.efforts["a"]["hinge"].accepted == 10.0
        assert probed.get_state().tick == 5
    finally:
        fresh.close()
    probed.close()
    probed.close()
    for call in (probed.get_state, lambda: probed.reset({}), lambda: probed.advance(commands)):
        with pytest.raises(InteractionBenchError, match="closed"):
            call()


def test_simulation_metadata_captures_nested_data_independently() -> None:
    from interactionbench.environment import simulation_metadata

    raw = {
        "engine": "test",
        "version": "1",
        "capabilities": dict(FAKE_CAPABILITIES),
        "details": {"samples": [1]},
    }
    captured = simulation_metadata(SimpleNamespace(metadata=raw))
    raw["details"]["samples"].append(2)
    raw["capabilities"]["effort_receipts"] = "per_tick"
    assert captured.document["details"] == {"samples": [1]}
    assert captured.document["capabilities"] == FAKE_CAPABILITIES
    assert captured.capabilities == FAKE_CAPABILITIES
