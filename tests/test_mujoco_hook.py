"""The built-in MuJoCo simulation's protected pre-step hook for prescribed wrenches."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from core_fixtures import HINGE_XML

from interactionbench.api import Effort, ExternalEffect, InteractionBenchError
from interactionbench.setup import Actor

pytest.importorskip("mujoco")

from interactionbench.mujoco_simulation import MujocoSimulation  # noqa: E402

TIMESTEP_NS = 2_000_000
TORQUE = 0.01


def _actors(tmp_path: Path) -> dict[str, Actor]:
    model = tmp_path / "hinge" / "hinge.xml"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(HINGE_XML, encoding="utf-8")
    return {"solo": Actor(model, (0.0, 0.0, 0.0))}


class _Twisted(MujocoSimulation):
    """Applies a world torque about +Z, the hinge axis, to the link and reports it."""

    def __init__(self, *args: Any, result: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[int, float, float]] = []
        self.result = result

    def _before_step(self) -> tuple[ExternalEffect, ...]:
        data, body = self._data, self._model.body("solo/link").id
        self.calls.append((self._tick, float(data.time), float(data.ctrl[0])))
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[body, 3:] = (0.0, 0.0, TORQUE)
        effect = ExternalEffect(
            "solo/twist",
            "prescribed_wrench",
            "solo",
            "link",
            True,
            force=(0.0, 0.0, 0.0),
            torque=(0.0, 0.0, TORQUE),
            point=tuple(map(float, data.xipos[body])),
        )
        return (effect,) if self.result is None else self.result


def test_default_hook_applies_nothing_and_reports_nothing(tmp_path: Path) -> None:
    simulation = MujocoSimulation(_actors(tmp_path), TIMESTEP_NS)
    assert simulation._before_step() == ()
    assert simulation.metadata["capabilities"]["external_effects"] == "none"
    simulation.reset({})
    for _ in range(5):
        step = simulation.advance({"solo": {"hinge": Effort(0.0)}})
        assert step.effects == ()
        assert not simulation._data.xfrc_applied.any()
        # Gravity is parallel to the hinge axis, so without a torque the link stays at rest.
        assert step.state.actors["solo"].qvel == (0.0,)


def test_hook_wrench_acts_during_its_own_interval_and_is_reported(tmp_path: Path) -> None:
    actors = _actors(tmp_path)
    twisted = _Twisted(actors, TIMESTEP_NS)
    plain = MujocoSimulation(actors, TIMESTEP_NS)
    twisted.reset({})
    plain.reset({})
    assert twisted.calls == [], "reset never calls the hook"
    twisted.get_state()
    assert twisted.calls == [], "get_state never calls the hook"

    link = twisted._model.body("solo/link").id
    commands = [Effort(3.0), Effort(-2.0), Effort(0.0)]
    for tick, command in enumerate(commands):
        before = tuple(map(float, twisted._data.xipos[link]))
        step = twisted.advance({"solo": {"hinge": command}})
        twin = plain.advance({"solo": {"hinge": command}})
        assert len(twisted.calls) == tick + 1, "exactly one call per interval"
        called_tick, called_time, called_control = twisted.calls[-1]
        # The hook runs at the interval's starting tick and clock, before the interval's
        # control is written: the control it sees is still the previous command.
        assert called_tick == tick
        assert called_time == pytest.approx(tick * TIMESTEP_NS / 1e9, abs=1e-15)
        assert called_control == (commands[tick - 1].torque if tick else 0.0)
        (effect,) = step.effects
        assert effect.torque == (0.0, 0.0, TORQUE)
        assert effect.point == before
        # Effort receipts are still the core's own.
        assert step.efforts == twin.efforts
        assert step.efforts["solo"]["hinge"].measured == command.torque

    # The prescribed torque is the only difference, so the velocity after the first
    # interval is that torque integrated by implicitfast with the hinge damping.
    baseline = MujocoSimulation(actors, TIMESTEP_NS)
    baseline.reset({})
    pushed = _Twisted(actors, TIMESTEP_NS)
    pushed.reset({})
    inertia = float(pushed._model.dof_M0[0])
    damping = float(pushed._model.dof_damping[0])
    base = baseline.advance({"solo": {"hinge": Effort(0.0)}}).state.actors["solo"].qvel[0]
    moved = pushed.advance({"solo": {"hinge": Effort(0.0)}}).state.actors["solo"].qvel[0]
    dt = TIMESTEP_NS / 1e9
    assert base == 0.0
    assert moved == pytest.approx(dt * TORQUE / (inertia + dt * damping), rel=1e-6)


def test_a_rejected_batch_never_reaches_the_hook(tmp_path: Path) -> None:
    simulation = _Twisted(_actors(tmp_path), TIMESTEP_NS)
    state = simulation.reset({})
    with pytest.raises(InteractionBenchError, match="commands for every actor"):
        simulation.advance({})
    with pytest.raises(InteractionBenchError, match="must cover its motors exactly"):
        simulation.advance({"solo": {}})
    assert simulation.calls == []
    assert simulation.get_state() is state
    assert simulation._data.time == 0.0


@pytest.mark.parametrize("result", [[], ("not an effect",), "effect"])
def test_a_malformed_hook_result_stops_the_interval(tmp_path: Path, result: Any) -> None:
    simulation = _Twisted(_actors(tmp_path), TIMESTEP_NS, result=result)
    state = simulation.reset({})
    with pytest.raises(InteractionBenchError, match="pre-step hook must return ExternalEffect"):
        simulation.advance({"solo": {"hinge": Effort(4.0)}})
    assert simulation.get_state() is state
    assert simulation._data.time == 0.0
    assert simulation._data.ctrl[0] == 0.0, "no control is written for a refused interval"
    assert np.array_equal(simulation._data.qvel, [0.0])
