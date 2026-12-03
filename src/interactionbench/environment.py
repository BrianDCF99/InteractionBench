"""The Environment: one Simulation, its Controllers, the reference, and the control cadence.

An `Environment` owns everything that changes during one trial. It creates the setup's
controllers, resets the simulation and every controller's history, and on each `step()`
asks only the controllers that are due for new commands, validates them, holds the last
command of every other actor, advances the shared simulation exactly once, validates the
interval, and returns a `Transition`. Persistence and streaming live elsewhere and
consume those transitions.
"""

import contextlib
import json
import platform
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .api import (
    Command,
    Controller,
    ControllerContext,
    InteractionBenchError,
    Model,
    Observation,
    SceneState,
    Simulation,
    Step,
    Target,
    Termination,
)
from .files import integer, json_text
from .plugins import controller_factory
from .reference import Reference
from .setup import Setup
from .validation import validate_capabilities, validate_commands, validate_reset, validate_step

type ControllerGroup = tuple[tuple[str, ...], Controller]


class StageClock:
    """Accumulate wall-clock time per stage and remember the phase most recently entered."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.stages: dict[str, float] = {}
        self.phase = "initialize"

    @contextlib.contextmanager
    def stage(self, name: str, *, phase: bool = True) -> Iterator[None]:
        if phase:
            self.phase = name
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start

    def summary(
        self,
        *,
        ticks: int | None,
        timestep_ns: int,
        loop_s: float | None,
        paced: bool,
        frames_published: int,
        preparation_s: float | None,
    ) -> dict[str, Any]:
        simulated = (ticks or 0) * timestep_ns / 1e9
        return {
            "clock": "time.perf_counter",
            "wall_s": time.perf_counter() - self.started,
            "preparation_s": preparation_s,
            "loop_s": loop_s,
            "stages_s": dict(sorted(self.stages.items())),
            "ticks": ticks,
            "simulated_s": simulated,
            "real_time_factor": (simulated / loop_s) if loop_s else None,
            "paced_to_wall_clock": paced,
            "frames_published": frames_published,
            "platform": platform.platform(),
            "python": platform.python_version(),
        }


@dataclass(frozen=True)
class Transition:
    """One validated interval and the commands that produced it.

    `commands` holds the command every actor applied during the interval, including
    commands held from an earlier tick; `command_ticks` names the tick that issued each
    one. `controlled` lists the actors whose controllers produced new commands this tick.
    """

    step: Step
    commands: Mapping[str, Mapping[str, Command]]
    command_ticks: Mapping[str, int]
    controlled: tuple[str, ...]

    @property
    def state(self) -> SceneState:
        return self.step.state

    @property
    def termination(self) -> Termination | None:
        return self.step.termination


def close_after(resource: Any, error: BaseException, label: str) -> None:
    """Best-effort release of a possibly invalid resource, keeping the original failure."""
    close = getattr(resource, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as close_error:
        error.add_note(f"Closing the {label} also failed: {close_error}")


@dataclass(frozen=True)
class SimulationMetadata:
    """A simulation's validated metadata and the capabilities it declares.

    `document` is a detached copy of the metadata as JSON data; `capabilities` maps every
    capability in `api.CAPABILITIES` to its declared level.
    """

    document: dict[str, Any]
    capabilities: dict[str, str]


def simulation_metadata(simulation: Simulation) -> SimulationMetadata:
    """Validate a simulation's metadata once: a JSON object with valid capabilities."""
    metadata = getattr(simulation, "metadata", None)
    if not isinstance(metadata, Mapping) or not all(
        isinstance(metadata.get(key), str) for key in ("engine", "version")
    ):
        raise InteractionBenchError(
            "Simulation metadata must be an object with string engine and version"
        )
    document = dict(metadata)
    try:
        document = json.loads(json_text(document))
    except (TypeError, ValueError) as error:
        raise InteractionBenchError(f"Simulation metadata must be JSON data: {error}") from error
    return SimulationMetadata(document, validate_capabilities(document))


class Environment:
    """Own one simulation, the setup's controllers, the reference, and the control cadence.

    The environment owns the simulation it is given and every controller it creates.
    `close()` releases controllers that expose `close()` in reverse creation order and
    then the simulation, each exactly once; it reports the first failure and attaches the
    others as notes. If construction fails, the controllers created so far are released
    and the simulation is left to the caller, which still owns it.
    """

    def __init__(
        self,
        setup: Setup,
        simulation: Simulation,
        reference: Reference | None,
        *,
        clock: StageClock | None = None,
    ) -> None:
        self.setup = setup
        self.simulation = simulation
        self.reference = reference
        self.clock = clock if clock is not None else StageClock()
        validated = simulation_metadata(simulation)
        self.metadata: dict[str, Any] = validated.document
        self.capabilities: dict[str, str] = validated.capabilities
        self.models: Mapping[str, Model] = simulation.models
        self._groups: list[ControllerGroup] = []
        try:
            self._create_controllers()
        except BaseException as error:
            for _, controller in reversed(self._groups):
                close_after(controller, error, "controller")
            raise
        self._commands: dict[str, Mapping[str, Command]] = {}
        self._command_ticks: dict[str, int] = {}
        self._state: SceneState | None = None
        self._termination: Termination | None = None
        self._closed = False

    # ------------------------------------------------------------------
    # Controller ownership
    # ------------------------------------------------------------------

    def _create_controllers(self) -> None:
        setup, models, reference = self.setup, self.models, self.reference
        names = tuple(models)
        members = [(name,) for name in names] if setup.grouping == "per_actor" else [names]
        factory = controller_factory(setup.controller)
        sample: Callable[[float], Mapping[str, Target]] | None = (
            (lambda ns, _r=reference, _m=models: _r.at(round(ns), _m))
            if reference is not None
            else None
        )
        for group in members:
            context = ControllerContext(
                models,
                group,
                setup.timestep_ns,
                setup.seed,
                setup.file.parent,
                setup.source,
                reference is not None,
                sample_reference=sample,
            )
            controller = factory(context, dict(setup.controller.settings))
            self._groups.append((group, controller))
            integer(controller.period_ticks, "controller period")

    @property
    def groups(self) -> tuple[ControllerGroup, ...]:
        """Each controller with the actors it owns, in creation order."""
        return tuple(self._groups)

    @property
    def controller_periods(self) -> dict[str, int]:
        return {
            actor: controller.period_ticks for group, controller in self._groups for actor in group
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def phase(self) -> str:
        """The lifecycle phase most recently entered, used to attribute failures."""
        return self.clock.phase

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise InteractionBenchError("The environment is closed")

    def reset(self, *, on_reset: Callable[[SceneState], None] | None = None) -> SceneState:
        """Reset the simulation to the reference start and every controller's history.

        The validated reset state is passed to `on_reset` before any controller sees it,
        so a caller can persist tick zero even if a controller then fails to reset.
        """
        self._require_open()
        models, reference = self.models, self.reference
        self._state = None
        self._termination = None
        self._commands.clear()
        self._command_ticks.clear()
        initial = reference.at(0, models) if reference is not None else {}
        with self.clock.stage("reset"):
            state = validate_reset(self.simulation.reset(initial), models, self.setup.timestep_ns)
        self._state = state
        if on_reset is not None:
            on_reset(state)
        with self.clock.stage("controller"):
            for _, controller in self._groups:
                controller.reset(state)
        return state

    def get_state(self) -> SceneState:
        """The latest validated state. Reading it never steps or changes anything."""
        self._require_open()
        if self._state is None:
            raise InteractionBenchError("Reset the environment before reading its state")
        return self._state

    def step(self) -> Transition:
        """Run due controllers, advance the shared simulation once, and validate the result."""
        state = self.get_state()
        if self._termination is not None:
            raise InteractionBenchError("The simulation already ended this episode")
        models, tick = self.models, state.tick
        due = [item for item in self._groups if tick % item[1].period_ticks == 0]
        controlled: list[str] = []
        if due:
            with self.clock.stage("controller"):
                reference = self.reference
                targets = reference.at(state.time_ns, models) if reference is not None else {}
                observation = Observation(state, targets)
                for group, controller in due:
                    issued = validate_commands(controller.step(observation), models, group)
                    self._commands.update(issued)
                    self._command_ticks.update(dict.fromkeys(group, tick))
                    controlled.extend(group)
        if set(self._commands) != set(models):
            raise InteractionBenchError("Every actor needs a command before the first advance")
        commands = MappingProxyType(dict(self._commands))
        command_ticks = MappingProxyType(dict(self._command_ticks))
        with self.clock.stage("advance"):
            step = self.simulation.advance(commands)
        with self.clock.stage("validate"):
            validate_step(step, models, tick + 1, self.setup.timestep_ns, self.capabilities)
        self._state = step.state
        self._termination = step.termination
        return Transition(step, commands, command_ticks, tuple(controlled))

    def close(self) -> None:
        """Release controllers, then the simulation. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._state = None
        failure: BaseException | None = None
        resources: list[tuple[str, Any]] = [
            ("controller", controller) for _, controller in reversed(self._groups)
        ]
        resources.append(("simulation", self.simulation))
        for label, resource in resources:
            close = getattr(resource, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception as error:
                if failure is None:
                    failure = error
                else:
                    failure.add_note(f"Closing the {label} also failed: {error}")
        if failure is not None:
            raise failure

    def __enter__(self) -> "Environment":
        return self

    def __exit__(self, kind: object, error: object, trace: object) -> None:
        if isinstance(error, BaseException):
            if not self._closed:
                self._closed = True
                self._state = None
                for _, controller in reversed(self._groups):
                    close_after(controller, error, "controller")
                close_after(self.simulation, error, "simulation")
        else:
            self.close()
