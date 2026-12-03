"""Types for controller, retargeter, and simulation implementations."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol


class InteractionBenchError(Exception):
    """A setup, a runtime result, or a saved artifact violates its declared requirements."""


type Vector = tuple[float, ...]
type Point = tuple[float, float, float]
type Pose = tuple[float, float, float, float, float, float, float]
type Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Joint:
    """An actuated scalar joint. `effort_limit` bounds the torque the simulation applies."""

    name: str
    qpos_index: int
    qvel_index: int
    effort_limit: tuple[float, float] | None


@dataclass(frozen=True)
class Model:
    path: Path
    fingerprint: str
    nq: int
    nv: int
    joints: tuple[Joint, ...]
    bodies: tuple[str, ...]
    default_configuration: Vector
    quaternion_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class ActorState:
    qpos: Vector
    qvel: Vector
    poses: Mapping[str, Pose]
    # Simulation-provided readings derived from the current state, keyed by sensor name.
    sensors: Mapping[str, Vector] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Contact:
    """A rigid contact solved by the simulation. See its declared `contact_observation`."""

    body_a: str
    body_b: str
    point: Point
    normal: Point
    force_on_b: Point


@dataclass(frozen=True)
class ExternalEffect:
    """A prescribed force or an engine constraint that is not a collision contact.

    `kind` is `prescribed_wrench` for forces a simulation applies from its settings and
    `fixed_constraint` for engine constraints such as timed grasps. `force` and `torque`
    are world-frame values applied to `body` at `point` (the body origin when None).
    They are None when the engine does not expose the applied value. `detail` carries
    effect-specific receipts such as the target pose, the capture tick, or hold period.
    """

    effect_id: str
    kind: str
    actor: str | None
    body: str | None
    active: bool
    force: Point | None = None
    torque: Point | None = None
    point: Point | None = None
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class SceneState:
    tick: int
    time_ns: int
    actors: Mapping[str, ActorState]
    contacts: tuple[Contact, ...]


@dataclass(frozen=True)
class Target:
    qpos: Vector
    qvel: Vector


@dataclass(frozen=True)
class Effort:
    torque: float


@dataclass(frozen=True)
class Impedance:
    position: float
    velocity: float
    kp: float
    kd: float
    feedforward: float = 0.0


@dataclass(frozen=True)
class JointOrientation:
    """Unit WXYZ orientation target for a spherical joint. The simulation owns its tuning."""

    orientation: Quaternion

    def __post_init__(self) -> None:
        value = self.orientation
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 4
            or any(not isinstance(item, Real) or isinstance(item, bool) for item in value)
        ):
            raise InteractionBenchError("A joint orientation needs four WXYZ numbers")
        quaternion = tuple(float(item) for item in value)
        if not all(map(math.isfinite, quaternion)) or abs(math.hypot(*quaternion) - 1) > 1e-6:
            raise InteractionBenchError("A joint orientation must be a finite unit quaternion")
        object.__setattr__(self, "orientation", quaternion)


type Command = Effort | Impedance | JointOrientation
type Commands = Mapping[str, Mapping[str, Command]]


@dataclass(frozen=True)
class AppliedEffort:
    """Effort receipt for one joint and one interval.

    `requested` is the effort implied by the controller's command before any limit.
    `accepted` is the effort after the simulation applied its position and force limits.
    `measured` is the actuator force the engine reports for the completed interval.
    """

    requested: float
    accepted: float
    measured: float


@dataclass(frozen=True)
class Termination:
    """A simulation's request to end the episode after the step that carries it."""

    success: bool
    reason: str

    def __post_init__(self) -> None:
        if type(self.success) is not bool or not isinstance(self.reason, str):
            raise InteractionBenchError("A termination needs a boolean success and a string reason")


@dataclass(frozen=True)
class Step:
    """One completed simulation interval.

    `state.contacts` are the contacts the solver resolved while producing this interval.
    `effects` lists prescribed forces and engine constraints active during the interval.
    """

    state: SceneState
    efforts: Mapping[str, Mapping[str, AppliedEffort]]
    termination: Termination | None = None
    effects: tuple[ExternalEffect, ...] = ()


@dataclass(frozen=True)
class ControllerContext:
    models: Mapping[str, Model]
    actor_ids: tuple[str, ...]
    timestep_ns: int
    seed: int
    directory: Path
    source: Path | None
    has_reference: bool
    sample_reference: Callable[[float], Mapping[str, "Target"]] | None = None


@dataclass(frozen=True)
class Observation:
    state: SceneState
    targets: Mapping[str, Target]


class Controller(Protocol):
    """Own a fixed actor group for one trial and return named motor commands.

    An `Environment` creates, resets, and schedules controllers. A controller may also
    expose a `provenance` attribute: a JSON object identifying the inputs it consumed,
    such as checkpoint hashes and runtime providers, which is stored in the outcome
    manifest. An optional `close()` method is called once when the environment closes.
    """

    period_ticks: int

    def reset(self, state: SceneState) -> None: ...
    def step(self, observation: Observation) -> Commands: ...


@dataclass(frozen=True)
class RetargetRequest:
    source: Path
    models: Mapping[str, Model]


# Declared simulation capabilities and their accepted values.
CAPABILITIES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        # per_tick: a receipt for every actuated joint of every actor in every step.
        # none: the engine exposes no actuator effort; `Step.efforts` stays empty.
        "effort_receipts": ("per_tick", "none"),
        # solver_step: every solver step is one tick, so each row holds every contact.
        # interval_endpoint: contacts are read once, after the last substep of the tick.
        "contact_observation": ("solver_step", "interval_endpoint"),
        # per_tick: `Step.effects` describes every prescribed force or constraint.
        # none: the simulation applies no external effects and reports none.
        "external_effects": ("per_tick", "none"),
    }
)


@dataclass(frozen=True)
class SimulationOutput:
    """Where a simulation may write its own run-time files, such as worker logs.

    Preparation passes it as the keyword `simulation_output` to a simulation factory that
    declares `accepts_simulation_output = True`; other factories are called exactly as
    before. `root` is the setup's folder and `runs` is the setup's resolved runs folder
    (`runs` in the setup, `<root>/runs` by default). Both are absolute. Record paths
    relative to `root` in metadata so they stay portable. This is not engine physics and
    never belongs in `simulation.settings`.
    """

    root: Path
    runs: Path

    def relative(self, path: Path) -> str:
        """`path` as a POSIX path relative to the setup folder."""
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError as error:
            raise InteractionBenchError(f"{path} is outside the setup folder") from error


class Simulation(Protocol):
    """Engine-facing dynamics: advance all actors together after validating a full batch.

    `metadata` is a JSON object with string `engine` and `version` entries plus a
    `capabilities` object declaring every key in `CAPABILITIES`. A simulation should also
    record the identity of every input it consumes, such as replay or scene file hashes.

    `get_state()` takes no arguments and returns the immutable `SceneState` cached by the
    latest successful `reset` or `advance`. Reading it never steps, never runs a new
    forward solve, never moves a kinematic actor, never replaces contact, effect, or effort
    evidence, and never changes time. Before the first reset and after `close()` it raises
    `InteractionBenchError`. `close()` releases engine resources; it is idempotent, and
    `reset`, `advance`, and `get_state` raise after it.

    A simulation factory that realizes static collision geometry declares the shape kinds
    it supports as `physical_scene_shapes` and accepts the keyword `physical_scene`, an
    `interactionbench.scenes.PhysicalScene`. Visual scenes never reach a simulation.

    A factory that writes its own files declares `accepts_simulation_output = True` and
    accepts the keyword `simulation_output`, a `SimulationOutput` naming the resolved runs
    folder of the setup being prepared.
    """

    models: Mapping[str, Model]

    @property
    def metadata(self) -> Mapping[str, Any]: ...
    def reset(self, targets: Mapping[str, Target]) -> SceneState: ...
    def advance(self, commands: Commands) -> Step: ...
    def get_state(self) -> SceneState: ...
    def close(self) -> None: ...
