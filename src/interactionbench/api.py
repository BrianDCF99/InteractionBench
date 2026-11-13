"""Types for controller, retargeter, and simulator implementations."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol


class ExperimentError(Exception):
    """An experiment or artifact violates its declared requirements."""


type Vector = tuple[float, ...]
type Point = tuple[float, float, float]
type Pose = tuple[float, float, float, float, float, float, float]
type Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Joint:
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
    # Backend-provided readings derived from the current state, keyed by sensor name.
    sensors: Mapping[str, Vector] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Contact:
    body_a: str
    body_b: str
    point: Point
    normal: Point
    force_on_b: Point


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
    """Unit WXYZ orientation target for a spherical joint. The backend owns its tuning."""

    orientation: Quaternion

    def __post_init__(self) -> None:
        value = self.orientation
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 4
            or any(not isinstance(item, Real) or isinstance(item, bool) for item in value)
        ):
            raise ExperimentError("A joint orientation needs four WXYZ numbers")
        quaternion = tuple(float(item) for item in value)
        if not all(map(math.isfinite, quaternion)) or abs(math.hypot(*quaternion) - 1) > 1e-6:
            raise ExperimentError("A joint orientation must be a finite unit quaternion")
        object.__setattr__(self, "orientation", quaternion)


type Command = Effort | Impedance | JointOrientation
type Commands = Mapping[str, Mapping[str, Command]]


@dataclass(frozen=True)
class AppliedEffort:
    requested: float
    accepted: float
    measured: float


@dataclass(frozen=True)
class Termination:
    """A backend's request to end the episode after the step that carries it."""

    success: bool
    reason: str

    def __post_init__(self) -> None:
        if type(self.success) is not bool or not isinstance(self.reason, str):
            raise ExperimentError("A termination needs a boolean success and a string reason")


@dataclass(frozen=True)
class Step:
    state: SceneState
    efforts: Mapping[str, Mapping[str, AppliedEffort]]
    termination: Termination | None = None


@dataclass(frozen=True)
class ControllerContext:
    models: Mapping[str, Model]
    actor_ids: tuple[str, ...]
    timestep_ns: int
    seed: int
    directory: Path
    source: Path | None
    has_reference: bool


@dataclass(frozen=True)
class Observation:
    state: SceneState
    targets: Mapping[str, Target]


class Controller(Protocol):
    """Own a fixed actor group for one run and return named motor commands."""

    period_ticks: int

    def reset(self, state: SceneState) -> None: ...
    def step(self, observation: Observation) -> Commands: ...


@dataclass(frozen=True)
class RetargetRequest:
    source: Path
    models: Mapping[str, Model]


class Physics(Protocol):
    """Advance all controlled actors together after validating a full command batch.

    `metadata` is a JSON object with at least string `engine` and `version` entries.
    `close` releases backend resources and is called once by the owner of the backend.
    """

    models: Mapping[str, Model]

    @property
    def metadata(self) -> Mapping[str, Any]: ...
    def reset(self, targets: Mapping[str, Target]) -> SceneState: ...
    def advance(self, commands: Commands) -> Step: ...
    def close(self) -> None: ...
