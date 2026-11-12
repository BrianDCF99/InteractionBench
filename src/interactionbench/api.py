"""Types for controller, retargeter, and simulator implementations."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class ExperimentError(Exception):
    """An experiment or artifact violates its declared requirements."""


type Vector = tuple[float, ...]
type Point = tuple[float, float, float]
type Pose = tuple[float, float, float, float, float, float, float]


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


type Commands = Mapping[str, Mapping[str, Effort | Impedance]]


@dataclass(frozen=True)
class AppliedEffort:
    requested: float
    accepted: float
    measured: float


@dataclass(frozen=True)
class Step:
    state: SceneState
    efforts: Mapping[str, Mapping[str, AppliedEffort]]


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
    """Advance all controlled actors together after validating a full command batch."""

    models: Mapping[str, Model]

    def reset(self, targets: Mapping[str, Target]) -> SceneState: ...
    def advance(self, commands: Commands) -> Step: ...
