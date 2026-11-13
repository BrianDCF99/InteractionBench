"""Resolve built-ins and installed experiment plugins."""

import math
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, cast

from .api import (
    Commands,
    Controller,
    ControllerContext,
    Effort,
    ExperimentError,
    Impedance,
    Observation,
    Physics,
    RetargetRequest,
    SceneState,
)
from .config import Actor, Plugin
from .files import fields, integer
from .reference import Reference

type ControllerFactory = Callable[[ControllerContext, dict[str, Any]], Controller]
type Retargeter = Callable[[RetargetRequest, dict[str, Any], Path], Reference]
# (actors, timestep_ns, seed, settings, experiment directory) -> backend
type PhysicsFactory = Callable[[Mapping[str, Actor], int, int, dict[str, Any], Path], Physics]


def _positive_gain(value: Any, label: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ExperimentError(f"{label} must be a finite nonnegative number")
    return float(value)


class _PD:
    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(settings, "PD settings", required=(), optional=("kp", "kd", "period_ticks"))
        if not context.has_reference:
            raise ExperimentError("PD requires a prepared reference")
        self.period_ticks = integer(settings.get("period_ticks", 1), "period_ticks")
        self._kp = _positive_gain(settings.get("kp", 30), "kp")
        self._kd = _positive_gain(settings.get("kd", 2), "kd")
        self._joints = {actor: context.models[actor].joints for actor in context.actor_ids}

    def reset(self, state: SceneState) -> None:
        """PD has no episode history."""

    def step(self, observation: Observation) -> Commands:
        return {
            actor: {
                joint.name: Impedance(
                    observation.targets[actor].qpos[joint.qpos_index],
                    observation.targets[actor].qvel[joint.qvel_index],
                    self._kp,
                    self._kd,
                )
                for joint in joints
            }
            for actor, joints in self._joints.items()
        }


class _Zero:
    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(settings, "zero settings", required=(), optional=("period_ticks",))
        self.period_ticks = integer(settings.get("period_ticks", 1), "period_ticks")
        self._commands = {
            actor: {joint.name: Effort(0.0) for joint in context.models[actor].joints}
            for actor in context.actor_ids
        }

    def reset(self, state: SceneState) -> None:
        """Zero effort has no episode history."""

    def step(self, observation: Observation) -> Commands:
        return self._commands


def _entry_point(group: str, name: str) -> Any:
    matches = tuple(entry_points(group=f"interactionbench.{group}", name=name))
    if len(matches) != 1:
        detail = "not installed" if not matches else "registered more than once"
        raise ExperimentError(f"{group} plugin {name!r} is {detail}")
    try:
        factory = matches[0].load()
    except (ImportError, AttributeError) as error:
        raise ExperimentError(f"Cannot load {group} plugin {name}: {error}") from error
    if not callable(factory):
        raise ExperimentError(f"{group} entry point {name!r} must be callable")
    return factory


def controller_factory(plugin: Plugin) -> ControllerFactory:
    match plugin.name:
        case "pd":
            return _PD
        case "zero":
            return _Zero
        case name:
            return cast(ControllerFactory, _entry_point("controllers", name))


def retargeter(plugin: Plugin) -> Retargeter:
    return cast(Retargeter, _entry_point("retargeters", plugin.name))


def _mujoco(
    actors: Mapping[str, Actor], timestep_ns: int, seed: int, settings: dict[str, Any], root: Path
) -> Physics:
    from .mujoco_backend import MujocoPhysics

    fields(settings, "mujoco settings", required=())
    return MujocoPhysics(actors, timestep_ns)


def physics_factory(plugin: Plugin) -> PhysicsFactory:
    match plugin.name:
        case "mujoco":
            return _mujoco
        case name:
            return cast(PhysicsFactory, _entry_point("physics", name))
