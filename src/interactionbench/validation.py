"""Validate simulation metadata, controller commands, and every interval.

Plugins are trusted code, but their output is scientific evidence. These checks reject
malformed or stale states so that `last_verified_tick` only advances over data that
matches the declared models and capabilities, and they reject malformed command batches
before a simulation advances.
"""

import math
from collections.abc import Collection, Mapping
from numbers import Real
from types import MappingProxyType
from typing import Any

import numpy as np

from .api import (
    CAPABILITIES,
    ActorState,
    AppliedEffort,
    Command,
    Contact,
    Effort,
    ExternalEffect,
    Impedance,
    JointOrientation,
    Model,
    SceneState,
    Step,
    Termination,
)
from .api import InteractionBenchError as Error
from .files import json_text

# Simulated quaternions are accepted when their norm is within this distance of one.
QUATERNION_TOLERANCE = 1e-4


def validate_capabilities(metadata: Mapping[str, Any]) -> dict[str, str]:
    declared = metadata.get("capabilities")
    if not isinstance(declared, Mapping) or set(declared) != set(CAPABILITIES):
        raise Error(f"Simulation metadata must declare capabilities {sorted(CAPABILITIES)}")
    for key, allowed in CAPABILITIES.items():
        if declared[key] not in allowed:
            raise Error(f"Simulation capability {key} must be one of {allowed}")
    return {key: str(declared[key]) for key in CAPABILITIES}


def _finite_number(value: Any, label: str) -> None:
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise Error(f"{label} must be a finite number")


def validate_commands(
    output: Any, models: Mapping[str, Model], group: Collection[str]
) -> dict[str, Mapping[str, Command]]:
    """Check one controller's output for its group and return a detached, read-only copy.

    The output must name exactly the group's actors, and each actor exactly its actuated
    joints, with an `Effort`, `Impedance`, or `JointOrientation` whose numbers are finite.
    Engine-specific limits (gains, accepted command types) stay with the simulation.
    """
    if not isinstance(output, Mapping) or set(output) != set(group):
        raise Error(f"Controller output must cover group {tuple(group)}")
    issued: dict[str, Mapping[str, Command]] = {}
    for actor in group:
        channels = output[actor]
        expected = {joint.name for joint in models[actor].joints}
        if not isinstance(channels, Mapping) or set(channels) != expected:
            raise Error(f"Controller command for {actor} must cover its actuated joints exactly")
        for joint, command in channels.items():
            label = f"Command for {actor}/{joint}"
            if isinstance(command, Effort):
                _finite_number(command.torque, label)
            elif isinstance(command, Impedance):
                for value in (
                    command.position,
                    command.velocity,
                    command.kp,
                    command.kd,
                    command.feedforward,
                ):
                    _finite_number(value, label)
            elif not isinstance(command, JointOrientation):
                raise Error(f"{label} must be an Effort, Impedance, or JointOrientation")
        issued[actor] = MappingProxyType(dict(channels))
    return issued


def _finite(values: Any, width: int, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise Error(f"{label} must be numeric") from error
    if array.shape != (width,) or not np.isfinite(array).all():
        raise Error(f"{label} must contain {width} finite numbers")
    return array


def _unit(values: np.ndarray, label: str) -> None:
    if abs(float(np.linalg.norm(values)) - 1.0) > QUATERNION_TOLERANCE:
        raise Error(f"{label} must be a unit quaternion")


def _actor(name: str, state: Any, model: Model) -> None:
    if not isinstance(state, ActorState):
        raise Error(f"State for {name} must be an ActorState")
    qpos = _finite(state.qpos, model.nq, f"{name} configuration")
    _finite(state.qvel, model.nv, f"{name} velocity")
    for index in model.quaternion_indices:
        _unit(qpos[index : index + 4], f"{name} configuration quaternion at {index}")
    if not isinstance(state.poses, Mapping) or set(state.poses) != set(model.bodies):
        raise Error(f"{name} poses must cover exactly its model bodies")
    for body, pose in state.poses.items():
        values = _finite(pose, 7, f"{name}/{body} pose")
        _unit(values[3:], f"{name}/{body} orientation")
    if not isinstance(state.sensors, Mapping):
        raise Error(f"{name} sensors must be a mapping")
    for sensor, readings in state.sensors.items():
        if not isinstance(sensor, str) or not sensor:
            raise Error(f"{name} sensor names must be strings")
        try:
            array = np.asarray(readings, dtype=float)
        except (TypeError, ValueError) as error:
            raise Error(f"{name} sensor {sensor} must be numeric") from error
        if array.ndim != 1 or not np.isfinite(array).all():
            raise Error(f"{name} sensor {sensor} must be a finite vector")


def _point(values: Any, label: str) -> None:
    _finite(values, 3, label)


def validate_contacts(contacts: Any) -> None:
    if not isinstance(contacts, tuple):
        raise Error("Contacts must be a tuple")
    for contact in contacts:
        if not isinstance(contact, Contact):
            raise Error("Each contact must be a Contact")
        if not all(isinstance(body, str) and body for body in (contact.body_a, contact.body_b)):
            raise Error("Contact bodies must be names")
        _point(contact.point, "contact point")
        _point(contact.normal, "contact normal")
        _point(contact.force_on_b, "contact force")


def validate_effects(effects: Any, models: Mapping[str, Model]) -> None:
    if not isinstance(effects, tuple):
        raise Error("Effects must be a tuple")
    seen: set[str] = set()
    for effect in effects:
        if not isinstance(effect, ExternalEffect):
            raise Error("Each effect must be an ExternalEffect")
        if not isinstance(effect.effect_id, str) or not effect.effect_id:
            raise Error("Effect IDs must be nonempty strings")
        if effect.effect_id in seen:
            raise Error(f"Effect {effect.effect_id} is reported twice in one interval")
        seen.add(effect.effect_id)
        if effect.kind not in ("prescribed_wrench", "fixed_constraint"):
            raise Error(f"Effect {effect.effect_id} has unsupported kind {effect.kind!r}")
        if type(effect.active) is not bool:
            raise Error(f"Effect {effect.effect_id} needs a boolean active flag")
        if effect.actor is not None:
            if effect.actor not in models:
                raise Error(f"Effect {effect.effect_id} names unknown actor {effect.actor!r}")
            if effect.body is not None and effect.body not in models[effect.actor].bodies:
                raise Error(f"Effect {effect.effect_id} names unknown body {effect.body!r}")
        for label, values in (
            ("force", effect.force),
            ("torque", effect.torque),
            ("point", effect.point),
        ):
            if values is not None:
                _point(values, f"effect {effect.effect_id} {label}")
        if not isinstance(effect.detail, Mapping):
            raise Error(f"Effect {effect.effect_id} detail must be a mapping")
        try:
            json_text(dict(effect.detail))
        except (TypeError, ValueError) as error:
            raise Error(f"Effect {effect.effect_id} detail must be JSON data: {error}") from error


def validate_efforts(efforts: Any, models: Mapping[str, Model], capability: str) -> None:
    if not isinstance(efforts, Mapping):
        raise Error("Efforts must be a mapping")
    for actor, joints in efforts.items():
        if actor not in models or not isinstance(joints, Mapping):
            raise Error(f"Effort receipts name unknown actor {actor!r}")
        names = {joint.name for joint in models[actor].joints}
        if not set(joints) <= names:
            raise Error(f"Effort receipts for {actor} name joints outside its model")
        for name, receipt in joints.items():
            if not isinstance(receipt, AppliedEffort) or not all(
                isinstance(value, float) and math.isfinite(value)
                for value in (receipt.requested, receipt.accepted, receipt.measured)
            ):
                raise Error(f"Effort receipt for {actor}/{name} must hold three finite floats")
    if capability == "none":
        if any(joints for joints in efforts.values()):
            raise Error("A simulation without effort receipts must not report efforts")
        return
    for actor, model in models.items():
        expected = {joint.name for joint in model.joints}
        if expected and set(efforts.get(actor, {})) != expected:
            raise Error(f"Effort receipts must cover every actuated joint of {actor}")


def validate_state(
    state: Any, models: Mapping[str, Model], tick: int, timestep_ns: int
) -> SceneState:
    if not isinstance(state, SceneState):
        raise Error("Simulation returned something other than a SceneState")
    if type(state.tick) is not int or type(state.time_ns) is not int:
        raise Error("Simulation state tick and time must be integers")
    if state.tick != tick or state.time_ns != tick * timestep_ns:
        raise Error("Simulation step returned an invalid tick or timestamp")
    if not isinstance(state.actors, Mapping) or set(state.actors) != set(models):
        raise Error("Simulation state must describe exactly the configured actors")
    for name, model in models.items():
        _actor(name, state.actors[name], model)
    validate_contacts(state.contacts)
    return state


def validate_reset(state: Any, models: Mapping[str, Model], timestep_ns: int) -> SceneState:
    return validate_state(state, models, 0, timestep_ns)


def validate_step(
    step: Any,
    models: Mapping[str, Model],
    tick: int,
    timestep_ns: int,
    capabilities: Mapping[str, str],
) -> Step:
    if not isinstance(step, Step):
        raise Error("Simulation returned something other than a Step")
    validate_state(step.state, models, tick, timestep_ns)
    if step.termination is not None and not isinstance(step.termination, Termination):
        raise Error("Simulation step returned an invalid termination")
    validate_efforts(step.efforts, models, capabilities["effort_receipts"])
    validate_effects(step.effects, models)
    if capabilities["external_effects"] == "none" and step.effects:
        raise Error("A simulation without external effects must not report effects")
    return step
