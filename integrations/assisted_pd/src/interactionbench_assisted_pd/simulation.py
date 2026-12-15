"""`assisted-mujoco`: the built-in MuJoCo simulation plus explicit, reported root assistance.

This is assisted tracking, not autonomous balance. Before every solver step the
simulation pulls each actor's floating root toward a saved reference with a world-frame
PD wrench and, when enabled, offsets part of each body's weight. Both are written to
`mjData.xfrc_applied` and reported as `prescribed_wrench` effects of the interval. The
controller's joint commands, the contact solve, and the effort receipts are those of the
built-in simulation, which this class extends through its protected `_before_step` hook.

Placement follows the built-in reset exactly: an actor's `translation` is added to the
reference root position, so the target of a translated actor is translated too.
Positions are never prescribed: the simulation never writes `qpos` or `qvel` after reset,
adds no kinematic constraint, and leaves global gravity and MuJoCo's own body gravity
compensation unchanged.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from interactionbench.api import (
    ExternalEffect,
    InteractionBenchError,
    Point,
    SceneState,
    Target,
)
from interactionbench.execution import reference_identity
from interactionbench.files import file_hash
from interactionbench.mujoco_simulation import MujocoSimulation
from interactionbench.reference import REFERENCE_SCHEMA, read_reference
from interactionbench.scenes import SHAPE_KINDS, PhysicalScene
from interactionbench.setup import Actor

from .rotations import limit_norm, rotation_error, to_world
from .settings import AssistanceSettings, parse_settings, reference_path

NAME = "assisted-mujoco"
# How a viewer caption or report should name the controller of an assisted trial: the
# setup's controller is the built-in `pd`, and the simulation adds the root assistance.
DISPLAY_LABEL = "Assisted PD"
ROOT_EFFECT = "root_assistance"
GRAVITY_EFFECT = "gravity_compensation"
# Reset targets must equal the assistance reference at time zero within this distance.
RESET_TOLERANCE = 1e-9
STATEMENT = (
    "Assisted tracking, not autonomous balance. Before every solver step the simulation "
    "applies prescribed world-frame wrenches that pull each actor's floating root toward "
    "the saved reference and, when enabled, offset part of each body's weight. The "
    "controller's joint torques are applied unchanged. A trial in this simulation does "
    "not show that the controller can balance or track the motion by itself."
)
ROOT_LAW = (
    "force = kp_t * (p_ref + translation - p) + kd_t * (v_ref - v); "
    "torque = kp_r * log(q_ref * conj(q)) + kd_r * (R(q_ref) w_ref - R(q) w); "
    "p, v: root body origin position and world velocity; q: body-to-world WXYZ "
    "orientation; w: free joint angular velocity in body axes; log: world rotation "
    "vector of the shortest rotation; each vector is scaled down to its norm limit"
)


@dataclass(frozen=True)
class _Root:
    """One actor's floating root in the combined model and in its reference layout."""

    actor: str
    body: str
    body_id: int
    qvel: int
    reference_qpos: int
    reference_qvel: int
    translation: tuple[float, float, float]


@dataclass(frozen=True)
class _Weight:
    """The constant compensation force of one massive body."""

    actor: str
    body: str
    body_id: int
    mass: float
    force: Point


def _point(values: Any) -> Point:
    return (float(values[0]), float(values[1]), float(values[2]))


def _list(values: Any) -> list[float]:
    return [float(value) for value in values]


class AssistedMujocoSimulation(MujocoSimulation):
    """Built-in MuJoCo physics with per-interval root assistance and weight offsets.

    `reference` is the saved reference file; it is parsed with the actor models and its
    SHA-256 is recorded. Each actor needs exactly one floating root: a free joint on a
    direct child of the world whose tree holds every body of the actor. Root bodies are
    found per actor, so actors may name them differently.
    """

    def __init__(
        self,
        actors: Mapping[str, Actor],
        timestep_ns: int,
        settings: AssistanceSettings,
        reference: Path,
        *,
        physical_scene: PhysicalScene | None = None,
    ):
        if not callable(getattr(MujocoSimulation, "_before_step", None)):
            raise InteractionBenchError(
                "assisted-mujoco requires the matching InteractionBench MuJoCo force-hook API; "
                "install the core from this checkout"
            )
        super().__init__(actors, timestep_ns, physical_scene=physical_scene)
        self._assistance = settings
        sha256 = file_hash(reference)
        self._reference = read_reference(reference, self.models)
        if file_hash(reference) != sha256:
            raise InteractionBenchError(f"{settings.reference} changed while it was read")
        self._reference_sha256 = sha256
        self._reference_identity = reference_identity(self._reference, self.models)
        self._start = self._reference.at(0, self.models)
        self._roots = MappingProxyType({actor: self._root(actor) for actor in self.models})
        self._gravity = np.array(self._model.opt.gravity, dtype=np.float64)
        self._weights = self._massive_bodies()

    # ------------------------------------------------------------------
    # Validation of the actor layout
    # ------------------------------------------------------------------

    def _root(self, actor: str) -> _Root:
        model, binding = self._model, self._bindings[actor]
        label = f"assisted-mujoco actor {actor}"
        if binding.free_root is None:
            raise InteractionBenchError(f"{label} needs one floating root (a free joint)")
        free = self._engine.mjtJoint.mjJNT_FREE
        joints = [
            index
            for index in range(model.njnt)
            if model.jnt_type[index] == free and int(model.jnt_qposadr[index]) == binding.free_root
        ]
        if len(joints) != 1:
            raise InteractionBenchError(f"{label}: cannot identify its floating root joint")
        joint = joints[0]
        body_id = int(model.jnt_bodyid[joint])
        qualified = str(model.body(body_id).name)
        prefix = f"{actor}/"
        body = qualified.removeprefix(prefix)
        if not qualified.startswith(prefix) or body not in self.models[actor].bodies:
            raise InteractionBenchError(f"{label}: its floating root is not one of its bodies")
        if int(model.body_parentid[body_id]) != 0:
            raise InteractionBenchError(
                f"{label}: floating root body {body} must be a direct child of the world"
            )
        if int(model.body_jntnum[body_id]) != 1:
            raise InteractionBenchError(
                f"{label}: floating root body {body} must carry its free joint only"
            )
        outside = sorted(
            name
            for name, index in zip(self.models[actor].bodies, binding.bodies, strict=True)
            if int(model.body_rootid[index]) != body_id
        )
        if outside:
            raise InteractionBenchError(
                f"{label}: every body must hang below floating root {body}; {outside} do not"
            )
        dof = int(model.jnt_dofadr[joint])
        local_qpos = binding.qpos.index(binding.free_root)
        local_qvel = binding.qvel.index(dof)
        if local_qpos + 3 not in self.models[actor].quaternion_indices:
            raise InteractionBenchError(f"{label}: its root orientation is not a quaternion")
        return _Root(actor, body, body_id, dof, local_qpos, local_qvel, binding.translation)

    def _massive_bodies(self) -> tuple[_Weight, ...]:
        """Every body with mass that moves with its actor, in actor and body order."""
        model, fraction = self._model, self._assistance.gravity_compensation_fraction
        weights = []
        for actor, binding in self._bindings.items():
            for name, index in zip(self.models[actor].bodies, binding.bodies, strict=True):
                mass = float(model.body_mass[index])
                if mass > 0.0 and int(model.body_weldid[index]) != 0:
                    force = _point(-fraction * mass * self._gravity)
                    weights.append(_Weight(actor, name, index, mass, force))
        return tuple(weights)

    # ------------------------------------------------------------------
    # Simulation protocol
    # ------------------------------------------------------------------

    @property
    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata
        settings, identity = self._assistance, self._reference_identity
        # Contact and effort declarations stay the built-in ones; effects are reported.
        metadata["capabilities"] = {**metadata["capabilities"], "external_effects": "per_tick"}
        metadata["body_gravity_compensation"] = settings.gravity_compensation
        bodies: dict[str, list[str]] = {actor: [] for actor in self.models}
        masses: dict[str, float] = dict.fromkeys(self.models, 0.0)
        for weight in self._weights:
            bodies[weight.actor].append(weight.body)
            masses[weight.actor] += weight.mass
        metadata["assistance"] = {
            "simulation": NAME,
            "display_label": DISPLAY_LABEL,
            "kind": "assisted_tracking",
            "autonomous_balance": False,
            "statement": STATEMENT,
            "application": (
                "mjData.xfrc_applied, cleared at reset and rewritten before every mj_step; "
                "qpos, qvel, global gravity, and MuJoCo body_gravcomp are never changed"
            ),
            "settings": settings.document(),
            "reference": {
                "path": settings.reference,
                "schema": REFERENCE_SCHEMA,
                "sha256": self._reference_sha256,
                "document_sha256": identity["reference_sha256"],
                "motion_sha256": identity["reference_motion_sha256"],
                "frames": len(self._reference.times_ns),
                "duration_ns": self._reference.times_ns[-1],
                "sampling": (
                    "Reference.at at the interval's starting tick; after the last frame the "
                    "last configuration is held with zero velocity"
                ),
                "model_sha256": {actor: model.fingerprint for actor, model in self.models.items()},
            },
            "root": {
                "enabled": settings.root_assistance,
                "effect_ids": {actor: f"{actor}/{ROOT_EFFECT}" for actor in self._roots},
                "gains": settings.gains(),
                "limits": {
                    "force_norm_n": settings.root_force_limit_n,
                    "torque_norm_nm": settings.root_torque_limit_nm,
                },
                "frame": "world",
                "application_point": "root body centre of mass",
                "law": ROOT_LAW,
                "actors": {
                    actor: {"body": root.body, "translation": list(root.translation)}
                    for actor, root in self._roots.items()
                },
            },
            "gravity_compensation": {
                "enabled": settings.gravity_compensation,
                "fraction": settings.gravity_compensation_fraction,
                "effect_ids": f"<actor>/{GRAVITY_EFFECT}/<body>",
                "method": (
                    "world force -fraction * body mass * gravity at the centre of mass of "
                    "every body with mass that moves with its actor"
                ),
                "gravity_m_s2": _list(self._gravity),
                "bodies": bodies,
                "compensated_mass_kg": masses,
            },
        }
        return metadata

    def reset(self, targets: Mapping[str, Target]) -> SceneState:
        """Reset to the assistance reference start and clear every applied wrench.

        The targets must be the assistance reference at time zero, which the Environment
        passes when the setup's `reference` is the same saved file. A different start
        would make the assistance pull toward motion the trial does not record.
        """
        if not self._closed:
            self._require_reference_start(targets)
            self._data.xfrc_applied[:] = 0.0
        return super().reset(targets)

    def _require_reference_start(self, targets: Mapping[str, Target]) -> None:
        if set(targets) != set(self.models):
            raise InteractionBenchError(
                "assisted-mujoco resets every actor to its assistance reference start; "
                "give the setup the same saved reference as simulation.settings.reference"
            )
        for actor, target in targets.items():
            start = self._start[actor]
            for label, given, expected in (
                ("qpos", target.qpos, start.qpos),
                ("qvel", target.qvel, start.qvel),
            ):
                if len(given) != len(expected) or not np.allclose(
                    given, expected, rtol=0.0, atol=RESET_TOLERANCE
                ):
                    raise InteractionBenchError(
                        f"The reset {label} of {actor} differs from the assistance reference "
                        "at time 0; give the setup the same saved reference as "
                        "simulation.settings.reference"
                    )

    # ------------------------------------------------------------------
    # Assistance applied before each solver step
    # ------------------------------------------------------------------

    def _before_step(self) -> tuple[ExternalEffect, ...]:
        """Rewrite `xfrc_applied` for the coming interval and report every wrench in it."""
        data = self._data
        data.xfrc_applied[:] = 0.0
        applied = np.zeros_like(data.xfrc_applied)
        effects: list[ExternalEffect] = []
        settings = self._assistance
        if settings.root_assistance:
            time_ns = self._tick * self.timestep_ns
            targets = self._reference.at(time_ns, self.models)
            for actor, root in self._roots.items():
                force, torque, effect = self._root_wrench(root, targets[actor], time_ns)
                applied[root.body_id, :3] += force
                applied[root.body_id, 3:] += torque
                effects.append(effect)
        if settings.gravity_compensation:
            for weight in self._weights:
                applied[weight.body_id, :3] += weight.force
                effects.append(self._weight_effect(weight))
        if not np.isfinite(applied).all():
            raise InteractionBenchError("assisted-mujoco computed a nonfinite wrench")
        data.xfrc_applied[:] = applied
        return tuple(effects)

    def _root_wrench(
        self, root: _Root, target: Target, time_ns: int
    ) -> tuple[Point, Point, ExternalEffect]:
        """The root force and torque to apply and the effect row reporting exactly them."""
        settings, data = self._assistance, self._data
        position = np.array(data.xpos[root.body_id], dtype=np.float64)
        orientation = np.array(data.xquat[root.body_id], dtype=np.float64)
        velocity = np.array(data.qvel[root.qvel : root.qvel + 6], dtype=np.float64)
        linear, angular = velocity[:3], to_world(orientation, velocity[3:])

        q, v = root.reference_qpos, root.reference_qvel
        # The same float64 addition the built-in reset applies to the root position.
        offset = np.array(root.translation, dtype=np.float64)
        target_position = np.array(target.qpos[q : q + 3], dtype=np.float64) + offset
        target_orientation = np.array(target.qpos[q + 3 : q + 7], dtype=np.float64)
        target_linear = np.array(target.qvel[v : v + 3], dtype=np.float64)
        target_angular = to_world(target_orientation, np.array(target.qvel[v + 3 : v + 6]))

        position_error = target_position - position
        orientation_error = rotation_error(orientation, target_orientation)
        stiffness = settings.root_translation_kp * position_error
        damping = settings.root_translation_kd * (target_linear - linear)
        requested_force = stiffness + damping
        twist = settings.root_rotation_kp * orientation_error
        spin = settings.root_rotation_kd * (target_angular - angular)
        requested_torque = twist + spin
        force, force_norm, force_capped = limit_norm(requested_force, settings.root_force_limit_n)
        torque, torque_norm, torque_capped = limit_norm(
            requested_torque, settings.root_torque_limit_nm
        )
        detail: dict[str, Any] = {
            "role": ROOT_EFFECT,
            "frame": "world",
            "application_point": "body_com",
            "error_point": "body_origin",
            "tick": self._tick,
            "reference_time_ns": time_ns,
            "target_position": _list(target_position),
            "target_orientation_wxyz": _list(target_orientation),
            "target_linear_velocity": _list(target_linear),
            "target_angular_velocity": _list(target_angular),
            "position": _list(position),
            "orientation_wxyz": _list(orientation),
            "linear_velocity": _list(linear),
            "angular_velocity": _list(angular),
            "position_error": _list(position_error),
            "rotation_error": _list(orientation_error),
            "requested_force": _list(requested_force),
            "requested_torque": _list(requested_torque),
            "requested_force_norm": force_norm,
            "requested_torque_norm": torque_norm,
            "force_limit_n": settings.root_force_limit_n,
            "torque_limit_nm": settings.root_torque_limit_nm,
            "force_capped": force_capped,
            "torque_capped": torque_capped,
            "gains": settings.gains(),
        }
        applied_force, applied_torque = _point(force), _point(torque)
        effect = ExternalEffect(
            f"{root.actor}/{ROOT_EFFECT}",
            "prescribed_wrench",
            root.actor,
            root.body,
            True,
            force=applied_force,
            torque=applied_torque,
            point=_point(data.xipos[root.body_id]),
            detail=MappingProxyType(detail),
        )
        return applied_force, applied_torque, effect

    def _weight_effect(self, weight: _Weight) -> ExternalEffect:
        detail: dict[str, Any] = {
            "role": GRAVITY_EFFECT,
            "frame": "world",
            "application_point": "body_com",
            "fraction": self._assistance.gravity_compensation_fraction,
            "mass_kg": weight.mass,
            "gravity_m_s2": _list(self._gravity),
        }
        return ExternalEffect(
            f"{weight.actor}/{GRAVITY_EFFECT}/{weight.body}",
            "prescribed_wrench",
            weight.actor,
            weight.body,
            True,
            force=weight.force,
            torque=(0.0, 0.0, 0.0),
            point=_point(self._data.xipos[weight.body_id]),
            detail=MappingProxyType(detail),
        )


class AssistedMujoco:
    """The `assisted-mujoco` simulation factory. It realizes every static shape kind.

    It follows the simulation factory protocol: `(actors, timestep_ns, seed, settings,
    root)` plus the keyword `physical_scene`. Settings are validated, and the reference
    path is confined to the setup folder `root`, before MuJoCo starts. `seed` is unused,
    as in the built-in simulation.
    """

    physical_scene_shapes = SHAPE_KINDS

    def __call__(
        self,
        actors: Mapping[str, Actor],
        timestep_ns: int,
        seed: int,
        settings: dict[str, Any],
        root: Path,
        *,
        physical_scene: PhysicalScene | None = None,
    ) -> AssistedMujocoSimulation:
        parsed = parse_settings(settings)
        reference = reference_path(Path(root), parsed.reference)
        return AssistedMujocoSimulation(
            actors, timestep_ns, parsed, reference, physical_scene=physical_scene
        )


assisted_mujoco = AssistedMujoco()
