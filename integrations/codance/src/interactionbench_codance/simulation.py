"""CoDance simulation: native-servo robot + kinematic partner + wrist springs.

Implements the interactionbench Simulation protocol for one episode of the released
CoDance waltz. The actors must be named `robot` and `partner`. The robot is a dynamic
actor with affine-bias position servos. The partner is a kinematic actor whose body
poses follow a recorded replay, updated every `PARTNER_UPDATE_PERIOD_TICKS` simulation
ticks (50 Hz at the required 5 ms timestep). Operational-space wrist springs are
applied during their active windows and reported as external effects.

Settings (all paths are relative to the setup directory)
--------------------------------------------------------
partner_replay : str, required
    NPZ with `times_s`, `configurations` (frames x partner nq) and `velocities`.
mujoco_options : object, optional
    `integrator`, `gravity`, `solver_iterations`, `ls_iterations`, `cone`, `jacobian`,
    `impratio`. Unknown keys are rejected.
robot_initial_q, robot_initial_v : lists, optional
    Fixed initial robot state in the robot model's own frame. They override the
    prepared reference at reset.
spring_effects : list, optional
    Spring objects validated by `springs.parse_spring`.

Static scene
------------
The floor and any static collision proxies come from the shared
`interactionbench.mujoco_scene.StaticWorld`, the same world assembly the built-in MuJoCo
simulation uses. Without a physical scene it is the historical floor. A setup's
`scene.physical` reaches this class as the keyword `physical_scene`; nothing about the
scene is read from the CoDance settings. The kinematic partner follows its replay and is
never pushed by static objects.

Placement
---------
An actor's `translation` is added once to its floating-root position: at reset for the
robot (whether the state comes from `robot_initial_q` or the reference) and at every
partner update. Reported configurations and poses are therefore world coordinates,
while references, replays, and `robot_initial_q` stay in each model's own frame.

Receipts
--------
Contacts are read from the solve that produced the interval, before the partner moves
or kinematics are recomputed. Effort receipts report the controller's requested effort
from its unclipped target, the accepted effort after `ctrlrange` clips the target and
force limits clip the result, and the actuator force the engine measured.

State access
------------
`get_state()` returns the state cached by the latest `reset` or `advance`. It never
steps, runs a forward pass, moves the partner, or touches the engine clock.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from interactionbench.api import (
    ActorState,
    AppliedEffort,
    Commands,
    Contact,
    ExternalEffect,
    Impedance,
    InteractionBenchError,
    Model,
    Point,
    Pose,
    SceneState,
    Step,
    Target,
)
from interactionbench.files import asset_path, fields
from interactionbench.mujoco_scene import StaticWorld
from interactionbench.mujoco_simulation import contact_rows
from interactionbench.scenes import SHAPE_KINDS, PhysicalScene
from interactionbench.setup import Actor

from .model import free_root, partner_model, robot_model, write_partner_proxy_xml
from .replay import PartnerReplay
from .springs import (
    SpringCapture,
    SpringEffect,
    parse_springs,
    quat_error_world,
    rot_to_wxyz,
    spring_target,
)

TIMESTEP_NS = 5_000_000
PARTNER_UPDATE_PERIOD_TICKS = 4
UPSTREAM_MUJOCO_VERSION = "3.8.1"
CAPABILITIES = {
    "effort_receipts": "per_tick",
    "contact_observation": "solver_step",
    "external_effects": "per_tick",
}

_INTEGRATORS = ("implicitfast", "implicit", "euler", "rk4")
_CONES = ("pyramidal", "elliptic")
_JACOBIANS = ("auto", "dense", "sparse")


def _number(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise InteractionBenchError(f"{label} must be a finite number")
    return float(value)


def _positive_count(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise InteractionBenchError(f"{label} must be a positive integer")
    return value


def parse_mujoco_options(value: Any) -> dict[str, Any]:
    label = "CoDance mujoco_options"
    spec = fields(
        value,
        label,
        required=(),
        optional=(
            "integrator",
            "gravity",
            "solver_iterations",
            "ls_iterations",
            "cone",
            "jacobian",
            "impratio",
        ),
    )
    integrator = spec.get("integrator", "implicitfast")
    if integrator not in _INTEGRATORS:
        raise InteractionBenchError(f"{label} integrator must be one of {_INTEGRATORS}")
    gravity = spec.get("gravity", [0.0, 0.0, -9.81])
    if not isinstance(gravity, list) or len(gravity) != 3:
        raise InteractionBenchError(f"{label} gravity must be a 3-element list")
    cone = spec.get("cone", "pyramidal")
    if cone not in _CONES:
        raise InteractionBenchError(f"{label} cone must be one of {_CONES}")
    jacobian = spec.get("jacobian", "sparse")
    if jacobian not in _JACOBIANS:
        raise InteractionBenchError(f"{label} jacobian must be one of {_JACOBIANS}")
    impratio = _number(spec.get("impratio", 1.0), f"{label} impratio")
    if impratio <= 0:
        raise InteractionBenchError(f"{label} impratio must be positive")
    return {
        "integrator": integrator,
        "gravity": [_number(x, f"{label} gravity") for x in gravity],
        "solver_iterations": _positive_count(
            spec.get("solver_iterations", 10), f"{label} solver_iterations"
        ),
        "ls_iterations": _positive_count(spec.get("ls_iterations", 20), f"{label} ls_iterations"),
        "cone": cone,
        "jacobian": jacobian,
        "impratio": impratio,
    }


def _state_vector(value: Any, width: int, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != width:
        raise InteractionBenchError(f"{label} must be a list of {width} numbers")
    return np.array([_number(item, label) for item in value], dtype=np.float64)


class CoDanceSimulation:
    """MuJoCo simulation of one CoDance episode."""

    # Static shape kinds the shared MuJoCo world assembly turns into collision geometry.
    physical_scene_shapes = SHAPE_KINDS

    def __init__(
        self,
        actors: Mapping[str, Actor],
        timestep_ns: int,
        seed: int,
        settings: dict[str, Any],
        directory: Path,
        *,
        physical_scene: PhysicalScene | None = None,
    ) -> None:
        try:
            import mujoco as _mj
        except ImportError as exc:
            raise InteractionBenchError(
                "Install interactionbench[simulation] to use the CoDance simulation"
            ) from exc
        self._mj = _mj

        if set(actors) != {"robot", "partner"}:
            raise InteractionBenchError(
                "CoDanceSimulation requires exactly 'robot' and 'partner' actors"
            )
        if timestep_ns != TIMESTEP_NS:
            raise InteractionBenchError(
                f"CoDanceSimulation requires timestep_ns={TIMESTEP_NS}: the partner replay and "
                f"wrist springs update every {PARTNER_UPDATE_PERIOD_TICKS} ticks at 50 Hz"
            )
        fields(
            settings,
            "CoDance simulation settings",
            required=("partner_replay",),
            optional=("mujoco_options", "spring_effects", "robot_initial_q", "robot_initial_v"),
        )
        self._dt = timestep_ns / 1_000_000_000
        self._timestep_ns = timestep_ns

        robot_actor = actors["robot"]
        partner_actor = actors["partner"]
        robot_native, robot_descriptor = robot_model(_mj, robot_actor.model)
        partner_native, partner_descriptor = partner_model(_mj, partner_actor.model)
        self._partner_native = partner_native
        self._models: Mapping[str, Model] = MappingProxyType(
            {"robot": robot_descriptor, "partner": partner_descriptor}
        )
        self._settings = parse_mujoco_options(settings.get("mujoco_options", {}))

        proxy_path = write_partner_proxy_xml(partner_native, _mj)
        try:
            self._model = self._compile(
                robot_actor,
                partner_actor,
                proxy_path,
                physical_scene,
                (robot_native, partner_native),
            )
        finally:
            with contextlib.suppress(OSError):
                proxy_path.unlink()
        self._data = _mj.MjData(self._model)

        self._robot_qpos = self._global_indices("robot", robot_native, "qpos")
        self._robot_qvel = self._global_indices("robot", robot_native, "qvel")
        self._robot_ctrl = np.array(
            [
                self._model.actuator(f"robot/{robot_native.actuator(k).name}").id
                for k in range(robot_native.nu)
            ],
            dtype=np.intp,
        )
        self._robot_body_ids = self._global_body_ids("robot", robot_descriptor.bodies)
        self._robot_translation = np.array(robot_actor.translation, dtype=np.float64)
        local_root = free_root(_mj, robot_native)
        self._robot_root = int(self._robot_qpos[local_root]) if local_root is not None else None
        self._init_gainprm = self._model.actuator_gainprm[self._robot_ctrl].copy()
        self._init_biasprm = self._model.actuator_biasprm[self._robot_ctrl].copy()

        self._partner_fk_data = _mj.MjData(partner_native)
        self._partner_body_ids = self._global_body_ids("partner", partner_descriptor.bodies)
        self._partner_mocap_ids = self._partner_mocap_id_map(partner_descriptor.bodies)
        self._partner_translation = np.array(partner_actor.translation, dtype=np.float64)
        self._partner_root = free_root(_mj, partner_native)

        self._robot_initial_q: np.ndarray | None = None
        self._robot_initial_v: np.ndarray | None = None
        if "robot_initial_q" in settings:
            q = _state_vector(settings["robot_initial_q"], robot_native.nq, "robot_initial_q")
            for index in robot_descriptor.quaternion_indices:
                if abs(float(np.linalg.norm(q[index : index + 4])) - 1.0) > 1e-6:
                    raise InteractionBenchError("robot_initial_q must hold unit quaternions")
            self._robot_initial_q = q
        if "robot_initial_v" in settings:
            if self._robot_initial_q is None:
                raise InteractionBenchError("robot_initial_v requires robot_initial_q")
            self._robot_initial_v = _state_vector(
                settings["robot_initial_v"], robot_native.nv, "robot_initial_v"
            )

        replay_setting = settings["partner_replay"]
        if not isinstance(replay_setting, str) or not replay_setting:
            raise InteractionBenchError("CoDance partner_replay must be a relative path")
        replay_path = asset_path(directory, replay_setting, "partner_replay")
        if not replay_path.is_file():
            raise InteractionBenchError(f"CoDance partner_replay does not exist: {replay_path}")
        self._replay = PartnerReplay(
            replay_path,
            partner_native.nq,
            partner_native.nv,
            partner_descriptor.quaternion_indices,
        )
        self._replay_setting = replay_setting

        bodies = {"robot": robot_descriptor.bodies, "partner": partner_descriptor.bodies}
        self._springs: list[SpringEffect] = parse_springs(
            settings.get("spring_effects", []), directory, bodies
        )
        self._spring_captures: dict[str, SpringCapture] = {}
        self._spring_hold: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}

        self._tick = 0
        self._state: SceneState | None = None
        self._closed = False
        self._partner_q: np.ndarray = partner_native.qpos0.copy()
        self._partner_v: np.ndarray = np.zeros(partner_native.nv)

        _mj.mj_resetData(self._model, self._data)
        self._write_partner_mocap(0.0)
        _mj.mj_forward(self._model, self._data)

    # ------------------------------------------------------------------
    # Scene assembly
    # ------------------------------------------------------------------

    def _compile(
        self,
        robot_actor: Actor,
        partner_actor: Actor,
        proxy_path: Path,
        physical_scene: PhysicalScene | None,
        natives: tuple[Any, ...],
    ) -> Any:
        _mj = self._mj
        options = self._settings
        try:
            scene = _mj.MjSpec()
            scene.modelname = "codance"
            scene.option.timestep = self._dt
            scene.option.integrator = {
                "implicitfast": _mj.mjtIntegrator.mjINT_IMPLICITFAST,
                "implicit": _mj.mjtIntegrator.mjINT_IMPLICIT,
                "euler": _mj.mjtIntegrator.mjINT_EULER,
                "rk4": _mj.mjtIntegrator.mjINT_RK4,
            }[options["integrator"]]
            scene.option.gravity = options["gravity"]
            scene.option.iterations = options["solver_iterations"]
            scene.option.ls_iterations = options["ls_iterations"]
            scene.option.cone = (
                _mj.mjtCone.mjCONE_PYRAMIDAL
                if options["cone"] == "pyramidal"
                else _mj.mjtCone.mjCONE_ELLIPTIC
            )
            scene.option.jacobian = {
                "auto": _mj.mjtJacobian.mjJAC_AUTO,
                "dense": _mj.mjtJacobian.mjJAC_DENSE,
                "sparse": _mj.mjtJacobian.mjJAC_SPARSE,
            }[options["jacobian"]]
            scene.option.impratio = options["impratio"]
            self._world = StaticWorld(_mj, scene, physical_scene)

            robot_frame = scene.worldbody.add_frame()
            robot_frame.name = "_anchor_robot"
            robot_frame.pos = list(robot_actor.translation)
            robot_spec = _mj.MjSpec.from_file(str(robot_actor.model))
            partner_frame = scene.worldbody.add_frame()
            partner_frame.name = "_anchor_partner"
            partner_frame.pos = list(partner_actor.translation)
            proxy_spec = _mj.MjSpec.from_file(str(proxy_path))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                scene.attach(robot_spec, prefix="robot/", frame=robot_frame)
                scene.attach(proxy_spec, prefix="partner/", frame=partner_frame)
                self._world.outrank(natives)
                return scene.compile()
        except (OSError, ValueError) as error:
            raise InteractionBenchError(f"Cannot assemble CoDance MuJoCo scene: {error}") from error

    # ------------------------------------------------------------------
    # Simulation protocol
    # ------------------------------------------------------------------

    @property
    def models(self) -> Mapping[str, Model]:
        return self._models

    @property
    def metadata(self) -> dict[str, Any]:
        metadata = self._engine_metadata()
        static = self._world.metadata()
        if static is not None:
            metadata["static_scene"] = static
        return metadata

    def _engine_metadata(self) -> dict[str, Any]:
        m = self._model.opt
        mj = self._mj
        return {
            "engine": "mujoco",
            "version": str(mj.__version__),
            "integrator": mj.mjtIntegrator(m.integrator).name,
            "solver": mj.mjtSolver(m.solver).name,
            "gravity_m_s2": tuple(map(float, m.gravity)),
            "impratio": float(m.impratio),
            "iterations": int(m.iterations),
            "ls_iterations": int(m.ls_iterations),
            "cone": mj.mjtCone(m.cone).name,
            "jacobian": mj.mjtJacobian(m.jacobian).name,
            "body_gravity_compensation": False,
            "upstream_mujoco_version": UPSTREAM_MUJOCO_VERSION,
            "capabilities": dict(CAPABILITIES),
            "partner_replay": {
                "path": self._replay_setting,
                "sha256": self._replay.sha256,
                "frames": self._replay.frames,
                "update_period_ticks": PARTNER_UPDATE_PERIOD_TICKS,
                "interpolation": "linear positions and velocities, slerp quaternions",
            },
            "spring_effects": [spring.describe() for spring in self._springs],
            "placement": {
                "robot": tuple(map(float, self._robot_translation)),
                "partner": tuple(map(float, self._partner_translation)),
                "semantics": "translation added once to each floating root; inputs are model-local",
            },
            "robot_initial_state": "settings" if self._robot_initial_q is not None else "reference",
            "actuation": (
                "affine position servo; requested uses the unclipped target, accepted applies "
                "ctrlrange to the target and force limits to the result"
            ),
        }

    def _require_open(self) -> None:
        if self._closed:
            raise InteractionBenchError("The CoDance simulation is closed")

    def reset(self, targets: Mapping[str, Target]) -> SceneState:
        self._require_open()
        mj = self._mj
        self._state = None
        mj.mj_resetData(self._model, self._data)
        self._model.actuator_gainprm[self._robot_ctrl] = self._init_gainprm
        self._model.actuator_biasprm[self._robot_ctrl] = self._init_biasprm

        placed = False
        if self._robot_initial_q is not None:
            self._data.qpos[self._robot_qpos] = self._robot_initial_q
            self._data.qvel[self._robot_qvel] = (
                self._robot_initial_v
                if self._robot_initial_v is not None
                else np.zeros(len(self._robot_qvel))
            )
            placed = True
        elif "robot" in targets:
            target = targets["robot"]
            self._data.qpos[self._robot_qpos] = target.qpos
            self._data.qvel[self._robot_qvel] = target.qvel
            placed = True
        if placed and self._robot_root is not None:
            self._data.qpos[self._robot_root : self._robot_root + 3] += self._robot_translation

        self._tick = 0
        self._spring_captures.clear()
        self._spring_hold.clear()
        self._write_partner_mocap(0.0)
        mj.mj_forward(self._model, self._data)
        self._check()
        self._state = self._read_state(())
        return self._state

    def get_state(self) -> SceneState:
        """The state cached by the latest reset or advance; reading it changes nothing."""
        self._require_open()
        if self._state is None:
            raise InteractionBenchError("Reset the CoDance simulation before reading its state")
        return self._state

    def _plan(self, commands: Commands) -> list[tuple[int, Any, float, float, float]]:
        """Validate the whole batch before touching any engine state."""
        if set(commands) != {"robot", "partner"}:
            raise InteractionBenchError(
                "CoDanceSimulation expects commands for 'robot' and 'partner'"
            )
        if commands["partner"]:
            raise InteractionBenchError("CoDanceSimulation partner commands must be empty")
        robot_cmds = commands["robot"]
        robot_descriptor = self._models["robot"]
        expected = {j.name for j in robot_descriptor.joints}
        if set(robot_cmds) != expected:
            raise InteractionBenchError(
                f"CoDanceSimulation robot commands must cover exactly {sorted(expected)}"
            )
        plan = []
        for motor_k, joint in enumerate(robot_descriptor.joints):
            cmd = robot_cmds[joint.name]
            if not isinstance(cmd, Impedance):
                raise InteractionBenchError(
                    f"CoDanceSimulation requires Impedance commands; got {type(cmd).__name__} "
                    f"for robot/{joint.name}"
                )
            values = (cmd.position, cmd.velocity, cmd.kp, cmd.kd, cmd.feedforward)
            if not all(math.isfinite(float(v)) for v in values):
                raise InteractionBenchError(f"Nonfinite effort for robot/{joint.name}")
            if not (cmd.kp >= 0 and cmd.kd >= 0):
                raise InteractionBenchError(
                    f"CoDanceSimulation: negative gains for robot/{joint.name}"
                )
            actuator = int(self._robot_ctrl[motor_k])
            target = float(cmd.position)
            if self._model.actuator_ctrllimited[actuator]:
                lo, hi = self._model.actuator_ctrlrange[actuator]
                target = float(np.clip(target, lo, hi))
            q = float(self._data.qpos[self._robot_qpos[joint.qpos_index]])
            v = float(self._data.qvel[self._robot_qvel[joint.qvel_index]])
            requested = cmd.kp * (cmd.position - q) + cmd.kd * (cmd.velocity - v) + cmd.feedforward
            accepted = cmd.kp * (target - q) + cmd.kd * (cmd.velocity - v) + cmd.feedforward
            if joint.effort_limit is not None:
                accepted = float(np.clip(accepted, joint.effort_limit[0], joint.effort_limit[1]))
            if not math.isfinite(requested) or not math.isfinite(accepted):
                raise InteractionBenchError(f"Nonfinite effort for robot/{joint.name}")
            plan.append((actuator, cmd, target, float(requested), float(accepted)))
        return plan

    def advance(self, commands: Commands) -> Step:
        self._require_open()
        if self._state is None:
            raise InteractionBenchError("Reset the CoDance simulation before advancing it")
        mj = self._mj
        plan = self._plan(commands)
        robot_descriptor = self._models["robot"]
        tick_from = self._tick
        tick_to = tick_from + 1
        sim_pre = tick_from * self._dt

        self._data.xfrc_applied[:] = 0.0
        effects = self._apply_springs(sim_pre, tick_from)
        for actuator, cmd, target, _, _ in plan:
            # torque = kp*(ctrl-q) + kd*(velocity-qdot) + feedforward via the affine bias.
            self._model.actuator_gainprm[actuator, 0] = cmd.kp
            self._model.actuator_biasprm[actuator, :3] = (
                cmd.kd * cmd.velocity + cmd.feedforward,
                -cmd.kp,
                -cmd.kd,
            )
            self._data.ctrl[actuator] = target

        mj.mj_step(self._model, self._data)
        self._tick = tick_to
        self._check()

        # Interval receipts come from the completed solve, before anything moves again.
        contacts = contact_rows(mj, self._model, self._data)
        measured = {
            joint.name: float(self._data.actuator_force[actuator])
            for joint, (actuator, _, _, _, _) in zip(robot_descriptor.joints, plan, strict=True)
        }
        for name, value in measured.items():
            if not math.isfinite(value):
                raise InteractionBenchError(f"Nonfinite actuator force for robot/{name}")

        if tick_to % PARTNER_UPDATE_PERIOD_TICKS == 0:
            self._write_partner_mocap(tick_to * self._dt)
        mj.mj_forward(self._model, self._data)
        self._state = self._read_state(contacts)
        robot_efforts = {
            joint.name: AppliedEffort(requested, accepted, measured[joint.name])
            for joint, (_, _, _, requested, accepted) in zip(
                robot_descriptor.joints, plan, strict=True
            )
        }
        return Step(self._state, {"robot": robot_efforts, "partner": {}}, effects=tuple(effects))

    def close(self) -> None:
        """Stop serving the trial. MuJoCo memory is released with the Python objects."""
        self._closed = True
        self._state = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _global_indices(self, actor: str, native: Any, kind: str) -> np.ndarray:
        result: list[int] = []
        for jidx in range(native.njnt):
            jname = native.joint(jidx).name
            combined_joint = self._model.joint(f"{actor}/{jname}")
            if kind == "qpos":
                local_start = int(native.jnt_qposadr[jidx])
                next_start = (
                    int(native.jnt_qposadr[jidx + 1]) if jidx + 1 < native.njnt else native.nq
                )
                global_start = int(combined_joint.qposadr[0])
            else:
                local_start = int(native.jnt_dofadr[jidx])
                next_start = (
                    int(native.jnt_dofadr[jidx + 1]) if jidx + 1 < native.njnt else native.nv
                )
                global_start = int(combined_joint.dofadr[0])
            result.extend(range(global_start, global_start + next_start - local_start))
        return np.array(result, dtype=np.intp)

    def _global_body_ids(self, actor: str, body_names: tuple[str, ...]) -> np.ndarray:
        return np.array(
            [self._model.body(f"{actor}/{bname}").id for bname in body_names], dtype=np.intp
        )

    def _partner_mocap_id_map(self, body_names: tuple[str, ...]) -> dict[str, int]:
        result = {}
        for bname in body_names:
            gb = self._model.body(f"partner/{bname}").id
            mocap_id = int(self._model.body_mocapid[gb])
            if mocap_id < 0:
                raise InteractionBenchError(
                    f"Partner body '{bname}' is not a mocap body in the combined scene"
                )
            result[bname] = mocap_id
        return result

    def _write_partner_mocap(self, sim_time_s: float) -> None:
        q, v = self._replay.sample(sim_time_s)
        self._partner_fk_data.qpos[:] = q
        self._mj.mj_kinematics(self._partner_native, self._partner_fk_data)
        for bname, mocap_id in self._partner_mocap_ids.items():
            local_bid = self._partner_native.body(bname).id
            self._data.mocap_pos[mocap_id] = (
                self._partner_fk_data.xpos[local_bid] + self._partner_translation
            )
            self._data.mocap_quat[mocap_id] = self._partner_fk_data.xquat[local_bid]
        if self._partner_root is not None:
            q[self._partner_root : self._partner_root + 3] += self._partner_translation
        self._partner_q = q
        self._partner_v = v

    def _apply_springs(self, sim_time_s: float, tick: int) -> list[ExternalEffect]:
        mj = self._mj
        effects: list[ExternalEffect] = []
        for spring in self._springs:
            if tick < spring.first_tick or not (
                spring.active_from <= sim_time_s < spring.active_to
            ):
                continue
            key = spring.effect_id
            body_id = self._body_id(spring.actor, spring.body_name)
            if spring.update_period > 1 and key in self._spring_hold:
                f_held, t_held, last_tick = self._spring_hold[key]
                if 0 < (tick - last_tick) < spring.update_period:
                    self._data.xfrc_applied[body_id, :3] += f_held
                    self._data.xfrc_applied[body_id, 3:] += t_held
                    effects.append(self._effect(spring, f_held, t_held, body_id, tick, held=True))
                    continue

            if key not in self._spring_captures:
                anchor_id = self._body_id(spring.capture_actor, spring.capture_body)
                ref_pos_raw, ref_quat_rot = spring.anchor_track.at(sim_time_s, interpolate=True)
                self._spring_captures[key] = SpringCapture(
                    tick=tick,
                    live_pos=np.array(self._data.xpos[anchor_id], dtype=np.float64),
                    live_quat=np.array(self._data.xquat[anchor_id], dtype=np.float64),
                    ref_pos=np.array(ref_pos_raw, dtype=np.float64),
                    ref_quat=rot_to_wxyz(ref_quat_rot),
                )
            capture = self._spring_captures[key]
            tgt_pos, tgt_quat = spring_target(spring, sim_time_s, capture)

            xpos = np.array(self._data.xpos[body_id], dtype=np.float64)
            twist = np.zeros(6)
            mj.mj_objectVelocity(self._model, self._data, mj.mjtObj.mjOBJ_XBODY, body_id, twist, 0)
            force = -spring.kp_lin * (xpos - tgt_pos) - spring.kd_lin * twist[3:]
            torque = np.zeros(3)
            if spring.kp_rot > 0 or spring.kd_rot > 0:
                xquat = np.array(self._data.xquat[body_id], dtype=np.float64)
                torque = (
                    -spring.kp_rot * quat_error_world(xquat, tgt_quat) - spring.kd_rot * twist[:3]
                )

            self._data.xfrc_applied[body_id, :3] += force
            self._data.xfrc_applied[body_id, 3:] += torque
            if spring.update_period > 1:
                self._spring_hold[key] = (force.copy(), torque.copy(), tick)
            effects.append(
                self._effect(
                    spring, force, torque, body_id, tick, held=False, target=(tgt_pos, tgt_quat)
                )
            )
        return effects

    def _effect(
        self,
        spring: SpringEffect,
        force: np.ndarray,
        torque: np.ndarray,
        body_id: int,
        tick: int,
        *,
        held: bool,
        target: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> ExternalEffect:
        capture = self._spring_captures[spring.effect_id]
        detail: dict[str, Any] = {
            "capture_tick": capture.tick,
            "capture_body": f"{spring.capture_actor}/{spring.capture_body}",
            "held": held,
            "update_period_ticks": spring.update_period,
            "frame": "world",
            "application_point": "body_com",
            "error_point": "body_frame_origin",
        }
        if target is not None:
            detail["target_position"] = [float(v) for v in target[0]]
            detail["target_orientation_wxyz"] = [float(v) for v in target[1]]
        return ExternalEffect(
            spring.effect_id,
            "prescribed_wrench",
            spring.actor,
            spring.body_name,
            True,
            force=_pt(force),
            torque=_pt(torque),
            point=_pt(self._data.xipos[body_id]),
            detail=MappingProxyType(detail),
        )

    def _body_id(self, actor: str, body_name: str) -> int:
        return int(self._model.body(f"{actor}/{body_name}").id)

    def _check(self) -> None:
        data = self._data
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise InteractionBenchError("MuJoCo produced nonfinite state")
        if not math.isclose(data.time, self._tick * self._dt, rel_tol=1e-9, abs_tol=1e-15):
            raise InteractionBenchError("MuJoCo clock differs from the setup clock")

    def _read_state(self, contacts: tuple[Contact, ...]) -> SceneState:
        data = self._data
        robot_descriptor = self._models["robot"]
        partner_descriptor = self._models["partner"]
        robot_poses: dict[str, Pose] = {
            name: _pose7(data.xpos[int(bid)], data.xquat[int(bid)])
            for name, bid in zip(robot_descriptor.bodies, self._robot_body_ids, strict=True)
        }
        robot_state = ActorState(
            tuple(map(float, data.qpos[self._robot_qpos])),
            tuple(map(float, data.qvel[self._robot_qvel])),
            MappingProxyType(robot_poses),
        )
        partner_poses: dict[str, Pose] = {
            name: _pose7(data.xpos[int(bid)], data.xquat[int(bid)])
            for name, bid in zip(partner_descriptor.bodies, self._partner_body_ids, strict=True)
        }
        partner_state = ActorState(
            tuple(map(float, self._partner_q)),
            tuple(map(float, self._partner_v)),
            MappingProxyType(partner_poses),
        )
        return SceneState(
            self._tick,
            self._tick * self._timestep_ns,
            MappingProxyType({"robot": robot_state, "partner": partner_state}),
            contacts,
        )


def _pose7(pos: Any, quat: Any) -> Pose:
    return (
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
    )


def _pt(arr: Any) -> Point:
    return (float(arr[0]), float(arr[1]), float(arr[2]))
