"""Compose isolated MJCF robot models into one CPU simulation."""

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .api import (
    ActorState,
    AppliedEffort,
    Commands,
    Contact,
    Effort,
    ExperimentError,
    Impedance,
    Joint,
    JointOrientation,
    Model,
    Point,
    Pose,
    SceneState,
    Step,
    Target,
)
from .config import Actor
from .files import directory_hash


def _engine() -> Any:
    try:
        import mujoco  # type: ignore[import-untyped]
    except ImportError as error:
        raise ExperimentError("Install interactionbench[simulation] to run MuJoCo") from error
    return mujoco


def _validate_assets(entry: Path) -> None:
    root = entry.parent
    visited: set[Path] = set()

    def resolve(value: str, base: Path = root) -> Path:
        path = (base / value).resolve()
        if Path(value).is_absolute() or not path.is_relative_to(root):
            raise ExperimentError(f"Model file reference escapes {root}: {value}")
        return path

    def inspect(path: Path) -> None:
        if path in visited:
            return
        visited.add(path)
        try:
            elements = list(ET.parse(path).getroot().iter())
        except (OSError, ET.ParseError) as error:
            raise ExperimentError(f"Invalid MJCF file {path}: {error}") from error
        for item in elements:
            if item.tag in ("plugin", "attach", "model"):
                raise ExperimentError(f"{item.tag} is outside the supported robot MJCF profile")
            if item.tag == "include" and "file" in item.attrib:
                inspect(resolve(item.attrib["file"]))
            if item.tag == "compiler":
                for key in ("assetdir", "meshdir", "texturedir"):
                    if key in item.attrib:
                        resolve(item.attrib[key])
            for key, value in item.attrib.items():
                external = key == "file" or (item.tag == "texture" and key.startswith("file"))
                if external and (Path(value).is_absolute() or ".." in Path(value).parts):
                    raise ExperimentError(f"Invalid MJCF asset path: {value}")

    inspect(entry)


def _joint_limits(model: Any, actuator: int, joint: int) -> tuple[float, float] | None:
    ranges = [
        limits
        for enabled, limits in (
            (model.actuator_ctrllimited[actuator], model.actuator_ctrlrange[actuator]),
            (model.actuator_forcelimited[actuator], model.actuator_forcerange[actuator]),
            (model.jnt_actfrclimited[joint], model.jnt_actfrcrange[joint]),
        )
        if enabled
    ]
    if not ranges:
        return None
    lower, upper = max(float(r[0]) for r in ranges), min(float(r[1]) for r in ranges)
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ExperimentError("Inconsistent motor effort limits")
    return lower, upper


def _describe(engine: Any, path: Path, native: Any) -> Model:
    if native.nu == 0 or native.nbody < 2:
        raise ExperimentError(f"{path.name} needs at least one moving body and motor")
    if np.any(native.body_gravcomp):
        raise ExperimentError(f"{path.name} contains body gravity compensation")
    bodies = tuple(native.body(index).name for index in range(1, native.nbody))
    joints = tuple(native.joint(index).name for index in range(native.njnt))
    if any(not name or "/" in name for name in bodies + joints):
        raise ExperimentError("Each body and joint needs a name without slashes")
    if np.any(native.body_mocapid >= 0) or np.any(native.geom_bodyid == 0):
        raise ExperimentError("Robot models must exclude world geometry and mocap bodies")
    channels = []
    motor_joints: set[int] = set()
    for motor in range(native.nu):
        name = native.actuator(motor).name
        if not name or "/" in name:
            raise ExperimentError("Each motor needs a name without slashes")
        if native.actuator_trntype[motor] != engine.mjtTrn.mjTRN_JOINT:
            raise ExperimentError(f"{name} must directly drive a joint")
        joint = int(native.actuator_trnid[motor, 0])
        if (
            joint in motor_joints
            or native.jnt_type[joint] != engine.mjtJoint.mjJNT_HINGE
            or native.actuator_dyntype[motor] != engine.mjtDyn.mjDYN_NONE
            or native.actuator_gaintype[motor] != engine.mjtGain.mjGAIN_FIXED
            or native.actuator_biastype[motor] != engine.mjtBias.mjBIAS_NONE
            or native.actuator_gainprm[motor, 0] != 1
            or tuple(native.actuator_gear[motor]) != (1, 0, 0, 0, 0, 0)
        ):
            raise ExperimentError(f"{name} must be a unit-gear torque motor on a unique hinge")
        motor_joints.add(joint)
        channels.append(
            Joint(
                joints[joint],
                int(native.jnt_qposadr[joint]),
                int(native.jnt_dofadr[joint]),
                _joint_limits(native, motor, joint),
            )
        )
    quaternion_indices = tuple(
        int(native.jnt_qposadr[joint]) + (3 if kind == engine.mjtJoint.mjJNT_FREE else 0)
        for joint, kind in enumerate(native.jnt_type)
        if kind in (engine.mjtJoint.mjJNT_FREE, engine.mjtJoint.mjJNT_BALL)
    )
    return Model(
        path,
        directory_hash(path),
        native.nq,
        native.nv,
        tuple(channels),
        bodies,
        tuple(float(value) for value in native.qpos0),
        quaternion_indices,
    )


@dataclass(frozen=True)
class _Binding:
    qpos: tuple[int, ...]
    qvel: tuple[int, ...]
    motors: tuple[int, ...]
    bodies: tuple[int, ...]
    translation: tuple[float, float, float]
    free_root: int | None


class MujocoPhysics:
    """A shared world with named observations and one torque per actuated hinge."""

    def __init__(self, actors: Mapping[str, Actor], timestep_ns: int):
        engine = self._engine = _engine()
        self.timestep_ns = timestep_ns
        scene = engine.MjSpec()
        scene.modelname = "interactionbench"
        scene.option.timestep = timestep_ns / 1_000_000_000
        scene.option.integrator = engine.mjtIntegrator.mjINT_IMPLICITFAST
        scene.worldbody.add_geom(name="floor", type=engine.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
        descriptors = {}
        natives = {}
        for actor, config in actors.items():
            _validate_assets(config.model)
            try:
                robot = engine.MjSpec.from_file(str(config.model))
                for geom in list(robot.worldbody.geoms):
                    if geom.type != engine.mjtGeom.mjGEOM_PLANE or geom.name != "floor":
                        raise ExperimentError("Use actor-local geometry in robot model files")
                    robot.delete(geom)
                native = robot.compile()
                descriptors[actor] = _describe(engine, config.model, native)
                natives[actor] = native
                frame = scene.worldbody.add_frame(pos=config.translation)
                scene.attach(robot, prefix=f"{actor}/", frame=frame)
            except (OSError, ValueError) as error:
                raise ExperimentError(
                    f"Cannot load {actor} model {config.model}: {error}"
                ) from error
        try:
            self._model = scene.compile()
        except ValueError as error:
            raise ExperimentError(f"Cannot assemble MuJoCo scene: {error}") from error
        self._data = engine.MjData(self._model)
        self.models: Mapping[str, Model] = MappingProxyType(descriptors)
        self._bindings = {
            actor: self._bind(actor, natives[actor], config.translation)
            for actor, config in actors.items()
        }
        self._tick = 0

    @property
    def metadata(self) -> dict[str, Any]:
        options = self._model.opt
        return {
            "engine": "mujoco",
            "version": str(self._engine.__version__),
            "integrator": self._engine.mjtIntegrator(options.integrator).name,
            "solver": self._engine.mjtSolver(options.solver).name,
            "gravity_m_s2": tuple(map(float, options.gravity)),
            "floor_friction": tuple(map(float, self._model.geom("floor").friction)),
            "body_gravity_compensation": False,
        }

    def close(self) -> None:
        """MuJoCo state is released with the Python objects."""

    def _bind(self, actor: str, native: Any, translation: tuple[float, float, float]) -> _Binding:
        model = self._model
        qpos: list[int] = []
        qvel: list[int] = []
        free_root = None
        for index in range(native.njnt):
            original = native.joint(index)
            combined = model.joint(f"{actor}/{original.name}")
            q_start = int(native.jnt_qposadr[index])
            v_start = int(native.jnt_dofadr[index])
            q_end = int(native.jnt_qposadr[index + 1]) if index + 1 < native.njnt else native.nq
            v_end = int(native.jnt_dofadr[index + 1]) if index + 1 < native.njnt else native.nv
            q_id, v_id = int(combined.qposadr[0]), int(combined.dofadr[0])
            qpos.extend(range(q_id, q_id + q_end - q_start))
            qvel.extend(range(v_id, v_id + v_end - v_start))
            if native.jnt_type[index] == self._engine.mjtJoint.mjJNT_FREE:
                if free_root is not None:
                    raise ExperimentError(f"{actor} has multiple floating roots")
                free_root = q_id
        return _Binding(
            tuple(qpos),
            tuple(qvel),
            tuple(
                model.actuator(f"{actor}/{native.actuator(i).name}").id for i in range(native.nu)
            ),
            tuple(model.body(f"{actor}/{name}").id for name in self.models[actor].bodies),
            translation,
            free_root,
        )

    def reset(self, targets: Mapping[str, Target]) -> SceneState:
        engine, model, data = self._engine, self._model, self._data
        engine.mj_resetData(model, data)
        for actor, target in targets.items():
            binding = self._bindings[actor]
            data.qpos[list(binding.qpos)] = target.qpos
            data.qvel[list(binding.qvel)] = target.qvel
            if binding.free_root is not None:
                data.qpos[binding.free_root : binding.free_root + 3] += binding.translation
        self._tick = 0
        engine.mj_forward(model, data)
        self._check_data()
        return self._snapshot(())

    def _check_data(self) -> None:
        data = self._data
        if any(not np.isfinite(values).all() for values in (data.qpos, data.qvel, data.xpos)):
            raise ExperimentError("MuJoCo produced nonfinite state")
        if not math.isclose(
            data.time, self._tick * self.timestep_ns / 1e9, rel_tol=1e-9, abs_tol=1e-15
        ):
            raise ExperimentError("MuJoCo clock differs from the experiment clock")

    def _snapshot(self, contacts: tuple[Contact, ...]) -> SceneState:
        data = self._data
        actors = {}
        for actor, binding in self._bindings.items():
            poses = {
                name: cast(Pose, tuple(map(float, (*data.xpos[index], *data.xquat[index]))))
                for name, index in zip(self.models[actor].bodies, binding.bodies, strict=True)
            }
            actors[actor] = ActorState(
                tuple(map(float, data.qpos[list(binding.qpos)])),
                tuple(map(float, data.qvel[list(binding.qvel)])),
                MappingProxyType(poses),
            )
        return SceneState(
            self._tick, self._tick * self.timestep_ns, MappingProxyType(actors), contacts
        )

    def _contacts(self) -> tuple[Contact, ...]:
        model, data = self._model, self._data
        result = []
        force = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            # An inactive contact or a flex contact has no rigid body force to report.
            if contact.efc_address < 0 or min(contact.geom) < 0:
                continue
            self._engine.mj_contactForce(model, data, index, force)
            axes = contact.frame.reshape((3, 3))
            a, b = (model.body(model.geom_bodyid[geom]).name for geom in contact.geom)
            result.append(
                Contact(
                    a,
                    b,
                    cast(Point, tuple(map(float, contact.pos))),
                    cast(Point, tuple(map(float, axes[0]))),
                    cast(Point, tuple(map(float, axes.T @ force[:3]))),
                )
            )
        return tuple(result)

    def advance(self, commands: Commands) -> Step:
        if set(commands) != set(self.models):
            raise ExperimentError("A physics step needs commands for every dynamic actor")
        engine, model, data = self._engine, self._model, self._data
        effort_rows = {}
        for actor, descriptor in self.models.items():
            binding = self._bindings[actor]
            if set(commands[actor]) != {joint.name for joint in descriptor.joints}:
                raise ExperimentError(f"{actor} command must cover its motors exactly")
            for joint, motor in zip(descriptor.joints, binding.motors, strict=True):
                command = commands[actor][joint.name]
                if isinstance(command, Effort):
                    requested = command.torque
                elif isinstance(command, Impedance):
                    if not (command.kp >= 0 and command.kd >= 0):
                        raise ExperimentError(f"Invalid impedance gains for {actor}/{joint.name}")
                    position = data.qpos[binding.qpos[joint.qpos_index]]
                    velocity = data.qvel[binding.qvel[joint.qvel_index]]
                    requested = (
                        command.kp * (command.position - position)
                        + command.kd * (command.velocity - velocity)
                        + command.feedforward
                    )
                elif isinstance(command, JointOrientation):
                    raise ExperimentError(
                        f"MuJoCo hinge {actor}/{joint.name} accepts Effort or Impedance only"
                    )
                else:
                    raise ExperimentError(f"Invalid command for {actor}/{joint.name}")
                if not math.isfinite(requested):
                    raise ExperimentError(f"Nonfinite effort for {actor}/{joint.name}")
                accepted = (
                    float(np.clip(requested, *joint.effort_limit))
                    if joint.effort_limit is not None
                    else float(requested)
                )
                effort_rows[motor] = (actor, joint.name, float(requested), accepted)

        for motor, (_, _, _, accepted) in effort_rows.items():
            data.ctrl[motor] = accepted
        engine.mj_step(model, data)
        self._tick += 1
        self._check_data()
        contacts = self._contacts()
        efforts: dict[str, dict[str, AppliedEffort]] = {actor: {} for actor in self.models}
        for motor, (actor, name, requested, accepted) in effort_rows.items():
            measured = float(data.actuator_force[motor])
            if not math.isfinite(measured):
                raise ExperimentError(f"Nonfinite actuator force for {actor}/{name}")
            efforts[actor][name] = AppliedEffort(requested, accepted, measured)
        engine.mj_forward(model, data)
        self._check_data()
        return Step(self._snapshot(contacts), efforts)
