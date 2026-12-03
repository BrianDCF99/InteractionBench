"""Build the released policy's observations and evaluate its ONNX checkpoint."""

import json
import math
from typing import Any

import mujoco
import numpy as np
import onnxruntime

from interactionbench.api import (
    Commands,
    ControllerContext,
    Impedance,
    InteractionBenchError,
    Observation,
    SceneState,
)
from interactionbench.files import asset_path, fields
from interactionbench.onnx_capture import capture_onnx

from .tracks import read_track, rotation

_TERM_NAMES = (
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
    "projected_gravity",
    "robot_ref_anchor_ori_b",
    "robot_ref_joint_state",
    "human_ref_pelvis_knees_pos_b",
    "desired_stiffness",
)


class CoDance:
    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(
            settings,
            "CoDance controller settings",
            required=("checkpoint", "compliance"),
            optional=("robot", "partner", "reference_offset_s"),
        )
        self.robot = settings.get("robot", "robot")
        self.partner = settings.get("partner", "partner")
        if self.robot == self.partner or set(context.actor_ids) != {self.robot, self.partner}:
            raise InteractionBenchError(
                "CoDance needs one controller group with its robot and partner"
            )
        sample_reference = context.sample_reference
        if sample_reference is None:
            raise InteractionBenchError("CoDance requires a prepared reference")
        self.sample_reference = sample_reference
        offset = settings.get("reference_offset_s", 0.02)
        if type(offset) not in (int, float) or not math.isfinite(offset) or offset < 0:
            raise InteractionBenchError("CoDance reference_offset_s must be finite and nonnegative")
        self.offset = np.float32(offset)
        checkpoint = asset_path(context.directory, settings["checkpoint"], "checkpoint")
        # The runtime loads the captured bytes; later edits to the files cannot change them.
        captured = capture_onnx(checkpoint)
        checkpoint_identity = captured.identity
        try:
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.policy = onnxruntime.InferenceSession(
                captured.model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
            )
            metadata = self.policy.get_modelmeta().custom_metadata_map
            self.names = metadata["joint_names"].split(",")
            self.depths = tuple(int(x) for x in metadata["observation_history_lengths"].split(","))
            self.widths = tuple(int(x) for x in metadata["observation_dims"].split(","))
            self.control_s = np.float32(metadata["control_dt"])
            # The simulation step key below belongs to the upstream checkpoint metadata.
            step_ns = round(float(metadata["physics_dt"]) * 1e9)
            control_ns = round(float(metadata["control_dt"]) * 1e9)
            self.default, self.scale, self.kp, self.kd = (
                np.array([float(x) for x in metadata[key].split(",")])
                for key in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")
            )
            self.partner_bodies = tuple(json.loads(metadata["observation_params"])[7]["body_names"])
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            raise InteractionBenchError(
                f"Invalid CoDance checkpoint {checkpoint.name}: {error}"
            ) from error

        descriptor = context.models[self.robot]
        joints = {joint.name: joint for joint in descriptor.joints}
        if (
            len(self.names) != len(joints)
            or set(self.names) != set(joints)
            or context.models[self.partner].joints
        ):
            raise InteractionBenchError(
                "CoDance checkpoint joints differ from the scene motor layout"
            )
        count = len(joints)
        widths = (3, count, count, count, 3, 6, 2 * count, 3 * len(self.partner_bodies), 4)
        if (
            tuple(metadata.get("observation_names", "").split(",")) != _TERM_NAMES
            or self.depths != (5, 5, 5, 5, 5, 5, 5, 50, 5)
            or self.widths != tuple(a * b for a, b in zip(widths, self.depths, strict=True))
            or any(
                x.shape != (count,) or not np.isfinite(x).all()
                for x in (self.default, self.scale, self.kp, self.kd)
            )
            or np.any(self.kp < 0)
            or np.any(self.kd < 0)
            or not set(self.partner_bodies) <= set(context.models[self.partner].bodies)
        ):
            raise InteractionBenchError("CoDance checkpoint has an incompatible observation layout")
        if step_ns != context.timestep_ns or control_ns < step_ns or control_ns % step_ns:
            raise InteractionBenchError(
                "CoDance checkpoint cadence differs from the simulation timestep"
            )
        self.period_ticks = control_ns // step_ns
        inputs, outputs = self.policy.get_inputs(), self.policy.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != [1, sum(self.widths)]
            or inputs[0].type != "tensor(float)"
            or len(outputs) != 1
            or outputs[0].shape != [1, count]
            or outputs[0].type != "tensor(float)"
        ):
            raise InteractionBenchError("CoDance checkpoint has incompatible ONNX tensors")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.q_indices = [joints[name].qpos_index for name in self.names]
        self.v_indices = [joints[name].qvel_index for name in self.names]
        self.fk = mujoco.MjModel.from_xml_path(str(descriptor.path))
        self.fk_data = mujoco.MjData(self.fk)
        pelvis = mujoco.mj_name2id(self.fk, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        torso = mujoco.mj_name2id(self.fk, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if pelvis < 0 or torso < 0:
            raise InteractionBenchError("CoDance requires pelvis and torso_link robot bodies")
        roots = np.flatnonzero(self.fk.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        imu = mujoco.mj_name2id(self.fk, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
        if (
            len(roots) != 1
            or self.fk.jnt_bodyid[roots[0]] != pelvis
            or imu < 0
            or self.fk.site_bodyid[imu] != pelvis
            or not np.allclose(np.abs(self.fk.site_quat[imu]), [1, 0, 0, 0], atol=1e-8)
        ):
            raise InteractionBenchError("CoDance needs a floating pelvis with a pelvis-aligned IMU")
        self.gyro_start = int(self.fk.jnt_dofadr[roots[0]]) + 3
        self.torso = torso
        compliance = asset_path(context.directory, settings["compliance"], "compliance")
        self.stiffness_times, values, compliance_hash = read_track(
            compliance, "times_s", stiffness=4
        )
        if np.any(values["stiffness"] <= 0):
            raise InteractionBenchError("CoDance stiffness must be positive")
        self.stiffness = np.log(values["stiffness"].astype(np.float32) + np.float32(1e-6))
        self.regular_stiffness = bool(
            np.allclose(
                self.stiffness_times,
                np.arange(len(self.stiffness_times)) * (control_ns / 1e9),
                rtol=0,
                atol=1e-10,
            )
        )
        # Everything the policy consumed, so a trial can be traced to exact inputs.
        self.provenance: dict[str, Any] = {
            "checkpoint": settings["checkpoint"],
            "checkpoint_sha256": checkpoint_identity["sha256"],
            "checkpoint_identity": checkpoint_identity,
            "compliance": settings["compliance"],
            "compliance_sha256": compliance_hash,
            "onnxruntime": onnxruntime.__version__,
            "providers": list(self.policy.get_providers()),
            "control_dt_s": float(self.control_s),
            "simulation_timestep_s": step_ns / 1e9,
            "reference_offset_s": float(self.offset),
            "joint_names": list(self.names),
            "observation_names": list(_TERM_NAMES),
            "robot": self.robot,
            "partner": self.partner,
        }

    def reset(self, state: SceneState) -> None:
        self.phase = self.offset
        self.prev_action = np.zeros(len(self.names), dtype=np.float32)
        self.history = [
            np.tile(term, (depth, 1))
            for term, depth in zip(self._terms(state), self.depths, strict=True)
        ]

    def _terms(self, state: SceneState) -> tuple[Any, ...]:
        robot, partner = state.actors[self.robot], state.actors[self.partner]
        reference = self.sample_reference(float(self.phase) * 1e9)[self.robot]
        self.fk_data.qpos[:] = reference.qpos
        mujoco.mj_kinematics(self.fk, self.fk_data)
        pelvis = rotation(robot.poses["pelvis"][3:])
        torso = rotation(robot.poses["torso_link"][3:])
        anchor = torso.inv() * rotation(self.fk_data.xquat[self.torso])
        partner_positions = np.array([partner.poses[name][:3] for name in self.partner_bodies])
        phase = np.clip(self.phase, self.stiffness_times[0], self.stiffness_times[-1])
        if self.regular_stiffness:
            frame = math.floor(np.float32(phase) / self.control_s + np.float32(1e-3))
        else:
            frame = int(np.searchsorted(self.stiffness_times, phase, side="right")) - 1
        return (
            np.array(robot.qvel[self.gyro_start : self.gyro_start + 3]),
            np.array(robot.qpos)[self.q_indices] - self.default,
            np.array(robot.qvel)[self.v_indices],
            self.prev_action,
            pelvis.inv().apply([0, 0, -1]),
            anchor.as_matrix()[:, :2].reshape(-1),
            np.r_[
                np.array(reference.qpos)[self.q_indices], np.array(reference.qvel)[self.v_indices]
            ],
            pelvis.inv().apply(partner_positions - robot.poses["pelvis"][:3]).reshape(-1),
            self.stiffness[min(frame, len(self.stiffness) - 1)],
        )

    def step(self, observation: Observation) -> Commands:
        for history, term in zip(self.history, self._terms(observation.state), strict=True):
            history[:-1] = history[1:]
            history[-1] = term
        vector = np.concatenate([history.reshape(-1) for history in self.history], dtype=np.float32)
        (actions,) = self.policy.run([self.output_name], {self.input_name: vector[None, :]})
        self.prev_action = actions[0]
        if not np.isfinite(self.prev_action).all():
            raise InteractionBenchError("CoDance checkpoint produced a nonfinite action")
        self.phase += self.control_s
        positions = self.default + self.scale * self.prev_action
        return {
            self.robot: {
                name: Impedance(float(position), 0.0, float(kp), float(kd))
                for name, position, kp, kd in zip(
                    self.names, positions, self.kp, self.kd, strict=True
                )
            },
            self.partner: {},
        }
