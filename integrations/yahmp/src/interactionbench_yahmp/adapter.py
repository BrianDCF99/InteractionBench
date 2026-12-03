"""Run the released nominal YAHMP policy as a per-actor controller."""

import json
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, InvalidArgument, InvalidProtobuf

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

from .observation import observation_block

JOINT_COUNT = 29
HISTORY_LENGTH = 10
LAYOUT = (
    ("command", 64),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos", 29),
    ("joint_vel", 29),
    ("actions", 29),
    ("history", 1570),
)


def _joint_values(metadata: dict[str, str], key: str, *, scalar: bool = False) -> np.ndarray:
    values = np.asarray([float(value) for value in metadata[key].split(",")])
    if values.size == 1 and scalar:
        values = np.repeat(values, JOINT_COUNT)
    if values.size != JOINT_COUNT or not np.isfinite(values).all():
        raise ValueError(f"{key} must provide finite values for all {JOINT_COUNT} joints")
    return values


class YAHMPController:
    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(settings, "YAHMP settings", required=("model",))
        if len(context.actor_ids) != 1:
            raise InteractionBenchError(
                'YAHMP needs one actor per controller. Use grouping "per_actor".'
            )
        if not context.has_reference:
            raise InteractionBenchError("YAHMP requires a prepared G1 reference")
        self.actor = context.actor_ids[0]
        model_path = asset_path(context.directory, settings["model"], "YAHMP model")
        if not model_path.is_file():
            raise InteractionBenchError(f"Missing YAHMP policy: {model_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        try:
            # The runtime loads the captured bytes; later edits to the files cannot change them.
            captured = capture_onnx(model_path)
        except InteractionBenchError as error:
            raise InteractionBenchError(f"Cannot load nominal YAHMP policy: {error}") from error
        model_identity = captured.identity
        try:
            self.session = ort.InferenceSession(
                captured.model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
            )
            metadata = self.session.get_modelmeta().custom_metadata_map
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            layout = tuple(
                (term["name"], term["flat_dim"])
                for term in json.loads(metadata["observation_terms_layout"])
            )
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or inputs[0].shape[-1:] != [sum(size for _, size in LAYOUT)]
                or outputs[0].shape[-1:] != [JOINT_COUNT]
                or layout != LAYOUT
                or metadata["root_body_name"] != "pelvis"
                or metadata["action_semantics"] != "residual_joint_position"
                or metadata["motion_command_step_offsets"].strip() not in ("", "0", "[0]")
            ):
                raise ValueError("expected the nominal YAHMP input and action layout")

            self.names = tuple(metadata["joint_names"].split(","))
            if (
                len(set(self.names)) != JOINT_COUNT
                or len(self.names) != JOINT_COUNT
                or metadata["action_target_names"].split(",") != list(self.names)
            ):
                raise ValueError("joint names and action target order must match")
            self.default = _joint_values(metadata, "default_joint_pos")
            self.scale = _joint_values(metadata, "action_scale", scalar=True)
            self.offset = _joint_values(metadata, "action_offset", scalar=True)
            self.kp = _joint_values(metadata, "joint_stiffness")
            self.kd = _joint_values(metadata, "joint_damping")
            if (self.kp < 0).any() or (self.kd < 0).any():
                raise ValueError("joint gains must be nonnegative")
            control_ns = round(float(metadata["control_dt"]) * 1_000_000_000)
            if control_ns != 20_000_000:
                raise ValueError("expected a 50 Hz policy")
        except (
            Fail,
            InvalidArgument,
            InvalidProtobuf,
            OSError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise InteractionBenchError(f"Cannot load nominal YAHMP policy: {error}") from error

        self.period_ticks, remainder = divmod(control_ns, context.timestep_ns)
        if remainder or self.period_ticks == 0:
            raise InteractionBenchError(
                "The simulation timestep must divide YAHMP's 20 ms control period"
            )

        model = context.models[self.actor]
        joints = {joint.name: joint for joint in model.joints}
        if (
            (model.nq, model.nv, model.quaternion_indices) != (36, 35, (3,))
            or model.bodies[:1] != ("pelvis",)
            or set(joints) != set(self.names)
            or {joint.qpos_index for joint in joints.values()} != set(range(7, 36))
            or {joint.qvel_index for joint in joints.values()} != set(range(6, 35))
        ):
            raise InteractionBenchError(
                "YAHMP needs a floating pelvis and the 29 nominal G1 joints"
            )
        self.position_indices = [joints[name].qpos_index for name in self.names]
        self.velocity_indices = [joints[name].qvel_index for name in self.names]
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        # Everything the policy consumed, so a run can be traced to exact inputs.
        self.provenance: dict[str, Any] = {
            "policy": settings["model"],
            "policy_sha256": model_identity["sha256"],
            "policy_identity": model_identity,
            "onnxruntime": ort.__version__,
            "providers": list(self.session.get_providers()),
            "control_dt_s": control_ns / 1e9,
            "period_ticks": self.period_ticks,
            "history_length": HISTORY_LENGTH,
            "joint_names": list(self.names),
            "actor": self.actor,
            "action_semantics": metadata["action_semantics"],
        }

    def reset(self, state: SceneState) -> None:
        self.previous_action = np.zeros(JOINT_COUNT, dtype=np.float32)
        self.history: np.ndarray | None = None

    def step(self, observation: Observation) -> Commands:
        actual = observation.state.actors[self.actor]
        reference = observation.targets[self.actor]
        ref_q = np.asarray(reference.qpos)
        block = observation_block(
            np.asarray(actual.qpos),
            np.asarray(actual.qvel),
            ref_q,
            np.asarray(reference.qvel),
            self.position_indices,
            self.velocity_indices,
            self.default,
            self.previous_action,
        )
        if self.history is None:
            self.history = np.tile(block, (HISTORY_LENGTH, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = block
        network_input = np.concatenate((block, self.history.ravel()))[None, :]
        (action,) = self.session.run([self.output_name], {self.input_name: network_input})
        self.previous_action = action.reshape(JOINT_COUNT)
        targets = ref_q[self.position_indices] + self.scale * self.previous_action + self.offset
        return {
            self.actor: {
                name: Impedance(float(position), 0.0, float(kp), float(kd))
                for name, position, kp, kd in zip(
                    self.names, targets, self.kp, self.kd, strict=True
                )
            }
        }


def create(context: ControllerContext, settings: dict[str, Any]) -> YAHMPController:
    return YAHMPController(context, settings)
