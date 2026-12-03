"""ONNX dual-policy controller for the native salsa interaction-graph scene.

Accepts two exported ONNX policies (one per actor) and maps body/reference
sensor observations to per-joint quaternion targets at every control tick.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import (
    Commands,
    ControllerContext,
    InteractionBenchError,
    JointOrientation,
    Observation,
    SceneState,
)
from interactionbench.files import asset_path, fields, parse_json
from interactionbench.onnx_capture import capture_onnx

from .contract import ACTORS, OBSERVATION_SIZE, SENSORS, TIMESTEP_NS, check_actor_model

# Written by export_policies.py beside the policies it exports.
EXPORT_MANIFEST = "export.json"
EXPORT_SCHEMA = "interactionbench.salsa-policy-export.v1"
_EXPORT_FIELDS = (
    "schema",
    "exporter",
    "upstream",
    "environment",
    "opset",
    "policy_mapping",
    "policies",
    "verification",
)


def export_lineage(policy: Path, sha256: str) -> dict[str, Any] | None:
    """The export record of a policy file, checked against the bytes that were loaded.

    Returns None when the policy folder has no export manifest, as for policies exported
    before the manifest existed; nothing is inferred for them. A manifest that does not
    list the file, or lists different bytes for it, is an error.
    """
    manifest = policy.parent / EXPORT_MANIFEST
    if not manifest.is_file():
        return None
    try:
        data = manifest.read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise InteractionBenchError(f"Cannot read {manifest}: {error}") from error
    spec = fields(parse_json(text, str(manifest)), "salsa policy export", required=_EXPORT_FIELDS)
    if spec["schema"] != EXPORT_SCHEMA:
        raise InteractionBenchError(f"{manifest} must use schema {EXPORT_SCHEMA}")
    policies = spec["policies"]
    if not isinstance(policies, dict):
        raise InteractionBenchError(f"{manifest}: policies must be an object")
    matches = [
        policy_id
        for policy_id, record in policies.items()
        if isinstance(record, dict) and record.get("file") == policy.name
    ]
    if len(matches) != 1:
        raise InteractionBenchError(f"{manifest} does not list {policy.name} exactly once")
    (policy_id,) = matches
    record = fields(policies[policy_id], f"export of {policy.name}", required=("file", "sha256"))
    if record["sha256"] != sha256:
        raise InteractionBenchError(
            f"{policy.name} differs from the file recorded by its export manifest"
        )
    return {
        "manifest": EXPORT_MANIFEST,
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "policy_id": policy_id,
        "exporter": spec["exporter"],
        "upstream": spec["upstream"],
        "environment": spec["environment"],
        "opset": spec["opset"],
        "verification": spec["verification"],
    }


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------


def _quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of WXYZ quaternions, broadcast over leading axes."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _axis_angle_quaternion(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map: axis-angle vectors (..., 3) -> unit WXYZ quaternions."""
    half = 0.5 * np.linalg.norm(rotvec, axis=-1, keepdims=True)
    # np.sinc(x) = sin(pi x)/(pi x) avoids singularity at zero.
    return np.concatenate((np.cos(half), rotvec * 0.5 * np.sinc(half / np.pi)), axis=-1)


def residual_orientations(reference: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Apply policy action as R_ref @ exp(action) for each joint row."""
    norms = np.linalg.norm(reference, axis=-1, keepdims=True)
    if not np.all(np.abs(norms - 1.0) <= 1e-3):
        raise InteractionBenchError("reference_orientation must contain unit quaternions")
    result = _quaternion_multiply(reference / norms, _axis_angle_quaternion(action))
    return np.asarray(result / np.linalg.norm(result, axis=-1, keepdims=True))


class NativeSalsaController:
    """Run the two exported ONNX policies and return one target orientation per joint."""

    period_ticks = 1

    def __init__(self, context: ControllerContext, settings: dict[str, Any]) -> None:
        fields(settings, "native salsa controller settings", required=("policies",))
        policies = fields(settings["policies"], "policies", required=ACTORS)
        if not context.actor_ids or not set(context.actor_ids) <= set(ACTORS):
            raise InteractionBenchError(f"native salsa controls only {ACTORS}")
        if context.timestep_ns != TIMESTEP_NS:
            raise InteractionBenchError(f"native salsa requires timestep_ns={TIMESTEP_NS}")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise InteractionBenchError("native salsa controller requires onnxruntime") from error

        self._actors: dict[str, tuple[Any, tuple[str, ...]]] = {}
        self.provenance: dict[str, Any] = {
            "onnxruntime": ort.__version__,
            "policies": {},
            "period_ticks": self.period_ticks,
            "action_semantics": "residual axis-angle on the reference orientation",
        }
        for actor in context.actor_ids:
            model = context.models.get(actor)
            if model is None:
                raise InteractionBenchError(f"Missing model for {actor}")
            count = check_actor_model(actor, model)
            path = asset_path(context.directory, policies[actor], f"policies.{actor}")
            if not path.is_file():
                raise InteractionBenchError(f"Missing policy file: {path}")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            try:
                # The runtime loads the captured bytes; later file edits cannot change them.
                captured = capture_onnx(path)
                session = ort.InferenceSession(
                    captured.model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
                )
            except Exception as error:
                raise InteractionBenchError(f"Cannot load policy {path}: {error}") from error
            identity = captured.identity
            lineage = export_lineage(path, identity["sha256"])
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise InteractionBenchError(
                    f"{path.name} must have one observation input and one action output"
                )
            for tensor, name, size in (
                (inputs[0], "obs", OBSERVATION_SIZE),
                (outputs[0], "action", 3 * count),
            ):
                shape = tensor.shape
                if (
                    tensor.name != name
                    or tensor.type != "tensor(float)"
                    or not isinstance(shape, (list, tuple))
                    or len(shape) != 2
                    or type(shape[1]) is not int
                    or shape[1] != size
                    or (type(shape[0]) is int and shape[0] < 1)
                ):
                    raise InteractionBenchError(
                        f"{path.name} must have {name}: float[batch, {size}], "
                        f"got {tensor.name}: {tensor.type}{shape}"
                    )
            names = tuple(joint.name for joint in model.joints)
            self._actors[actor] = (session, names)
            self.provenance["policies"][actor] = {
                "path": policies[actor],
                "sha256": identity["sha256"],
                "identity": identity,
                "providers": list(session.get_providers()),
                "export": lineage,
            }

    def _inputs(self, state: SceneState, actor: str) -> tuple[np.ndarray, np.ndarray]:
        sample = state.actors.get(actor)
        if sample is None:
            raise InteractionBenchError(f"Scene state is missing {actor}")
        sensors = sample.sensors
        if not set(SENSORS) <= set(sensors):
            raise InteractionBenchError(f"{actor} state needs sensors {SENSORS}")
        observation = np.asarray(sensors["policy_observation"], dtype=np.float32)
        reference = np.asarray(sensors["reference_orientation"], dtype=np.float64)
        count = len(self._actors[actor][1])
        if observation.shape != (OBSERVATION_SIZE,) or reference.shape != (4 * count,):
            raise InteractionBenchError(f"{actor} sensors have unexpected sizes")
        if not (np.isfinite(observation).all() and np.isfinite(reference).all()):
            raise InteractionBenchError(f"{actor} sensors are nonfinite")
        return observation, reference.reshape(count, 4)

    def reset(self, state: SceneState) -> None:
        """Stateless policies; validate the first observation on reset."""
        for actor in self._actors:
            self._inputs(state, actor)

    def step(self, observation: Observation) -> Commands:
        commands: dict[str, dict[str, JointOrientation]] = {}
        for actor, (session, names) in self._actors.items():
            obs, reference = self._inputs(observation.state, actor)
            (action,) = session.run(["action"], {"obs": obs[None, :]})
            action = np.asarray(action, dtype=np.float64).reshape(-1)
            if action.shape != (3 * len(names),) or not np.isfinite(action).all():
                raise InteractionBenchError(f"{actor} policy produced an invalid action")
            targets = residual_orientations(reference, action.reshape(-1, 3))
            commands[actor] = {
                name: JointOrientation((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                for name, q in zip(names, targets, strict=True)
            }
        return commands
