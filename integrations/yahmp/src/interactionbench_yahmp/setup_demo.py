"""Generate a single-G1 setup from a released, retargeted YAHMP motion."""

import argparse
import hashlib
import io
import math
from pathlib import Path

import mujoco
import numpy as np

from interactionbench.api import InteractionBenchError
from interactionbench.files import asset_path, write_json
from interactionbench.mujoco_simulation import describe_model
from interactionbench.plugins import code_identity
from interactionbench.reference import PROVENANCE_SCHEMA, REFERENCE_SCHEMA
from interactionbench.setup import SETUP_SCHEMA, identifier

SIMULATION_STEP_NS = 5_000_000


def setup(root: Path, motion: Path, model: str, policy: str, name: str | None = None) -> Path:
    root = root.resolve()
    model_path = asset_path(root, model, "G1 model")
    policy_path = asset_path(root, policy, "YAHMP policy")
    if not policy_path.is_file():
        raise InteractionBenchError(f"Missing YAHMP policy: {policy_path}")
    if name is not None:
        name = identifier(name, "Demo name")
    reference = root / (f"{name}-reference.json" if name else "reference.json")
    setup_file = root / (f"{name}.json" if name else "setup.json")
    for path in (reference, setup_file):
        if path.exists():
            raise InteractionBenchError(f"Output already exists: {path}")

    native = mujoco.MjModel.from_xml_path(str(model_path))
    if (
        (native.nq, native.nv, native.njnt, native.nu) != (36, 35, 30, 29)
        or int(native.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE)
        or native.body(int(native.jnt_bodyid[0])).name != "pelvis"
        or any(int(kind) != int(mujoco.mjtJoint.mjJNT_HINGE) for kind in native.jnt_type[1:])
    ):
        raise InteractionBenchError(
            "The demo needs a torque-actuated 29-joint G1 with a free pelvis"
        )

    target = describe_model(mujoco, model_path, native)
    fingerprint = target.fingerprint
    if len(target.joints) != 29:
        raise InteractionBenchError("Every G1 hinge must have one unit-gear torque motor")

    motion_bytes = motion.read_bytes()
    with np.load(io.BytesIO(motion_bytes), allow_pickle=False) as arrays:
        fps_values = np.asarray(arrays["fps"], dtype=float).reshape(-1)
        positions = np.asarray(arrays["root_pos"], dtype=float)
        orientations = np.asarray(arrays["root_quat_w"], dtype=float)
        joints = np.asarray(arrays["joint_pos"], dtype=float)

    if fps_values.shape != (1,) or not math.isfinite(fps_values[0]) or fps_values[0] <= 0:
        raise InteractionBenchError("Motion fps must be a positive finite scalar")
    fps = float(fps_values[0])
    frames = len(positions)
    if (
        frames < 2
        or positions.shape != (frames, 3)
        or orientations.shape != (frames, 4)
        or joints.shape != (frames, 29)
        or not all(np.isfinite(array).all() for array in (positions, orientations, joints))
    ):
        raise InteractionBenchError("Expected finite root poses and 29 joint angles per frame")
    norms = np.linalg.norm(orientations, axis=1)
    if np.any(norms < 1e-8):
        raise InteractionBenchError("Motion includes a zero-length root quaternion")
    qpos = np.column_stack((positions, orientations / norms[:, None], joints))
    qvel = np.empty((frames, native.nv))
    times_ns = [round(frame * 1e9 / fps) for frame in range(frames)]
    for frame, velocity in enumerate(qvel):
        first, last = max(0, frame - 1), min(frames - 1, frame + 1)
        elapsed = (times_ns[last] - times_ns[first]) / 1e9
        if elapsed <= 0:
            raise InteractionBenchError("Motion has repeated timestamps")
        mujoco.mj_differentiatePos(native, velocity, elapsed, qpos[first], qpos[last])
    ticks = times_ns[-1] // SIMULATION_STEP_NS
    if ticks < 1:
        raise InteractionBenchError("Motion is shorter than one simulation tick")

    write_json(
        reference,
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": times_ns,
            "actors": {
                "g1": {
                    "model_sha256": fingerprint,
                    "qpos": qpos.tolist(),
                    "qvel": qvel.tolist(),
                }
            },
            "provenance": {
                "schema": PROVENANCE_SCHEMA,
                "kind": "converted",
                "source": {
                    "name": motion.name,
                    "sha256": hashlib.sha256(motion_bytes).hexdigest(),
                },
                "converter": {
                    "name": "interactionbench_yahmp.setup_demo",
                    "identity": code_identity("interactionbench_yahmp.setup_demo"),
                    "arrays": ["fps", "root_pos", "root_quat_w", "joint_pos"],
                    "fps": fps,
                    "frames": frames,
                    "velocities": "central differences via mj_differentiatePos",
                    "quaternions": "normalized root_quat_w",
                },
                "targets": {"g1": fingerprint},
                "target_model": {"path": model, "sha256": fingerprint},
            },
        },
    )
    write_json(
        setup_file,
        {
            "schema": SETUP_SCHEMA,
            "actors": {"g1": {"model": model}},
            "controller": {"name": "yahmp", "settings": {"model": policy}},
            "grouping": "per_actor",
            "reference": reference.name,
            "simulation": {"timestep_ns": SIMULATION_STEP_NS, "ticks": ticks, "sample_every": 4},
        },
    )
    return setup_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", required=True, help="MJCF path relative to the setup")
    parser.add_argument("--policy", required=True, help="ONNX path relative to the setup")
    parser.add_argument("--name", help="Prefix used for the generated setup and reference files")
    args = parser.parse_args()
    try:
        print(setup(args.directory, args.motion, args.model, args.policy, args.name))
    except (InteractionBenchError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
