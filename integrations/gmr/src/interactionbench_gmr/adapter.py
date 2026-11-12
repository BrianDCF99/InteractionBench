"""Run an externally installed GMR solver for each target actor."""

from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import ExperimentError, RetargetRequest
from interactionbench.files import fields, file_hash, integer, read_json
from interactionbench.reference import REFERENCE_SCHEMA, Reference, parse_reference


def _human_track(value: Any, count: int, actor: str) -> tuple[tuple[str, ...], Any, Any]:
    item = fields(value, actor, required=("joints", "positions", "rotations_wxyz"))
    joints = item["joints"]
    if (
        not isinstance(joints, list)
        or not joints
        or any(not isinstance(name, str) or not name for name in joints)
        or len(set(joints)) != len(joints)
    ):
        raise ExperimentError(f"Invalid source joint names for {actor}")
    try:
        positions = np.asarray(item["positions"], dtype=float)
        rotations = np.asarray(item["rotations_wxyz"], dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ExperimentError(f"Invalid source transforms for {actor}") from error
    if positions.shape != (count, len(joints), 3) or rotations.shape != (count, len(joints), 4):
        raise ExperimentError(f"Source transforms for {actor} do not match joints and timestamps")
    if not np.isfinite(positions).all() or not np.allclose(
        np.linalg.norm(rotations, axis=-1), 1.0, rtol=0, atol=1e-5
    ):
        raise ExperimentError(f"Nonfinite positions or nonunit rotations for {actor}")
    return tuple(joints), positions, rotations


def prepare(request: RetargetRequest, settings: dict[str, Any], root: Path) -> Reference:
    """Consume synchronized world joint transforms and return target configurations."""
    import sys

    try:
        import mujoco
        from scipy.spatial.transform import Rotation

        with redirect_stdout(sys.stderr):
            from general_motion_retargeting import GeneralMotionRetargeting
    except ImportError as error:
        raise ExperimentError(
            f"Install the upstream GMR checkout and dependencies: {error}"
        ) from error

    fields(
        settings,
        "GMR settings",
        required=("robot",),
        optional=("human_format", "height_m", "rest_rotation_x_deg"),
    )
    if not isinstance(settings["robot"], str):
        raise ExperimentError("GMR robot must be an upstream model name")
    human_format = settings.get("human_format", "smplx")
    height = settings.get("height_m")
    degrees = settings.get("rest_rotation_x_deg", 0)
    if (
        not isinstance(human_format, str)
        or (height is not None and (type(height) not in (int, float) or not 0 < height < 10))
        or type(degrees) not in (int, float)
        or not -360 <= degrees <= 360
    ):
        raise ExperimentError("Invalid GMR format, source height or rest rotation")
    source = fields(
        read_json(request.source),
        "GMR source",
        required=("schema", "times_ns", "actors"),
    )
    if source["schema"] != "interactionbench.joint-motion.v1":
        raise ExperimentError("Expected interactionbench.joint-motion.v1")
    if not isinstance(source["times_ns"], list) or not source["times_ns"]:
        raise ExperimentError("GMR source needs timestamps")
    times = tuple(integer(t, "source time", 0) for t in source["times_ns"])
    if times[0] != 0 or any(a >= b for a, b in pairwise(times)):
        raise ExperimentError("GMR timestamps must start at zero and increase")
    actors = fields(source["actors"], "source actors", required=request.models)
    tracks = {}
    for name, model in request.models.items():
        joints, positions, quaternions = _human_track(actors[name], len(times), name)
        with redirect_stdout(sys.stderr):
            try:
                solver = GeneralMotionRetargeting(
                    src_human=human_format,
                    tgt_robot=settings["robot"],
                    actual_human_height=height,
                    verbose=False,
                )
            except (KeyError, ValueError, OSError) as error:
                raise ExperimentError(f"Cannot configure upstream GMR: {error}") from error
        if file_hash(Path(solver.xml_file)) != file_hash(model.path):
            raise ExperimentError(f"GMR and simulation must use the same robot XML for {name}")
        if degrees:
            rest = Rotation.from_euler("x", degrees, degrees=True)
            source_rotations = Rotation.from_quat(quaternions.reshape(-1, 4), scalar_first=True)
            quaternions = (
                (source_rotations * rest).as_quat(scalar_first=True).reshape(quaternions.shape)
            )
        poses = []
        for points, orientations in zip(positions, quaternions, strict=True):
            inputs = {
                joint: [point.copy(), orientation.copy()]
                for joint, point, orientation in zip(joints, points, orientations, strict=True)
            }
            try:
                output = solver.retarget(inputs)
            except (KeyError, ValueError, RuntimeError) as error:
                raise ExperimentError(f"GMR failed for {name}: {error}") from error
            poses.append(np.array(output, dtype=float))
        velocity = np.zeros((len(poses), model.nv))
        for i, (a, b) in enumerate(pairwise(times)):
            mujoco.mj_differentiatePos(
                solver.model, velocity[i], (b - a) / 1e9, poses[i], poses[i + 1]
            )
        tracks[name] = {
            "model_sha256": model.fingerprint,
            "qpos": [pose.tolist() for pose in poses],
            "qvel": velocity.tolist(),
        }
    return parse_reference(
        {"schema": REFERENCE_SCHEMA, "times_ns": times, "actors": tracks},
        request.models,
    )
