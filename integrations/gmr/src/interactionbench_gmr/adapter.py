"""Run an externally installed GMR solver for each target actor.

The solver works on its own copy of the robot model. The simulation actor may use a
different file, for example one with a physically motivated actuator profile, as long
as its controlled skeleton matches the solver model. The skeleton is every joint, in
order, with its type, coordinate addresses, body, axis and anchor, and every body that
carries a joint or is an ancestor of one, matched by name, with its parent and local
transform, plus the full rest configuration. Every non-free joint name, including hinge,
slide and ball joints, must match. A free root joint's label may differ when everything
else about it is identical, and the alias is recorded. Jointless bodies outside every
joint's ancestor chain, such as markers or
visual frames, cannot move the skeleton. Such bodies may exist in only one model. Bodies
present in both must still match. Actuators, inertia, collision geometry and limits are
physical properties and are not part of the check. Both model identities are recorded in
the reference provenance.

The upstream checkout's revision is checked before any solve. When the checkout is a Git
work tree, its HEAD must be the pinned ``UPSTREAM_COMMIT``; any other revision is
rejected. An unpacked checkout without ``.git`` cannot prove a revision, so the
provenance records the revision as unverified and identifies the code only by its
source hashes. The solver model is named by its path inside the upstream checkout and its
SHA-256, never by a machine-specific absolute path.
"""

import hashlib
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import InteractionBenchError, RetargetRequest
from interactionbench.files import (
    fields,
    file_hash,
    git_revision,
    integer,
    json_text,
    read_json,
)
from interactionbench.reference import REFERENCE_SCHEMA, Reference, parse_reference

UPSTREAM_COMMIT = "25f56db79ac411258b377b6d4ccba0c8ff3372ac"
_TOLERANCE = 1e-6
_FREE_JOINT = 0  # mujoco.mjtJoint.mjJNT_FREE
_JOINT_FIELDS = ("type", "qposadr", "dofadr", "body", "axis", "pos")
_BODY_FIELDS = ("parent", "pos", "quat")
COMPATIBILITY = (
    "controlled skeleton: all joints in order (type, addresses, body, axis, anchor; "
    "names except a free root label), every jointed body and ancestor by name "
    "(parent, local pos and quat), shared jointless bodies, and qpos0; jointless bodies "
    "off every joint chain may exist in one model only; actuation, inertia, geometry "
    "and limits may differ"
)


def kinematic_signature(path: Path) -> dict[str, Any]:
    """The kinematic tree of a compiled MJCF, without actuation or physical properties."""
    import mujoco

    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    except ValueError as error:
        raise InteractionBenchError(f"Cannot compile {path}: {error}") from error
    joints = [
        {
            "name": model.joint(j).name,
            "type": int(model.jnt_type[j]),
            "qposadr": int(model.jnt_qposadr[j]),
            "dofadr": int(model.jnt_dofadr[j]),
            "body": model.body(int(model.jnt_bodyid[j])).name,
            "axis": [float(v) for v in model.jnt_axis[j]],
            "pos": [float(v) for v in model.jnt_pos[j]],
        }
        for j in range(model.njnt)
    ]
    bodies = [
        {
            "name": model.body(b).name,
            "parent": model.body(int(model.body_parentid[b])).name,
            "parent_index": int(model.body_parentid[b]),
            "pos": [float(v) for v in model.body_pos[b]],
            "quat": [float(v) for v in model.body_quat[b]],
            "joints": int(model.body_jntnum[b]),
            "mocap": bool(model.body_mocapid[b] >= 0),
        }
        for b in range(model.nbody)
    ]
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "joints": joints,
        "bodies": bodies,
        "qpos0": [float(v) for v in model.qpos0],
    }


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


def signature_hash(signature: dict[str, Any]) -> str:
    return hashlib.sha256(json_text(_rounded(signature)).encode()).hexdigest()


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= _TOLERANCE
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[key], b[key]) for key in a)
    return bool(a == b)


def _joint_chain(signature: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    """Bodies that carry a joint, and all their ancestors up to the world, by name."""
    bodies = signature["bodies"]
    chain: set[int] = set()
    for index, body in enumerate(bodies):
        if not body["joints"]:
            continue
        while index not in chain:
            chain.add(index)
            if index == 0:
                break
            index = bodies[index]["parent_index"]
    named: dict[str, dict[str, Any]] = {}
    for index in sorted(chain):
        body = bodies[index]
        if not body["name"]:
            raise InteractionBenchError(f"{label} has an unnamed body on a joint chain: {index}")
        named[body["name"]] = {field: body[field] for field in _BODY_FIELDS}
    return named


def _off_chain(
    signature: dict[str, Any], chain: dict[str, Any], other: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Jointless bodies off every joint chain: those named in the other model, and extras."""
    other_names = {body["name"] for body in other["bodies"] if body["name"]}
    shared: dict[str, dict[str, Any]] = {}
    extra: list[dict[str, Any]] = []
    for index, body in enumerate(signature["bodies"]):
        if body["name"] and body["name"] in chain:
            continue
        if body["name"] and body["name"] in other_names:
            shared[body["name"]] = {field: body[field] for field in _BODY_FIELDS}
        else:
            extra.append(
                {
                    "name": body["name"] or f"<unnamed body {index}>",
                    "parent": body["parent"],
                    "mocap": body["mocap"],
                }
            )
    return shared, extra


def check_kinematic_equivalence(solver_xml: Path, target_xml: Path, actor: str) -> dict[str, Any]:
    """Raise when the target actor's controlled skeleton differs from the solver model.

    Both files are only read. Returns both file identities, both full kinematic
    signatures, the hash of the compared skeleton, any free-root alias and the jointless
    off-chain bodies present in one model only.
    """
    solver = kinematic_signature(solver_xml)
    target = kinematic_signature(target_xml)

    def fail(message: str) -> InteractionBenchError:
        return InteractionBenchError(f"GMR solver model and {actor} model {message}")

    for key in ("nq", "nv"):
        if solver[key] != target[key]:
            raise fail(f"differ in {key}: {solver[key]} vs {target[key]}")
    if len(solver["joints"]) != len(target["joints"]):
        raise fail("have different joints counts")
    aliases: list[dict[str, Any]] = []
    for left, right in zip(solver["joints"], target["joints"], strict=True):
        if left["name"] != right["name"]:
            # Only a free root's label may differ; every other joint name (hinge, slide
            # and ball) identifies a control.
            if left["type"] != _FREE_JOINT or right["type"] != _FREE_JOINT:
                raise fail(f"order joints differently: {left['name']!r} vs {right['name']!r}")
            aliases.append(
                {
                    "type": "free",
                    "body": left["body"],
                    "qposadr": left["qposadr"],
                    "solver_name": left["name"],
                    "target_name": right["name"],
                }
            )
        for field in _JOINT_FIELDS:
            if not _same(left[field], right[field]):
                raise fail(
                    f"differ at joint {left['name']!r} {field}: {left[field]} vs {right[field]}"
                )

    solver_chain = _joint_chain(solver, "GMR solver model")
    target_chain = _joint_chain(target, f"{actor} model")
    if set(solver_chain) != set(target_chain):
        raise fail(
            "have different joint chains: "
            f"solver only {sorted(set(solver_chain) - set(target_chain))}, "
            f"{actor} only {sorted(set(target_chain) - set(solver_chain))}"
        )
    solver_shared, solver_extra = _off_chain(solver, solver_chain, target)
    target_shared, target_extra = _off_chain(target, target_chain, solver)
    for kind, left_bodies, right_bodies in (
        ("body", solver_chain, target_chain),
        ("jointless body", solver_shared, target_shared),
    ):
        for name, left in left_bodies.items():
            right = right_bodies.get(name)
            if right is None:
                raise fail(f"place {kind} {name!r} differently")
            for field in _BODY_FIELDS:
                if not _same(left[field], right[field]):
                    raise fail(
                        f"differ at {kind} {name!r} {field}: {left[field]} vs {right[field]}"
                    )
    if not _same(solver["qpos0"], target["qpos0"]):
        raise fail("have different qpos0")

    skeleton: dict[str, Any] = {
        "nq": target["nq"],
        "nv": target["nv"],
        "qpos0": target["qpos0"],
        "joints": [
            {**joint, "name": None if joint["type"] == _FREE_JOINT else joint["name"]}
            for joint in target["joints"]
        ],
        "bodies": target_chain,
    }
    solver_sha256, target_sha256 = file_hash(solver_xml), file_hash(target_xml)
    return {
        "solver_model_sha256": solver_sha256,
        "target_model_sha256": target_sha256,
        "byte_identical": solver_sha256 == target_sha256,
        "kinematic_signature_sha256": signature_hash(target),
        "solver_kinematic_signature_sha256": signature_hash(solver),
        "controlled_skeleton_sha256": signature_hash(skeleton),
        "free_joint_aliases": aliases,
        "solver_only_jointless_bodies": solver_extra,
        "target_only_jointless_bodies": target_extra,
    }


def _human_track(value: Any, count: int, actor: str) -> tuple[tuple[str, ...], Any, Any]:
    item = fields(value, actor, required=("joints", "positions", "rotations_wxyz"))
    joints = item["joints"]
    if (
        not isinstance(joints, list)
        or not joints
        or any(not isinstance(name, str) or not name for name in joints)
        or len(set(joints)) != len(joints)
    ):
        raise InteractionBenchError(f"Invalid source joint names for {actor}")
    try:
        positions = np.asarray(item["positions"], dtype=float)
        rotations = np.asarray(item["rotations_wxyz"], dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise InteractionBenchError(f"Invalid source transforms for {actor}") from error
    if positions.shape != (count, len(joints), 3) or rotations.shape != (count, len(joints), 4):
        raise InteractionBenchError(
            f"Source transforms for {actor} do not match joints and timestamps"
        )
    if not np.isfinite(positions).all() or not np.allclose(
        np.linalg.norm(rotations, axis=-1), 1.0, rtol=0, atol=1e-5
    ):
        raise InteractionBenchError(f"Nonfinite positions or nonunit rotations for {actor}")
    return tuple(joints), positions, rotations


def upstream_revision(root: Path) -> str | None:
    """The pinned revision when ``root`` is a Git checkout at it, else None if unknowable.

    Raises when ``root`` is a Git checkout at any other revision. Returns None for an
    unpacked tree without ``.git`` (or when Git cannot run), which cannot verify a
    revision; callers must then record the revision as unverified.
    """
    revision = git_revision(root)
    if revision is not None and revision != UPSTREAM_COMMIT:
        raise InteractionBenchError(
            f"GMR checkout is at revision {revision}, not the pinned {UPSTREAM_COMMIT}"
        )
    return revision


def solver_model_identity(solver_xml: Path, upstream_root: Path) -> dict[str, str]:
    """The solver model's path inside the upstream checkout and its SHA-256."""
    resolved = solver_xml.resolve()
    root = upstream_root.resolve()
    if not resolved.is_relative_to(root):
        raise InteractionBenchError(
            f"GMR solver model {solver_xml.name} is outside the upstream checkout, "
            "so it has no upstream-relative identity"
        )
    return {
        "path": resolved.relative_to(root).as_posix(),
        "relative_to": "upstream checkout",
        "sha256": file_hash(resolved),
    }


def prepare(request: RetargetRequest, settings: dict[str, Any], root: Path) -> Reference:
    """Consume synchronized world joint transforms and return target configurations."""
    import sys

    try:
        import mujoco
        from scipy.spatial.transform import Rotation

        with redirect_stdout(sys.stderr):
            import general_motion_retargeting
            from general_motion_retargeting import GeneralMotionRetargeting
    except ImportError as error:
        raise InteractionBenchError(
            f"Install the upstream GMR checkout and dependencies: {error}"
        ) from error
    gmr_root = Path(general_motion_retargeting.__file__).resolve().parent.parent
    verified_revision = upstream_revision(gmr_root)

    fields(
        settings,
        "GMR settings",
        required=("robot",),
        optional=("human_format", "height_m", "rest_rotation_x_deg"),
    )
    if not isinstance(settings["robot"], str):
        raise InteractionBenchError("GMR robot must be an upstream model name")
    human_format = settings.get("human_format", "smplx")
    height = settings.get("height_m")
    degrees = settings.get("rest_rotation_x_deg", 0)
    if (
        not isinstance(human_format, str)
        or (height is not None and (type(height) not in (int, float) or not 0 < height < 10))
        or type(degrees) not in (int, float)
        or not -360 <= degrees <= 360
    ):
        raise InteractionBenchError("Invalid GMR format, source height or rest rotation")
    source = fields(
        read_json(request.source),
        "GMR source",
        required=("schema", "times_ns", "actors"),
    )
    if source["schema"] != "interactionbench.joint-motion.v1":
        raise InteractionBenchError("Expected interactionbench.joint-motion.v1")
    if not isinstance(source["times_ns"], list) or not source["times_ns"]:
        raise InteractionBenchError("GMR source needs timestamps")
    times = tuple(integer(t, "source time", 0) for t in source["times_ns"])
    if times[0] != 0 or any(a >= b for a, b in pairwise(times)):
        raise InteractionBenchError("GMR timestamps must start at zero and increase")
    actors = fields(source["actors"], "source actors", required=request.models)
    tracks = {}
    model_identity: dict[str, Any] = {}
    solver_identity: dict[str, str] | None = None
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
                raise InteractionBenchError(f"Cannot configure upstream GMR: {error}") from error
        solver_xml = Path(solver.xml_file)
        solver_identity = solver_model_identity(solver_xml, gmr_root)
        model_identity[name] = check_kinematic_equivalence(solver_xml, model.path, name)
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
                raise InteractionBenchError(f"GMR failed for {name}: {error}") from error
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
    from interactionbench.plugins import package_identity

    provenance = {
        "solver": "general_motion_retargeting",
        "method": "independent per-actor IK on shared timestamps; "
        "velocities by mj_differentiatePos",
        "upstream": {
            "repository": "https://github.com/YanjieZe/GMR",
            "expected_revision": UPSTREAM_COMMIT,
            "verified_revision": verified_revision,
            # "git": HEAD equals the pin (a different HEAD is rejected before solving).
            # "unavailable": no .git, so the revision is unknown; the package source
            # hashes below are the only code identity.
            "revision_check": "git" if verified_revision is not None else "unavailable",
            "package": package_identity("general_motion_retargeting"),
        },
        "settings": {
            "robot": settings["robot"],
            "human_format": human_format,
            "height_m": height,
            "rest_rotation_x_deg": degrees,
        },
        "solver_model": solver_identity,
        "target_models": model_identity,
        "model_compatibility": COMPATIBILITY,
    }
    return parse_reference(
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": times,
            "actors": tracks,
            "provenance": provenance,
        },
        request.models,
    )
