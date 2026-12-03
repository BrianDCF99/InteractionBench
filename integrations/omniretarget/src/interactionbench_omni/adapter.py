"""OmniRetarget adapter: subprocess bridge to the holosoma InteractionMeshRetargeter.

Source format
-------------
Reads ``interactionbench.joint-motion.v1`` from ``request.source``.  Each actor
entry must supply ``joints`` (list of lowercase source-body names that map 1-to-1
onto all 22 SMPLX_DEMO_JOINTS via SOURCE_TO_SMPLX in the worker), and ``positions``
((T, J, 3) world-frame metres, Z-up).  ``rotations_wxyz`` must be present but is
ignored; it is kept so the same source file works with GMR.

Required settings
-----------------
``venv_python``    Path to the Python interpreter inside the isolated solver environment.
``holosoma_root``  Path to the pinned patched holosoma checkout
                   (commit b739a6cb, patch applied; ``src/holosoma_retargeting``
                   must exist under this root).
``source_model``   Path to the paired source-actor MuJoCo XML used for
                   stature measurement via collision-geometry extent at qpos0.
                   Both actors must share one model (the solver uses a shared
                   stature average).
``actor_prefixes`` JSON object mapping each actor-id to the body-name prefix in
                   the source model XML that identifies that actor's collision
                   geoms (e.g. ``{"a": "p1_", "b": "p2_"}``).

Optional settings
-----------------
``timeout_s``      Subprocess wall-clock limit in seconds (default 3600). Must be a
                   finite positive number.

Target model checks
-------------------
Every actor model must have ``nq == 36`` and the 29 canonical G1 hinge joints in
qpos-address order (``_G1_HINGE_JOINTS``). The worker additionally checks that each
named joint has the same qpos address and axis in the upstream solver model and reads
joint limits from the compiled model, so XML units and defaults are honoured.

Provenance and diagnostics
--------------------------
The returned Reference carries provenance ``details`` with the worker's result
document (normalization, per-actor bounds audit, solver parameters, timing), the
expected and verified holosoma revision, the compatibility patch hash, and the
worker script hash. Worker progress is forwarded to stderr so the CLI's stdout stays
machine-readable.

Failure behaviour
-----------------
Any bad setting, missing/wrong source schema, actor count != 2, layout mismatch,
subprocess error, non-finite qpos, malformed worker result, or unexpected holosoma
revision raises InteractionBenchError with a descriptive message.

Solver isolation
----------------
All holosoma/cvxpy/scipy imports run inside the venv subprocess.  No holosoma
types are imported in this process.  The venv must contain:
  mujoco, numpy, scipy, cvxpy (with CLARABEL), and the holosoma package.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from interactionbench.api import InteractionBenchError, RetargetRequest
from interactionbench.files import fields, file_hash, git_revision, integer, parse_json, read_json
from interactionbench.reference import REFERENCE_SCHEMA, Reference, parse_reference

_SOURCE_SCHEMA = "interactionbench.joint-motion.v1"
_EXPECTED_NQ = 36  # freejoint(7) + 29 G1 hinges
_WORKER = Path(__file__).with_name("worker.py")
_PATCH = Path(__file__).with_name("holosoma-joint-type-compat.patch")
PROTOCOL_VERSION = 2
UPSTREAM_COMMIT = "b739a6cb7b1f8b9918669f8f776edb1855bfda1a"
UPSTREAM_REPOSITORY = "https://github.com/amazon-far/holosoma"
_RESULT_STATUSES = ("ok", "failed", "fatal")

# Canonical G1 hinge joint names in qposadr order (addresses 7-35).
# Verified against g1_29dof.xml (upstream) and production g1.xml target models.
_G1_HINGE_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
assert len(_G1_HINGE_JOINTS) == 29  # sanity


def _positions(value: Any, count: int, actor: str) -> tuple[list[str], np.ndarray]:
    item = fields(value, actor, required=("joints", "positions", "rotations_wxyz"))
    joints = item["joints"]
    if (
        not isinstance(joints, list)
        or not joints
        or any(not isinstance(n, str) or not n for n in joints)
        or len(set(joints)) != len(joints)
    ):
        raise InteractionBenchError(f"Invalid joint names for {actor}")
    try:
        pos = np.asarray(item["positions"], dtype=float)
    except (TypeError, ValueError, OverflowError) as err:
        raise InteractionBenchError(f"Invalid positions for {actor}") from err
    if pos.shape != (count, len(joints), 3) or not np.isfinite(pos).all():
        raise InteractionBenchError(f"Positions for {actor} must be finite ({count}, J, 3)")
    return list(joints), pos


def _timeout(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise InteractionBenchError("OmniRetarget: timeout_s must be a finite positive number")
    return float(value)


def applied_diff_sha256(root: Path) -> str | None:
    """Hash of the uncommitted changes in a checkout, i.e. the patch actually applied."""
    import hashlib

    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(root), "diff", "HEAD", "--binary"],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return hashlib.sha256(completed.stdout).hexdigest()


def check_layout(actor_id: str, model_path: Path, nq: int) -> None:
    """Reject target models whose hinge joints differ from the canonical G1 layout."""
    try:
        import mujoco as _mj
    except ImportError as err:
        raise InteractionBenchError(
            f"OmniRetarget: mujoco required for model validation: {err}"
        ) from err
    if nq != _EXPECTED_NQ:
        raise InteractionBenchError(
            f"OmniRetarget: actor {actor_id!r} model nq={nq}, expected {_EXPECTED_NQ}"
        )
    try:
        compiled = _mj.MjModel.from_xml_path(str(model_path))
    except Exception as err:
        raise InteractionBenchError(
            f"OmniRetarget: actor {actor_id!r} model could not be loaded: {err}"
        ) from err
    hinge_joints = []
    for jid in range(compiled.njnt):
        if int(compiled.jnt_type[jid]) == int(_mj.mjtJoint.mjJNT_HINGE):
            jname = _mj.mj_id2name(compiled, _mj.mjtObj.mjOBJ_JOINT, jid) or ""
            hinge_joints.append((jname, int(compiled.jnt_qposadr[jid])))
    actual_names = tuple(n for n, _ in sorted(hinge_joints, key=lambda x: x[1]))
    if actual_names != _G1_HINGE_JOINTS:
        mismatches = [
            f"[{i}] {a!r} vs expected {e!r}"
            for i, (a, e) in enumerate(zip(actual_names, _G1_HINGE_JOINTS, strict=False))
            if a != e
        ]
        raise InteractionBenchError(
            f"OmniRetarget: actor {actor_id!r} model hinge joint layout does not match "
            f"G1 canonical order. nq={nq} but joint names differ: "
            + (
                ", ".join(mismatches)
                if mismatches
                else f"count {len(actual_names)} vs {len(_G1_HINGE_JOINTS)}"
            )
        )


def _read_result(
    work_dir: Path, actor_ids: list[str], frames: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Validate the worker's result documents before trusting any number in them."""
    result_json_path = work_dir / "result.json"
    if not result_json_path.exists():
        raise InteractionBenchError("OmniRetarget: worker did not produce result.json")
    try:
        meta = parse_json(result_json_path.read_text(encoding="utf-8"), "OmniRetarget result.json")
    except (OSError, UnicodeError, json.JSONDecodeError) as err:
        raise InteractionBenchError(f"OmniRetarget: result.json malformed: {err}") from err
    status = meta.get("status") if isinstance(meta, dict) else None
    if status not in _RESULT_STATUSES:
        raise InteractionBenchError(
            f"OmniRetarget: worker result status {status!r} is not one of {_RESULT_STATUSES}"
        )
    if meta["status"] == "fatal":
        raise InteractionBenchError(f"OmniRetarget: worker fatal: {meta.get('error', '?')}")
    if meta.get("protocol_version") != PROTOCOL_VERSION:
        raise InteractionBenchError(
            f"OmniRetarget: worker answered protocol {meta.get('protocol_version')!r}, "
            f"expected {PROTOCOL_VERSION}"
        )
    actor_errors = meta.get("actor_errors")
    if not isinstance(actor_errors, dict):
        raise InteractionBenchError("OmniRetarget: worker result lacks an actor_errors object")
    if actor_errors or meta["status"] != "ok":
        raise InteractionBenchError(
            f"OmniRetarget: solver failed for {sorted(actor_errors)}: {actor_errors}"
        )
    if meta.get("patch_verified") is not True:
        raise InteractionBenchError(
            "OmniRetarget: worker did not verify the holosoma joint-type compatibility patch"
        )
    if meta.get("actor_ids") != actor_ids:
        raise InteractionBenchError("OmniRetarget: worker result names different actors")

    result_npz_path = work_dir / "result.npz"
    if not result_npz_path.exists():
        raise InteractionBenchError("OmniRetarget: worker did not produce result.npz")
    solved: dict[str, np.ndarray] = {}
    try:
        with np.load(str(result_npz_path), allow_pickle=False) as npz:
            for i, actor_id in enumerate(actor_ids):
                if f"qpos_{i}" not in npz.files:
                    raise InteractionBenchError(
                        f"OmniRetarget: worker missing qpos for actor {actor_id!r}"
                    )
                solved[actor_id] = np.array(npz[f"qpos_{i}"], dtype=float, copy=True)
    except (OSError, ValueError, TypeError, EOFError, KeyError, BadZipFile) as err:
        raise InteractionBenchError(f"OmniRetarget: result.npz unreadable: {err}") from err
    for actor_id, qpos in solved.items():
        if qpos.shape != (frames, _EXPECTED_NQ):
            raise InteractionBenchError(
                f"OmniRetarget: actor {actor_id!r} qpos shape {qpos.shape} "
                f"!= ({frames}, {_EXPECTED_NQ})"
            )
        if not np.isfinite(qpos).all():
            raise InteractionBenchError(
                f"OmniRetarget: actor {actor_id!r} has non-finite qpos values"
            )
    return meta, solved


def prepare(request: RetargetRequest, settings: dict[str, Any], root: Path) -> Reference:
    """Retarget source SMPLX joint motion to G1 robots via the holosoma SQP solver."""
    fields(
        settings,
        "OmniRetarget settings",
        required=("venv_python", "holosoma_root", "source_model", "actor_prefixes"),
        optional=("timeout_s",),
    )

    for key in ("venv_python", "holosoma_root", "source_model"):
        if not isinstance(settings[key], str) or not settings[key]:
            raise InteractionBenchError(f"OmniRetarget: {key} must be a nonempty path")
    # Preserve the interpreter symlink so Python locates its virtual environment.
    venv_python = root / settings["venv_python"]
    holosoma_root = root / settings["holosoma_root"]
    source_model = root / settings["source_model"]
    actor_prefixes = settings["actor_prefixes"]
    timeout_s = _timeout(settings.get("timeout_s", 3600))

    if not venv_python.is_file():
        raise InteractionBenchError(f"OmniRetarget: venv_python not found: {venv_python}")
    if not holosoma_root.is_dir():
        raise InteractionBenchError(f"OmniRetarget: holosoma_root not found: {holosoma_root}")
    if not source_model.is_file():
        raise InteractionBenchError(f"OmniRetarget: source_model not found: {source_model}")
    if not isinstance(actor_prefixes, dict) or not actor_prefixes:
        raise InteractionBenchError("OmniRetarget: actor_prefixes must be a non-empty object")
    for actor_id, prefix in actor_prefixes.items():
        if not isinstance(actor_id, str) or not isinstance(prefix, str):
            raise InteractionBenchError("OmniRetarget: actor_prefixes must map strings to strings")

    verified_revision = git_revision(holosoma_root)
    if verified_revision is not None and verified_revision != UPSTREAM_COMMIT:
        raise InteractionBenchError(
            f"OmniRetarget: holosoma_root is at revision {verified_revision}, "
            f"expected {UPSTREAM_COMMIT}"
        )

    # Validate source file
    source = read_json(request.source)
    source = fields(source, "OmniRetarget source", required=("schema", "times_ns", "actors"))
    if source["schema"] != _SOURCE_SCHEMA:
        raise InteractionBenchError(f"OmniRetarget: expected source schema {_SOURCE_SCHEMA!r}")
    if not isinstance(source["times_ns"], list) or not source["times_ns"]:
        raise InteractionBenchError("OmniRetarget: source needs at least one timestamp")
    times_ns = tuple(integer(t, "source timestamp", 0) for t in source["times_ns"])
    if times_ns[0] != 0 or any(a >= b for a, b in pairwise(times_ns)):
        raise InteractionBenchError(
            "OmniRetarget: source timestamps must start at zero and increase"
        )

    actor_ids = list(request.models)
    if len(actor_ids) != 2:
        raise InteractionBenchError(
            f"OmniRetarget: exactly 2 actors required, got {len(actor_ids)}"
        )
    missing_prefix = [a for a in actor_ids if a not in actor_prefixes]
    if missing_prefix:
        raise InteractionBenchError(
            f"OmniRetarget: actor_prefixes missing entries for: {missing_prefix}"
        )
    if not isinstance(source["actors"], dict) or set(source["actors"]) != set(actor_ids):
        raise InteractionBenchError(
            "OmniRetarget: source actors must match configured actors exactly"
        )

    for actor_id, model in request.models.items():
        check_layout(actor_id, model.path, model.nq)

    T = len(times_ns)
    actor_joint_names: list[str] | None = None
    actor_positions: dict[str, np.ndarray] = {}
    for actor_id in actor_ids:
        joint_names, pos = _positions(source["actors"][actor_id], T, actor_id)
        if actor_joint_names is None:
            actor_joint_names = joint_names
        elif actor_joint_names != joint_names:
            raise InteractionBenchError("OmniRetarget: all actors must share the same joint layout")
        actor_positions[actor_id] = pos
    assert actor_joint_names is not None

    upstream_model = (
        holosoma_root / "src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml"
    ).resolve()
    times_s = np.array(times_ns, dtype=np.float64) / 1e9
    work_dir = Path(tempfile.mkdtemp(prefix="omni_retarget_"))
    try:
        req_json = {
            "protocol_version": PROTOCOL_VERSION,
            "actor_ids": actor_ids,
            "actor_prefixes": {a: actor_prefixes[a] for a in actor_ids},
            "source_model_path": str(source_model.resolve()),
            "upstream_model_path": str(upstream_model),
            "physical_model_paths": {a: str(request.models[a].path.resolve()) for a in actor_ids},
            "holosoma_root": str(holosoma_root.resolve()),
            "channel_joint_names": actor_joint_names,
            "upstream_commit": UPSTREAM_COMMIT,
        }
        (work_dir / "request.json").write_text(json.dumps(req_json, indent=2))

        npz_kwargs: dict[str, Any] = {"times": times_s}
        for i, actor_id in enumerate(actor_ids):
            npz_kwargs[f"positions_{i}"] = actor_positions[actor_id]
        np.savez_compressed(str(work_dir / "request.npz"), **npz_kwargs)

        try:
            proc = subprocess.run(
                [str(venv_python), str(_WORKER), "--work-dir", str(work_dir)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as err:
            raise InteractionBenchError(
                f"OmniRetarget: worker timed out after {timeout_s}s"
            ) from err
        except OSError as err:
            raise InteractionBenchError(
                f"OmniRetarget: could not start worker subprocess: {err}"
            ) from err

        # Diagnostics never touch stdout: the CLI prints its summary there.
        for line in (proc.stdout or "").splitlines():
            print(f"[omni_worker stdout] {line}", file=sys.stderr, flush=True)
        for line in (proc.stderr or "").splitlines():
            print(f"[omni_worker] {line}", file=sys.stderr, flush=True)

        if proc.returncode not in (0, 1) and not (work_dir / "result.json").exists():
            raise InteractionBenchError(
                f"OmniRetarget: worker fatal error (exit {proc.returncode}): "
                f"{(proc.stderr or '')[-800:]}"
            )
        try:
            meta, solved_qpos = _read_result(work_dir, actor_ids, T)
        except InteractionBenchError as error:
            # The work directory is deleted below; keep the worker's own account in the
            # error so it reaches the attempt's diagnostics log.
            result_json = work_dir / "result.json"
            if result_json.is_file():
                error.add_note(f"OmniRetarget worker result.json:\n{result_json.read_text()}")
            if proc.stderr:
                error.add_note(f"OmniRetarget worker stderr (tail):\n{proc.stderr[-4000:]}")
            raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    try:
        import mujoco as _mj
    except ImportError as err:  # pragma: no cover - layout check already needed it
        raise InteractionBenchError(f"OmniRetarget: mujoco required: {err}") from err
    tracks: dict[str, Any] = {}
    for actor_id, model in request.models.items():
        mjmodel = _mj.MjModel.from_xml_path(str(model.path))
        qpos = solved_qpos[actor_id]
        velocity = np.zeros((T, model.nv))
        for i, (a, b) in enumerate(pairwise(times_ns)):
            _mj.mj_differentiatePos(mjmodel, velocity[i], (b - a) / 1e9, qpos[i], qpos[i + 1])
        tracks[actor_id] = {
            "model_sha256": model.fingerprint,
            "qpos": [row.tolist() for row in qpos],
            "qvel": velocity.tolist(),
        }

    provenance = {
        "solver": "holosoma InteractionMeshRetargeter",
        "method": "two independent SQP solves sharing one stature normalization",
        "upstream": {
            "repository": UPSTREAM_REPOSITORY,
            "expected_revision": UPSTREAM_COMMIT,
            "verified_revision": verified_revision,
            "revision_check": "git" if verified_revision is not None else "unavailable",
            "patch": _PATCH.name,
            "patch_sha256": file_hash(_PATCH),
            "applied_diff_sha256": applied_diff_sha256(holosoma_root),
            "patch_verified_at_runtime": True,
        },
        "worker_sha256": file_hash(_WORKER),
        "protocol_version": PROTOCOL_VERSION,
        "settings": {
            "venv_python": settings["venv_python"],
            "holosoma_root": settings["holosoma_root"],
            "source_model": settings["source_model"],
            "source_model_sha256": file_hash(source_model),
            "actor_prefixes": {a: actor_prefixes[a] for a in actor_ids},
            "timeout_s": timeout_s,
        },
        "upstream_model_sha256": file_hash(upstream_model) if upstream_model.is_file() else None,
        "worker_result": meta,
    }
    return parse_reference(
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": list(times_ns),
            "actors": tracks,
            "provenance": provenance,
        },
        request.models,
    )
