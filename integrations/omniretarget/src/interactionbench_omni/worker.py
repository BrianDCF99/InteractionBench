"""OmniRetarget subprocess worker. Runs inside the isolated solver environment.

This script is launched by `adapter.prepare()` as a standalone process with the solver
environment's interpreter. It must stay importable without holosoma so that the limit
and protocol helpers can be tested from the production environment.

Upstream:               https://github.com/amazon-far/holosoma
Upstream pinned commit: b739a6cb7b1f8b9918669f8f776edb1855bfda1a
Compatibility patch:    holosoma-joint-type-compat.patch must be applied; checked per actor.
Solver:                 the worker does not choose or change the QP solver. The pinned
                        upstream ``interaction_mesh_retargeter.py`` calls ``cp.CLARABEL``
                        in both branches of its solve; its initial-step retry drops the
                        second-order-cone constraints and solves again with CLARABEL. It
                        does not fall back to OSQP or ECOS.

Protocol (version 2)
--------------------
Reads from --work-dir:
  request.json  protocol_version, actor_ids, actor_prefixes, source_model_path,
                upstream_model_path, physical_model_paths, holosoma_root,
                channel_joint_names
  request.npz   times (T,) seconds, positions_0 (T,J,3), positions_1 (T,J,3)

Writes to --work-dir:
  result.json   status, normalization, bounds, actor_meta, actor_errors, patch_verified
  result.npz    times (T,) seconds, copied unchanged from request.npz, and qpos_<i>
                (T,36) for each actor index i whose solve succeeded. It is written only
                when at least one actor succeeded.

Each ``actor_meta`` entry records ``phase`` (the phase that was running when the actor
finished or failed), ``completed_phases``, and ``patch_check``: ``passed`` when the
joint-type patch check ran to completion and found every hinge and slide column
active, ``failed`` when it ran and found an inactive column, ``incomplete`` when it
raised before finishing, and ``not_run`` when the actor failed before reaching it.
``patch_verified`` is true exactly when ``patch_check`` is ``passed``; the top-level
``patch_verified`` is true only when it is true for every actor. Any ordinary exception
in an actor's solve becomes a failed actor entry; KeyboardInterrupt and SystemExit are
not caught.

The request carries absolute local paths because the worker must open those files.
``result.json`` names files by logical identity instead: models by actor id and SHA-256,
and the upstream model by its path inside the holosoma checkout and SHA-256.

Exit codes:  0 = success; 1 = solver failure; 2 = fatal pre-solve error.
All human-readable progress goes to stderr. Nothing is written to stdout.

SOURCE_TO_SMPLX maps lowercase source joint names to SMPLX_DEMO_JOINTS.
All 22 SMPLX joints must be covered.  Unknown source names are rejected.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_VERSION = 2

SOURCE_TO_SMPLX: dict[str, str] = {
    "pelvis": "Pelvis",
    "left_hip": "L_Hip",
    "right_hip": "R_Hip",
    "spine1": "Spine1",
    "left_knee": "L_Knee",
    "right_knee": "R_Knee",
    "spine2": "Spine2",
    "left_ankle": "L_Ankle",
    "right_ankle": "R_Ankle",
    "spine3": "Spine3",
    "left_foot": "L_Foot",
    "right_foot": "R_Foot",
    "neck": "Neck",
    "left_collar": "L_Collar",
    "right_collar": "R_Collar",
    "head": "Head",
    "left_shoulder": "L_Shoulder",
    "right_shoulder": "R_Shoulder",
    "left_elbow": "L_Elbow",
    "right_elbow": "R_Elbow",
    "left_wrist": "L_Wrist",
    "right_wrist": "R_Wrist",
}

# G1 nominal design height, metres. Normalization scales the source to this height and
# the pinned upstream RobotConfig("g1").ROBOT_HEIGHT must agree (checked before solving).
_ROBOT_HEIGHT = 1.32
_ROBOT_HEIGHT_TOLERANCE = 1e-9
_ROBOT_DOF = 29  # G1 hinge DOF
_N_FLOATING = 7  # freejoint: 3 pos + 4 quat (wxyz)
_NQ_A = _N_FLOATING + _ROBOT_DOF  # 36
_UPSTREAM_COMMIT = "b739a6cb7b1f8b9918669f8f776edb1855bfda1a"


def _log(message: str) -> None:
    print(f"[omni_worker] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# sys.path setup
# ---------------------------------------------------------------------------


def _setup_holosoma_path(holosoma_root: str) -> None:
    root = Path(holosoma_root)
    pkg_root = root / "src" / "holosoma_retargeting"
    pkg_dir = pkg_root / "holosoma_retargeting"
    src_dir = pkg_dir / "src"
    for p in [str(pkg_root), str(pkg_dir), str(src_dir)]:
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Physical limit extraction from the compiled model
# ---------------------------------------------------------------------------


def _parse_physical_limits(xml_path: Path) -> dict[str, dict[str, Any]]:
    """Effective hinge limits of a compiled MuJoCo model.

    Compiling applies angle units, default classes, and includes, so the returned
    ranges are radians regardless of how the XML spelled them. Hinges without
    `limited` ranges contribute no bound.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    limits: dict[str, dict[str, Any]] = {}
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) != hinge:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if not name:
            continue
        if not bool(model.jnt_limited[joint]):
            continue
        limits[name] = {
            "range": (float(model.jnt_range[joint, 0]), float(model.jnt_range[joint, 1])),
            "axis": tuple(float(v) for v in model.jnt_axis[joint]),
            "qposadr": int(model.jnt_qposadr[joint]),
        }
    return limits


def _compute_bound_overrides(
    upstream_model: Any,
    physical_limits: dict[str, dict[str, Any]],
    existing_lb: dict[str, float],
    existing_ub: dict[str, float],
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    import mujoco

    merged_lb = {str(int(k)): float(v) for k, v in existing_lb.items()}
    merged_ub = {str(int(k)): float(v) for k, v in existing_ub.items()}
    audit: dict[str, dict[str, Any]] = {}

    for name, physical in physical_limits.items():
        phys_lo, phys_hi = physical["range"]
        phys_axis = physical["axis"]
        jid = mujoco.mj_name2id(upstream_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Physical joint {name!r} not found in upstream model")
        jtype = int(upstream_model.jnt_type[jid])
        if jtype != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"Joint {name!r} in upstream model has type {jtype}, expected hinge")
        ups_axis = tuple(float(upstream_model.jnt_axis[jid, k]) for k in range(3))
        if any(abs(phys_axis[k] - ups_axis[k]) > 1e-4 for k in range(3)):
            raise ValueError(
                f"Axis mismatch for {name!r}: physical={list(phys_axis)} upstream={list(ups_axis)}"
            )
        qposadr = int(upstream_model.jnt_qposadr[jid])
        if qposadr < _N_FLOATING or qposadr >= _NQ_A:
            raise ValueError(f"Joint {name!r} qposadr={qposadr} outside [{_N_FLOATING},{_NQ_A})")
        if physical["qposadr"] != qposadr:
            raise ValueError(
                f"Coordinate mismatch for {name!r}: physical qposadr={physical['qposadr']} "
                f"upstream qposadr={qposadr}"
            )
        key = str(qposadr)
        ups_lo = float(upstream_model.jnt_range[jid, 0])
        ups_hi = float(upstream_model.jnt_range[jid, 1])
        existing_lo = float(merged_lb.get(key, ups_lo))
        existing_hi = float(merged_ub.get(key, ups_hi))
        merged_lo = max(phys_lo, ups_lo, existing_lo)
        merged_hi = min(phys_hi, ups_hi, existing_hi)
        if merged_lo > merged_hi + 1e-9:
            raise ValueError(
                f"Empty joint limit intersection for {name!r}: "
                f"physical=[{phys_lo:.6f},{phys_hi:.6f}] upstream=[{ups_lo:.6f},{ups_hi:.6f}]"
            )
        merged_lb[key] = merged_lo
        merged_ub[key] = merged_hi
        audit[name] = {
            "qposadr": qposadr,
            "physical_range_rad": [phys_lo, phys_hi],
            "upstream_range_rad": [ups_lo, ups_hi],
            "merged_lb": merged_lo,
            "merged_ub": merged_hi,
            "lb_was_tightened": merged_lo > ups_lo + 1e-9,
            "ub_was_tightened": merged_hi < ups_hi - 1e-9,
        }

    return merged_lb, merged_ub, audit


# ---------------------------------------------------------------------------
# Source stature measurement from collision geoms at qpos0
# ---------------------------------------------------------------------------


def _measure_source_stature(source_model_path: str, actor_prefixes: list[str]) -> dict[str, Any]:
    import mujoco

    m = mujoco.MjModel.from_xml_path(source_model_path)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)

    heights = []
    per_actor_data = []
    for prefix in actor_prefixes:
        geom_extents = []
        for g in range(m.ngeom):
            gtype = int(m.geom_type[g])
            if gtype not in (2, 3):  # sphere=2, capsule=3
                continue
            body_id = int(m.geom_bodyid[g])
            body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if not body_name.startswith(prefix):
                continue
            size = m.geom_size[g]
            z_center = float(d.geom_xpos[g, 2])
            if gtype == 2:
                extent = float(size[0])
            else:
                local_z_world = d.geom_xmat[g].reshape(3, 3)[:, 2]
                extent = float(size[0]) + float(size[1]) * abs(float(local_z_world[2]))
            geom_extents.append((z_center - extent, z_center + extent))
        if not geom_extents:
            raise RuntimeError(
                f"No sphere/capsule geoms for prefix {prefix!r} in source model. "
                "Check source_model and actor_prefixes in settings."
            )
        z_min_geom = min(x[0] for x in geom_extents)
        z_max_geom = max(x[1] for x in geom_extents)
        h = z_max_geom - z_min_geom
        if h <= 0.3:
            raise RuntimeError(f"Implausible stature {h:.4f}m for prefix {prefix!r}")
        heights.append(h)
        per_actor_data.append(
            {
                "prefix": prefix,
                "z_min_geom": round(z_min_geom, 6),
                "z_max_geom": round(z_max_geom, 6),
                "height_m": round(h, 6),
                "n_geoms": len(geom_extents),
            }
        )

    shared = float(np.mean(heights))
    return {
        "actor_heights_m": heights,
        "shared_height_m": shared,
        "per_actor": per_actor_data,
        "method": "source_model_qpos0_collision_geom_vertical_extent",
    }


# ---------------------------------------------------------------------------
# Ground anchor grid
# ---------------------------------------------------------------------------


def _make_ground_points(
    actor_pelvis_xy: np.ndarray, margin: float = 2.0, size: int = 10
) -> np.ndarray:
    cx, cy = float(actor_pelvis_xy[0]), float(actor_pelvis_xy[1])
    xs = np.linspace(cx - margin, cx + margin, size)
    ys = np.linspace(cy - margin, cy + margin, size)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.flatten(), Y.flatten(), np.zeros(size * size)], axis=1)


# ---------------------------------------------------------------------------
# Initial yaw from hip axis
# ---------------------------------------------------------------------------


def _compute_initial_yaw_quat(
    frame0_joints: np.ndarray, demo_joints: list[str], actor_label: str
) -> tuple[np.ndarray, float]:
    l_hip_idx = demo_joints.index("L_Hip")
    r_hip_idx = demo_joints.index("R_Hip")
    l_hip_xy = frame0_joints[l_hip_idx, :2]
    r_hip_xy = frame0_joints[r_hip_idx, :2]
    left_axis_xy = l_hip_xy - r_hip_xy
    sep = float(np.linalg.norm(left_axis_xy))
    if sep < 0.02:
        raise RuntimeError(
            f"[{actor_label}] Degenerate hip XY separation at frame 0: {sep:.5f}m. "
            "Cannot initialize yaw from hip geometry."
        )
    lx, ly = float(left_axis_xy[0]), float(left_axis_xy[1])
    forward = np.array([ly, -lx, 0.0])
    forward /= np.linalg.norm(forward)
    yaw = float(np.arctan2(forward[1], forward[0]))
    wxyz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float64)
    wxyz /= np.linalg.norm(wxyz)
    return wxyz, yaw


# ---------------------------------------------------------------------------
# Source positions -> SMPLX_DEMO_JOINTS order
# ---------------------------------------------------------------------------


def _extract_smplx_positions(
    positions: np.ndarray, channel_joint_names: list[str], demo_joints: list[str]
) -> np.ndarray:
    for src_name in channel_joint_names:
        if src_name not in SOURCE_TO_SMPLX:
            raise ValueError(
                f"Source joint {src_name!r} not in SOURCE_TO_SMPLX. "
                "Update SOURCE_TO_SMPLX in worker.py."
            )
    mapped = {SOURCE_TO_SMPLX[n] for n in channel_joint_names}
    missing = set(demo_joints) - mapped
    if missing:
        raise ValueError(f"Source joints missing for SMPLX: {sorted(missing)}")

    smplx_to_src_idx: dict[str, int] = {
        SOURCE_TO_SMPLX[n]: i for i, n in enumerate(channel_joint_names)
    }
    T = positions.shape[0]
    out = np.zeros((T, len(demo_joints), 3), dtype=np.float64)
    for j, smplx_name in enumerate(demo_joints):
        out[:, j, :] = positions[:, smplx_to_src_idx[smplx_name], :]
    return out


# ---------------------------------------------------------------------------
# Shared pair normalization
# ---------------------------------------------------------------------------


def _compute_shared_normalization(
    stature: dict[str, Any],
    joints_a: np.ndarray,
    joints_b: np.ndarray,
    demo_joints: list[str],
) -> tuple[float, float]:
    l_foot_idx = demo_joints.index("L_Foot")
    r_foot_idx = demo_joints.index("R_Foot")
    all_foot_z = np.concatenate(
        [
            joints_a[:, l_foot_idx, 2],
            joints_a[:, r_foot_idx, 2],
            joints_b[:, l_foot_idx, 2],
            joints_b[:, r_foot_idx, 2],
        ]
    )
    z_min = float(all_foot_z.min())
    smpl_scale = _ROBOT_HEIGHT / stature["shared_height_m"]
    return z_min, smpl_scale


def _apply_normalization(joints: np.ndarray, z_min: float, scale: float) -> np.ndarray:
    out = joints.copy()
    out[:, :, 2] -= z_min
    return out * scale


# ---------------------------------------------------------------------------
# Task constants builder
# ---------------------------------------------------------------------------


def _build_task_constants(
    upstream_model_path: str, physical_model_path: str, holosoma_root: str
) -> Any:
    from types import SimpleNamespace

    import mujoco
    from holosoma_retargeting.config_types.data_type import (
        JOINTS_MAPPINGS,
        SMPLX_DEMO_JOINTS,
        TOE_NAMES_BY_FORMAT,
    )
    from holosoma_retargeting.config_types.robot import RobotConfig

    robot_cfg = RobotConfig(robot_type="g1")
    upstream_height = float(robot_cfg.ROBOT_HEIGHT)
    if abs(upstream_height - _ROBOT_HEIGHT) > _ROBOT_HEIGHT_TOLERANCE:
        raise ValueError(
            f"Upstream G1 ROBOT_HEIGHT {upstream_height} differs from the nominal "
            f"{_ROBOT_HEIGHT} m used for normalization"
        )
    tc = SimpleNamespace()
    tc.ROBOT_DOF = robot_cfg.ROBOT_DOF
    tc.ROBOT_HEIGHT = robot_cfg.ROBOT_HEIGHT
    _urdf_rel = "src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.urdf"
    tc.ROBOT_URDF_FILE = str(Path(holosoma_root) / _urdf_rel)
    tc.OBJECT_NAME = "ground"
    tc.OBJECT_URDF_FILE = None
    tc.OBJECT_MESH_FILE = None
    tc.DEMO_JOINTS = list(SMPLX_DEMO_JOINTS)
    tc.JOINTS_MAPPING = dict(JOINTS_MAPPINGS[("smplx", "g1")])
    tc.TOE_NAMES = list(TOE_NAMES_BY_FORMAT["smplx"])  # ["L_Foot", "R_Foot"]
    tc.MANUAL_LB = dict(robot_cfg.MANUAL_LB)
    tc.MANUAL_UB = dict(robot_cfg.MANUAL_UB)
    tc.MANUAL_COST = dict(robot_cfg.MANUAL_COST)
    tc.NOMINAL_TRACKING_INDICES = robot_cfg.NOMINAL_TRACKING_INDICES
    tc.FOOT_STICKING_LINKS = list(robot_cfg.FOOT_STICKING_LINKS)

    phys_limits = _parse_physical_limits(Path(physical_model_path))
    upstream_model = mujoco.MjModel.from_xml_path(upstream_model_path)
    merged_lb, merged_ub, audit = _compute_bound_overrides(
        upstream_model=upstream_model,
        physical_limits=phys_limits,
        existing_lb=tc.MANUAL_LB,
        existing_ub=tc.MANUAL_UB,
    )
    tc.MANUAL_LB = merged_lb
    tc.MANUAL_UB = merged_ub
    tc._bounds_audit = audit
    tc._physical_model_sha256 = hashlib.sha256(Path(physical_model_path).read_bytes()).hexdigest()
    tc._n_joints_configured = len(audit)
    return tc


def _logical_path(path: str, root: str) -> str:
    """``path`` relative to ``root`` when inside it; otherwise the local path unchanged."""
    try:
        return Path(path).relative_to(Path(root)).as_posix()
    except ValueError:
        return path


# ---------------------------------------------------------------------------
# Per-actor progress and the compatibility patch check
# ---------------------------------------------------------------------------


def _new_progress() -> dict[str, Any]:
    return {"phase": None, "completed_phases": [], "patch_check": "not_run"}


def _enter(progress: dict[str, Any], phase: str) -> None:
    """Mark the running phase complete and start ``phase``."""
    if progress["phase"] is not None:
        progress["completed_phases"].append(progress["phase"])
    progress["phase"] = phase


def _patch_check_outcome(progress: dict[str, Any]) -> str:
    """The patch check's state, reporting a check that raised midway as incomplete."""
    state = str(progress["patch_check"])
    return "incomplete" if state == "running" else state


def _inactive_patch_columns(robot_model: Any, transform: np.ndarray) -> list[dict[str, int]]:
    """Hinge and slide joints whose qdot-to-qvel entry is not 1 (patch not applied)."""
    import mujoco

    single = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    inactive = []
    for joint in range(robot_model.njnt):
        if int(robot_model.jnt_type[joint]) not in single:
            continue
        dof = int(robot_model.jnt_dofadr[joint])
        qpos = int(robot_model.jnt_qposadr[joint])
        if not np.isclose(transform[dof, qpos], 1.0):
            inactive.append({"joint": joint, "dofadr": dof, "qposadr": qpos})
    return inactive


# ---------------------------------------------------------------------------
# Per-actor solve
# ---------------------------------------------------------------------------


def _retarget_actor(
    joints_norm: np.ndarray,  # (T, 22, 3) normalised SMPLX positions
    actor_label: str,
    tc: Any,
    progress: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve one actor, tracking each phase and the patch check in ``progress``."""
    _enter(progress, "import_upstream")
    from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
    from holosoma_retargeting.src.utils import extract_foot_sticking_sequence_velocity

    _enter(progress, "prepare_inputs")
    T = len(joints_norm)
    pelvis_idx = tc.DEMO_JOINTS.index("Pelvis")
    mean_pelvis_xy = joints_norm[:, pelvis_idx, :2].mean(axis=0)
    ground_pts = _make_ground_points(mean_pelvis_xy, margin=2.0, size=10)

    object_poses = np.tile(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]), (T, 1))

    foot_sticking = extract_foot_sticking_sequence_velocity(
        joints_norm, tc.DEMO_JOINTS, tc.TOE_NAMES, velocity_threshold=0.01
    )

    p0 = joints_norm[0, pelvis_idx]
    yaw_wxyz, yaw_rad = _compute_initial_yaw_quat(joints_norm[0], tc.DEMO_JOINTS, actor_label)
    q_init = np.concatenate([p0, yaw_wxyz, np.zeros(_ROBOT_DOF)])

    _log(
        f"{actor_label}: yaw={float(np.degrees(yaw_rad)):.2f}deg "
        f"pelvis0=({p0[0]:.3f},{p0[1]:.3f},{p0[2]:.3f})"
    )

    _enter(progress, "build_retargeter")
    retargeter = InteractionMeshRetargeter(
        task_constants=tc,
        object_urdf_path=None,
        q_a_init_idx=-7,
        activate_foot_sticking=True,
        activate_obj_non_penetration=True,
        activate_joint_limits=True,
        step_size=0.2,
        collision_detection_threshold=0.1,
        penetration_tolerance=1e-3,
        foot_sticking_tolerance=1e-3,
        foot_lock=None,
        visualize=False,
        debug=False,
        w_nominal_tracking_init=5.0,
        nominal_tracking_tau=10.0,
    )

    # Verify compat patch: hinge/slide joints must have T[dofadr, qposadr] == 1.0
    _enter(progress, "patch_check")
    progress["patch_check"] = "running"
    transform = np.asarray(retargeter._build_transform_qdot_to_qvel_fast())
    inactive = _inactive_patch_columns(retargeter.robot_model, transform)
    if inactive:
        progress["patch_check"] = "failed"
        raise RuntimeError(
            "[omni_worker] Jacobian column inactive: joint-type-compat patch not applied. "
            f"Inactive joints: {inactive}"
        )
    progress["patch_check"] = "passed"

    _enter(progress, "solve")
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".npz", prefix=f"omni_{actor_label}_")
    os.close(tmp_fd)
    t_start = time.monotonic()
    try:
        result = retargeter.retarget_motion(
            human_joint_motions=joints_norm,
            object_poses=object_poses,
            object_poses_augmented=object_poses,
            object_points_local_demo=ground_pts,
            object_points_local=ground_pts,
            foot_sticking_sequences=foot_sticking,
            q_a_init=q_init,
            q_nominal_list=None,
            original=True,
            dest_res_path=tmp_path,
        )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    elapsed = time.monotonic() - t_start
    _enter(progress, "validate_output")
    qpos_out = np.asarray(result[0])  # (T, nq_upstream)

    if qpos_out.shape != (T, retargeter.nq):
        raise RuntimeError(
            f"[omni_worker] {actor_label}: unexpected shape {qpos_out.shape}, "
            f"expected ({T},{retargeter.nq})"
        )
    if not np.isfinite(qpos_out).all():
        bad = np.where(~np.isfinite(qpos_out).all(axis=1))[0].tolist()
        raise RuntimeError(
            f"[omni_worker] {actor_label}: non-finite qpos in {len(bad)} frames (first: {bad[:10]})"
        )

    _enter(progress, "done")
    meta = {
        "actor_label": actor_label,
        "status": "ok",
        "phase": progress["phase"],
        "completed_phases": list(progress["completed_phases"]),
        "patch_check": _patch_check_outcome(progress),
        "patch_verified": progress["patch_check"] == "passed",
        "T": T,
        "nq_upstream": int(retargeter.nq),
        "elapsed_s": elapsed,
        "initial_yaw_deg": float(np.degrees(yaw_rad)),
        "initial_yaw_rad": float(yaw_rad),
        "per_qp_solver_status": "unavailable_upstream_api",
        "foot_sticking_L_n_frames": int(sum(bool(fs.get("L_Foot", False)) for fs in foot_sticking)),
        "foot_sticking_R_n_frames": int(sum(bool(fs.get("R_Foot", False)) for fs in foot_sticking)),
        "floor_shift_applied": False,
        "solver_params": {
            "q_a_init_idx": -7,
            "step_size": 0.2,
            "collision_detection_threshold": 0.1,
            "penetration_tolerance": 1e-3,
            "foot_sticking_tolerance": 1e-3,
            "w_nominal_tracking_init": 5.0,
            "nominal_tracking_tau": 10.0,
            "cvxpy_solver": "CLARABEL",
        },
    }
    _log(f"{actor_label} done: {elapsed:.1f}s shape={qpos_out.shape}")
    return qpos_out, meta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(work_dir: Path) -> int:
    t_start = time.monotonic()

    try:
        req = json.loads((work_dir / "request.json").read_text())
        if req.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(
                f"request protocol_version {req.get('protocol_version')!r} "
                f"is not {PROTOCOL_VERSION}"
            )
        with np.load(str(work_dir / "request.npz"), allow_pickle=False) as npz:
            times = np.array(npz["times"], dtype=np.float64)
            positions: dict[str, np.ndarray] = {}
            for i, actor_id in enumerate(req["actor_ids"]):
                positions[actor_id] = np.array(npz[f"positions_{i}"], dtype=np.float64)
        actor_ids: list[str] = req["actor_ids"]
        actor_prefixes: list[str] = [req["actor_prefixes"][a] for a in actor_ids]
        source_model_path: str = req["source_model_path"]
        upstream_model_path: str = req["upstream_model_path"]
        physical_model_paths: dict[str, str] = req["physical_model_paths"]
        holosoma_root: str = req["holosoma_root"]
        channel_joint_names: list[str] = req["channel_joint_names"]
    except Exception as exc:
        _write_fatal(work_dir, f"Failed to read request: {exc}")
        return 2

    _setup_holosoma_path(holosoma_root)

    try:
        from holosoma_retargeting.config_types.data_type import SMPLX_DEMO_JOINTS
    except Exception as exc:
        _write_fatal(work_dir, f"Cannot import holosoma: {exc}")
        return 2

    # Build per-actor task constants (each actor may have distinct physical limits).
    # This also checks the upstream ROBOT_HEIGHT against the normalization constant.
    actor_tc: dict[str, Any] = {}
    actor_tightened: dict[str, list[str]] = {}
    for actor_id in actor_ids:
        phys_path = physical_model_paths[actor_id]
        try:
            tc = _build_task_constants(upstream_model_path, phys_path, holosoma_root)
            tightened = [
                name
                for name, info in tc._bounds_audit.items()
                if info.get("lb_was_tightened") or info.get("ub_was_tightened")
            ]
            actor_tc[actor_id] = tc
            actor_tightened[actor_id] = tightened
            _log(
                f"{actor_id} limit contract: {tc._n_joints_configured} joints configured, "
                f"{len(tightened)} tightened"
            )
        except Exception as exc:
            _write_fatal(work_dir, f"Task constants build failed for {actor_id}: {exc}")
            return 2

    try:
        stature = _measure_source_stature(source_model_path, actor_prefixes)
        _log(
            f"Stature: shared={stature['shared_height_m']:.6f}m actors={stature['actor_heights_m']}"
        )
    except Exception as exc:
        _write_fatal(work_dir, f"Stature measurement failed: {exc}")
        return 2

    try:
        demo_joints = list(SMPLX_DEMO_JOINTS)
        smplx_positions: dict[str, np.ndarray] = {}
        for actor_id in actor_ids:
            smplx_positions[actor_id] = _extract_smplx_positions(
                positions[actor_id], channel_joint_names, demo_joints
            )
    except Exception as exc:
        _write_fatal(work_dir, f"SMPLX extraction failed: {exc}")
        return 2

    try:
        z_min, smpl_scale = _compute_shared_normalization(
            stature, smplx_positions[actor_ids[0]], smplx_positions[actor_ids[1]], demo_joints
        )
        norm_positions: dict[str, np.ndarray] = {
            a: _apply_normalization(smplx_positions[a], z_min, smpl_scale) for a in actor_ids
        }
        _log(
            f"Normalization: z_min={z_min:.4f}m scale={smpl_scale:.4f} "
            f"(ROBOT_HEIGHT={_ROBOT_HEIGHT}/stature={stature['shared_height_m']:.6f})"
        )
    except Exception as exc:
        _write_fatal(work_dir, f"Normalization failed: {exc}")
        return 2

    actor_qpos: dict[str, np.ndarray] = {}
    actor_meta: dict[str, dict[str, Any]] = {}
    actor_errors: dict[str, str] = {}

    for actor_id in actor_ids:
        label = f"actor_{actor_id}"
        _log(f"=== Retargeting {label} ===")
        progress = _new_progress()
        try:
            qpos_out, meta = _retarget_actor(
                norm_positions[actor_id], label, actor_tc[actor_id], progress
            )
            actor_qpos[actor_id] = qpos_out
            actor_meta[actor_id] = meta
        except Exception as exc:  # KeyboardInterrupt and SystemExit propagate.
            err_msg = f"{type(exc).__name__}: {exc}"
            _log(f"SOLVER FAILURE {label} during {progress['phase']}: {err_msg}")
            actor_errors[actor_id] = err_msg
            actor_meta[actor_id] = {
                "actor_label": label,
                "status": "failed",
                "error": err_msg,
                "error_type": type(exc).__name__,
                "phase": progress["phase"],
                "completed_phases": list(progress["completed_phases"]),
                "patch_check": _patch_check_outcome(progress),
                "patch_verified": progress["patch_check"] == "passed",
                "per_qp_solver_status": "unavailable_upstream_api",
            }

    any_failed = bool(actor_errors)
    physical_sha256s = {a: actor_tc[a]._physical_model_sha256 for a in actor_ids}
    upstream_sha256 = hashlib.sha256(Path(upstream_model_path).read_bytes()).hexdigest()

    normalization_info = {
        "z_min_m": z_min,
        "smpl_scale": smpl_scale,
        "robot_height_m": _ROBOT_HEIGHT,
        "robot_height_source": "nominal G1 height, equal to upstream RobotConfig ROBOT_HEIGHT",
        "stature": stature,
        "method": "shared_both_actors_z_min_and_collision_geom_scale",
    }
    bounds_info = {
        "per_actor": {
            a: {
                "n_joints_configured": actor_tc[a]._n_joints_configured,
                "physical_model_sha256": actor_tc[a]._physical_model_sha256,
                "joints_tightened": actor_tightened[a],
                "audit": actor_tc[a]._bounds_audit,
            }
            for a in actor_ids
        },
        "upstream_model": _logical_path(upstream_model_path, holosoma_root),
        "upstream_model_sha256": upstream_sha256,
    }
    result_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "status": "failed" if any_failed else "ok",
        "actor_ids": actor_ids,
        "actor_prefixes": req["actor_prefixes"],
        "actor_meta": actor_meta,
        "actor_errors": actor_errors,
        "patch_verified": bool(actor_meta)
        and all(m.get("patch_verified") is True for m in actor_meta.values()),
        "nq_upstream": _NQ_A,
        "normalization": normalization_info,
        "bounds": bounds_info,
        "upstream_commit": _UPSTREAM_COMMIT,
        "physical_model_sha256s": physical_sha256s,
        "total_elapsed_s": time.monotonic() - t_start,
        "per_qp_solver_status": "unavailable_upstream_api",
        "limitations": [
            "Two independent SQP solves; inter-actor contact/coupling is not constrained.",
            "No gravity, controller, or balance. Kinematic reference only.",
            "Post-solve floor shift omitted; non-penetration constraint manages floor contacts.",
            "Per-frame CVXPY solver status not exposed by upstream API.",
            "Stature measured from collision-geometry extent at qpos0; "
            "approximate physical stature.",
        ],
    }

    (work_dir / "result.json").write_text(json.dumps(result_meta, indent=2, default=str))

    if actor_qpos:
        npz_kwargs: dict[str, Any] = {"times": times}
        for i, actor_id in enumerate(actor_ids):
            if actor_id in actor_qpos:
                npz_kwargs[f"qpos_{i}"] = actor_qpos[actor_id]
        np.savez_compressed(str(work_dir / "result.npz"), **npz_kwargs)
        _log("result.npz: " + ", ".join(f"{a}:{actor_qpos[a].shape}" for a in actor_qpos))

    return 1 if any_failed else 0


def _write_fatal(work_dir: Path, message: str) -> None:
    _log(f"FATAL: {message}")
    with contextlib.suppress(Exception):
        (work_dir / "result.json").write_text(
            json.dumps(
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "fatal",
                    "error": message,
                    "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OmniRetarget subprocess worker")
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    sys.exit(main(Path(args.work_dir)))
