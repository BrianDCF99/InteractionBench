"""Physics metrics that need a reference clip and a physics-output clip (step 7 adds the rest).

Every function refuses a `reference` clip where physics output is required (SourceError) and, for
metrics that
depend on a free root, a clip whose root is pinned to the reference (PinnedRootError): those
numbers are 0 by
construction and would read as perfect tracking.
"""

from __future__ import annotations

import numpy as np

from ..schema import ClipData, PinnedRootError, SourceError
from ..thresholds import check_value, default_value

FALL_Z_M = default_value("fall.rule_c.height_error_m")  # PDF 3.4 (configs/thresholds.yaml)
FALL_ROT_RAD = default_value("fall.rule_c.rotation_error_rad")  # PDF 3.4
LARGE_ANGLE_RAD = default_value("large_angle.threshold_rad")  # PDF 3.5


def _pair(ref: ClipData, sim: ClipData, metric: str, needs_free_root: bool) -> None:
    if ref.source != "reference":
        raise SourceError(
            f"{metric}: first clip must be the kinematic reference, got source={ref.source!r}"
        )
    if sim.source != "physics_output":
        raise SourceError(
            f"{metric}: needs physics output, got source={sim.source!r}; "
            "never compute it on reference data"
        )
    if ref.robot != sim.robot or ref.n_frames != sim.n_frames or abs(ref.fps - sim.fps) > 1e-6:
        raise ValueError(f"{metric}: reference and physics clips differ in robot/frames/fps")
    if needs_free_root and sim.root_pinned:
        raise PinnedRootError(
            f"{metric} is 0 by construction: the root of {sim.method!r} is pinned to the reference "
            "(pd_pinned_root), so it does not measure balance or drift"
        )


def _yaw(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def global_tracking_error(ref: ClipData, sim: ClipData, agent: int = 1) -> dict:
    """PDF 3.3 on the root: mean position error (m) and mean absolute yaw error (rad) in world
    coordinates."""
    _pair(ref, sim, "global tracking error", needs_free_root=True)
    a, b = (ref.qpos_r1, sim.qpos_r1) if agent == 1 else (ref.qpos_r2, sim.qpos_r2)
    dyaw = np.angle(np.exp(1j * (_yaw(b[:, 3:7]) - _yaw(a[:, 3:7]))))
    return {
        "global_position_error_m": float(np.linalg.norm(b[:, :3] - a[:, :3], axis=1).mean()),
        "global_yaw_error_rad": float(np.abs(dyaw).mean()),
        "root_pinned": sim.root_pinned,
    }


def fall_check(
    ref: ClipData,
    sim: ClipData,
    agent: int,
    anchor_link: str,
    ee_links,
    z_m: float = FALL_Z_M,
    rot_rad: float = FALL_ROT_RAD,
) -> dict:
    """PDF 3.4: a frame falls if the z error of the anchor or any end effector exceeds 0.25 m, or
    the anchor
    (root) rotation error exceeds 0.8 rad. An episode (one clip) fell if any frame did."""
    _pair(ref, sim, "fall rate", needs_free_root=True)
    pr, ps = (ref.pos_r1, sim.pos_r1) if agent == 1 else (ref.pos_r2, sim.pos_r2)
    qr, qs = (ref.qpos_r1, sim.qpos_r1) if agent == 1 else (ref.qpos_r2, sim.qpos_r2)
    # Each clip is indexed by its OWN link order: the reference and the simulated output may list
    # the same links in a different order (indexing both with the reference's order compared
    # different links and reported falls that did not happen).
    names = (anchor_link, *ee_links)
    idx_ref = [ref.link_index(n) for n in names]
    idx_sim = [sim.link_index(n) for n in names]
    dz = np.abs(ps[:, idx_sim, 2] - pr[:, idx_ref, 2]).max(axis=1)
    dot = np.clip(np.abs((qr[:, 3:7] * qs[:, 3:7]).sum(axis=1)), 0.0, 1.0)
    rot = 2 * np.arccos(dot)
    fell = (dz > z_m) | (rot > rot_rad)
    return {
        "fell": bool(fell.any()),
        "first_fall_frame": int(np.argmax(fell)) if fell.any() else None,
        "n_clips": 1,
        "note": "per clip this is 0 or 1: a flag, not a rate",
    }


def mutual_fall(f1: dict, f2: dict) -> dict:
    """PDF 5.2 for one episode: either robot fell."""
    return {
        "mutual_fell": bool(f1["fell"] or f2["fell"]),
        "robot1_fell": f1["fell"],
        "robot2_fell": f2["fell"],
    }


def mutual_fall_check(ref: ClipData, sim: ClipData, anchor_link: str, ee_links) -> dict:
    return mutual_fall(
        fall_check(ref, sim, 1, anchor_link, ee_links),
        fall_check(ref, sim, 2, anchor_link, ee_links),
    )


def large_angle_ratio(
    sim: ClipData,
    agent: int = 1,
    limits_from: str = None,
    *,
    threshold_rad: float = LARGE_ANGLE_RAD,
) -> dict:
    """PDF 3.5: fraction of joint-frames above an absolute angle, floating base excluded. Physics
    output only.

    The shipped threshold is 0.5 rad, NOT any MJCF's joint limits; `limits_from` is recorded
    only so the
    output says which limits (if any) were in play."""
    if sim.source != "physics_output":
        raise SourceError(
            "large angle ratio needs physics output, got "
            f"source={sim.source!r}: in kinematic replay poses "
            "are set directly, so a large angle has no physical consequence"
        )
    threshold_rad = check_value("large_angle.threshold_rad", threshold_rad)
    th = sim.joint_angles(agent)
    return {
        "large_angle_ratio": float((np.abs(th) > threshold_rad).mean()),
        "threshold_rad": threshold_rad,
        "n_joints": int(th.shape[1]),
        "n_frames": int(th.shape[0]),
        "mjcf_limits_used": limits_from
        or (
            "none (fixed 0.5 rad threshold from the PDF)"
            if threshold_rad == LARGE_ANGLE_RAD
            else (
                f"none (configured {threshold_rad:g} rad absolute-angle threshold; not MJCF limits)"
            )
        ),
    }


def large_angle_stats(theta, *, threshold_rad: float = LARGE_ANGLE_RAD) -> dict:
    """PDF 3.5 on a joint-angle array (T,J) in rad: share above the absolute-angle threshold
    (floating base excluded by the caller).
    Source-free: it works on a kinematic replay too (there it only says how far the retargeted pose
    bends; the PDF says it matters mainly
    under physics, where motors enforce limits)."""
    threshold_rad = check_value("large_angle.threshold_rad", threshold_rad)
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim != 2:
        raise ValueError(f"theta must be (T,J), got {th.shape}")
    return {
        "large_angle_ratio": float((np.abs(th) > threshold_rad).mean()),
        "threshold_rad": threshold_rad,
        "n_joints": int(th.shape[1]),
        "n_frames": int(th.shape[0]),
    }


def mpjpe(pos_sim, pos_ref) -> dict:
    """PDF 3.1 / 5.1: mean over frames and joints of ||FK(physics) - FK(kinematic reference)||, in
    m. Arrays (T,J,3), same joints."""
    a, b = np.asarray(pos_sim, dtype=np.float64), np.asarray(pos_ref, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"pos_sim and pos_ref must both be (T,J,3), got {a.shape} and {b.shape}")
    return {
        "mpjpe_m": float(np.linalg.norm(a - b, axis=-1).mean()),
        "n_frames": int(a.shape[0]),
        "n_joints": int(a.shape[1]),
    }


def _rotmat_wxyz(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def local_tracking_error(pos_sim, pos_ref, q_anchor_sim, q_anchor_ref, anchor: int) -> dict:
    """PDF 3.2 (position part): anchor-centred error. Per frame the reference bodies are moved by
    the yaw-only rotation
    R_delta = Rz(yaw(R_anchor_sim R_anchor_ref^T)) about the reference anchor and put at p_delta =
    (anchor_sim x, anchor_sim y, anchor_ref z):
        p_des_b = R_delta (p_ref_b - p_ref_anchor) + p_delta,   error = mean over bodies and frames
        of ||p_des_b - p_sim_b||  (m).
    `anchor` indexes the anchor link in the (T,J,3) arrays; q_anchor_* are its wxyz quaternions
    (the root for the pelvis). The orientation,
    velocity and angular-velocity versions the PDF also mentions are not computed."""
    s, r = np.asarray(pos_sim, dtype=np.float64), np.asarray(pos_ref, dtype=np.float64)
    if s.shape != r.shape or s.ndim != 3:
        raise ValueError(f"pos_sim and pos_ref must both be (T,J,3), got {s.shape} and {r.shape}")
    Rs, Rr = _rotmat_wxyz(q_anchor_sim), _rotmat_wxyz(q_anchor_ref)
    M = np.einsum("tij,tkj->tik", Rs, Rr)  # R_sim R_ref^T
    yaw = np.arctan2(M[:, 1, 0], M[:, 0, 0])
    c, sn = np.cos(yaw), np.sin(yaw)
    Rd = np.zeros((len(yaw), 3, 3))
    Rd[:, 0, 0], Rd[:, 0, 1], Rd[:, 1, 0], Rd[:, 1, 1], Rd[:, 2, 2] = c, -sn, sn, c, 1.0
    pd = np.stack([s[:, anchor, 0], s[:, anchor, 1], r[:, anchor, 2]], -1)
    des = np.einsum("tij,tbj->tbi", Rd, r - r[:, anchor : anchor + 1]) + pd[:, None, :]
    return {
        "local_position_error_m": float(np.linalg.norm(des - s, axis=-1).mean()),
        "n_frames": int(s.shape[0]),
        "n_bodies": int(s.shape[1]),
    }
