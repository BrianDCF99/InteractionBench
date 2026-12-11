"""Two-person kinematic metrics. Pure functions: arrays in, numbers out, no file access.

Scope is part of the result structure: whole-clip results and in-window results are returned
separately and the runner nests them under 'whole_clip' / 'in_window'.
"""

from __future__ import annotations

import numpy as np

from ..geometry import point_to_box, torso_box
from ..thresholds import default_value
from .counts import confusion_counts, prf

DEFAULT_F1_TAUS_M = tuple(
    default_value("f1.taus_m")
)  # the shipped default lives in configs/thresholds.yaml


def jpe(pos_robot, pos_human_rescaled, robot_idx=None, human_idx=None) -> dict:
    """Mean joint position error (PDF 4.1): mean over frames and joints of ||robot - rescaled
    human||.

    pos_human_rescaled is the human skeleton fitted to the robot bone lengths; the adapter must
    supply it (ClipData.pos_h*_rescaled). robot_idx / human_idx select corresponding joints.
    """
    if pos_human_rescaled is None:
        raise ValueError(
            "JPE needs the human skeleton rescaled to the robot's bone lengths "
            "(pos_h1_rescaled / pos_h2_rescaled); the adapter did not provide it"
        )
    r, h = np.asarray(pos_robot, dtype=np.float64), np.asarray(pos_human_rescaled, dtype=np.float64)
    if robot_idx is not None:
        r = r[:, list(robot_idx)]
    if human_idx is not None:
        h = h[:, list(human_idx)]
    if r.shape != h.shape or r.ndim != 3 or r.shape[-1] != 3:
        raise ValueError(
            f"robot and rescaled human joints must both be (T,J,3), got {r.shape} and {h.shape}"
        )
    return {
        "jpe_m": float(np.linalg.norm(r - h, axis=-1).mean()),
        "n_frames": int(r.shape[0]),
        "n_joints": int(r.shape[1]),
    }


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1)


def awd(
    robot_a, robot_b, human_a, human_b, height_ratio: float, return_matrix: bool = False
) -> dict:
    """Average workspace distance, two variants (both returned, both labelled):

    awd_cross_m  PRIMARY: only the cross-agent N x N block of the pairwise distance matrix, with the
                 human distances scaled by `height_ratio` (robot height / human height).
    awd_full_m   PDF-literal: the full 2N x 2N matrix (within-agent blocks and zero diagonal
    included),
                 human NOT scaled, mean over all (2N)^2 entries.
    Inputs are (T,N,3) keypoints per agent in the same role order. return_matrix adds the
    time-averaged |D_robot - D_human| matrices for a heatmap.
    """
    arrs = [np.asarray(x, dtype=np.float64) for x in (robot_a, robot_b, human_a, human_b)]
    if any(x.ndim != 3 or x.shape[-1] != 3 or x.shape != arrs[0].shape for x in arrs):
        raise ValueError(
            f"all four keypoint arrays must be (T,N,3) and equal, got {[x.shape for x in arrs]}"
        )
    ra, rb, ha, hb = arrs
    cross = np.abs(_pairwise(ra, rb) - height_ratio * _pairwise(ha, hb))
    rr, hh = np.concatenate([ra, rb], axis=1), np.concatenate([ha, hb], axis=1)
    full = np.abs(_pairwise(rr, rr) - _pairwise(hh, hh))
    out = {
        "awd_cross_m": float(cross.mean()),
        "awd_full_m": float(full.mean()),
        "awd_cross_definition": "cross-agent NxN block, human scaled by height_ratio (primary)",
        "awd_full_definition": "PDF-literal (2N)x(2N) mean incl. within-agent blocks and zero "
        "diagonal, human unscaled",
        "height_ratio": float(height_ratio),
        "n_frames": int(ra.shape[0]),
        "n_keypoints_per_agent": int(ra.shape[1]),
    }
    if return_matrix:
        out["awd_cross_matrix_m"] = cross.mean(axis=0)
        out["awd_full_matrix_m"] = full.mean(axis=0)
    return out


def contact_f1_by_tau(d_human, d_robot, taus=DEFAULT_F1_TAUS_M, window_mask=None) -> dict:
    """Contact precision / recall / F1 / accuracy per tau, micro-averaged over every frame (and over
    pairs when d_* are (P,T)). y = d_human < tau, yhat = d_robot < tau. If window_mask (T,) is given
    only those frames count (in-window variant). Each entry carries tau_m, n_contact_frames (TP+FN)
    and n_frames; F1 and recall are NaN when n_contact_frames == 0 (see counts.prf).
    """
    dh, dr = np.asarray(d_human, dtype=np.float64), np.asarray(d_robot, dtype=np.float64)
    if dh.shape != dr.shape or dh.ndim not in (1, 2):
        raise ValueError(
            f"d_human and d_robot must both be (T,) or (P,T), got {dh.shape} and {dr.shape}"
        )
    if window_mask is not None:
        m = np.asarray(window_mask, dtype=bool)
        dh, dr = dh[..., m], dr[..., m]
    return {
        f"tau_{tau:g}": {
            "tau_m": float(tau),
            **prf(confusion_counts((dh < tau).ravel(), (dr < tau).ravel())),
        }
        for tau in taus
    }


def _gap_stats(d_robot, d_human, sel) -> dict:
    n = int(sel.sum())
    if n == 0:
        nan = float("nan")
        return {
            "n_frames": 0,
            "robot_mean_m": nan,
            "robot_max_m": nan,
            "abs_error_vs_human_mean_m": nan,
        }
    r, h = d_robot[sel], d_human[sel]
    return {
        "n_frames": n,
        "robot_mean_m": float(r.mean()),
        "robot_max_m": float(r.max()),
        "abs_error_vs_human_mean_m": float(np.abs(r - h).mean()),
    }


def hand_gap(d_robot, d_human, window_mask, hold_mask=None) -> dict:
    """Robot contact distance ('hand gap') inside the human contact windows, and in the hold phase.

    Frames outside the mask are ignored. abs_error_vs_human compares with the UNSCALED human
    distance over the same frames. NaN with n_frames = 0 when the mask is empty.
    """
    dr, dh = np.asarray(d_robot, dtype=np.float64), np.asarray(d_human, dtype=np.float64)
    out = {"in_window": _gap_stats(dr, dh, np.asarray(window_mask, dtype=bool))}
    if hold_mask is not None:
        out["hold"] = _gap_stats(dr, dh, np.asarray(hold_mask, dtype=bool))
    return out


def wrist_in_torso_share(
    kp1: dict,
    kp2: dict,
    window_mask,
    depth_m: float,
    margin_m: float = 0.0,
    depth_scale: float = 1.0,
) -> dict:
    """Wrist-in-torso share: the fraction of IN-WINDOW frames in which a wrist is inside the
    partner's
    torso volume.

    Torso volume = oriented box (evalkit.geometry.torso_box): pelvis -> shoulder-midpoint along the
    spine, shoulder line across, `depth_m * depth_scale` front-to-back, every half-extent inflated
    by
    `margin_m`. 'Inside' means on or inside the box. share_any_wrist counts a frame if either wrist
    of
    either agent is inside the other agent's box; the per-agent shares count only that agent's
    wrists.
    NaN when the window is empty.
    """
    m = np.asarray(window_mask, dtype=bool)
    box1 = torso_box(
        kp1["pelvis"], kp1["left_shoulder"], kp1["right_shoulder"], depth_m * depth_scale, margin_m
    )
    box2 = torso_box(
        kp2["pelvis"], kp2["left_shoulder"], kp2["right_shoulder"], depth_m * depth_scale, margin_m
    )
    in1 = (
        point_to_box(kp1["left_wrist"], box2)[1] | point_to_box(kp1["right_wrist"], box2)[1]
    )  # agent 1 wrists in agent 2's torso
    in2 = point_to_box(kp2["left_wrist"], box1)[1] | point_to_box(kp2["right_wrist"], box1)[1]
    n = int(m.sum())
    share = (lambda x: float(x[m].mean())) if n else (lambda x: float("nan"))
    return {
        "n_window_frames": n,
        "share_any_wrist": share(in1 | in2),
        "share_agent1_wrists_in_agent2_torso": share(in1),
        "share_agent2_wrists_in_agent1_torso": share(in2),
        "torso_depth_m_used": float(depth_m * depth_scale),
        "torso_margin_m": float(margin_m),
    }
