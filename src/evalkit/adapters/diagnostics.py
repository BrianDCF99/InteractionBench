"""Observations about retargeted joint trajectories. Pure: they REPORT, they never fix anything."""

from __future__ import annotations

import numpy as np


def joint_limit_report(dof_pos, names, lower, upper, limited=None) -> dict:
    """Per-joint violation of [lower, upper] in radians, worst first.

    -> {"max_violation_rad", "n_joints_violating", "joints": [{joint, max_violation_rad,
        n_frames, frac_frames, side}]}; joints with limited[j] False are skipped.
    """
    d = np.asarray(dof_pos, dtype=np.float64)
    lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    lim = np.ones(d.shape[1], bool) if limited is None else np.asarray(limited, dtype=bool)
    rows = []
    for j, name in enumerate(names):
        if not lim[j]:
            continue
        below, above = lo[j] - d[:, j], d[:, j] - hi[j]
        viol = np.maximum(below, above)
        n = int((viol > 0).sum())
        if n:
            rows.append(
                {
                    "joint": name,
                    "max_violation_rad": float(viol.max()),
                    "n_frames": n,
                    "frac_frames": n / d.shape[0],
                    "side": "lower" if below.max() >= above.max() else "upper",
                }
            )
    rows.sort(key=lambda r: -r["max_violation_rad"])
    n_viol = sum(
        int((np.maximum(lo[j] - d[:, j], d[:, j] - hi[j]) > 0).sum())
        for j in range(d.shape[1])
        if lim[j]
    )
    return {
        "max_violation_rad": rows[0]["max_violation_rad"] if rows else 0.0,
        "n_joints_violating": len(rows),
        "share_joint_frames_violating": n_viol / (d.shape[0] * int(lim.sum()))
        if lim.any()
        else 0.0,
        "joints": rows,
    }


def near_constant_joints(
    dof_pos,
    names,
    within_rad: float = 0.05,
    min_frac: float = 0.9,
    min_abs_median_rad: float = 0.3,
    lower=None,
    upper=None,
) -> list:
    """Joints sitting within `within_rad` of their median for >= min_frac of frames at a median
    away from zero (|median| >= min_abs_median_rad): candidates for 'pinned' joints. If limits are
    given,
    `at_limit` says whether the median is within `within_rad` of the lower or upper limit."""
    d = np.asarray(dof_pos, dtype=np.float64)
    out = []
    for j, name in enumerate(names):
        med = float(np.median(d[:, j]))
        frac = float((np.abs(d[:, j] - med) <= within_rad).mean())
        if frac >= min_frac and abs(med) >= min_abs_median_rad:
            at = None
            if lower is not None and abs(med - lower[j]) <= within_rad:
                at = "lower"
            elif upper is not None and abs(med - upper[j]) <= within_rad:
                at = "upper"
            out.append(
                {
                    "joint": name,
                    "median_rad": med,
                    "frac_within": frac,
                    "std_rad": float(d[:, j].std()),
                    "at_limit": at,
                }
            )
    return out


def lag_alignment(d_robot, d_human, max_lag: int = 10, normalize: bool = False) -> dict:
    """How well a robot distance series lines up with the human one at integer frame lags.

    For lag L the robot frame t is compared with the human frame t + L over the overlap. Uses an
    inter-agent distance, so it needs no common world frame. normalize rescales the human series by
    median(robot) / median(human) first (when the two are at different scales). The data is never
    shifted.

    Besides the MAE per lag it reports whether the minimum is at the edge of the range (then the
    true
    minimum may lie beyond it), how many lags are within 5% of the best (a flat minimum is not
    'clear'),
    and `minimum_is_clear` = interior and at most 3 such lags. Evidence, not proof.
    """
    r, h = np.asarray(d_robot, dtype=np.float64), np.asarray(d_human, dtype=np.float64)
    if r.shape != h.shape or r.ndim != 1:
        raise ValueError("d_robot and d_human must be 1-D and equal length")
    if normalize:
        h = h * (np.median(r) / np.median(h))
    mae = {}
    for lag in range(-max_lag, max_lag + 1):
        a, b = (r[: len(r) - lag], h[lag:]) if lag >= 0 else (r[-lag:], h[: len(h) + lag])
        mae[lag] = float(np.abs(a - b).mean())
    best = min(mae, key=mae.get)
    near_best = sum(1 for v in mae.values() if v <= 1.05 * mae[best])
    interior = -max_lag < best < max_lag
    return {
        "mae_by_lag_frames": mae,
        "best_lag_frames": best,
        "mae_at_best_m": mae[best],
        "mae_at_zero_m": mae[0],
        "improvement_vs_zero_rel": (mae[0] - mae[best]) / mae[0] if mae[0] > 0 else 0.0,
        "minimum_at_range_edge": not interior,
        "n_lags_within_5pct_of_best": near_best,
        "minimum_is_clear": bool(interior and near_best <= 3),
        "max_lag_frames": max_lag,
    }


def compare_qpos(qpos_a, qpos_b) -> dict:
    """Max abs difference between two (T,7+n) qpos arrays, by block. The quaternion difference is
    sign-insensitive (q and -q are the same rotation). Use it to check a converted qpos against an
    independently stored one (e.g. the retargeter's own raw npz)."""
    a, b = np.asarray(qpos_a, dtype=np.float64), np.asarray(qpos_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] < 7:
        raise ValueError(f"qpos shapes must match and be (T,>=7), got {a.shape} and {b.shape}")
    dq = np.minimum(
        np.abs(a[:, 3:7] - b[:, 3:7]).max(axis=1), np.abs(a[:, 3:7] + b[:, 3:7]).max(axis=1)
    )
    return {
        "max_abs_base_pos_m": float(np.abs(a[:, :3] - b[:, :3]).max()),
        "max_abs_base_quat": float(dq.max()),
        "max_abs_dof_rad": float(np.abs(a[:, 7:] - b[:, 7:]).max()) if a.shape[1] > 7 else 0.0,
    }
