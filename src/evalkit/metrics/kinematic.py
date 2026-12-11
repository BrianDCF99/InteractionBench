"""Single-robot kinematic metrics. Pure functions: arrays in, numbers out.

Definitions follow docs/metrics.pdf section 2 except where README "Deviations" says so.
Run these on RAW adapter output: never snap the floor before scoring. Every result
carries the settings it was computed with (theta, floor height, sole offset) so a report
can record them. Units are in the key names (_cm, _cm_s, _m_s3, _frac).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..thresholds import default_value
from .counts import confusion_counts

DEFAULT_THETA_M_S = default_value(
    "skating.theta_m_s"
)  # GUESS: not stated in the PDF or the OmniRetarget paper (the shipped default lives in configs/thresholds.yaml)  # noqa: E501 (retained literal/expectation)
DEFAULT_THETA_SWEEP_M_S = (0.05, 0.1, 0.2, 0.5)
NEAR_GROUND_M = default_value("skating.near_ground_m")  # PDF section 2.1 (configs/thresholds.yaml)
M_TO_CM = 100.0


def _feet(foot_pos) -> np.ndarray:
    a = np.asarray(foot_pos, dtype=np.float64)
    if a.ndim == 2:
        a = a[:, None, :]
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"foot_pos must be (T,3) or (T,F,3), got {a.shape}")
    return a


def _heights(feet: np.ndarray, floor_height: float, sole_offset: float, foot_z=None) -> np.ndarray:
    """(T,F) foot height above the floor. foot_z (T,F), if given, is the true per-frame sole height
    and replaces the link-origin z (sole_offset is then ignored)."""
    if foot_z is None:
        return feet[..., 2] - floor_height - sole_offset
    z = np.asarray(foot_z, dtype=np.float64)
    if z.shape != feet.shape[:2]:
        raise ValueError(f"foot_z must be {feet.shape[:2]}, got {z.shape}")
    return z - floor_height


def foot_skating(
    foot_pos,
    fps: float,
    theta: float = DEFAULT_THETA_M_S,
    near_ground: float = NEAR_GROUND_M,
    floor_height: float = 0.0,
    sole_offset: float = 0.0,
    stance_mask=None,
    foot_z=None,
    strict_both_frames: bool = False,
) -> dict:
    """Skating duration and max skating speed (PDF 2.1, 2.2).

    v_t = (p_{t+1} - p_t) * fps over x,y, so there are T-1 speeds; duration divides by T
    as in the PDF. With several feet a frame skates if ANY foot skates; max speed is over
    all feet. Max speed is NaN if no foot is ever near the ground.

    `skating_duration_frac` (divided by T) is the PDF version and the primary output.
    `skating_duration_per_stance_frac` is a second, optional denominator: skating frames
    divided by stance frames. Stance is the near-ground frames unless `stance_mask` (T,)
    is given (e.g. from human foot velocity). It is NOT claimed to match any paper's table.

    strict_both_frames (secondary diagnostic): the foot must be near the ground at BOTH t and t+1,
    so a foot
    that leaves or lands during the step is not counted. `near_ground_speed_{median,p95}_cm_s`
    describe the
    horizontal speeds of the near-ground foot-frames (NaN if there are none).
    """
    f = _feet(foot_pos)
    T = f.shape[0]
    if T < 2:
        raise ValueError(f"skating needs >= 2 frames, got {T}")
    h_all = _heights(f, floor_height, sole_offset, foot_z)
    h = h_all[:-1]
    v = (
        np.linalg.norm(np.diff(f[:, :, :2], axis=0), axis=-1) * fps
    )  # (T-1,F), m/s (x,y of the link origin)
    near = h < near_ground
    if strict_both_frames:
        near = near & (h_all[1:] < near_ground)
    skating = (near & (v > theta)).any(axis=1)
    if stance_mask is None:
        stance, stance_def = near.any(axis=1), "near_ground"
    else:
        sm = np.asarray(stance_mask, dtype=bool)
        if sm.shape != (T,):
            raise ValueError(f"stance_mask must be ({T},), got {sm.shape}")
        stance, stance_def = sm[:-1], "provided_mask"
    n_stance = int(stance.sum())
    return {
        "skating_duration_frac": float(skating.sum() / T),
        "skating_duration_per_stance_frac": float((skating & stance).sum() / n_stance)
        if n_stance
        else float("nan"),
        "n_stance_frames": n_stance,
        "stance_definition": stance_def,
        "skating_max_vel_cm_s": float(v[near].max() * M_TO_CM) if near.any() else float("nan"),
        "near_ground_speed_median_cm_s": float(np.median(v[near]) * M_TO_CM)
        if near.any()
        else float("nan"),
        "near_ground_speed_p95_cm_s": float(np.percentile(v[near], 95) * M_TO_CM)
        if near.any()
        else float("nan"),
        "strict_both_frames": bool(strict_both_frames),
        "skating_theta_m_s": float(theta),
        "near_ground_m": float(near_ground),
        "n_skating_frames": int(skating.sum()),
        "n_near_ground_frames": int(near.any(axis=1).sum()),
        "n_frames": int(T),
        "floor_height_m": float(floor_height),
        "sole_offset_m": float(sole_offset),
        "height_source": "true_sole_z (per frame)" if foot_z is not None else "link_origin_z",
    }


def skating_peak(
    foot_pos,
    fps: float,
    theta: float = DEFAULT_THETA_M_S,
    near_ground: float = NEAR_GROUND_M,
    floor_height: float = 0.0,
    sole_offset: float = 0.0,
    foot_z=None,
    context: int = 3,
):
    """Where the max skating speed happens (the frame the metric reports), without changing the
    metric.

    Returns None if no foot is ever near the ground, else {frame, foot_index, speed_cm_s,
    neighbor_speeds_cm_s, neighbor_max_ratio, one_frame_spike, height_m}. `frame` t means the speed
    between frames t and t+1. one_frame_spike: both neighbours of the peak (same foot) are below
    half of it.
    """
    f = _feet(foot_pos)
    h = _heights(f, floor_height, sole_offset, foot_z)[:-1]
    v = np.linalg.norm(np.diff(f[:, :, :2], axis=0), axis=-1) * fps
    near = h < near_ground
    if not near.any():
        return None
    t, fi = np.unravel_index(int(np.argmax(np.where(near, v, -1.0))), v.shape)
    nb = [v[t + k, fi] for k in (-1, 1) if 0 <= t + k < len(v)]
    peak = v[t, fi]
    run, lo, hi = 1, t, t
    if peak > 0:  # a zero peak has no 'run at half the peak'
        while lo - 1 >= 0 and v[lo - 1, fi] >= 0.5 * peak:
            lo, run = lo - 1, run + 1
        while hi + 1 < len(v) and v[hi + 1, fi] >= 0.5 * peak:
            hi, run = hi + 1, run + 1
    return {
        "frame": int(t),
        "foot_index": int(fi),
        "speed_cm_s": float(peak * M_TO_CM),
        "neighbor_speeds_cm_s": {
            int(k): float(v[t + k, fi] * M_TO_CM)
            for k in range(-context, context + 1)
            if 0 <= t + k < len(v)
        },
        "neighbor_max_ratio": float(max(nb) / peak) if nb and peak > 0 else 0.0,
        "one_frame_spike": bool(nb and max(nb) < 0.5 * peak),
        "height_m": float(h[t, fi]),
        "contiguous_frames_ge_half_peak": int(run),
        "run_first_frame": int(lo),
        "run_last_frame": int(hi),
        "sustained": bool(run >= 3),
    }


def foot_skating_theta_sweep(
    foot_pos, fps: float, thetas: Sequence[float] = DEFAULT_THETA_SWEEP_M_S, **kw
) -> dict:
    """Skating duration at several thresholds (max speed does not depend on theta)."""
    runs = [foot_skating(foot_pos, fps, theta=t, **kw) for t in thetas]
    return {
        "thetas_m_s": [float(t) for t in thetas],
        "skating_duration_frac": [r["skating_duration_frac"] for r in runs],
        "n_skating_frames": [r["n_skating_frames"] for r in runs],
        "skating_max_vel_cm_s": runs[0]["skating_max_vel_cm_s"],
        "n_frames": runs[0]["n_frames"],
    }


def skating_ranking_across_theta(
    duration_by_method: Mapping[str, Sequence[float]], thetas: Sequence[float], tol: float = 1e-12
) -> dict:
    """Does the method ranking (lower duration is better) hold across theta?

    A pair 'flips' if its order (a<b, a==b, a>b) is not the same at every theta.
    """
    methods = sorted(duration_by_method)
    for m in methods:
        if len(duration_by_method[m]) != len(thetas):
            raise ValueError(
                f"{m}: expected {len(thetas)} durations, got {len(duration_by_method[m])}"
            )

    def order(a, b):
        return 0 if abs(a - b) <= tol else (-1 if a < b else 1)

    flipped = []
    for i, a in enumerate(methods):
        for b in methods[i + 1 :]:
            signs = {
                order(duration_by_method[a][k], duration_by_method[b][k])
                for k in range(len(thetas))
            }
            if len(signs) > 1:
                flipped.append((a, b))
    ranking = {
        float(t): sorted(methods, key=lambda m: (duration_by_method[m][k], m))
        for k, t in enumerate(thetas)
    }
    return {"ranking_by_theta_m_s": ranking, "ranking_holds": not flipped, "flipped_pairs": flipped}


def foot_floor_penetration(
    foot_pos, floor_height: float = 0.0, sole_offset: float = 0.0, foot_z=None, deep_cm: float = 1.0
) -> dict:
    """Foot below the floor (PDF 2.3, 2.4): h_t = z - floor_height - sole_offset < 0 (foot_z, if
    given, replaces z).

    Per frame the depth is that of the deepest foot (0 if none is below the floor). Reported:
    duration (fraction of
    frames, tolerance 0), max / median / mean depth over ALL frames (cm), median / mean over the
    penetrating frames
    only (NaN if none), and the share of frames deeper than `deep_cm`.
    """
    f = _feet(foot_pos)
    h = _heights(f, floor_height, sole_offset, foot_z)
    pen = h < 0
    frames = pen.any(axis=1)
    depth_cm = np.clip(-h, 0.0, None).max(axis=1) * M_TO_CM  # (T,)
    nan = float("nan")
    return {
        "foot_floor_penetration_duration_frac": float(frames.mean()),
        "foot_floor_penetration_max_depth_cm": float(depth_cm.max()),
        "foot_floor_penetration_median_depth_cm": float(np.median(depth_cm)),
        "foot_floor_penetration_mean_depth_cm": float(depth_cm.mean()),
        "foot_floor_penetration_median_depth_cm_penetrating": float(np.median(depth_cm[frames]))
        if frames.any()
        else nan,
        "foot_floor_penetration_mean_depth_cm_penetrating": float(depth_cm[frames].mean())
        if frames.any()
        else nan,
        "foot_floor_penetration_frac_deeper_than_1cm": float((depth_cm > deep_cm).mean()),
        "deep_threshold_cm": float(deep_cm),
        "n_foot_floor_penetration_frames": int(frames.sum()),
        "n_frames": int(f.shape[0]),
        "floor_height_m": float(floor_height),
        "sole_offset_m": float(sole_offset),
    }


def foot_floor_penetration_variants(
    foot_pos, sole_z=None, fixed_sole_offset: float = None, floor_height: float = 0.0
) -> dict:
    """Foot-floor penetration, flat keys:
    *_sole          PRIMARY: height of the true per-frame sole point (`sole_z`, T x F; the lowest
    foot
                    collision point, with the real foot orientation). Omitted if `sole_z` is None.
    *_pdf_literal   the PDF: height of the foot link origin.
    *_fixed_offset  SECONDARY, only if `fixed_sole_offset` is given: origin minus a constant. A
    constant is
                    wrong whenever the foot is tilted, so do not use it as the headline number.
    """
    keys = (
        "foot_floor_penetration_duration_frac",
        "foot_floor_penetration_max_depth_cm",
        "n_foot_floor_penetration_frames",
        "foot_floor_penetration_median_depth_cm",
        "foot_floor_penetration_mean_depth_cm",
        "foot_floor_penetration_median_depth_cm_penetrating",
        "foot_floor_penetration_mean_depth_cm_penetrating",
        "foot_floor_penetration_frac_deeper_than_1cm",
    )
    runs = {"pdf_literal": foot_floor_penetration(foot_pos, floor_height, 0.0)}
    if sole_z is not None:
        runs["sole"] = foot_floor_penetration(foot_pos, floor_height, 0.0, foot_z=sole_z)
    if fixed_sole_offset is not None:
        runs["fixed_offset"] = foot_floor_penetration(foot_pos, floor_height, fixed_sole_offset)
    out = {f"{k}_{tag}": r[k] for tag, r in runs.items() for k in keys}
    out.update(
        n_frames=runs["pdf_literal"]["n_frames"],
        floor_height_m=float(floor_height),
        sole_height_source="true per-frame sole z"
        if sole_z is not None
        else "none: clip has no sole geometry",
    )
    if fixed_sole_offset is not None:
        out["fixed_sole_offset_m"] = float(fixed_sole_offset)
    return out


HOLOSOMA_PENETRATION_TOL_M = (
    0.01  # holosoma eval_retargeting.py: penetration_tolerance (commit b633c2f)
)
# holosoma eval_retargeting.py: sliding_threshold, an xy step per frame in metres (not a speed)
HOLOSOMA_SLIDING_STEP_M = 0.01


def foot_floor_penetration_tol(
    foot_pos, tol_m: float = HOLOSOMA_PENETRATION_TOL_M, floor_height: float = 0.0, foot_z=None
) -> dict:
    """Secondary, holosoma-style penetration duration: a frame penetrates if ANY foot is more than
    `tol_m` below the floor,
    h = z - floor_height < -tol_m (strict). `foot_z` (T,F), if given, is the true per-frame sole
    height and replaces the link-origin z.
    duration_frac = penetrating frames / T. The existing tolerance-0 keys are not touched."""
    f = _feet(foot_pos)
    h = _heights(f, floor_height, 0.0, foot_z)
    frames = (h < -tol_m).any(axis=1)
    return {
        "duration_frac": float(frames.mean()),
        "n_frames_penetrating": int(frames.sum()),
        "n_frames": int(f.shape[0]),
        "tolerance_m": float(tol_m),
        "floor_height_m": float(floor_height),
        "height_source": "true_sole_z (per frame)" if foot_z is not None else "link_origin_z",
    }


def foot_sliding_holosoma_style(
    robot_foot_pos, human_foot_pos, fps: float, step_threshold_m: float = HOLOSOMA_SLIDING_STEP_M
) -> dict:
    """Secondary, holosoma-style foot sliding (eval_retargeting.py detect_foot_sliding +
    utils.extract_foot_sticking_sequence_velocity).

    Per foot, step_t = ||xy_t - xy_{t-1}|| for t = 1..T-1 (metres per frame; frame 0 has no step
    and is not counted).
    A foot is PLANTED when the HUMAN foot's step <= `step_threshold_m`; it SLIDES when planted and
    the ROBOT foot's step > threshold.
    sliding_frac = frames where any foot slides / frames where any foot is planted (NaN if no frame
    has a planted foot).
    max_sliding_speed_cm_s = max over sliding feet and frames of robot step * fps * 100 (NaN if
    none slides).
    Inputs are (T,F,3), the same foot order on both sides."""
    r, h = (np.asarray(x, dtype=np.float64) for x in (robot_foot_pos, human_foot_pos))
    if r.ndim != 3 or r.shape != h.shape or r.shape[-1] != 3:
        raise ValueError(
            f"robot and human foot positions must both be (T,F,3), got {r.shape} and {h.shape}"
        )
    if r.shape[0] < 2:
        raise ValueError(f"foot sliding needs >= 2 frames, got {r.shape[0]}")
    rs = np.linalg.norm(np.diff(r[:, :, :2], axis=0), axis=-1)  # (T-1, F), m per frame
    hs = np.linalg.norm(np.diff(h[:, :, :2], axis=0), axis=-1)
    planted = hs <= step_threshold_m
    slides = planted & (rs > step_threshold_m)
    n_planted, n_slide = int(planted.any(axis=1).sum()), int(slides.any(axis=1).sum())
    nan = float("nan")
    return {
        "foot_sliding_frac": n_slide / n_planted if n_planted else nan,
        "n_sliding_frames": n_slide,
        "n_planted_frames": n_planted,
        "max_sliding_speed_cm_s": float(rs[slides].max() * fps * M_TO_CM) if slides.any() else nan,
        "step_threshold_m": float(step_threshold_m),
        "fps": float(fps),
        "n_steps": int(rs.shape[0]),
    }


DEFAULT_CONTACT_TOLERANCE_CM = default_value(
    "contact.tolerance_cm"
)  # GUESS: how deep an intended-contact overlap may be (configs/thresholds.yaml)


def _depth_summary(depth: np.ndarray) -> dict:
    """depth (T,Ja,Jb), -inf = ignored pair. Max depth in m, affected frames, worst pair."""
    T = depth.shape[0]
    flat = depth.reshape(T, -1)
    frame_depth = flat.max(axis=1)
    affected = frame_depth > 0
    if affected.any():
        t = int(np.argmax(frame_depth))
        i, j = np.unravel_index(int(np.argmax(flat[t])), depth.shape[1:])
        return {
            "max_m": float(frame_depth.max()),
            "n": int(affected.sum()),
            "worst": (int(i), int(j)),
        }
    return {"max_m": 0.0, "n": 0, "worst": None}


def inter_robot_penetration(
    pos_a,
    pos_b,
    radii_a,
    radii_b,
    contact_pairs: Sequence = (),
    contact_tolerance_cm: float = DEFAULT_CONTACT_TOLERANCE_CM,
) -> dict:
    """APPROXIMATE overlap between two robots, modelling each link as a sphere on its origin.

    depth_ij = r_a[i] + r_b[j] - |p_a[i] - p_b[j]|. `contact_pairs` are (i, j) link-index pairs
    (i into robot a, j into robot b) where touching is intended (from the scenario's
    contact_pairs): an overlap on them is allowed up to `contact_tolerance_cm` and counts
    (with its full depth) only if deeper. Every other pair counts from depth > 0.
    The primary keys use that rule; the `_unexcluded` keys count every pair with no tolerance.
    """
    a, b = np.asarray(pos_a, dtype=np.float64), np.asarray(pos_b, dtype=np.float64)
    ra, rb = np.asarray(radii_a, dtype=np.float64), np.asarray(radii_b, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != 3 or b.shape[2] != 3:
        raise ValueError(f"pos_a/pos_b must be (T,J,3) with equal T, got {a.shape} and {b.shape}")
    if ra.shape != (a.shape[1],) or rb.shape != (b.shape[1],):
        raise ValueError("radii must be (J,) matching the link axis of each position array")
    d = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1)  # (T,Ja,Jb)
    depth = ra[None, :, None] + rb[None, None, :] - d
    tol = np.zeros(depth.shape[1:])
    for i, j in contact_pairs:
        tol[i, j] = contact_tolerance_cm / M_TO_CM
    T = a.shape[0]
    p = _depth_summary(np.where(depth > tol[None], depth, -np.inf))
    u = _depth_summary(depth)
    return {
        "inter_robot_penetration_max_depth_cm": p["max_m"] * M_TO_CM,
        "inter_robot_penetration_duration_frac": p["n"] / T,
        "n_inter_robot_penetration_frames": p["n"],
        "inter_robot_penetration_worst_pair": p["worst"],
        "inter_robot_penetration_max_depth_cm_unexcluded": u["max_m"] * M_TO_CM,
        "inter_robot_penetration_duration_frac_unexcluded": u["n"] / T,
        "n_inter_robot_penetration_frames_unexcluded": u["n"],
        "contact_tolerance_cm": float(contact_tolerance_cm),
        "n_contact_pairs": len({(int(i), int(j)) for i, j in contact_pairs}),
        "inter_robot_penetration_model": "sphere_approximation",
        "n_frames": int(T),
    }


def contact_preservation(d_human, d_robot, tau: float = 0.35) -> dict:
    """Fraction of 'should touch' frames where the robot touches (PDF 2.5).

    Identical to recall at the same tau (same TP and FN). NaN when the human never
    touches, because neither 0 nor 1 is a correct answer there.
    """
    c = confusion_counts(np.asarray(d_human) < tau, np.asarray(d_robot) < tau)
    n = c["n_contact_frames"]
    return {
        "contact_preservation_frac": c["tp"] / n if n > 0 else float("nan"),
        "tau_m": float(tau),
        "n_contact_frames": n,
        "n_frames": c["n_frames"],
        "tp": c["tp"],
        "fn": c["fn"],
    }


def jerk_stats(pos, fps: float, joint_idx=None) -> dict:
    """Mean and std of ||jerk|| in m/s^3 (PDF 2.6), third difference of positions.

    jerk_t = (p_{t+3} - 3 p_{t+2} + 3 p_{t+1} - p_t) * fps^3. Std is the population std.
    """
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim != 3 or p.shape[-1] != 3:
        raise ValueError(f"pos must be (T,J,3), got {p.shape}")
    if p.shape[0] < 4:
        raise ValueError(f"jerk needs at least 4 frames, got T={p.shape[0]}")
    if joint_idx is not None:
        p = p[:, list(joint_idx)]
    j = (p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3]) * fps**3
    mag = np.linalg.norm(j, axis=-1).ravel()
    return {
        "jerk_mean_m_s3": float(mag.mean()),
        "jerk_std_m_s3": float(mag.std()),
        "n_jerk_samples": int(mag.size),
    }


def jerk_vs_human(
    pos_robot, pos_human, fps: float, robot_joint_idx=None, human_joint_idx=None
) -> dict:
    """Robot jerk next to the human mocap baseline (same fps). Joint sets differ in size, so
    pick comparable joints with the *_joint_idx arguments if you want a like-for-like ratio."""
    r = jerk_stats(pos_robot, fps, robot_joint_idx)
    h = jerk_stats(pos_human, fps, human_joint_idx)
    return {
        "robot": r,
        "human_baseline": h,
        "jerk_mean_ratio_robot_over_human": r["jerk_mean_m_s3"] / h["jerk_mean_m_s3"]
        if h["jerk_mean_m_s3"] > 0
        else float("nan"),
    }
