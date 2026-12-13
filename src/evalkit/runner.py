"""Assemble the metrics for one clip under one scenario. Arrays in, nested dict out (no file
access).

Result layout: {"meta", "scenario", "whole_clip", "in_window", "window_sensitivity", "warnings"}.
Whole-clip and in-window results live under separate keys so the scope is never implicit.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

from . import thresholds as TH
from .adapters.diagnostics import lag_alignment
from .geometry import estimate_height
from .geometry import height_ratio as _height_ratio
from .hugdiag import (
    HAND_PAIRS,
    PAIR_CHOICES,
    counted_class_depths,
    exclusion_sets,
    hand_gap_definitions,
    hand_to_hand_min,
    hug_diagnostics,
    penetration_detail,
    series_stats,
    torso_center_distance,
    wrist_pair_distances,
)
from .keypoints import (
    AWD_ROLES,
    DEFAULT_HUMAN_KEYPOINTS,
    HUMAN_FOOT_JOINTS,
    ROLES,
    check_human_keypoints,
    hand_point,
    human_keypoints,
    robot_keypoints,
)
from .metrics.interaction import (
    DEFAULT_F1_TAUS_M,
    awd,
    contact_f1_by_tau,
    hand_gap,
    jpe,
    wrist_in_torso_share,
)
from .metrics.kinematic import (
    DEFAULT_CONTACT_TOLERANCE_CM,
    DEFAULT_THETA_M_S,
    DEFAULT_THETA_SWEEP_M_S,
    NEAR_GROUND_M,
    contact_preservation,
    foot_floor_penetration_tol,
    foot_floor_penetration_variants,
    foot_skating,
    foot_skating_theta_sweep,
    foot_sliding_holosoma_style,
    inter_robot_penetration,
    jerk_vs_human,
    skating_peak,
)
from .scenarios.scenario import (
    DEFAULT_SWEEP_KS,
    DEFAULT_SWEEP_TAUS_M,
    analyze_human,
    contact_link_pairs,
    evaluate_reach,
    evaluate_success,
    min_distance,
    pair_distance_series,
    window_sensitivity,
)
from .scenarios.windows import PHASE_NAMES

HOLD = PHASE_NAMES.index("hold")
NOISE_LEVEL_DEPTH_CM = (
    0.2  # GUESS: below this max depth, a duration at tolerance 0 is sub-2-mm noise
)


def variant_label(clip) -> str:
    """Name shown in every table, plot and CSV row. PD runs with the root pinned to the reference
    say so."""
    if clip.source == "physics_output" and clip.root_pinned:
        return f"{clip.method} [pd_pinned_root]"
    return clip.method


def estimate_clip_height_ratio(clip, cfg) -> float:
    """Robot / human height of ONE clip: head keypoint minus the lowest ankle keypoint, median over
    frames, averaged
    over both agents. Compute it once on the reference variant and pass it to every run of a
    comparison."""
    names = clip.link_names

    def kp(pos, mp):
        return robot_keypoints(pos, names, mp)

    def feet(k):
        return np.stack([k["left_ankle"], k["right_ankle"]], axis=1)

    rob = [kp(p, cfg.keypoints) for p in (clip.pos_r1, clip.pos_r2)]
    hum = [human_keypoints(p) for p in (clip.pos_h1, clip.pos_h2)]
    return _height_ratio(
        np.mean([estimate_height(w["head"], feet(w)) for w in rob]),
        np.mean([estimate_height(h["head"], feet(h)) for h in hum]),
    )


def _skating_block(
    fp, sole, fps, theta, floor_height, foot_names=(), near_ground=NEAR_GROUND_M
) -> dict:
    """PDF skating definition (primary) plus labelled secondary diagnostics, for one robot."""
    height_src = "true per-frame sole z" if sole is not None else "link origin z"
    prim = {
        **foot_skating(
            fp, fps, theta, floor_height=floor_height, foot_z=sole, near_ground=near_ground
        ),
        "definition": f"PDF: frames where a foot below {near_ground} m moves horizontally faster than theta, / T; foot height = {height_src}",  # noqa: E501 (retained literal/expectation)
    }
    z = sole if sole is not None else fp[:, :, 2]
    off = float(
        np.median(z.min(axis=1))
    )  # one constant per clip: the typical height of the lower foot
    sec = {
        "speed_distribution_near_ground": {
            "median_cm_s": prim["near_ground_speed_median_cm_s"],
            "p95_cm_s": prim["near_ground_speed_p95_cm_s"],
            "note": "horizontal speed of near-ground foot-frames; diagnostic",
        },
        "strict_near_ground_t_and_t1": {
            **foot_skating(
                fp,
                fps,
                theta,
                floor_height=floor_height,
                foot_z=sole,
                strict_both_frames=True,
                near_ground=near_ground,
            ),
            "note": "diagnostic: near ground at BOTH t and t+1",
        },
        "constant_floor_offset": {
            **foot_skating(
                fp,
                fps,
                theta,
                floor_height=floor_height + off,
                foot_z=sole,
                near_ground=near_ground,
            ),
            "floor_offset_m": off,
            "note": "diagnostic: ONE constant per-clip offset (median over frames of "
            "the lower foot's height) "
            "subtracted, so the near-ground test is not confounded by feet "
            "that sit below the floor "
            "in every frame",
        },
        "peak": skating_peak(
            fp, fps, theta, floor_height=floor_height, foot_z=sole, near_ground=near_ground
        ),
    }
    if sole is not None:
        sec["pdf_literal_link_origin"] = {
            **foot_skating(fp, fps, theta, floor_height=floor_height, near_ground=near_ground),
            "note": "link-origin height instead of the true sole",
        }
    if sec["peak"] and foot_names:
        sec["peak"]["foot"] = foot_names[sec["peak"]["foot_index"]]
    return {"primary_pdf_definition": prim, "secondary_diagnostics": sec}


def _penetration_block(fp, sole, fixed_offset, floor_height) -> dict:
    v = foot_floor_penetration_variants(fp, sole, fixed_offset, floor_height)
    stat = (
        "max_depth_cm",
        "median_depth_cm",
        "mean_depth_cm",
        "median_depth_cm_penetrating",
        "mean_depth_cm_penetrating",
        "frac_deeper_than_1cm",
    )

    def g(tag, k):
        return v[
            f"n_foot_floor_penetration_frames_{tag}"
            if k == "n_frames_penetrating"
            else f"foot_floor_penetration_{k}_{tag}"
        ]

    out = {}
    if sole is not None:
        out["headline_true_sole"] = {
            **{k: g("sole", k) for k in stat},
            "n_frames": v["n_frames"],
            "definition": "per-frame depth of the deepest foot below the floor, true sole z; "
            "median/mean over all frames; frac_deeper_than_1cm = share of frames > 1 cm",
        }
        mx = g("sole", "max_depth_cm")
        out["secondary_duration_tol0_true_sole"] = {
            "duration_frac": g("sole", "duration_frac"),
            "n_frames_penetrating": g("sole", "n_frames_penetrating"),
            "noise_level": bool(mx < NOISE_LEVEL_DEPTH_CM),
            "note": "tolerance 0: any dip below the floor counts as a penetrating "
            "frame, so this is noise-level for a method "
            f"whose max depth is below {NOISE_LEVEL_DEPTH_CM} cm (flagged by noise_level)",
        }
    pdf = {
        "max_depth_cm": g("pdf_literal", "max_depth_cm"),
        "duration_frac": g("pdf_literal", "duration_frac"),
        "n_frames_penetrating": g("pdf_literal", "n_frames_penetrating"),
    }
    if sole is not None:
        pdf["reads_less_than_true_sole_by_cm"] = g("sole", "max_depth_cm") - pdf["max_depth_cm"]
    pdf["note"] = (
        "PDF definition on the link origin. BLIND for a method whose "
        "soles sit at the floor: the origin is "
        "~3.5 cm above the sole of a flat foot, so it reads 0 (as Omni does in your runs: REPORTED)"
    )
    out["secondary_pdf_literal_link_origin"] = pdf
    if fixed_offset is not None:
        out["secondary_fixed_offset"] = {
            "max_depth_cm": g("fixed_offset", "max_depth_cm"),
            "fixed_sole_offset_m": fixed_offset,
            "note": "a constant origin-to-sole offset; wrong for tilted feet",
        }
    return out


def run_clip(
    clip,
    scn,
    cfg,
    *,
    floor_height: float = 0.0,
    theta: float = DEFAULT_THETA_M_S,
    contact_tolerance_cm: float = DEFAULT_CONTACT_TOLERANCE_CM,
    f1_taus=DEFAULT_F1_TAUS_M,
    sweep_taus=DEFAULT_SWEEP_TAUS_M,
    sweep_ks=DEFAULT_SWEEP_KS,
    height_ratio: float = None,
    height_ratio_source: str = None,
    source_file: str = None,
    threshold_origins: dict = None,
    near_ground_m: float = NEAR_GROUND_M,
    settings: TH.ThresholdSettings = None,
) -> dict:
    """height_ratio: ONE fixed robot/human ratio for a whole comparison (so AWD scaling and the
    robot torso-box depth
    do not differ between methods). If None it is estimated from this clip alone."""
    T, names = clip.n_frames, clip.link_names
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    # Wrist keypoints without palm offset: used for AWD and the PDF wrist-to-wrist F1.
    w1 = robot_keypoints(clip.pos_r1, names, cfg.keypoints)
    w2 = robot_keypoints(clip.pos_r2, names, cfg.keypoints)
    # Contact-distance keypoints: with the optional palm offset (default 0 = link origin).
    r1 = robot_keypoints(clip.pos_r1, names, cfg.keypoints, cfg.hand_offset_m)
    r2 = robot_keypoints(clip.pos_r2, names, cfg.keypoints, cfg.hand_offset_m)

    def feet(kp):
        return np.stack([kp["left_ankle"], kp["right_ankle"]], axis=1)

    ratio_this_clip = _height_ratio(
        np.mean([estimate_height(w["head"], feet(w)) for w in (w1, w2)]),
        np.mean([estimate_height(h["head"], feet(h)) for h in (h1, h2)]),
    )
    ratio = ratio_this_clip if height_ratio is None else float(height_ratio)
    ratio_source = height_ratio_source or (
        "estimated from this clip" if height_ratio is None else "fixed by the caller"
    )

    ana = analyze_human(scn, h1, h2)
    kcheck = check_human_keypoints(clip.pos_h1)
    warnings = list(ana.warnings) + [f"human keypoint check: {f}" for f in kcheck["failures"]]
    box = (scn.torso_depth_m, scn.torso_margin_m)
    pairs = scn.contact_pairs or scn.forbidden_pairs  # reach measures its sanity pairs

    def wants(name, scope):
        return name in scn.metrics_in_scope(scope)

    d_h = d_r = series_r = None
    if pairs:
        d_h = min_distance(pair_distance_series(pairs, h1, h2, *box))
        series_r = pair_distance_series(pairs, r1, r2, *box, depth_scale=ratio)
        d_r = min_distance(series_r)

    whole, inwin = {}, {}
    robots = ((1, clip.pos_r1, h1), (2, clip.pos_r2, h2))

    sole = {1: clip.sole_z_r1, 2: clip.sole_z_r2}
    if wants("foot_skating", "whole_clip"):
        whole["foot_skating"] = {}
        for i, pos, _ in robots:
            fp = pos[:, cfg.foot_indices(names)]
            blk = _skating_block(
                fp, sole[i], clip.fps, theta, floor_height, cfg.foot_links, near_ground_m
            )
            blk["theta_sweep"] = foot_skating_theta_sweep(
                fp,
                clip.fps,
                DEFAULT_THETA_SWEEP_M_S,
                floor_height=floor_height,
                foot_z=sole[i],
                near_ground=near_ground_m,
            )
            whole["foot_skating"][f"robot{i}"] = blk
        whole["foot_sliding_holosoma_style"] = {}
        for i, pos, _ in robots:
            hum = (clip.pos_h1, clip.pos_h2)[i - 1]
            if hum.shape[1] <= max(HUMAN_FOOT_JOINTS):
                whole["foot_sliding_holosoma_style"][f"robot{i}"] = {
                    "status": "skipped",
                    "reason": f"the human array has {hum.shape[1]} joints; foot joints "
                    f"{HUMAN_FOOT_JOINTS} are needed",
                }
                continue
            whole["foot_sliding_holosoma_style"][f"robot{i}"] = {
                **foot_sliding_holosoma_style(
                    pos[:, cfg.foot_indices(names)], hum[:, list(HUMAN_FOOT_JOINTS)], clip.fps
                ),
                "human_foot_joints": list(HUMAN_FOOT_JOINTS),
                "robot_foot_links": list(cfg.foot_links),
                "note": "holosoma-style: human foot xy step <= 0.01 m = planted; robot "
                "step > 0.01 m while planted = sliding. The robot side is the "
                "ankle_roll link origin (no toe link is emitted), the human side "
                "the SMPL-X foot joint",
            }
    if wants("foot_floor_penetration", "whole_clip"):
        whole["foot_floor_penetration"] = {
            f"robot{i}": _penetration_block(
                pos[:, cfg.foot_indices(names)], sole[i], cfg.foot_sole_offset_m, floor_height
            )
            for i, pos, _ in robots
        }
        whole["foot_floor_penetration_tol"] = {
            f"robot{i}": (
                {
                    **foot_floor_penetration_tol(
                        pos[:, cfg.foot_indices(names)], floor_height=floor_height, foot_z=sole[i]
                    ),
                    "note": "holosoma-style secondary: a frame penetrates only if a foot's "
                    "true sole z is below -0.01 m",
                }
                if sole[i] is not None
                else {
                    "status": "skipped",
                    "reason": "the clip carries no sole geometry (link-origin height used)",
                }
            )
            for i, pos, _ in robots
        }
    if wants("inter_robot_penetration", "whole_clip"):
        radii = cfg.radii_for(names)
        cpairs = contact_link_pairs(scn.contact_pairs, cfg.keypoints, cfg.torso_links, names)
        whole["inter_robot_penetration"] = inter_robot_penetration(
            clip.pos_r1, clip.pos_r2, radii, radii, cpairs, contact_tolerance_cm
        )
        whole["inter_robot_penetration_detail"] = penetration_detail(
            clip.pos_r1,
            clip.pos_r2,
            radii,
            radii,
            cpairs,
            names,
            contact_tolerance_cm,
            clip.fps,
            cfg.radius_labels(names),
        )
        whole["inter_robot_penetration_exclusion_sets"] = _exclusion_set_block(
            clip, scn, cfg, radii, cpairs, contact_tolerance_cm
        )
    if wants("jerk", "whole_clip"):
        roles = [r for r in ROLES if r in cfg.keypoints]
        ridx = [names.index(cfg.keypoints[r]) for r in roles]
        hidx = [DEFAULT_HUMAN_KEYPOINTS[r] for r in roles]
        whole["jerk"] = {
            f"robot{i}": jerk_vs_human(pos, hp, clip.fps, ridx, hidx)
            for (i, pos, _), hp in zip(robots, (clip.pos_h1, clip.pos_h2), strict=False)
        }
    if d_h is not None:
        if wants("contact_preservation", "whole_clip"):
            whole["contact_preservation"] = contact_preservation(d_h, d_r, 0.35)
        if wants("f1_whole_clip", "whole_clip"):
            whole["f1"] = contact_f1_by_tau(d_h, d_r, f1_taus)
        if wants("f1_wrist_pdf", "whole_clip"):
            dh4, dr4 = wrist_pair_distances(h1, h2), wrist_pair_distances(w1, w2)
            names4 = list(HAND_PAIRS)
            dh2 = np.stack([dh4[n] for n in ("left_left", "right_right")])
            dr2 = np.stack([dr4[n] for n in ("left_left", "right_right")])

            def f1(ns):
                return contact_f1_by_tau(
                    np.stack([dh4[n] for n in ns]), np.stack([dr4[n] for n in ns]), f1_taus
                )

            whole["f1_wrist_pdf"] = {
                "definition": "PDF: wrist-to-wrist, left-left and right-right pairs, "
                "micro-averaged over frames and both pairs (the PDF text does not say which "
                "two pairs: REPORTED 'both hand pairs')",
                **contact_f1_by_tau(dh2, dr2, f1_taus),
                "by_pair": {n: contact_f1_by_tau(dh4[n], dr4[n], f1_taus) for n in names4},
                "pair_choices": {label: f1(ns) for label, ns in PAIR_CHOICES.items()},
                "pair_stats": {
                    n: {
                        "human": series_stats(dh4[n], clip.fps, f1_taus),
                        "robot": series_stats(dr4[n], clip.fps, f1_taus),
                    }
                    for n in names4
                },
            }
            dh_any, dr_any = hand_to_hand_min(h1, h2), hand_to_hand_min(w1, w2)
            whole["f1_wrist_pdf_any_pair"] = {
                "definition": "PDF wrist F1 (any pair): wrist-to-wrist distance = minimum over "
                "the four pairs LL, RR, LR, RL, "
                "one series, contact when it is below tau",
                **contact_f1_by_tau(dh_any, dr_any, f1_taus),
            }
    if wants("awd", "whole_clip"):

        def k(kp):
            return np.stack([kp[r] for r in AWD_ROLES], axis=1)

        whole["awd"] = awd(k(w1), k(w2), k(h1), k(h2), ratio, return_matrix=True)
    if wants("jpe", "whole_clip"):
        if clip.pos_h1_rescaled is None or clip.pos_h2_rescaled is None:
            whole["jpe"] = {
                "status": "skipped",
                "reason": "pos_h1_rescaled/pos_h2_rescaled not provided by the adapter",
            }
        else:
            roles = [r for r in ROLES if r in cfg.keypoints]
            ridx = [names.index(cfg.keypoints[r]) for r in roles]
            hidx = [DEFAULT_HUMAN_KEYPOINTS[r] for r in roles]
            whole["jpe"] = {
                f"robot{i}": jpe(pos, hp, ridx, hidx)
                for (i, pos, _), hp in zip(
                    robots, (clip.pos_h1_rescaled, clip.pos_h2_rescaled), strict=False
                )
            }
    if not scn.expect_contact and scn.forbidden_pairs:
        k1, k2 = r1, r2
        whole["reach_sanity"] = evaluate_reach(scn, k1, k2, ratio)

    sensitivity = None
    if ana.windows and d_h is not None:
        mask = ana.mask
        hold = ana.phase_labels == HOLD
        if wants("f1_in_window", "in_window"):
            inwin["f1"] = contact_f1_by_tau(d_h, d_r, f1_taus, mask)
        if wants("hand_gap", "in_window"):
            inwin["hand_gap"] = hand_gap(d_r, d_h, mask, hold)
            inwin["hand_gap"]["measurement_point"] = hand_point(cfg)["short"]
        if wants("hand_gap", "in_window") and any(q.b == "torso" for q in pairs):
            dc_h = min_distance(pair_distance_series(pairs, h1, h2, *box, torso_distance="center"))
            dc_r = min_distance(
                pair_distance_series(
                    pairs, r1, r2, *box, depth_scale=ratio, torso_distance="center"
                )
            )
            inwin["hand_gap_torso_center"] = hand_gap(dc_r, dc_h, mask, hold)
            inwin["hand_gap_torso_center"]["measurement_point"] = hand_point(cfg)["short"]
            inwin["hand_gap_torso_center"]["note"] = (
                "distance to the torso box centre; 'hand_gap' above is to the "
                "box surface. Source definition unverified: both reported"
            )
        if wants("success", "in_window") and scn.success["type"] != "none":
            inwin["success"] = _success_variants(scn, series_r, mask, r1, r2, pairs, box, ratio)
            _label_success(inwin["success"], scn)
        if wants("wrist_in_torso", "in_window"):
            inwin["wrist_in_torso"] = {
                "robot": wrist_in_torso_share(r1, r2, mask, *box, depth_scale=ratio),
                "human_baseline": wrist_in_torso_share(h1, h2, mask, *box),
            }
        if scn.success["type"] != "none":
            sensitivity = window_sensitivity(scn, d_h, series_r, r1, r2, sweep_taus, sweep_ks)
    else:
        inwin["status"] = "no_contact_window" if pairs else "no_contact_pairs_in_scenario"

    hug = None
    if d_h is not None and scn.success["type"] == "hug":
        dh_hand, dr_hand = hand_to_hand_min(h1, h2), hand_to_hand_min(r1, r2)
        dtt = torso_center_distance(h1, h2, *box)
        hug = hug_diagnostics(scn, clip.fps, d_h, d_r, dtt, dh_hand, dr_hand, ratio, f1_taus)
        if hug["current_trigger_window"]["covers_whole_clip"]:
            warnings.append(
                f"DEGENERATE trigger: the contact window ({scn.name}, tau "
                f"{scn.tau_m:g} m, k {scn.k_frames}) is the whole clip "
                f"(frames 0-{T}); the human is inside the threshold on every "
                "frame, so in-window metrics are whole-clip metrics"
            )
    hgd = None
    if pairs and scn.success["type"] in ("hug", "handshake"):
        hgd = hand_gap_definitions(
            scn.name,
            names,
            clip.pos_r1,
            clip.pos_r2,
            h1,
            h2,
            ana.mask if ana.windows else np.zeros(T, dtype=bool),
            ratio,
            clip.fps,
            {
                "left_wrist": cfg.keypoints["left_wrist"],
                "right_wrist": cfg.keypoints["right_wrist"],
            },
        )
    if sensitivity and sensitivity.get("degenerate"):
        warnings.append("DEGENERATE sweep: " + sensitivity["summary"])

    # Alignment evidence (recorded, never applied): right-wrist distance, robot vs human, lags
    # -10..+10 frames.
    dh_w = np.linalg.norm(h1["right_wrist"] - h2["right_wrist"], axis=-1)
    dr_w = np.linalg.norm(w1["right_wrist"] - w2["right_wrist"], axis=-1)
    alignment = {
        "signal": "right-wrist to right-wrist distance, robot frame t vs human frame t + lag",
        "raw_metres": lag_alignment(dr_w, dh_w),
        "scale_normalised": lag_alignment(dr_w, dh_w, normalize=True),
        "data_shifted": False,
    }
    prov = json.loads(clip.provenance) if clip.provenance else None
    obs = {}
    if prov and prov.get("observations"):
        o = prov["observations"]
        obs = {
            "joint_limits_from": prov.get("joint_limits_from"),
            "joint_limit_violations": {k: v["joint_limit_violations"] for k, v in o.items()},
            "near_constant_joints": {k: v["near_constant_joints"] for k, v in o.items()},
            "observed_range_rad": {k: v.get("observed_range_rad") for k, v in o.items()},
            "limits_rad": {k: v.get("limits_rad") for k, v in o.items()},
        }
    label = variant_label(clip)
    warnings += degenerate_f1_warnings({"whole_clip": whole, "in_window": inwin})
    if clip.source == "physics_output" and clip.root_pinned:
        warnings.append(
            "pd_pinned_root: the root is pinned to the reference at every "
            "substep, so fall rate, mutual fall "
            "rate and global tracking error are 0 by construction and are not reported"
        )

    # every threshold this result used, with its basis and where its value came from
    # (evalkit.thresholds; nothing here changes a value)
    o, S = threshold_origins or {}, settings or TH.ThresholdSettings()
    th = {
        **scn.thresholds(),
        "skating.theta_m_s": S.entry("skating.theta_m_s", float(theta), o.get("skating.theta_m_s")),
        "skating.near_ground_m": S.entry(
            "skating.near_ground_m", float(near_ground_m), o.get("skating.near_ground_m")
        ),
        "floor.height_m": S.entry("floor.height_m", float(floor_height), o.get("floor.height_m")),
        "contact.tolerance_cm": S.entry(
            "contact.tolerance_cm", float(contact_tolerance_cm), o.get("contact.tolerance_cm")
        ),
        "f1.taus_m": S.entry("f1.taus_m", [float(t) for t in f1_taus], o.get("f1.taus_m")),
    }
    result = {
        "meta": {
            "clip_id": clip.clip_id,
            "method": clip.method,
            "robot": clip.robot,
            "source": clip.source,
            "fps": clip.fps,
            "n_frames": T,
            "scenario": scn.name,
            "floor_height_m": float(floor_height),
            "floor_snap": "none (scored on raw adapter output)",
            "skating_theta_m_s": float(theta),
            "skating_theta_sweep_m_s": list(DEFAULT_THETA_SWEEP_M_S),
            "f1_taus_m": [float(t) for t in f1_taus],
            "contact_tolerance_cm": float(contact_tolerance_cm),
            "fixed_sole_offset_m": cfg.foot_sole_offset_m,
            "foot_height_primary": "true per-frame sole z"
            if clip.sole_z_r1 is not None
            else "link origin (clip has no sole geometry)",
            "height_ratio_robot_over_human": ratio,
            "height_ratio_source": ratio_source,
            "height_ratio_estimated_from_this_clip": ratio_this_clip,
            "variant": label,
            "root_pinned": clip.root_pinned,
            "source_file": source_file or (prov or {}).get("run_dir"),
            "alignment": alignment,
            "torso_depth_m_human": scn.torso_depth_m,
            "torso_depth_m_robot": scn.torso_depth_m * ratio,
            "torso_margin_m": scn.torso_margin_m,
            "hand_offset_m": {k: list(v) for k, v in cfg.hand_offset_m.items()},
            "human_keypoint_check": kcheck,
            "keypoint_profile": cfg.keypoint_profile,
            "keypoint_links": dict(cfg.keypoints),
            "hand_gap_point": hand_point(cfg),
            "thresholds": th,
            "threshold_summary": TH.summary_text(TH.summarize(th)),
            "provenance": prov,
        },
        "scenario": ana.to_dict(),
        "whole_clip": whole,
        "in_window": inwin,
        "window_sensitivity": sensitivity,
        "hug_diagnostics": hug,
        "hand_gap_definitions": hgd,
        "observations": obs,
        "warnings": warnings,
    }
    if d_h is not None:  # arrays for plots; keys starting with "_" are never written to JSON/CSV
        result["_arrays"] = {
            "d_human": d_h,
            "d_robot": d_r,
            "window_mask": ana.mask,
            "fps": clip.fps,
            "windows": ana.windows,
            "pairs": [(q.a, q.b, q.symmetric) for q in pairs],
        }
        if hug:
            result["_arrays"]["hug_human"] = {
                "wrist_to_torso_box_m": d_h,
                "torso_to_torso_centre_m": dtt,
                "hand_to_hand_min4_m": dh_hand,
                **{f"wrist_{n}_m": v for n, v in wrist_pair_distances(h1, h2).items()},
            }
    return result


def degenerate_f1_warnings(res: dict) -> list:
    """One warning per F1 block (all of its taus together) with a degenerate tau: n_contact_frames
    is 0 or equals
    n_frames, so F1 is printed as 'degenerate' and the number is not meaningful."""
    found = {}

    def walk(node, path):
        if isinstance(node, dict):
            if node.get("degenerate") is True and "n_contact_frames" in node and "f1" in node:
                found.setdefault(".".join(path[:-1]), []).append(
                    f"{node.get('tau_m', float('nan')):g} m: "
                    f"{node['n_contact_frames']}/{node['n_frames']}"
                    + (" (none to find)" if node["n_contact_frames"] == 0 else " (all frames)")
                )
            for k, v in node.items():
                walk(v, path + [str(k)])

    walk(res, [])
    return [
        f"DEGENERATE F1 at {k}: n_contact_frames/n_frames = "
        + "; ".join(v)
        + ". 0 = nothing to find; all frames = an always-touching robot also scores 1.0"
        for k, v in found.items()
    ]


def _exclusion_set_block(clip, scn, cfg, radii, cpairs, tol_cm) -> dict:
    """Headline inter-robot penetration under two labelled exclusion sets; hand x head and hand x
    hand always counted."""
    names = clip.link_names
    s1, s2 = exclusion_sets(scn.contact_pairs, names, cfg.keypoints, cfg.torso_links)
    pick = (
        "inter_robot_penetration_max_depth_cm",
        "inter_robot_penetration_duration_frac",
        "n_inter_robot_penetration_frames",
        "contact_tolerance_cm",
        "n_contact_pairs",
    )
    blk = {}
    for key, label, pairs in (
        (
            "set1",
            "set 1: scenario contact pairs on the profile's wrist links x "
            "torso (anatomical: wrist_yaw x torso)",
            s1,
        ),
        ("set2", "set 2: set 1 + rubber_hand x torso", s2),
    ):
        r = inter_robot_penetration(clip.pos_r1, clip.pos_r2, radii, radii, pairs, tol_cm)
        d = penetration_detail(
            clip.pos_r1,
            clip.pos_r2,
            radii,
            radii,
            pairs,
            names,
            tol_cm,
            clip.fps,
            cfg.radius_labels(names),
        )
        blk[key] = {
            "label": label,
            **{k: r[k] for k in pick},
            "max_depth_cm_all_pairs": r["inter_robot_penetration_max_depth_cm_unexcluded"],
            "worst_non_excluded_pair": d["worst_non_excluded_pair"],
            "top_pairs": d["top_pairs"],
            "n_excluded_link_pairs": len(pairs),
            "excluded_pairs": [[names[i], names[j]] for i, j in pairs],
        }
    blk["always_counted"] = counted_class_depths(
        clip.pos_r1, clip.pos_r2, radii, radii, names, clip.fps, (s1, s2)
    )
    blk["note"] = (
        "`inter_robot_penetration` (above) is set 1. Set 2 adds "
        "rubber_hand x torso. hand x head and hand x hand are in "
        "neither set and are counted from depth > 0 in both."
    )
    return blk


def _label_success(variants: dict, scn) -> None:
    """The yes/no's label says whether its distance is the shipped default or a user value
    (windows.py only knows the number)."""
    e = scn.thresholds().get("success.dist_m")
    for v in variants.values():
        if isinstance(v, dict) and "threshold_label" in v and e:
            v["threshold_label"] = TH.threshold_phrase(e["value"], e["unit"], e["origin"])
            if scn.success["type"] == "distance_share":
                v["threshold_label"] += (
                    f"; at least {scn.success['share_of_window'] * 100:g}% of human window frames"
                )


def _success_variants(scn, series_r, mask, r1, r2, pairs, box, ratio) -> dict:
    kind = scn.success["type"]
    if kind == "handshake":
        pos = dataclasses.replace(scn, success={**scn.success, "std_of": "position"})
        return {
            "distance_std": {
                **evaluate_success(scn, series_r, mask, r1, r2),
                "note": "PDF-literal default (std of distance)",
            },
            "position_std": {
                **evaluate_success(pos, series_r, mask, r1, r2),
                "note": "labelled variant (std of the hand midpoint); NOT claimed to be the "
                "Beyond Mimicry definition: verify against the paper",
            },
        }
    if kind in ("distance_duration", "distance_share"):
        return {
            kind: {
                **evaluate_success(scn, series_r, mask),
                "note": (
                    "reader-selected share of human-window frames on the scenario's contact pairs"
                    if kind == "distance_share"
                    else "generic distance-and-duration rule on the scenario's contact pairs"
                ),
            }
        }
    center = pair_distance_series(pairs, r1, r2, *box, depth_scale=ratio, torso_distance="center")
    return {
        "box_surface": {
            **evaluate_success(scn, series_r, mask),
            "note": "distance to the torso box surface",
        },
        "torso_center": {
            **evaluate_success(scn, center, mask),
            "note": "distance to the torso box centre",
        },
        "note": "the source definition of '0.45 m from partner torso' is "
        "unverified; both are reported",
    }
