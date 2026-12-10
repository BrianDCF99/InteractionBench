"""Flat metric registry (one list per stage) with tags, and the derived-metrics table.

Tags on every metric: stage (kinematic | physics), unit (per_agent | pair), scope (whole_clip |
in_window),
source (reference | physics_output = the clip source the metric requires). The README tables are
generated from
this file (`evalkit metrics-table`), a test keeps them equal, and report.json / report.csv carry
the tags of every
result key. Nothing here changes a metric value.
"""

from __future__ import annotations

from dataclasses import dataclass

STAGES = ("kinematic", "physics")


@dataclass(frozen=True)
class Metric:
    name: str  # as shown in the README / report
    stage: str
    unit: str  # per_agent | pair  (NOT the value unit)
    scope: str  # whole_clip | in_window
    source: str  # reference | physics_output
    value_unit: str
    definition: str
    bad: str
    result_key: str = (
        ""  # "<scope>.<key>" in the result dict (tag lookup); "" = not in report.json yet
    )
    kind: str = "base"  # base | derived (see DERIVED)
    status: str = "implemented"


def _k(name, unit, scope, source, value_unit, definition, bad, result_key="", **kw):
    return Metric(
        name, "kinematic", unit, scope, source, value_unit, definition, bad, result_key, **kw
    )


def _p(name, unit, scope, source, value_unit, definition, bad, result_key="", **kw):
    return Metric(
        name, "physics", unit, scope, source, value_unit, definition, bad, result_key, **kw
    )


METRICS = (
    _k(
        "skating_duration_frac",
        "per_agent",
        "whole_clip",
        "reference",
        "fraction, lower is better, target 0",
        "frames where a foot with h < 0.05 m moves horizontally faster than theta, divided by T",
        "feet slide while planted: retargeting artefact. Compare across "
        "`theta_sweep`; a ranking that flips with theta is not robust",
        "whole_clip.foot_skating",
    ),
    _k(
        "skating_max_vel_cm_s",
        "per_agent",
        "whole_clip",
        "reference",
        "cm/s",
        "max horizontal foot speed over near-ground frames",
        "rare but violent sliding that the duration hides. NaN means the "
        "foot was never near the ground",
        "whole_clip.foot_skating",
    ),
    _k(
        "skating_duration_per_stance_frac",
        "per_agent",
        "whole_clip",
        "reference",
        "fraction, lower is better",
        "second, optional denominator: skating frames / stance frames "
        "(stance = near-ground frames, or a supplied mask)",
        "same as above; the PDF's `/T` version stays primary. Not "
        "claimed comparable to any paper's table",
        "whole_clip.foot_skating",
    ),
    _k(
        "foot_floor_penetration_duration_frac_{sole,pdf_literal}",
        "per_agent",
        "whole_clip",
        "reference",
        "fraction, lower is better",
        "frames where foot height (z - floor - offset) < 0, divided by "
        "T. `sole`: true per-frame sole z. `pdf_literal`: link origin as "
        "in the PDF",
        "leg-length mismatch makes the foot sink",
        "whole_clip.foot_floor_penetration",
    ),
    _k(
        "penetration_duration_tol_1cm",
        "per_agent",
        "whole_clip",
        "reference",
        "fraction, lower is better",
        "frames where the true sole z is below -0.01 m (holosoma's "
        "penetration tolerance), divided by T; worse robot at the headline",
        "the foot sinks more than 1 cm; ignores the sub-centimetre dips "
        "the tolerance-0 duration counts",
        "whole_clip.foot_floor_penetration_tol",
    ),
    _k(
        "foot_sliding_holosoma_style, foot_sliding_holosoma_style_max_speed",
        "per_agent",
        "whole_clip",
        "reference",
        "fraction, lower is better / cm/s",
        "frames where the human foot's xy step is <= 0.01 m (planted) "
        "and the robot foot's step is > 0.01 m, divided by frames where "
        "either foot "
        "is planted; max sliding speed = robot step * fps",
        "the robot foot moves while the human foot stays put. The robot "
        "side is the ankle link origin, not a toe",
        "whole_clip.foot_sliding_holosoma_style",
    ),
    _k(
        "foot_floor_penetration_max_depth_cm_{sole,pdf_literal}",
        "per_agent",
        "whole_clip",
        "reference",
        "cm, lower is better",
        "deepest sink, same two variants",
        "worst-case floor clip",
        "whole_clip.foot_floor_penetration",
    ),
    _k(
        "inter_robot_penetration_max_depth_cm, _duration_frac, n_inter_robot_penetration_frames",
        "pair",
        "whole_clip",
        "reference",
        "cm / fraction / frames",
        "sphere-per-link overlap between robots (approximation). Overlap "
        "on exclusion set 1 (wrist_yaw x torso) is allowed up to "
        "`contact_tolerance_cm`; deeper counts with its full depth. "
        "Exclusion set 2 (+ rubber_hand x torso) is reported beside it "
        "(`inter_robot_penetration_exclusion_sets`); hand x head and "
        "hand x hand are always counted",
        "robots interpenetrate",
        "whole_clip.inter_robot_penetration",
    ),
    _k(
        "inter_robot_penetration_*_unexcluded",
        "pair",
        "whole_clip",
        "reference",
        "cm / fraction / frames",
        "every link pair, no tolerance",
        "what the number would be if intended contact counted too",
        "whole_clip.inter_robot_penetration",
    ),
    _k(
        "jerk_mean_m_s3, jerk_std_m_s3",
        "per_agent",
        "whole_clip",
        "reference",
        "m/s^3, lower is better",
        "mean/std of the norm of the third position difference over "
        "joints and frames, next to the human baseline",
        "retargeting jitter. Compare against the human value, not against 0",
        "whole_clip.jerk",
    ),
    _k(
        "contact_preservation_frac",
        "pair",
        "whole_clip",
        "reference",
        "fraction, higher is better, target 1",
        "recall at tau = 0.35 m: frames with robot distance < tau among "
        "frames with human distance < tau",
        "robot misses contact the human made. NaN (with "
        "`n_contact_frames = 0`) if the human never touches",
        "whole_clip.contact_preservation",
        kind="derived",
    ),
    _k(
        "awd_cross_m (primary), awd_full_m (PDF-literal)",
        "pair",
        "whole_clip",
        "reference",
        "m, lower is better",
        "mean abs difference of pairwise keypoint distances between the "
        "two agents (see Deviations)",
        "the robots are in the wrong spatial relationship",
        "whole_clip.awd",
        kind="derived",
    ),
    _k(
        "f1.tau_* (precision, recall, f1, accuracy, n_contact_frames, n_frames)",
        "pair",
        "whole_clip",
        "reference",
        "fraction, higher is better",
        "contact per frame at tau, y = human distance < tau, yhat = "
        "robot distance < tau, micro-averaged",
        "low recall: robot misses contact; low precision: robot touches when it should not",
        "whole_clip.f1",
        kind="derived",
    ),
    _k(
        "f1.tau_* (in window)",
        "pair",
        "in_window",
        "reference",
        "fraction",
        "same, only frames inside the human contact windows",
        "blind to false positives outside the window",
        "in_window.f1",
        kind="derived",
    ),
    _k(
        "f1_wrist_pdf.tau_*",
        "pair",
        "whole_clip",
        "reference",
        "fraction",
        "PDF wrist-to-wrist F1 over both hand pairs (for comparing old "
        "numbers); `f1_wrist_pdf_any_pair` = min over the four pairs",
        "as above",
        "whole_clip.f1_wrist_pdf",
        kind="derived",
    ),
    _k(
        "hand_gap.in_window, .hold (robot_mean_m, robot_max_m, abs_error_vs_human_mean_m)",
        "pair",
        "in_window",
        "reference",
        "m, lower is usually better",
        "robot contact distance inside the human window and in its hold phase",
        "hands do not meet",
        "in_window.hand_gap",
        kind="derived",
    ),
    _k(
        "success.*",
        "pair",
        "in_window",
        "reference",
        "bool",
        "handshake / hug criterion on the robot (see Scenarios)",
        "interaction did not succeed",
        "in_window.success",
        kind="derived",
    ),
    _k(
        "wrist_in_torso.robot, .human_baseline",
        "pair",
        "in_window",
        "reference",
        "fraction",
        "share of window frames with a wrist inside the partner's torso box (see Assumptions)",
        "arms pass through the partner's body",
        "in_window.wrist_in_torso",
    ),
    _k(
        "jpe_m",
        "per_agent",
        "whole_clip",
        "reference",
        "m, lower is better",
        "mean distance from each robot keypoint to the rescaled human; needs `pos_h*_rescaled`",
        "robot pose deviates from its rescaled reference",
        "whole_clip.jpe",
    ),
    _k(
        "window_sensitivity",
        "pair",
        "in_window",
        "reference",
        "-",
        "window boundaries and success over a tau x k grid; says whether they are stable or flip",
        "a flip means the window or success result depends on the trigger parameters",
        "window_sensitivity",
    ),
    _k(
        "hug_diagnostics (hand-to-hand gap, trigger sweeps)",
        "pair",
        "in_window",
        "reference",
        "m / frames / s",
        "human distances behind the hug trigger, trigger sweeps, "
        "alternative triggers, hand-to-hand gaps",
        "diagnostic only; no headline",
        "hug_diagnostics",
    ),
    _k(
        "reach_sanity",
        "pair",
        "whole_clip",
        "reference",
        "bool / frames",
        "reach scenarios: pass if no robot frame has a forbidden pair closer than the tau",
        "robot touches when it should not",
        "whole_clip.reach_sanity",
    ),
    _k(
        "observations (joint limits, near-constant joints)",
        "per_agent",
        "whole_clip",
        "reference",
        "rad / counts",
        "recorded, not corrected",
        "see Adapters",
        "observations",
    ),
    _p(
        "global_position_error_m, global_yaw_error_rad",
        "per_agent",
        "whole_clip",
        "physics_output",
        "m / rad, lower is better",
        "PDF 3.3 on the root: mean position and absolute yaw error in "
        "world coordinates (reference vs physics output)",
        "root drifts; 0 by construction for pd_pinned_root, so it raises PinnedRootError there",
    ),
    _p(
        "fall (fell, first_fall_frame)",
        "per_agent",
        "whole_clip",
        "physics_output",
        "bool per clip",
        "PDF 3.4: z error of anchor / end effector > 0.25 m or root "
        "rotation error > 0.8 rad on any frame",
        "robot fell; a flag per clip, aggregated into the fall rate",
        kind="derived",
    ),
    _p(
        "mutual_fell",
        "pair",
        "whole_clip",
        "physics_output",
        "bool per clip",
        "PDF 5.2: either robot fell",
        "at least one robot fell",
        kind="derived",
    ),
    _p(
        "large_angle_ratio",
        "per_agent",
        "whole_clip",
        "physics_output",
        "fraction, lower is better",
        "PDF 3.5: fraction of joint-frames with |theta| > 0.5 rad, floating base excluded",
        "joints saturate at large angles",
    ),
    _p(
        "contact_force_symmetry",
        "pair",
        "whole_clip",
        "physics_output",
        "not defined here",
        "PDF 5.4 (symmetric contact in mocap should produce symmetric "
        "forces); needs `contact_forces` (T,2,3). Definition not implemented",
        "n/a",
        kind="derived",
        status="not implemented (step 7)",
    ),
    _p(
        "mpjpe, local_tracking_error",
        "per_agent",
        "whole_clip",
        "physics_output",
        "m",
        "not written",
        "n/a",
        status="not implemented (step 7)",
    ),
)

DERIVED = (
    (
        "contact label",
        "per frame: y = d_human < tau, yhat = d_robot < tau",
        "pair_contact_distance (human), pair_contact_distance (robot)",
        "kinematic",
    ),
    (
        "precision / recall / F1 / accuracy",
        "from TP, FP, FN, TN of the contact label (micro-averaged)",
        "contact label",
        "kinematic",
    ),
    (
        "contact preservation",
        "recall at tau = 0.35 m",
        "contact label (recall at 0.35)",
        "kinematic",
    ),
    (
        "AWD (cross, full)",
        "mean |D_robot - ratio * D_human| over keypoint pairs",
        "keypoint pair distances (robot), keypoint pair distances (human), height ratio",
        "kinematic",
    ),
    (
        "hand gap error",
        "mean |d_robot - d_human| over window / hold frames",
        "pair_contact_distance (human, robot), human contact window mask",
        "kinematic",
    ),
    (
        "task success",
        "handshake / hug criterion on the robot distance inside the window",
        "pair_contact_distance (robot), human contact window mask",
        "kinematic",
    ),
    (
        "fall rate",
        "share of clips with a fall (z error > 0.25 m or rotation error > 0.8 rad on any frame)",
        "root pose and link z (reference), root pose and link z (physics_output)",
        "physics",
    ),
    (
        "mutual fall rate",
        "share of clips where either robot fell",
        "fall (robot 1), fall (robot 2)",
        "physics",
    ),
    (
        "contact force symmetry",
        "NOT IMPLEMENTED (PDF 5.4)",
        "contact_forces (T,2,3) (physics_output)",
        "physics",
    ),
)


def _record(scope: str, path: str):
    """Registry record of a result key (first record listing it), or None."""
    from .registry import record_for_result_key

    top = path.split(".", 1)[0]
    return record_for_result_key(f"{scope}.{top}") or record_for_result_key(scope)


def tags_for(m) -> dict:
    """Tags of a Metric row or of a registry record."""
    src = m["source_required"] if isinstance(m, dict) else m.source
    g = (lambda k: m[k]) if isinstance(m, dict) else (lambda k: getattr(m, k))
    return {"stage": g("stage"), "unit": g("unit"), "scope": g("scope"), "source": src}


def tag_for_key(scope: str, path: str):
    """Tags of a result key, from configs/metric_registry.yaml. scope: whole_clip / in_window /
    window_sensitivity /
    hug_diagnostics / observations; path: the metric path under that scope. None for an
    unregistered key."""
    r = _record(scope, path)
    return tags_for(r) if r else None


def origin_for_key(scope: str, path: str):
    r = _record(scope, path)
    return (
        None
        if r is None
        else {"origin": r["origin"], "verified": bool(r["verified_against_paper"])}
    )


def tags_str(t) -> str:
    return "" if not t else ";".join(f"{k}={t[k]}" for k in ("stage", "unit", "scope", "source"))


def result_tags(result: dict) -> dict:
    """{'<scope>.<key>': tags} for every top-level key present in a run result (the report.json
    `tags` field)."""
    out = {}
    for scope in ("whole_clip", "in_window"):
        for k in result.get(scope) or {}:
            t = tag_for_key(scope, k)
            if t:
                out[f"{scope}.{k}"] = t
    for scope in ("window_sensitivity", "hug_diagnostics", "hand_gap_definitions", "observations"):
        if result.get(scope):
            out[scope] = tag_for_key(scope, "")
    return out


def result_origins(result: dict) -> dict:
    """{'<scope>.<key>': {'origin', 'verified'}} for every top-level result key (the report.json
    `origin` / `verified` fields)."""
    out = {}
    for scope in ("whole_clip", "in_window"):
        for k in result.get(scope) or {}:
            o = origin_for_key(scope, k)
            if o:
                out[f"{scope}.{k}"] = o
    for scope in ("window_sensitivity", "hug_diagnostics", "hand_gap_definitions", "observations"):
        if result.get(scope):
            out[scope] = origin_for_key(scope, "")
    return out


def _cell(s) -> str:
    return str(s).replace("|", "/")


def metrics_markdown() -> str:
    """The flat metric list per stage plus the derived table, as markdown (pasted into the
    README)."""
    out = []
    for stage in STAGES:
        out += [
            f"**Stage: {stage}**",
            "",
            "| metric | kind | unit | scope | source | value unit | "
            "definition | bad score means | status |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m in (x for x in METRICS if x.stage == stage):
            out.append(
                "| "
                + " | ".join(
                    _cell(c)
                    for c in (
                        f"`{m.name}`",
                        m.kind,
                        m.unit,
                        m.scope,
                        m.source,
                        m.value_unit,
                        m.definition,
                        m.bad,
                        m.status,
                    )
                )
                + " |"
            )
        out.append("")
    out += [
        "**Derived metrics**",
        "",
        "| derived metric | formula | base metrics | stage |",
        "|---|---|---|---|",
    ]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in DERIVED]
    return "\n".join(out)


def metrics_text() -> str:
    """Plain-text version for report.txt: one flat table per stage, then the derived table."""
    from .report import _table

    out = []
    for stage in STAGES:
        rows = [
            [m.name, m.kind, m.unit, m.scope, m.source, m.value_unit, m.status]
            for m in METRICS
            if m.stage == stage
        ]
        out.append(
            _table(
                f"METRICS: {stage} stage (flat list; tags: unit = per_agent | "
                "pair, scope, source required)",
                ["metric", "kind", "unit", "scope", "source", "value unit", "status"],
                rows,
            )
        )
    out.append(
        _table(
            "DERIVED METRICS and the base metrics they come from",
            ["derived metric", "formula", "base metrics", "stage"],
            [list(r) for r in DERIVED],
        )
    )
    return "\n\n".join(out)
