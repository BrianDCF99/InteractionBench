"""Physics section from an InteractionBench outcome (`run.sqlite3`): fall time, tracking error,
contact counts and net forces, and the interaction
metrics measured on the SIMULATED robots, with every value that is measured after a fall marked.
Nothing is simulated here; the outcome is read.

Pieces:
  * physics_clip(): the outcome's sampled configurations at the kept reference frames
    (align_samples: the nearest sampled state, only where one
    lies within half the outcome's sampling interval of the frame), forward kinematics on the same
    model as the kinematic clip
    -> ClipData(source="physics_output", root_pinned=False).
    The root is NOT pinned in these runs, so the fall and global tracking metrics are real (the
    stored PD runs of v1.metrics pinned it).
  * coverage: an outcome that ends before the reference (a terminated trial, a shorter run) is
    measured on the frames it OBSERVED only, frames
    0..k-1. A frame is observed when a sampled state lies within half the sampling interval of it
    (nearest-neighbour quantisation), so the last
    observed frame may lie up to half an interval AFTER the last state (it then uses that state);
    every later frame is counted as not observed and
    is never filled with the last pose. Every number of the block
    (windows, tracking, the hand-gap series, the fall frame) is over those k frames, and
    `source.coverage` says so. The page (tools/build_ib_page.py,
    tools/build_ib_viewer3d.py) shows whole clips only and refuses an outcome that does not cover
    its clip; `evalkit report` reports it.
  * identity: before anything is read the outcome is tied to the clip: the reference.json beside it
    is the clip's reference, the outcome's manifest
    records that same reference hash, the human source hash (when recorded) and, for both actors,
    the bundle digest of the given model, which
    must also be the model the kinematic clip was converted with
    (evalkit.adapters.ib.model_bundle_sha256). Anything else is refused.
  * falls: three rules, each labelled. A: pelvis below 0.45 m for at least 0.2 s (the rule
    InteractionBench's own docs use for these trials,
    docs/scope.md "Validation envelope"; the time is the start of that low stretch). B: a pelvis or
    torso contact with the floor with force > 0.01 N (same docs).
    C: evalkit's PDF rule (physics.fall_check: height error > 0.25 m or root rotation error > 0.8
    rad), at clip frame resolution.
    The fall time used beside the interaction metrics is rule A (None when the robot never falls by
    A).
  * a value is "after a fall" when its frames are at or after the first fall time of EITHER robot
    (mutual fall, PDF 5.2).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from . import thresholds as TH
from .adapters import fk
from .adapters.common import AdapterError
from .adapters.ib import model_bundle_sha256, read_reference, sha256_file
from .adapters.ib_outcome import check_identity, read_identity, read_outcome
from .keypoints import AWD_ROLES, hand_point, human_keypoints, robot_keypoints
from .metrics import physics as P
from .metrics.interaction import awd
from .scenarios.scenario import min_distance, pair_distance_series
from .scenarios.windows import window_share
from .schema import ClipData
from .schemas import stamp

# the shipped defaults live in configs/thresholds.yaml (evalkit.thresholds); the rule in force
# comes from a ThresholdSettings (a thresholds config file or CLI flags)
FALL_Z_M, FALL_MIN_S, TORSO_FORCE_N = (
    TH.default_value(k)
    for k in ("fall.rule_a.pelvis_z_m", "fall.rule_a.min_duration_s", "fall.rule_a.torso_force_n")
)


def rule_a_text(z=FALL_Z_M, s=FALL_MIN_S) -> str:
    return f"pelvis below {z} m for at least {s} s (the rule InteractionBench's docs use; time = start of that stretch)"  # noqa: E501 (retained literal/expectation)


def rule_b_text(force=TORSO_FORCE_N) -> str:
    return f"pelvis or torso touching the floor with a contact force above {force} N (same docs)"


def rule_c_text(z=P.FALL_Z_M, rot=P.FALL_ROT_RAD) -> str:
    return f"PDF 3.4 (evalkit): anchor or end-effector height error above {z} m, or root rotation error above {rot} rad"  # noqa: E501 (retained literal/expectation)


RULE_A, RULE_B, RULE_C = rule_a_text(), rule_b_text(), rule_c_text()


def rule_text(rule: TH.FallRule) -> str:
    """The text of the fall rule in force. Rule A at the shipped numbers is RULE_A exactly."""
    if rule.rule == "C":
        return rule_c_text(rule.height_error_m, rule.rotation_error_rad)
    if rule.rule == "custom":
        t = f"your rule: pelvis below {rule.pelvis_z_m} m for at least {rule.min_duration_s} s"
        t += (
            ""
            if rule.torso_force_n is None
            else f", or a pelvis or torso contact with the floor with a force above {rule.torso_force_n} N"  # noqa: E501 (retained literal/expectation)
        )
        return t + "; time = start of that low stretch, or the first such contact"
    if (rule.pelvis_z_m, rule.min_duration_s) == (FALL_Z_M, FALL_MIN_S):
        return RULE_A
    return (
        f"pelvis below {rule.pelvis_z_m} m for at least {rule.min_duration_s} s (rule A with your numbers; the shipped rule A is {FALL_Z_M} m for {FALL_MIN_S} s; "  # noqa: E501 (retained literal/expectation)
        "time = start of that stretch)"
    )


EE_LINKS = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
SAMPLE_RULE = (
    "nearest sampled state to each kept reference frame, only where "
    "one lies within half the outcome's sampling interval (so a frame "
    "at most half an interval after the last sampled state is "
    "observed, from that state); frames further past the last state "
    "are not "
    "observed and are left out"
)
# Reasons are stated about the inputs this adapter reads (an outcome, its reference and the human
# joint motion), not about one dataset: the integrated evaluation runs them for any clip.
NOT_AVAILABLE = {
    "contact_force_profile": "needs a human force reference (force plate or ground-reaction "
    "data); the human motion import holds joint positions only",
    "terrain_adaptation": "needs uneven terrain with a terrain-aware reference; this adapter "
    "measures against the flat floor of the outcome's contacts only",
    "object_displacement_error": "needs a manipulated object with a reference pose; the "
    "reference and outcome describe the two actors only",
}


def _head(clip: ClipData, k: int) -> ClipData:
    """The first k frames of a clip (arrays only; metadata unchanged)."""
    fields = {}
    for f in dataclasses.fields(clip):
        v = getattr(clip, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == clip.n_frames:
            fields[f.name] = v[:k]
    return dataclasses.replace(clip, **fields)


def align_samples(t_keep, sample_time_s, fps) -> dict:
    """Which kept frames (times t_keep, s) the outcome observed, and the sampled state of each.
    Returns {frames_observed k, frames_total,
    sample_index (k,), max_sample_time_error_ms, tolerance_ms, sample_interval_ms,
    observed_until_s, last_sample_s, complete}.

    The outcome's states sit at its own sampling interval; a frame is observed when the nearest
    state lies within half that interval
    (nearest-neighbour resolution, never more than half a frame). The observed frames must be
    0..k-1 (k >= 2): a frame without a close
    state BEFORE the outcome's last state is a sampling gap and is refused (AdapterError), as is
    sampling coarser than the frame rate.
    At the end of a run that ended early, the same tolerance applies: a frame within half an
    interval after the last state is observed (from
    that state, e.g. frame 0.1001 s against a last state at 0.1000 s with 5 ms sampling); frames
    further past it are not observed."""
    t_keep, st = np.asarray(t_keep, dtype=np.float64), np.asarray(sample_time_s, dtype=np.float64)
    if len(st) < 2 or np.any(np.diff(st) <= 0):
        raise AdapterError("the outcome's sampled states are not at increasing times")
    interval = float(np.median(np.diff(st)))
    if interval > 1.0 / fps + 1e-9:
        raise AdapterError(
            f"the outcome samples its state every {interval * 1e3:.2f} ms, "
            f"coarser than the {1e3 / fps:.2f} ms between kept frames: "
            "nearest-state sampling would repeat states across frames; "
            "record states at least once per frame"
        )
    tol = 0.5 * interval + 1e-6
    j = np.searchsorted(st, t_keep)  # nearest state; a tie goes to the earlier one
    lo, hi = np.clip(j - 1, 0, len(st) - 1), np.clip(j, 0, len(st) - 1)
    sel = np.where(np.abs(st[hi] - t_keep) < np.abs(st[lo] - t_keep), hi, lo)
    err = np.abs(st[sel] - t_keep)
    ok = err <= tol
    k = int(np.argmin(ok)) if not ok.all() else len(t_keep)
    gap = np.nonzero(~ok & (t_keep <= st[-1]))[0]
    if len(gap):
        i = int(gap[0])
        raise AdapterError(
            f"kept frame {i} ({t_keep[i]:.4f} s) has no sampled state within "
            f"{tol * 1e3:.2f} ms (nearest {err[i] * 1e3:.2f} ms away), "
            "although the outcome continues after it: its states have a gap; "
            "the excessive sampling error is refused"
        )
    if k < 2:
        raise AdapterError(
            f"the outcome observes {k} of the {len(t_keep)} kept frames (its "
            f"last state is at {st[-1]:.4f} s): fewer than two frames to measure"
        )
    return {
        "frames_observed": k,
        "frames_total": int(len(t_keep)),
        "sample_index": sel[:k],
        "max_sample_time_error_ms": float(err[:k].max() * 1e3),
        "tolerance_ms": float(tol * 1e3),
        "sample_interval_ms": interval * 1e3,
        "observed_until_s": float(t_keep[k - 1]),
        "last_sample_s": float(st[-1]),
        "reference_end_s": float(t_keep[-1]),
        "complete": k == len(t_keep),
    }


def coverage_record(al: dict, status: str) -> dict:
    """The JSON part of align_samples plus the execution status, as stored in the block's source."""
    rec = {k: v for k, v in al.items() if k != "sample_index"}
    rec["execution_status"] = status
    rec["rule"] = SAMPLE_RULE
    rec["note"] = (
        None
        if al["complete"]
        else f"NOT OBSERVED after {al['observed_until_s']:.3f} s: the outcome "
        f"({status}) has states up to {al['last_sample_s']:.3f} s (a "
        "frame counts "
        f"as observed within {al['tolerance_ms']:.2f} ms, half its "
        "sampling interval, of a state), the reference runs to "
        f"{al['reference_end_s']:.3f} s; frames "
        f"{al['frames_observed']}..{al['frames_total'] - 1} have no "
        "physics data and every value here covers "
        f"frames 0..{al['frames_observed'] - 1} only"
    )
    return rec


def check_lineage(ref_clip: ClipData, run_dir, model_xml) -> dict:
    """Refuse an outcome that is not this clip's run (AdapterError); see the module docstring.
    Returns the identities that were checked."""
    prov = json.loads(ref_clip.provenance)
    run_dir = Path(run_dir)
    ids = [prov["actor_map"]["robot1"], prov["actor_map"]["robot2"]]
    if not (run_dir / "reference.json").is_file():
        raise AdapterError(f"{run_dir}: the outcome folder has no reference.json to check against")
    ref_sha = sha256_file(run_dir / "reference.json")
    if ref_sha != prov["reference"]["sha256"]:
        raise AdapterError(
            f"{run_dir}: its reference.json ({ref_sha[:16]}) is not the "
            f"reference of this clip ({prov['reference']['sha256'][:16]})"
        )
    clip_bundle = (prov.get("model") or {}).get("bundle_sha256")
    if not clip_bundle:
        raise AdapterError(
            f"clip {ref_clip.clip_id} {ref_clip.method}: its npz records no "
            "model bundle digest (converted by an older evalkit); "
            "convert the reference again with `evalkit convert-ib`"
        )
    bundle, _ = model_bundle_sha256(model_xml)
    if bundle != clip_bundle:
        raise AdapterError(
            f"{model_xml}: model bundle {bundle[:16]}, but clip "
            f"{ref_clip.clip_id} {ref_clip.method} was converted with bundle {clip_bundle[:16]}; "
            "pass the same model folder to the report as to convert-ib"
        )
    ident = read_identity(run_dir)
    check_identity(
        ident,
        run_dir,
        reference_sha256=ref_sha,
        source_sha256=(prov.get("import") or {}).get("joint_motion_sha256"),
        model_bundle_sha256=bundle,
        actor_ids=ids,
    )
    return {
        "status": "verified",
        "reference_sha256": ref_sha,
        "model_bundle_sha256": bundle,
        "source_sha256_recorded_by_outcome": ident["source_sha256"],
        "checks": [
            "the reference.json beside the outcome is the clip's reference",
            "the outcome's manifest records that reference_sha256",
            "both actors were simulated with the model bundle the clip was converted with",
            "the outcome's source_sha256 (when recorded) is the clip's joint-motion.json",
        ],
    }


def physics_clip(ref_clip: ClipData, run_dir, model_xml, cfg):
    """(sim ClipData over the observed frames, outcome dict, info dict). info['reference_observed']
    is the kinematic clip cut to the same frames;
    info['coverage'] says which frames those are. Refuses an outcome that is not this clip's run or
    whose sampling is too coarse."""
    prov = json.loads(ref_clip.provenance)
    ids = [prov["actor_map"]["robot1"], prov["actor_map"]["robot2"]]
    run_dir = Path(run_dir)
    lineage = check_lineage(ref_clip, run_dir, model_xml)
    out = read_outcome(run_dir, ids)
    ref = read_reference(run_dir / "reference.json")
    idx = np.arange(0, len(ref["times_ns"]), prov["stride"])
    if len(idx) != ref_clip.n_frames:
        raise AdapterError(
            f"the outcome's reference gives {len(idx)} kept frames, the clip "
            f"has {ref_clip.n_frames}"
        )
    al = align_samples(ref["times_ns"][idx] / 1e9, out["sample_time_s"], ref_clip.fps)
    k, sel = al["frames_observed"], al["sample_index"]
    ref_obs = ref_clip if k == ref_clip.n_frames else _head(ref_clip, k)
    model = fk.load_model(str(model_xml))
    names_base = tuple(cfg.emit_links) or fk.body_names(model)
    q = [out["sample_configuration"][sel, j] for j in (0, 1)]
    pos = [
        fk.fk_links(model, qj, names_base, dict(cfg.body_aliases), dict(cfg.derived_links))[0]
        for qj in q
    ]
    sole = (
        [fk.foot_sole_z(model, qj, cfg.foot_links) for qj in q] if cfg.foot_links else [None, None]
    )
    tick = out["sample_ticks"][sel]
    rr = out["robot_robot_net_force"][tick]  # net force of the other robot on each robot, N
    cov = coverage_record(al, out["status"])
    sim_prov = {
        "adapter": "evalkit.ib_physics.physics_clip",
        "kind": "physics output",
        "run_id": out["run_id"],
        "outcome_dir": str(run_dir),
        "database_sha256": out["database_sha256"],
        "reference_sha256": lineage["reference_sha256"],
        "model_bundle_sha256": lineage["model_bundle_sha256"],
        "sample_rule": SAMPLE_RULE,
        "max_sample_time_error_ms": al["max_sample_time_error_ms"],
        "coverage": cov,
        "lineage": lineage,
    }
    sim = ClipData(
        fps=ref_clip.fps,
        link_names=ref_clip.link_names,
        pos_r1=pos[0],
        pos_r2=pos[1],
        sole_z_r1=sole[0],
        sole_z_r2=sole[1],
        qpos_r1=q[0],
        qpos_r2=q[1],
        pos_h1=ref_obs.pos_h1,
        pos_h2=ref_obs.pos_h2,
        contact_forces=rr,
        clip_id=ref_clip.clip_id,
        method=ref_clip.method,
        robot=ref_clip.robot,
        source="physics_output",
        root_pinned=False,
        provenance=json.dumps(sim_prov),
    )
    return (
        sim,
        out,
        {
            "max_sample_time_error_ms": al["max_sample_time_error_ms"],
            "ids": ids,
            "sample_index": sel,
            "coverage": cov,
            "reference_observed": ref_obs,
            "lineage": lineage,
        },
    )


# ------------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# falls
def fall_rule_a(t, pelvis_z, dt, z_m: float = FALL_Z_M, min_s: float = FALL_MIN_S) -> float | None:
    """Start time of the first stretch with the pelvis below z_m lasting at least min_s (the
    shipped rule A by default); None if there is none."""
    low = np.asarray(pelvis_z) < z_m
    i = 0
    while i < len(t):
        if low[i]:
            j = i
            while j < len(t) and low[j]:
                j += 1
            if t[j - 1] - t[i] + dt >= min_s - 1e-9:
                return float(t[i])
            i = j
        else:
            i += 1
    return None


def _pelvis_at(st, z, x):
    """Pelvis height at time x, interpolated between sampled states; None outside the sampled span
    (never the last value held)."""
    return float(np.interp(x, st, z)) if st[0] - 1e-9 <= x <= st[-1] + 1e-9 else None


def falls(ref_clip, sim_clip, out, rule: TH.FallRule = None) -> dict:
    """ref_clip / sim_clip: the observed frames (physics_clip's reference_observed and sim). rule:
    the fall rule in force (default: the shipped rule A).
    `time_s`, `first_fall_*` and every "after a fall" mark follow that rule. The shipped rule A is
    always computed too (`default_rule`), beside it; rule B (torso or
    pelvis on the floor) and rule C (the PDF's) are reported per robot whichever rule is in
    force."""
    rule = rule or TH.ThresholdSettings().fall_rule()
    dflt = TH.ThresholdSettings().fall_rule()
    dt = out["timestep_ns"] / 1e9
    st = out["sample_time_s"]
    res, shipped = {}, {}
    for k, key in enumerate(("robot1", "robot2")):
        z = out["sample_pelvis"][:, k, 2]
        force = out["torso_floor_force"][:, k]
        a = fall_rule_a(st, z, dt, rule.pelvis_z_m, rule.min_duration_s)
        hit = np.nonzero(force > rule.rule_b_force_n)[0]
        c = P.fall_check(
            ref_clip,
            sim_clip,
            k + 1,
            "pelvis",
            [n for n in EE_LINKS if n in ref_clip.link_names],
            rule.height_error_m,
            rule.rotation_error_rad,
        )
        pdf_time = None if c["first_fall_frame"] is None else c["first_fall_frame"] / ref_clip.fps
        if rule.rule == "C":
            used = pdf_time
        else:
            used = a
            if (
                rule.rule == "custom" and rule.torso_force_n is not None
            ):  # the reader's optional floor-contact condition: whichever comes first
                hc = np.nonzero(force > rule.torso_force_n)[0]
                touch = float(out["tick_time_s"][hc[0]]) if len(hc) else None
                used = min([x for x in (a, touch) if x is not None], default=None)
        shipped[key] = fall_rule_a(st, z, dt, dflt.pelvis_z_m, dflt.min_duration_s)
        res[key] = {
            "fell": used is not None,
            "time_s": used,
            "rule": rule_text(rule),
            "torso_floor_contact_time_s": (float(out["tick_time_s"][hit[0]]) if len(hit) else None),
            "torso_floor_rule": rule_b_text(rule.rule_b_force_n),
            "pdf_rule_first_frame": c["first_fall_frame"],
            "pdf_rule_time_s": pdf_time,
            "pdf_rule": rule_c_text(rule.height_error_m, rule.rotation_error_rad),
            "lowest_pelvis_m": float(z.min()),
            "pelvis_m_first_second": {
                f"{x:.1f}s": _pelvis_at(st, z, x) for x in np.arange(0, 1.01, 0.1)
            },
        }

    def first(ts):
        return min([t for t in ts if t is not None], default=None)

    times = [r["time_s"] for r in res.values() if r["time_s"] is not None]
    res["first_fall_time_s"] = min(times) if times else None
    res["first_fall_frame"] = (
        None if not times else int(math.ceil(min(times) * ref_clip.fps - 1e-9))
    )
    res["rule_selected"] = {
        "rule": rule.rule,
        "text": rule_text(rule),
        "is_default": bool(rule.is_default),
        "values": {
            "pelvis_z_m": rule.pelvis_z_m,
            "min_duration_s": rule.min_duration_s,
            "torso_force_n": rule.torso_force_n,
            "height_error_m": rule.height_error_m,
            "rotation_error_rad": rule.rotation_error_rad,
        },
    }
    ff = first(shipped.values())
    res["default_rule"] = {
        "rule": "A",
        "text": rule_text(dflt),
        "robot1": {"fell": shipped["robot1"] is not None, "time_s": shipped["robot1"]},
        "robot2": {"fell": shipped["robot2"] is not None, "time_s": shipped["robot2"]},
        "first_fall_time_s": ff,
        "first_fall_frame": None if ff is None else int(math.ceil(ff * ref_clip.fps - 1e-9)),
    }
    res["note"] = (
        "a value is marked 'after a fall' when its frames are at or "
        "after the first fall of either robot; pelvis heights past the "
        "outcome's last state are null"
    )
    return res


# ------------------------------------------------------------------------------------------------
# interaction
def headline_gap_cm(clip: ClipData, scn, cfg, ratio):
    """Per-frame hand gap (cm) of the scenario's headline definition for the ROBOTS: hug = closest
    of the four wrist-link pairs,
    otherwise the scenario's contact pair(s). Same construction as runner.run_clip /
    tools/export_gap_curves.py."""
    if scn.name == "hug":
        a, b = (clip.link_names.index(cfg.keypoints[k]) for k in ("left_wrist", "right_wrist"))
        d = np.stack(
            [
                np.linalg.norm(clip.pos_r1[:, i] - clip.pos_r2[:, j], axis=-1)
                for i in (a, b)
                for j in (a, b)
            ]
        )
        return d.min(0) * 100.0
    r1 = robot_keypoints(clip.pos_r1, clip.link_names, cfg.keypoints, cfg.hand_offset_m)
    r2 = robot_keypoints(clip.pos_r2, clip.link_names, cfg.keypoints, cfg.hand_offset_m)
    d = min_distance(
        pair_distance_series(
            scn.contact_pairs, r1, r2, scn.torso_depth_m, scn.torso_margin_m, depth_scale=ratio
        )
    )
    return np.asarray(d) * 100.0


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def physics_success(sim_clip, scn, cfg, ratio, mask, unobserved=0) -> dict:
    """The same interaction criteria as the reference, on observed physics keypoints.

    Normalization is fixed by the reference, never estimated from the simulated pose.
    A partial human window has an unknown full-window verdict; observed counts remain
    available separately. Missing frames are neither synthesized nor removed from the total.
    """
    from .runner import _success_variants

    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or ratio <= 0
    ):
        raise ValueError("physics success needs the positive fixed reference height ratio")
    observed = int(mask.sum())
    common = {
        "height_ratio_robot_over_human": float(ratio),
        "normalization_source": "the fixed ratio used by the kinematic reference",
        "window_frames": observed + unobserved,
        "window_frames_observed": observed,
        "window_frames_not_observed": unobserved,
        "criterion": dict(scn.success),
    }
    if scn.success["type"] == "none":
        return {
            **common,
            "status": "not_applicable",
            "reason": "the scenario has no success task",
            "results": {},
        }
    if not observed:
        return {
            **common,
            "status": "partial" if unobserved else "not_available",
            "reason": "no human window frame has an observed physics sample"
            if unobserved
            else "the human interaction window is empty",
            "results": {},
        }
    keypoints = [
        robot_keypoints(pos, sim_clip.link_names, cfg.keypoints, cfg.hand_offset_m)
        for pos in (sim_clip.pos_r1, sim_clip.pos_r2)
    ]
    box = (scn.torso_depth_m, scn.torso_margin_m)
    series = pair_distance_series(scn.contact_pairs, *keypoints, *box, depth_scale=ratio)
    variants = _success_variants(scn, series, mask, *keypoints, scn.contact_pairs, box, ratio)
    # Measurements must not change when the same scenario is copied to Apply's input file.
    # Default/user provenance belongs to the report's threshold metadata and saved inputs;
    # this label states the numeric criterion without deriving identity from a temporary path.
    for value in variants.values():
        if isinstance(value, dict) and "threshold_label" in value:
            value["threshold_label"] = f"distance < {scn.success['dist_m']:g} m"
            if scn.success["type"] == "distance_share":
                value["threshold_label"] += (
                    f" on at least {scn.success['share_of_window'] * 100:g}% of human window frames"
                )
    if not unobserved:
        return {**common, "status": "available", "reason": "", "results": variants}
    reason = (
        f"{unobserved} human window frames were not observed; the full-window verdict is unknown"
    )
    unknown = {}
    for key, value in variants.items():
        if not isinstance(value, dict) or "success" not in value:
            continue
        unknown[key] = {"success": None, "reason": reason, "n_window_frames": observed + unobserved}
        if "n_frames_under_threshold" in value:
            unknown[key]["n_frames_under_threshold"] = value["n_frames_under_threshold"]
        if scn.success["type"] == "distance_share":
            unknown[key].update(
                share_of_window=scn.success["share_of_window"],
                required_window_frames=math.ceil(
                    window_share(scn.success["share_of_window"]) * (observed + unobserved)
                ),
            )
    return {
        **common,
        "status": "partial",
        "reason": reason,
        "results": unknown,
        "observed_results": variants,
    }


def interaction_block(ref_clip, sim_clip, fall, kin_result, scn, cfg, ratio, n_total=None) -> dict:
    """ref_clip / sim_clip: the observed frames; n_total: the frames of the whole clip (the
    scenario windows are over the whole clip)."""
    fps, n = ref_clip.fps, ref_clip.n_frames
    n_total = n if n_total is None else int(n_total)
    full = np.zeros(n_total, dtype=bool)
    for a, b in (kin_result.get("scenario") or {}).get("windows") or []:
        full[a : min(b, n_total)] = True
    mask, not_obs = full[:n], int(full[n:].sum())
    t = np.arange(n) / fps
    ft = fall["first_fall_time_s"]
    after = np.zeros(n, dtype=bool) if ft is None else t >= ft - 1e-9
    g_ref, g_sim = (
        headline_gap_cm(ref_clip, scn, cfg, ratio),
        headline_gap_cm(sim_clip, scn, cfg, ratio),
    )
    w_after, w_before = mask & after, mask & ~after

    def ok(res):
        return {
            k: bool(v.get("success"))
            for k, v in ((res.get("in_window") or {}).get("success") or {}).items()
            if isinstance(v, dict)
        }

    return {
        "window_frames": int(full.sum()),
        "window_frames_observed": int(mask.sum()),
        "window_frames_not_observed": not_obs,
        "window_frames_after_first_fall": int(w_after.sum()),
        "window_frames_before_first_fall": int(w_before.sum()),
        "first_fall_time_s": ft,
        "hand_gap_cm": {
            "definition": (
                "closest of the four wrist-link pairs"
                if scn.name == "hug"
                else "the scenario's contact pair"
            )
            + " (robot link origins)",
            "measurement_point": hand_point(cfg)["short"],
            "measurement_point_detail": hand_point(cfg),
            "frames": "observed window frames only (the kinematic reference over the same frames)",
            "kinematic_reference_window_mean": _mean(g_ref[mask]),
            "physics_window_mean": _mean(g_sim[mask]),
            "physics_window_mean_before_fall": _mean(g_sim[w_before]),
            "physics_window_mean_after_fall": _mean(g_sim[w_after]),
            "measured_after_a_fall": bool(w_after.any()),
            "mark": (
                None
                if not w_after.any()
                else f"AFTER A FALL: {int(w_after.sum())} of {int(mask.sum())} "
                f"window frames{' with physics data' if not_obs else ''} "
                f"are at or after the first fall ({ft:.3f} s)"
            ),
            "not_observed_mark": (
                None
                if not not_obs
                else f"NOT OBSERVED: {not_obs} of {int(full.sum())} window frames are "
                "more than half a sampling interval after the "
                "outcome's last state; no value is measured for them"
            ),
        },
        "success": {
            "kinematic_reference": ok(kin_result),
            "physics": physics_success(sim_clip, scn, cfg, ratio, mask, not_obs),
            "mark": (
                f"Includes {int(w_after.sum())} window frames at or after a fall; "
                "the distance criteria do not exclude fallen poses"
                if w_after.any()
                else None
            ),
        },
        "series_cm": {
            "kinematic_reference": [round(float(x), 3) for x in g_ref],
            "physics": [round(float(x), 3) for x in g_sim],
        },
    }


# ------------------------------------------------------------------------------------------------
# tracking
def tracking_block(ref_clip, sim_clip, fall, cfg, settings: TH.ThresholdSettings = None) -> dict:
    """ref_clip / sim_clip: the observed frames."""
    settings = settings or TH.ThresholdSettings()
    n, names = ref_clip.n_frames, list(ref_clip.link_names)
    anchor = names.index("pelvis")
    ff = fall["first_fall_frame"]

    def over(k):
        rc, sc = _head(ref_clip, k), _head(sim_clip, k)
        out = {}
        for i in (1, 2):
            ps, pr = getattr(sc, f"pos_r{i}"), getattr(rc, f"pos_r{i}")
            qs, qr = getattr(sc, f"qpos_r{i}"), getattr(rc, f"qpos_r{i}")
            out[f"robot{i}"] = {
                "mpjpe_m": P.mpjpe(ps, pr)["mpjpe_m"],
                "local_position_error_m": P.local_tracking_error(
                    ps, pr, qs[:, 3:7], qr[:, 3:7], anchor
                )["local_position_error_m"],
                **{
                    k_: v
                    for k_, v in P.global_tracking_error(rc, sc, i).items()
                    if k_ != "root_pinned"
                },
                "joint_angle_rms_rad": float(np.sqrt(np.mean((qs[:, 7:] - qr[:, 7:]) ** 2))),
                "large_angle_ratio": P.large_angle_ratio(
                    sc, i, threshold_rad=settings.value("large_angle.threshold_rad")
                )["large_angle_ratio"],
            }
        return out

    block = {
        "frames_all": n,
        "all_frames": over(n),
        "definition": "sim = outcome configuration at the observed kept frames, ref = "
        "the kinematic reference at the same frames, link positions by "
        "FK on "
        "the same model; mpjpe: mean joint-position error; local: "
        "pelvis-centred, yaw-aligned (PDF 3.2 position part); global: "
        "root position "
        "and yaw (PDF 3.3); joint angle RMS: all 29 joints, sim vs reference qpos",
    }
    if ff is None:
        block["frames_after_first_fall"] = 0
        block["all_frames_after_a_fall"] = "no fall by rule A: every frame counts as before a fall"
    elif ff >= n:
        block["frames_after_first_fall"] = 0
        block["all_frames_after_a_fall"] = (
            f"the first fall (frame {ff}) is after the last observed frame "
            f"{n - 1}: every observed frame is before it"
        )
    elif ff >= 2:
        block["frames_after_first_fall"] = n - ff
        block["frames_before_first_fall"] = int(ff)
        block["before_first_fall"] = over(ff)
        block["all_frames_after_a_fall"] = (
            f"AFTER A FALL for frames {ff}..{n - 1} ({n - ff} of {n} frames): "
            "the 'all_frames' numbers include them"
        )
    else:
        block["frames_after_first_fall"] = n - ff
        block["before_first_fall"] = {
            "status": "not_available",
            "reason": f"the first fall is at frame {ff}: fewer than two frames before it",
        }
        block["all_frames_after_a_fall"] = (
            f"AFTER A FALL for frames {ff}..{n - 1}: every number here was measured after a fall"
        )
    # AWD on the physics output (human unscaled in the PDF variant, scaled in the primary one), same
    # keypoints as the kinematic runs
    h1, h2 = human_keypoints(ref_clip.pos_h1), human_keypoints(ref_clip.pos_h2)

    def k(d):
        return np.stack([d[r] for r in AWD_ROLES], 1)

    def rk(c):
        return (
            k(robot_keypoints(c.pos_r1, c.link_names, cfg.keypoints)),
            k(robot_keypoints(c.pos_r2, c.link_names, cfg.keypoints)),
        )

    (a1, a2), (b1, b2) = rk(sim_clip), rk(ref_clip)
    block["awd_m"] = {
        "physics_awd_full": awd(a1, a2, k(h1), k(h2), 1.0)["awd_full_m"],
        "kinematic_awd_full": awd(b1, b2, k(h1), k(h2), 1.0)["awd_full_m"],
        "note": "PDF 4.2 full-matrix variant, human unscaled, all observed "
        "frames (includes frames after a fall when there is one)",
    }
    return block


# ------------------------------------------------------------------------------------------------
# contact force
def contact_block(out, fall) -> dict:
    t, ft = out["tick_time_s"], fall["first_fall_time_s"]
    floor, rr = out["floor_net_force"], out["robot_robot_net_force"]
    floor_n, self_n, rr_n = (
        out["floor_contact_count"],
        out["self_contact_count"],
        out["robot_robot_contact_count"],
    )
    before = np.ones(len(t), dtype=bool) if ft is None else t < ft
    obs = out.get("contact_observation")
    res = {
        "observation": obs,
        "count_resolution": out.get("contact_count_resolution"),
        "definition": "contacts are COUNTED per tick from the recorded rows: a tick "
        "has robot-robot contact when at least one row joins a body of "
        "one robot to a body "
        "of the other, whatever the forces add up to; a contact between "
        "two bodies of the same robot is a self-contact and never robot-robot. "
        "Net force is a separate measurement: per tick, the vector sum "
        "of the contact forces acting on a robot's bodies (N, world "
        "frame), which can "
        "be zero while contacts exist; floor = contacts with `world`. "
        + (
            "Contacts of tick t are those of the solver step that ends at t."
            if obs == "solver_step"
            else "Contacts of tick t are those present at the end of tick t; "
            "contacts between tick endpoints are not seen."
            if obs == "interval_endpoint"
            else "The outcome does not declare how its contacts were observed."
        ),
    }
    for k, key in enumerate(("robot1", "robot2")):
        mag = np.linalg.norm(floor[:, k], axis=1)
        res[key] = {
            "floor_net_force_peak_n": float(mag.max()),
            "floor_net_force_peak_time_s": float(t[mag.argmax()]),
            "floor_vertical_mean_before_fall_n": _mean(floor[before, k, 2]),
            "floor_vertical_mean_after_fall_n": (
                None if ft is None else _mean(floor[~before, k, 2])
            ),
            "ticks_with_floor_contact": int((floor_n[:, k] > 0).sum()),
            "floor_contact_rows": int(floor_n[:, k].sum()),
            "ticks": int(len(t)),
            "ticks_with_self_contact": int((self_n[:, k] > 0).sum()),
            "robot_robot_net_force_peak_n": float(np.linalg.norm(rr[:, k], axis=1).max()),
        }
    has = rr_n > 0
    n_rr = int(has.sum())
    res["robot_robot"] = {
        "ticks_with_contact": n_rr,
        "contact_rows": int(rr_n.sum()),
        "ticks_with_contact_after_fall": (None if ft is None else int((has & ~before).sum())),
        "first_contact_time_s": (float(t[np.argmax(has)]) if n_rr else None),
        "single_contact_force_peak_n": (
            float(out["robot_robot_contact_force_max"].max()) if n_rr else None
        ),
        "contact_force_symmetry": (
            {"status": "not_available", "reason": "no robot-robot contact in this run"}
            if n_rr == 0
            else {
                "status": "not_computed",
                "reason": "robot-robot contact exists; the symmetry definition is not "
                "implemented in this adapter yet",
            }
        ),
    }
    res["after_a_fall"] = (
        None
        if ft is None
        else f"floor forces from {ft:.3f} s on are measured after a fall (see "
        "the before/after means)"
    )
    e = out["effort"]
    res["joint_effort"] = {
        "status": e["status"],
        "reason": e["reason"],
        "capability": e["capability"],
        "clamped_fraction": e["clamped_fraction"],
        "peak_measured_nm": e["peak_measured_nm"],
        "coverage": {
            "transition_ticks": e["transition_ticks"],
            "ticks_with_receipts": e["ticks_with_receipts"],
            "joint_ticks": e["joint_ticks"],
        },
        "definition": "share of joint-ticks where the accepted effort differs from the "
        "requested one (the simulation clamped it); peak |measured "
        "actuator effort|. "
        "Only when the simulation declares effort_receipts: per_tick; "
        "otherwise not available (null), never 0",
    }
    return res


# -------------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# block
def physics_thresholds(settings: TH.ThresholdSettings = None) -> dict:
    """The thresholds of the physics numbers with their basis and origin: the fall rule in force
    and its numbers (rule A and C, rule B's force, and the reader's own
    numbers for a custom rule) and the large-angle line. With no settings these are the shipped
    defaults."""
    return (settings or TH.ThresholdSettings()).fall_thresholds()


def physics_block(
    ref_clip, run_dir, model_xml, cfg, scn, kin_result, settings: TH.ThresholdSettings = None
) -> dict:
    sim, out, info = physics_clip(ref_clip, run_dir, model_xml, cfg)
    ref_obs = info["reference_observed"]
    ratio = kin_result["meta"]["height_ratio_robot_over_human"]
    settings = settings or TH.ThresholdSettings()
    fall = falls(ref_obs, sim, out, settings.fall_rule())
    ref_prov = json.loads(ref_clip.provenance)
    ctl = out["controller"] or {}
    return {
        **stamp("physics_ib"),
        "source": {
            "run_id": out["run_id"],
            "outcome_dir": out["dir"],
            "database_sha256": out["database_sha256"],
            "setup_sha256": out["setup_sha256"],
            "reference_sha256": ref_prov["reference"]["sha256"],
            "model_bundle_sha256": info["lineage"]["model_bundle_sha256"],
            "model_xml_sha256": ref_prov["model"]["sha256"],
            "source_sha256": (ref_prov.get("import") or {}).get("joint_motion_sha256"),
            "lineage": info["lineage"],
            "retargeter": retargeter_id(ref_clip),
            "controller": ctl.get("name"),
            "controller_settings": ctl.get("settings"),
            "status": out["status"],
            "schema": out["schema"],
            "ticks": out["n_ticks"],
            "timestep_ns": out["timestep_ns"],
            "duration_s": out["duration_s"],
            "kept_frames": ref_clip.n_frames,
            "frames_observed": info["coverage"]["frames_observed"],
            "coverage": info["coverage"],
            "max_sample_time_error_ms": info["max_sample_time_error_ms"],
            "smplx_stand_in": ref_prov["smplx_stand_in"],
            "root_pinned": False,
        },
        "fall": fall,
        "thresholds": physics_thresholds(settings),
        "interaction": interaction_block(
            ref_obs, sim, fall, kin_result, scn, cfg, ratio, n_total=ref_clip.n_frames
        ),
        "tracking": tracking_block(ref_obs, sim, fall, cfg, settings),
        "contact_force": contact_block(out, fall),
        "not_available": {
            k: {"status": "not_available", "reason": v} for k, v in NOT_AVAILABLE.items()
        },
    }


def retargeter_id(clip: ClipData):
    """The retargeter's own name from the reference's saved provenance (e.g. 'gmr', 'omni'); None
    if it is not recorded."""
    prov = json.loads(clip.provenance)
    return (
        (((prov.get("reference") or {}).get("provenance") or {}).get("retargeter") or {})
        .get("identity", {})
        .get("name")
    )


def attach_outcomes(
    runs, clips, outcomes, cfg_for, scn_for, settings: TH.ThresholdSettings = None
) -> int:
    """Set result['physics_ib'][controller] on every run whose clip the outcome belongs to.
    outcomes: [(run folder, model xml)].
    An outcome belongs to the clip whose reference.json it carries (sha256 of the file), so
    several retargeters and several controllers of one
    clip go into one report. The key is the controller's name from the outcome's own manifest
    ('pd', 'yahmp', ...); two outcomes with the same
    controller for one clip are refused. cfg_for(profile) / scn_for(clip_id): the robot config of
    the run's keypoint profile and the scenario."""
    n = 0
    for run_dir, model_xml in outcomes:
        if not (Path(run_dir) / "reference.json").is_file():
            raise AdapterError(
                f"{run_dir}: the outcome folder has no reference.json to check against"
            )
        sha = sha256_file(Path(run_dir) / "reference.json")
        owners = [c for c in clips if json.loads(c.provenance)["reference"]["sha256"] == sha]
        if not owners:
            raise AdapterError(
                f"{run_dir}: its reference.json matches none of the clips given to the report"
            )
        for clip in owners:
            blocks = {}
            for r in runs:
                if str(r.clip_id) != str(clip.clip_id) or r.variant != clip.method:
                    continue
                if r.profile not in blocks:
                    blocks[r.profile] = physics_block(
                        clip,
                        run_dir,
                        model_xml,
                        cfg_for(r.profile),
                        scn_for(str(clip.clip_id)),
                        r.result,
                        settings,
                    )
                ctl = blocks[r.profile]["source"]["controller"] or "unknown"
                have = r.result.setdefault("physics_ib", {})
                if ctl in have:
                    raise AdapterError(
                        f"clip {clip.clip_id} {clip.method}: two outcomes with the "
                        f"controller {ctl!r}"
                    )
                have[ctl] = blocks[r.profile]
                n += 1
    return n


# ------------------------------------------------------------------------------------------------
# text
def _f(x, nd=3, unit=""):
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


def physics_text(runs) -> str:
    seen, out = set(), []
    for r in runs:
        blocks = (r.result or {}).get("physics_ib") or {}
        for b in [] if (r.clip_id, r.variant) in seen else blocks.values():
            out.append(_physics_one(r, b))
        seen.add((r.clip_id, r.variant))
    return "\n".join(out)


def _physics_one(r, b) -> str:
    out = []
    s, fl, it, tr, cf = b["source"], b["fall"], b["interaction"], b["tracking"], b["contact_force"]
    cov = s.get("coverage") or {}
    ft = fl["first_fall_time_s"]
    out += [
        "=" * 110,
        "PHYSICS  (InteractionBench outcome, read from run.sqlite3)   "
        f"clip {r.clip_id}  {r.variant}  retargeter {s['retargeter']}  "
        f"controller {s['controller']}",
        "=" * 110,
        f"run id {s['run_id']}; controller {s['controller']} "
        f"{s['controller_settings']}; status {s['status']}; {s['ticks']} "
        f"ticks of {s['timestep_ns'] / 1e6:g} ms "
        f"({s['duration_s']:.2f} s); root NOT pinned; frames observed "
        f"{s.get('frames_observed', s['kept_frames'])} of {s['kept_frames']} "
        f"(nearest sampled state, max time error {s['max_sample_time_error_ms']:.2f} ms)",
        f"sha256: reference {s['reference_sha256'][:16]}, model bundle "
        f"{s['model_bundle_sha256'][:16]} (XML file {s['model_xml_sha256'][:16]}), "
        f"outcome database {s['database_sha256'][:16]}, setup "
        f"{str(s['setup_sha256'])[:16]}; lineage {s['lineage']['status']}",
    ]
    if cov.get("note"):
        out.append("COVERAGE: " + cov["note"])
    if s["smplx_stand_in"]:
        out.append(
            "WARNING SMPL-X STAND-IN: the human the retargeter used came "
            "from the python smplx package, not the Blender add-on; provisional."
        )
    sel = fl["rule_selected"]
    out += [
        "",
        "FALL",
        f"  rule {sel['rule']} (headline{'' if sel['is_default'] else ', your choice'}): {sel['text']}",  # noqa: E501 (retained literal/expectation)
        f"  rule B: {fl['robot1']['torso_floor_rule']}",
        f"  rule C: {fl['robot1']['pdf_rule']}",
    ]
    for key in ("robot1", "robot2"):
        f = fl[key]
        out.append(
            f"  {key}: fell {'at ' + _f(f['time_s'], 3, ' s') if f['fell'] else 'never (rule ' + sel['rule'] + ')'} | torso/pelvis on floor from {_f(f['torso_floor_contact_time_s'], 3, ' s')} | "  # noqa: E501 (retained literal/expectation)
            f"rule C at {_f(f['pdf_rule_time_s'], 3, ' s')} | lowest pelvis {f['lowest_pelvis_m']:.3f} m"  # noqa: E501 (retained literal/expectation)
        )
        out.append(
            "     pelvis height (m) at 0.0 .. 1.0 s: "
            + " ".join(
                "n/a" if v is None else f"{v:.2f}" for v in f["pelvis_m_first_second"].values()
            )
        )
    out.append(
        f"  first fall (either robot): {_f(ft, 3, ' s')}"
        + ("" if ft is None else f" = frame {fl['first_fall_frame']} of {s['kept_frames']}")
    )
    if not sel["is_default"]:
        d = fl["default_rule"]
        out.append(
            f"  first fall by the default rule A ({d['text']}): {_f(d['first_fall_time_s'], 3, ' s')}"  # noqa: E501 (retained literal/expectation)
            + ("" if d["first_fall_time_s"] is None else f" = frame {d['first_fall_frame']}")
            + "; the numbers above use your rule"
        )
    g = it["hand_gap_cm"]
    out += [
        "",
        f"INTERACTION METRICS beside the fall time (first fall {_f(ft, 3, ' s')}; window {it['window_frames']} frames, "  # noqa: E501 (retained literal/expectation)
        f"{it.get('window_frames_observed', it['window_frames'])} with physics data, {it['window_frames_after_first_fall']} of them at or after the fall)",  # noqa: E501 (retained literal/expectation)
        f"  hand gap, {g['definition']}, measured at the {g.get('measurement_point', 'point not recorded')}, window mean (cm):",  # noqa: E501 (retained literal/expectation)
        f"     kinematic reference {_f(g['kinematic_reference_window_mean'], 1)} | physics output {_f(g['physics_window_mean'], 1)}"  # noqa: E501 (retained literal/expectation)
        f" | before the fall {_f(g['physics_window_mean_before_fall'], 1)} | after the fall {_f(g['physics_window_mean_after_fall'], 1)}",  # noqa: E501 (retained literal/expectation)
        f"     {g['mark'] or 'no window frame is after a fall'}",
    ]
    if g.get("not_observed_mark"):
        out.append(f"     {g['not_observed_mark']}")
    task = it["success"]["physics"]
    if task["status"] == "available":
        verdicts = ", ".join(
            f"{key}={value['success']}"
            for key, value in task["results"].items()
            if isinstance(value, dict) and "success" in value
        )
        out.append(
            f"  success: kinematic reference {it['success']['kinematic_reference']} "
            f"| physics output: {verdicts}"
        )
    else:
        out.append(f"  success on physics output: {task['status']}: {task['reason']}")
    if it["success"].get("mark"):
        out.append("  " + it["success"]["mark"])
    out += [
        "",
        "TRACKING ERROR (simulated robots against the kinematic reference, observed frames)",
        f"  {tr.get('all_frames_after_a_fall', '')}",
        "  robot | frames | MPJPE m | local pos m | global pos m | "
        "global yaw rad | joint RMS rad | large-angle share",
    ]
    for label, blk, nfr in (
        ("all frames", tr["all_frames"], tr["frames_all"]),
        ("before first fall", tr.get("before_first_fall"), tr.get("frames_before_first_fall")),
    ):
        if not isinstance(blk, dict) or "status" in blk:
            out.append(
                f"  {label}: not available "
                f"({(blk or {}).get('reason', 'no fall: same as all frames')})"
            )
            continue
        for key in ("robot1", "robot2"):
            v = blk[key]
            out.append(
                f"  {key} {label:17s}| {nfr:6d} | {v['mpjpe_m']:.3f} | "
                f"{v['local_position_error_m']:.3f} | "
                f"{v['global_position_error_m']:.3f} | "
                f"{v['global_yaw_error_rad']:.3f} | "
                f"{v['joint_angle_rms_rad']:.3f} | {v['large_angle_ratio']:.3f}"
            )
    out.append(
        "  AWD (PDF full, human unscaled, observed frames): physics "
        f"{tr['awd_m']['physics_awd_full']:.3f} m, kinematic reference "
        f"{tr['awd_m']['kinematic_awd_full']:.3f} m"
    )
    out += [
        "",
        "CONTACTS (counted from the rows) AND NET FORCE (N)",
        f"  {cf['definition']}",
        f"  contact observation: {cf['observation']}: {cf['count_resolution']}",
    ]
    for key in ("robot1", "robot2"):
        v = cf[key]
        out.append(
            f"  {key}: floor contact on {v['ticks_with_floor_contact']} of "
            f"{v['ticks']} ticks; floor net force peak "
            f"{v['floor_net_force_peak_n']:.0f} at "
            f"{v['floor_net_force_peak_time_s']:.2f} s; mean vertical "
            f"{_f(v['floor_vertical_mean_before_fall_n'], 0)} before the fall, "
            f"{_f(v['floor_vertical_mean_after_fall_n'], 0)} after; "
            f"robot-robot net force peak {v['robot_robot_net_force_peak_n']:.1f}; "
            f"self-contact on {v['ticks_with_self_contact']} ticks (not counted as robot-robot)"
        )
    rr = cf["robot_robot"]
    out.append(
        f"  robot-robot contact: {rr['ticks_with_contact']} ticks "
        f"({rr['contact_rows']} contact rows; largest single "
        f"contact {_f(rr['single_contact_force_peak_n'], 1, ' N')}); "
        "contact force symmetry: "
        f"{rr['contact_force_symmetry']['status']} ({rr['contact_force_symmetry']['reason']})"
    )
    je = cf["joint_effort"]
    if je["status"] == "available":
        out.append(
            "  joint effort clamped by the simulation (share of "
            f"joint-ticks): robot1 {je['clamped_fraction'][0]:.3f}, "
            f"robot2 {je['clamped_fraction'][1]:.3f}; "
            f"peak measured effort {je['peak_measured_nm'][0]:.1f} / "
            f"{je['peak_measured_nm'][1]:.1f} N m"
        )
    else:
        out.append(f"  joint effort: not available: {je['reason']}")
    if cf["after_a_fall"]:
        out.append("  " + cf["after_a_fall"])
    out += (
        ["", "NOT AVAILABLE"]
        + [f"  {k}: not available: {v['reason']}" for k, v in b["not_available"].items()]
        + [""]
    )
    return "\n".join(out)
