"""Plain-language observation lines computed from one run_clip result. They REPORT; nothing is
fixed or removed.

Every line is derived from the numbers in the result (and optional limits of other MJCFs); none is
typed in.
"""

from __future__ import annotations

import math

MAGNITUDE_NOTE_RAD = (
    2.0  # joints observed beyond this magnitude get a line even when within their limits
)


def _isnan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


def observation_lines(res: dict, other_limits: dict = None) -> list:
    """other_limits: {label: {joint: [lo, hi]}} from other MJCFs, used for cross-model comparison
    lines (marked INFERRED)."""
    m = res["meta"]
    tag = f"[{m['variant']}]"
    out, n = [], m["n_frames"]
    obs = res.get("observations") or {}
    src = obs.get("joint_limits_from")
    for rob in ("robot1", "robot2"):
        for j in (obs.get("near_constant_joints") or {}).get(rob, []):
            where = f"at its {j['at_limit']} limit" if j.get("at_limit") else "not at a limit"
            out.append(
                f"OBSERVATION {tag} {rob}: {j['joint']} is near-constant at "
                f"{j['median_rad']:+.3f} rad "
                f"({j['frac_within']:.0%} of frames within 0.05 rad), {where} (limits from {src})"
            )
        ranges, limits = (
            (obs.get("observed_range_rad") or {}).get(rob) or {},
            (obs.get("limits_rad") or {}).get(rob) or {},
        )
        for v in ((obs.get("joint_limit_violations") or {}).get(rob) or {}).get("joints", [])[:3]:
            lo, hi = ranges.get(v["joint"], [float("nan")] * 2)
            lim = limits.get(v["joint"], [float("nan")] * 2)
            line = (
                f"OBSERVATION {tag} {rob}: {v['joint']} observed range "
                f"[{lo:+.2f}, {hi:+.2f}] rad exceeds its limit "
                f"[{lim[0]:+.2f}, {lim[1]:+.2f}] by up to "
                f"{v['max_violation_rad']:.2f} rad in {v['n_frames']} frames "
                f"(limits from {src})"
            )
            for label, lims in (other_limits or {}).items():
                o = lims.get(v["joint"])
                if o:
                    inside = o[0] - 1e-9 <= lo and hi <= o[1] + 1e-9
                    line += (
                        f"; INFERRED: {'within' if inside else 'still outside'} the "
                        f"{label} limits [{o[0]:+.2f}, {o[1]:+.2f}]"
                    )
            out.append(line)
        for jn, (lo, hi) in ranges.items():
            lim = limits.get(jn)
            if (
                max(abs(lo), abs(hi)) >= MAGNITUDE_NOTE_RAD
                and lim
                and lo >= lim[0] - 1e-9
                and hi <= lim[1] + 1e-9
            ):
                out.append(
                    f"OBSERVATION {tag} {rob}: {jn} reaches magnitude "
                    f"{max(abs(lo), abs(hi)):.2f} rad "
                    f"(range [{lo:+.2f}, {hi:+.2f}]), within its limits from {src}"
                )
    fs = res["whole_clip"].get("foot_skating") or {}
    for rob, blk in fs.items():
        pk = (blk.get("secondary_diagnostics") or {}).get("peak")
        if (
            pk and pk["speed_cm_s"] > 100.0 * m["skating_theta_m_s"]
        ):  # only a peak above the skating threshold is worth a line
            kind = (
                "a ONE-FRAME SPIKE"
                if pk["one_frame_spike"]
                else "SUSTAINED: speeds stay at or above half the peak for "
                f"{pk['contiguous_frames_ge_half_peak']} consecutive "
                f"frames (frames {pk['run_first_frame']}-{pk['run_last_frame']}), "
                "not a one-frame spike"
                if pk["sustained"]
                else "short (above half the peak for "
                f"{pk['contiguous_frames_ge_half_peak']} frames)"
            )
            out.append(
                f"OBSERVATION {tag} {rob}: max foot speed {pk['speed_cm_s']:.0f} "
                f"cm/s at frame {pk['frame']}, "
                f"{pk['foot'] if 'foot' in pk else 'foot ' + str(pk['foot_index'])} is {kind}"
            )
    for rob, blk in (res["whole_clip"].get("foot_floor_penetration") or {}).items():
        h, d = blk.get("headline_true_sole"), blk.get("secondary_duration_tol0_true_sole")
        if h and d:
            if d["n_frames_penetrating"] == n:
                out.append(
                    f"OBSERVATION {tag} {rob}: true soles are below the floor in ALL {n} frames "
                    f"(median depth {h['median_depth_cm']:.1f} cm, max {h['max_depth_cm']:.1f} cm)"
                )
            elif d["noise_level"] and d["n_frames_penetrating"] > 0:
                out.append(
                    f"OBSERVATION {tag} {rob}: max sole depth {h['max_depth_cm']:.2f} "
                    "cm; the tolerance-0 duration "
                    f"({d['duration_frac']:.0%}) is noise-level"
                )
            p = blk["secondary_pdf_literal_link_origin"]
            if p["reads_less_than_true_sole_by_cm"] > 0.05:
                out.append(
                    f"OBSERVATION {tag} {rob}: the link-origin (PDF-literal) "
                    f"penetration reads {p['max_depth_cm']:.2f} cm "
                    f"while the true sole reaches {h['max_depth_cm']:.2f} cm: blind "
                    "for feet near the floor"
                )
    al = m["alignment"]
    out.append(
        f"OBSERVATION {tag} alignment (recorded, data not shifted): best "
        f"lag raw {al['raw_metres']['best_lag_frames']:+d}, "
        f"scale-normalised {al['scale_normalised']['best_lag_frames']:+d} frames "
        f"(clear minimum: raw {al['raw_metres']['minimum_is_clear']}, "
        f"normalised {al['scale_normalised']['minimum_is_clear']})"
    )
    out.append(
        f"OBSERVATION {tag} height ratio "
        f"{m['height_ratio_robot_over_human']:.3f} ({m['height_ratio_source']})"
    )
    for w in res.get("warnings", []):
        out.append(f"WARNING {tag}: {w}")
    return out
