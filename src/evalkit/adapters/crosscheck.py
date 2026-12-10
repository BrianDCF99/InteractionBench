"""Print the existing metrics.json beside this repo's numbers, with every definition named.

Nothing here claims the two agree. The existing file's definitions are only partly known (skating
over 5 cm/s on grounded frames; penetration share over 1 cm; the 'grounded' rule is not known), so
the rows below that imitate them say what was assumed.
"""

from __future__ import annotations

import numpy as np

from ..metrics.kinematic import foot_floor_penetration, foot_skating


def flatten_scalars(node, prefix="") -> list:
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out += flatten_scalars(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, (int, float, str, bool)) or node is None:
        out.append((prefix, node))
    return out


def our_rows(clip, cfg, floor_height: float = 0.0) -> list:
    """(label, value, definition) per robot for the foot metrics, under this repo's and imitated
    definitions."""
    rows = []
    fidx = cfg.foot_indices(clip.link_names)
    for i, (pos, sz) in enumerate(
        ((clip.pos_r1, clip.sole_z_r1), (clip.pos_r2, clip.sole_z_r2)), start=1
    ):
        fp = pos[:, fidx]
        zs = [("link-origin z", fp[:, :, 2])] + ([("TRUE SOLE z", sz)] if sz is not None else [])
        for tag, z in zs:
            lo = z.min(axis=1)

            def cm(x):
                return float(x * 100.0)

            rows.append(
                (
                    f"robot{i}.floor_height[{tag}].min_cm",
                    cm(lo.min()),
                    "lowest foot, all frames; compare with the file's *_min",
                )
            )
            rows.append(
                (
                    f"robot{i}.floor_height[{tag}].median_cm",
                    cm(np.median(lo)),
                    "median over frames of the lower foot; compare with the file's *_median",
                )
            )
            rows.append(
                (
                    f"robot{i}.floor_height[{tag}].max_cm",
                    cm(lo.max()),
                    "highest of the per-frame lower foot",
                )
            )
        for fz, htag in (
            ((sz, "TRUE SOLE height"), (None, "link-origin height"))
            if sz is not None
            else ((None, "link-origin height"),)
        ):
            for theta, tag in (
                (0.2, "evalkit default"),
                (0.05, "imitates 'skating > 5 cm/s'; grounded = z < 0.05 m ASSUMED"),
            ):
                r = foot_skating(fp, clip.fps, theta=theta, floor_height=floor_height, foot_z=fz)
                rows.append(
                    (
                        f"robot{i}.skating_duration_frac[{htag}, theta {theta}]",
                        r["skating_duration_frac"],
                        f"frames with a foot height < 0.05 m moving > {theta} m/s, / T [{tag}]",
                    )
                )
                rows.append(
                    (
                        f"robot{i}.skating_max_vel_cm_s[{htag}, theta {theta}]",
                        r["skating_max_vel_cm_s"],
                        "over near-ground frames",
                    )
                )
        variants = (
            [(0.0, None, "link origin, PDF")]
            + ([(0.0, sz, "TRUE SOLE z")] if sz is not None else [])
            + (
                [(cfg.foot_sole_offset_m, None, f"fixed offset {cfg.foot_sole_offset_m} m")]
                if cfg.foot_sole_offset_m
                else []
            )
        )
        for off, fz, tag in variants:
            p = foot_floor_penetration(fp, floor_height, off, foot_z=fz)
            rows.append(
                (
                    f"robot{i}.penetration_duration_frac[{tag}]",
                    p["foot_floor_penetration_duration_frac"],
                    "frames with any foot below the floor, / T",
                )
            )
            rows.append(
                (
                    f"robot{i}.penetration_max_depth_cm[{tag}]",
                    p["foot_floor_penetration_max_depth_cm"],
                    "deepest sink",
                )
            )
            h = (fp[:, :, 2] - off if fz is None else fz) - floor_height
            rows.append(
                (
                    f"robot{i}.penetration_share_over_1cm[{tag}]",
                    float((h < -0.01).any(axis=1).mean()),
                    "imitates 'penetration share over 1 cm': frames with a foot more "
                    "than 1 cm below the floor",
                )
            )
    return rows


def format_crosscheck(existing: dict, clip, cfg, floor_height: float = 0.0) -> str:
    L = [
        "EXISTING metrics.json (values and key names exactly as stored; "
        "definitions are the file's own)"
    ]
    for k, v in flatten_scalars(existing):
        L.append(f"  {k:<60} {v:.6g}" if isinstance(v, float) else f"  {k:<60} {v}")
    L += [
        "",
        f"EVALKIT (clip {clip.clip_id}, method {clip.method}, source "
        f"{clip.source}, floor_height {floor_height:g} m, "
        f"raw FK, no snapping)",
    ]
    for label, val, d in our_rows(clip, cfg, floor_height):
        v = "NaN" if isinstance(val, float) and np.isnan(val) else f"{val:.6g}"
        L.append(f"  {label:<60} {v:<12} {d}")
    L += ["", "No equivalence is claimed. Match rows by their definitions, not by name."]
    return "\n".join(L)
