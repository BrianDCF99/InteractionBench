"""Checks that a converted clip means what we think: foot heights, head/height ratio, keypoint
links,
skating peak, alignment. Everything is computed from the clip (plus the MJCF for true sole geometry
and
the native-rate frames); nothing is assumed, and the data is never shifted or corrected.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..geometry import estimate_height
from ..keypoints import check_keypoint_dict, human_keypoints, robot_keypoints
from ..metrics.kinematic import skating_peak
from . import fk
from .common import build_qpos, load_motion_pkl
from .diagnostics import lag_alignment

HEIGHT_RATIO_EXPECTED = (
    0.7,
    0.95,
)  # warn outside this; head-joint-to-ankle heights, not total heights


def _stats(x) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def _segments(kp) -> dict:
    def d(a, b):
        return float(np.median(np.linalg.norm(kp[a] - kp[b], axis=-1)))

    return {
        "shoulder_width_m": d("left_shoulder", "right_shoulder"),
        "upper_arm_m": (d("left_shoulder", "left_elbow") + d("right_shoulder", "right_elbow")) / 2,
        "forearm_m": (d("left_elbow", "left_wrist") + d("right_elbow", "right_wrist")) / 2,
        "pelvis_to_head_m": d("pelvis", "head"),
    }


def _native_context(prov, mjcf, cfg, agent: int, foot: int, t: int, half: int = 4) -> dict:
    """Foot speed at the NATIVE frame rate around resampled frame t (which spans native frames t*s
    .. (t+1)*s)."""
    try:
        s = prov["stride"]
        m = load_motion_pkl(Path(prov["run_dir"]) / f"p{agent}.pkl")
        q = build_qpos(m["root_pos"], m["root_rot"], m["dof_pos"])
        a, b = max(0, t * s - half), min(len(q) - 1, (t + 1) * s + half)
        pos = fk.fk_positions(
            fk.load_model(mjcf), q[a : b + 1], [cfg.foot_links[foot]], cfg.body_aliases
        )[:, 0, :]
        v = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) * m["fps"] * 100.0
        return {
            "native_fps": m["fps"],
            "resampled_frame_spans_native": [t * s, (t + 1) * s],
            "native_speeds_cm_s": {int(a + k): float(x) for k, x in enumerate(v)},
        }
    except Exception as e:  # diagnostic only: never fail the verification
        return {"error": f"{type(e).__name__}: {e}"}


def verify_clip(clip, cfg, mjcf, raw_p1=None, raw_p2=None) -> dict:
    model = fk.load_model(mjcf)
    fidx = cfg.foot_indices(clip.link_names)
    prov = json.loads(clip.provenance) if clip.provenance else None
    out = {
        "clip_id": clip.clip_id,
        "method": clip.method,
        "source": clip.source,
        "fps": clip.fps,
        "n_frames": clip.n_frames,
        "keypoint_profile": cfg.keypoint_profile,
        "floor_height_m": 0.0,
        "mjcf": str(mjcf),
        "warnings": [],
    }

    robots = (
        (1, clip.pos_r1, clip.qpos_r1, clip.sole_z_r1),
        (2, clip.pos_r2, clip.qpos_r2, clip.sole_z_r2),
    )
    foot = {}
    for i, pos, q, stored in robots:
        origin = pos[:, fidx, 2]
        sole = fk.foot_sole_z(model, q, cfg.foot_links)
        foot[f"robot{i}"] = {
            "feet": list(cfg.foot_links),
            "origin_z_m": _stats(origin),
            "sole_z_m": _stats(sole),
            "sole_z_min_over_feet_m": _stats(sole.min(axis=1)),
            "origin_minus_sole_m": _stats(origin - sole),
            "stored_sole_z_matches_recomputed": None
            if stored is None
            else bool(np.allclose(stored, sole, atol=1e-9)),
            "n_frames_origin_below_floor": int((origin < 0).any(axis=1).sum()),
            "n_frames_sole_below_floor": int((sole < 0).any(axis=1).sum()),
        }
    out["foot_heights_raw"] = foot

    h = [human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)]
    names = clip.link_names
    r = [robot_keypoints(p, names, cfg.keypoints) for p in (clip.pos_r1, clip.pos_r2)]
    seg_r, seg_h = _segments(r[0]), _segments(h[0])
    out["keypoint_segments"] = {
        k: {"robot_m": seg_r[k], "human_m": seg_h[k], "ratio": seg_r[k] / seg_h[k]} for k in seg_r
    }
    out["keypoint_links"] = dict(cfg.keypoints)
    out["derived_links"] = {
        k: {"parent": v["parent"], "offset_m": list(v["offset_m"])}
        for k, v in cfg.derived_links.items()
    }
    out["human_keypoint_check"] = [check_keypoint_dict(x) for x in h]
    out["robot_keypoint_check"] = [check_keypoint_dict(x, check_lengths=False) for x in r]

    def feet(kp):
        return np.stack([kp["left_ankle"], kp["right_ankle"]], axis=1)

    rob_h = float(np.mean([estimate_height(x["head"], feet(x)) for x in r]))
    hum_h = float(np.mean([estimate_height(x["head"], feet(x)) for x in h]))
    ratio = rob_h / hum_h
    out["height"] = {
        "definition": "median over frames of head keypoint z minus the lowest ankle "
        "keypoint z, averaged over both agents",
        "robot_head_to_ankle_m": rob_h,
        "human_head_to_ankle_m": hum_h,
        "ratio_robot_over_human": ratio,
        "human_standing_height_from_file_m": (prov or {}).get("human_source", {}).get("height_p1"),
    }
    if not HEIGHT_RATIO_EXPECTED[0] <= ratio <= HEIGHT_RATIO_EXPECTED[1]:
        out["warnings"].append(
            f"height ratio {ratio:.3f} outside {HEIGHT_RATIO_EXPECTED}: check "
            "the head and ankle keypoints before trusting AWD scaling"
        )
    for i, c in enumerate(out["robot_keypoint_check"], start=1):
        if not c["ok"]:
            out["warnings"].append(f"robot{i} keypoint check failed: {'; '.join(c['failures'])}")

    off = {}
    for prof in cfg.keypoint_profiles:
        alt = cfg.with_profile(prof).keypoints
        if all(ln in names for ln in alt.values()):
            ka = robot_keypoints(clip.pos_r1, names, alt)
            off[prof] = {
                role: float(np.median(np.linalg.norm(ka[role] - r[0][role], axis=-1)))
                for role in alt
                if alt[role] != cfg.keypoints.get(role)
            }
    out["keypoint_profile_offsets_m"] = off

    peaks = {}
    for i, pos, _, stored in robots:
        fp = pos[:, fidx]
        for tag, fz in (
            ("primary_sole_height" if stored is not None else "link_origin_height", stored),
            ("pdf_literal_origin_height", None),
        ):
            if tag == "pdf_literal_origin_height" and stored is None:
                continue
            pk = skating_peak(fp, clip.fps, foot_z=fz)
            if pk is not None:
                pk["foot"] = cfg.foot_links[pk["foot_index"]]
                pk["native"] = (
                    _native_context(prov, mjcf, cfg, i, pk["foot_index"], pk["frame"])
                    if prov
                    else None
                )
            peaks[f"robot{i}.{tag}"] = pk
    out["skating_peak"] = peaks

    dh = np.linalg.norm(h[0]["right_wrist"] - h[1]["right_wrist"], axis=-1)
    dr = np.linalg.norm(r[0]["right_wrist"] - r[1]["right_wrist"], axis=-1)
    out["alignment_right_wrist_distance"] = {
        "raw_metres": lag_alignment(dr, dh),
        "scale_normalised": lag_alignment(dr, dh, normalize=True),
    }
    if raw_p1 is not None and raw_p2 is not None:
        try:
            with np.load(raw_p1, allow_pickle=False) as a, np.load(raw_p2, allow_pickle=False) as b:
                ra, rb = a["human_joints"], b["human_joints"]
            rh = np.linalg.norm(ra[:, 21] - rb[:, 21], axis=-1)
            if len(rh) == len(dr):
                out["alignment_vs_retargeter_human_joints"] = {
                    "robot_vs_raw_human_joints": lag_alignment(dr, rh, normalize=True),
                    "raw_human_joints_vs_hs_data": lag_alignment(rh, dh, normalize=True),
                }
            else:
                out["warnings"].append(
                    f"raw human_joints has {len(rh)} frames, clip has {len(dr)}: "
                    "alignment vs raw not computed"
                )
        except Exception as e:
            out["warnings"].append(f"raw human_joints alignment failed: {type(e).__name__}: {e}")
    out["provenance"] = prov
    return out


def _fmt_lags(a) -> list:
    L = [
        "  " + " ".join(f"{k:+d}:{x:.4f}" for k, x in a["mae_by_lag_frames"].items()),
        f"  best lag {a['best_lag_frames']:+d} frames (MAE "
        f"{a['mae_at_best_m']:.4f} vs {a['mae_at_zero_m']:.4f} at 0, "
        f"{a['improvement_vs_zero_rel']:.0%} better); minimum at range "
        f"edge: {a['minimum_at_range_edge']}; "
        f"lags within 5% of best: {a['n_lags_within_5pct_of_best']}; "
        f"clear minimum: {a['minimum_is_clear']}",
    ]
    return L


def format_verify(v: dict) -> str:
    L = [
        f"clip {v['clip_id']}  method {v['method']}  source {v['source']} "
        f" fps {v['fps']:g}  frames {v['n_frames']}  "
        f"keypoint profile {v['keypoint_profile']}  floor_height {v['floor_height_m']:g} m",
        f"FK model: {v['mjcf']}",
        "",
        "FOOT HEIGHTS (raw FK, no snapping), metres. PRIMARY = true sole "
        "z; link origin is the PDF variant",
    ]
    for rob, f in v["foot_heights_raw"].items():

        def s(k, f=f):
            return "min {min:.4f}  median {median:.4f}  max {max:.4f}".format(**f[k])

        L += [
            f"  {rob} feet {f['feet']}",
            f"    true sole z (geoms)       {s('sole_z_m')}",
            f"    lowest sole over feet     {s('sole_z_min_over_feet_m')}",
            f"    link-origin z             {s('origin_z_m')}",
            f"    origin - true sole        {s('origin_minus_sole_m')}",
            "    frames below floor: true sole "
            f"{f['n_frames_sole_below_floor']}, origin {f['n_frames_origin_below_floor']}; "
            f"stored sole z matches recomputed: {f['stored_sole_z_matches_recomputed']}",
        ]
    L += ["", "KEYPOINT LINKS: " + ", ".join(f"{k}={x}" for k, x in v["keypoint_links"].items())]
    if v["derived_links"]:
        L.append(
            "DERIVED POINTS (parent origin + R_parent @ offset): "
            + ", ".join(
                f"{k} = {d['parent']} + R @ {d['offset_m']}" for k, d in v["derived_links"].items()
            )
        )
    L.append("KEYPOINT SEGMENT LENGTHS (median, agent 1)")
    for k, s in v["keypoint_segments"].items():
        L.append(
            f"  {k:<20} robot {s['robot_m']:.3f}  human {s['human_m']:.3f}  ratio {s['ratio']:.3f}"
        )
    h = v["height"]
    L += [
        f"HEIGHT RATIO {h['ratio_robot_over_human']:.3f} = robot "
        f"{h['robot_head_to_ankle_m']:.3f} m / human "
        f"{h['human_head_to_ankle_m']:.3f} m "
        "(head keypoint to lowest ankle keypoint; human standing height "
        f"in file: {h['human_standing_height_from_file_m']})"
    ]
    for name in ("human_keypoint_check", "robot_keypoint_check"):
        for i, c in enumerate(v[name], start=1):
            L.append(f"{name} agent{i}: {'ok' if c['ok'] else 'FAIL ' + '; '.join(c['failures'])}")
    for prof, d in v["keypoint_profile_offsets_m"].items():
        L.append(
            f"profile {prof} vs common, median distance (m): "
            + ", ".join(f"{k} {x:.3f}" for k, x in d.items())
        )
    L += [
        "",
        "SKATING PEAK (the frame behind the max skating velocity; metric "
        "unchanged). frame t = speed between resampled frames t and t+1",
    ]
    for key, pk in v["skating_peak"].items():
        if pk is None:
            L.append(f"  {key}: no near-ground frames")
            continue
        L.append(
            f"  {key}: {pk['speed_cm_s']:.1f} cm/s at resampled frame "
            f"{pk['frame']} foot {pk['foot']} (height {pk['height_m']:.3f} m); "
            f"neighbours ratio {pk['neighbor_max_ratio']:.2f}; ONE-FRAME "
            f"SPIKE: {pk['one_frame_spike']}"
        )
        L.append(
            "    resampled speeds cm/s: "
            + " ".join(f"{k:+d}:{x:.1f}" for k, x in pk["neighbor_speeds_cm_s"].items())
        )
        n = pk.get("native")
        if n and "error" not in n:
            L.append(
                f"    native ({n['native_fps']:g} fps) frames "
                f"{n['resampled_frame_spans_native']} speeds cm/s: "
                + " ".join(f"{k}:{x:.1f}" for k, x in n["native_speeds_cm_s"].items())
            )
        elif n:
            L.append(f"    native context unavailable: {n['error']}")
    L += (
        [
            "",
            "ALIGNMENT, robot right-wrist distance vs human hs_data (MAE m "
            "by frame lag, robot t vs human t+lag; data NOT shifted)",
            " raw metres:",
        ]
        + _fmt_lags(v["alignment_right_wrist_distance"]["raw_metres"])
        + [" scale-normalised:"]
        + _fmt_lags(v["alignment_right_wrist_distance"]["scale_normalised"])
    )
    ar = v.get("alignment_vs_retargeter_human_joints")
    if ar:
        L += (
            [
                "ALIGNMENT vs the retargeter's own human_joints (p1_raw/p2_raw), scale-normalised:",
                " robot vs raw human_joints:",
            ]
            + _fmt_lags(ar["robot_vs_raw_human_joints"])
            + [" raw human_joints vs hs_data:"]
            + _fmt_lags(ar["raw_human_joints_vs_hs_data"])
        )
    p = v.get("provenance")
    if p:
        L += [
            "",
            f"RESAMPLE: {p['resample']}; native {p['robot_fps_native']} fps / "
            f"{p['robot_frames_native']} frames -> "
            f"{p['output_fps']:.4f} fps / {p['robot_frames_used']['n']} frames "
            f"(human declared {p['human_fps_declared']} "
            f"fps, difference {p['fps_rel_difference']:.2%})",
            f"FRAME 0: {p['frame0_mapping']}",
            "META: method "
            + str(p["meta"]["method"])
            + ", options "
            + str(p["meta"]["options"])
            + ", steps "
            + str([(s["label"], s["script"]) for s in p["meta"]["steps"]]),
            f"JOINT LIMITS FROM: {p.get('joint_limits_from')}",
        ]
        for rob, o in p["observations"].items():
            lv = o["joint_limit_violations"]
            L.append(
                f"OBSERVATION {rob}: {o['n_dof_moving']}/{o['n_dof']} joints "
                "move; joint-limit violations against that file: "
                f"max {lv['max_violation_rad']:.3f} rad over {lv['n_joints_violating']} joints "
                + ", ".join(f"{j['joint']} {j['max_violation_rad']:.2f}" for j in lv["joints"][:5])
            )
            for j in o["near_constant_joints"]:
                L.append(
                    f"  near-constant: {j['joint']} median {j['median_rad']:.3f} rad, "
                    f"at limit: {j.get('at_limit')}"
                )
        for w in p["warnings"]:
            L.append(f"WARNING: {w}")
    for w in v["warnings"]:
        L.append(f"WARNING: {w}")
    return "\n".join(L)
