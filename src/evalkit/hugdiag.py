"""Hug diagnostics: where the human actually is close, alternative window triggers, hand-to-hand
gaps, and which
link pairs penetrate. Pure functions: arrays in, plain values out. Every number is computed from
the clip.

Why this exists (step 6 on real clip 1137): the scenario trigger (wrist to torso-box surface < 0.30
m) was true on
every frame, so the "contact window" was the whole clip and every F1 was degenerate. These
functions print the human
distances the trigger sees, sweep the trigger, and add labelled alternative triggers. Nothing here
changes the data
or removes the scenario's own trigger.
"""

from __future__ import annotations

import numpy as np

from .geometry import torso_box
from .metrics.interaction import contact_f1_by_tau
from .scenarios.windows import find_contact_windows, window_mask

# agent1.<a> <-> agent2.<b>. LL / RR run along the same side, LR / RL cross the body (what a
# face-to-face hug gives).
HAND_PAIRS = {
    "left_left": ("left_wrist", "left_wrist"),
    "right_right": ("right_wrist", "right_wrist"),
    "left_right": ("left_wrist", "right_wrist"),
    "right_left": ("right_wrist", "left_wrist"),
}
PAIR_CHOICES = {
    "LL+RR pooled (existing PDF-literal reading)": ("left_left", "right_right"),
    "LR+RL pooled": ("left_right", "right_left"),
    "all four pooled": tuple(HAND_PAIRS),
}
SWEEP_TAUS_M = (
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.50,
)  # wider than the scenario sweep, which sat above the data
SWEEP_KS = (3, 5, 10)
HAND_SWEEP_TAUS_M = (
    0.03,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.20,
)  # hand-to-hand candidate trigger (wrist link origins)
HAND_CANDIDATE_TAUS_M = (
    0.05,
    0.10,
    0.20,
)  # GUESS: taus shown as full trigger rows (window, F1, gap) in H3
PROPOSAL_FRACTION = 0.5  # GUESS: tau = closest + this * (median - closest)


def wrist_pair_distances(k1: dict, k2: dict) -> dict:
    """{pair name: (T,)} wrist-to-wrist distances for the four hand pairs."""
    return {n: np.linalg.norm(k1[a] - k2[b], axis=-1) for n, (a, b) in HAND_PAIRS.items()}


def hand_to_hand_min(k1: dict, k2: dict) -> np.ndarray:
    """(T,) minimum over the four wrist pairs."""
    return np.min(np.stack(list(wrist_pair_distances(k1, k2).values())), axis=0)


def torso_center_distance(
    k1: dict, k2: dict, depth_m: float, margin_m: float = 0.0, depth_scale: float = 1.0
) -> np.ndarray:
    """(T,) distance between the two torso-box centres (pelvis/shoulder-midpoint midpoints)."""
    c = [
        torso_box(
            k["pelvis"], k["left_shoulder"], k["right_shoulder"], depth_m * depth_scale, margin_m
        )[0]
        for k in (k1, k2)
    ]
    return np.linalg.norm(c[0] - c[1], axis=-1)


def series_stats(d, fps: float, taus=(0.2, 0.35, 0.5)) -> dict:
    d = np.asarray(d, dtype=np.float64)
    t = int(np.argmin(d))
    return {
        "min_m": float(d.min()),
        "median_m": float(np.median(d)),
        "max_m": float(d.max()),
        "closest_frame": t,
        "closest_t_s": float(t / fps),
        "n_frames": int(d.size),
        "n_frames_below": {f"tau_{x:g}": int((d < x).sum()) for x in taus},
    }


def timeline(d, fps: float, n_points: int = 12) -> dict:
    """The distance at ~n_points evenly spaced frames, for a one-line printout (the full series
    goes to the CSV)."""
    d = np.asarray(d, dtype=np.float64)
    idx = np.unique(np.linspace(0, len(d) - 1, min(n_points, len(d))).round().astype(int))
    return {
        "frames": [int(i) for i in idx],
        "t_s": [float(i / fps) for i in idx],
        "d_m": [float(d[i]) for i in idx],
    }


def _win_info(windows, T, fps) -> dict:
    n = int(window_mask(T, windows).sum())
    return {
        "windows": [list(w) for w in windows],
        "n_windows": len(windows),
        "n_window_frames": n,
        "n_frames": int(T),
        "start_frame": windows[0][0] if windows else None,
        "end_frame": windows[-1][1] if windows else None,
        "start_s": windows[0][0] / fps if windows else None,
        "end_s": windows[-1][1] / fps if windows else None,
        "covers_whole_clip": bool(n == T),
        "empty": bool(n == 0),
    }


def trigger_sweep(d, scn, fps: float, taus=SWEEP_TAUS_M, ks=SWEEP_KS) -> list:
    """Window size for every (tau, k) on one HUMAN distance series (scenario margin / hysteresis
    kept)."""
    d = np.asarray(d, dtype=np.float64)
    out = []
    for tau in taus:
        for k in ks:
            w = find_contact_windows(d, tau, k, scn.margin_m, scn.hysteresis, k)
            out.append(
                {
                    "tau_m": float(tau),
                    "k_frames": int(k),
                    **{
                        x: _win_info(w, len(d), fps)[x]
                        for x in (
                            "n_windows",
                            "n_window_frames",
                            "start_frame",
                            "end_frame",
                            "start_s",
                            "end_s",
                            "covers_whole_clip",
                        )
                    },
                    **closest_info(d, window_mask(len(d), w), fps),
                }
            )
    return out


def closest_info(d, mask, fps: float) -> dict:
    """Closest frame/time of the series over the whole clip and inside a window mask (None when the
    mask is empty)."""
    d = np.asarray(d, dtype=np.float64)
    t = int(np.argmin(d))
    out = {
        "series_closest_frame": t,
        "series_closest_t_s": float(t / fps),
        "series_closest_m": float(d[t]),
    }
    m = np.asarray(mask, dtype=bool)
    if m.any():
        idx = np.nonzero(m)[0]
        ti = int(idx[np.argmin(d[idx])])
        out.update(
            window_closest_frame=ti,
            window_closest_t_s=float(ti / fps),
            window_closest_m=float(d[ti]),
        )
    else:
        out.update(window_closest_frame=None, window_closest_t_s=None, window_closest_m=None)
    return out


def propose_tau(d, fraction: float = PROPOSAL_FRACTION) -> float:
    """GUESS rule: a threshold between the closest approach and the typical distance, from the
    human series itself."""
    d = np.asarray(d, dtype=np.float64)
    return float(d.min() + fraction * (np.median(d) - d.min()))


def _gap_vs_human(dr, dh, sel, ratio) -> dict:
    n = int(np.asarray(sel).sum())
    if n == 0:
        nan = float("nan")
        return {
            "n_frames": 0,
            "robot_mean_m": nan,
            "human_mean_m": nan,
            "abs_err_vs_scaled_human_mean_m": nan,
            "abs_err_vs_unscaled_human_mean_m": nan,
        }
    r, h = dr[sel], dh[sel]
    return {
        "n_frames": n,
        "robot_mean_m": float(r.mean()),
        "human_mean_m": float(h.mean()),
        "abs_err_vs_scaled_human_mean_m": float(np.abs(r - ratio * h).mean()),
        "abs_err_vs_unscaled_human_mean_m": float(np.abs(r - h).mean()),
    }


def hand_gap_block(dr_hand, dh_hand, mask, ratio: float, fps: float) -> dict:
    """Hand-to-hand gap (minimum over the four wrist pairs) in a window and at the human-closest
    frame.

    abs_err_vs_scaled_human uses ratio * human distance (the robot is smaller); the unscaled error
    is kept beside it.
    """
    dr, dh = np.asarray(dr_hand, dtype=np.float64), np.asarray(dh_hand, dtype=np.float64)
    t = int(np.argmin(dh))
    return {
        "definition": "minimum over the four wrist-to-wrist pairs (LL, RR, LR, RL), "
        "wrist link origins",
        "in_window": _gap_vs_human(dr, dh, np.asarray(mask, dtype=bool), ratio),
        "at_human_closest": {
            "frame": t,
            "t_s": float(t / fps),
            "human_gap_m": float(dh[t]),
            "human_gap_scaled_m": float(ratio * dh[t]),
            "robot_gap_m": float(dr[t]),
            "robot_minus_scaled_human_m": float(dr[t] - ratio * dh[t]),
        },
        "whole_clip": _gap_vs_human(dr, dh, np.ones(len(dh), dtype=bool), ratio),
        "robot_closest_whole_clip": {
            "frame": int(np.argmin(dr)),
            "t_s": float(np.argmin(dr) / fps),
            "gap_m": float(dr.min()),
        },
    }


def hug_diagnostics(
    scn, fps: float, d_h, d_r, dtt_h, dh_hand, dr_hand, ratio: float, f1_taus
) -> dict:
    """d_h / d_r: scenario contact distance (wrist to partner torso-box surface), human / robot,
    (T,).
    dtt_h: human torso-centre distance. dh_hand / dr_hand: hand-to-hand minimum, human / robot."""
    d_h, d_r = np.asarray(d_h, dtype=np.float64), np.asarray(d_r, dtype=np.float64)
    T = len(d_h)
    cur = find_contact_windows(
        d_h, scn.tau_m, scn.k_frames, scn.margin_m, scn.hysteresis, scn.k_end_frames
    )
    series = {
        "wrist_to_torso_box": d_h,
        "torso_to_torso_centre": dtt_h,
        "hand_to_hand_min4": dh_hand,
    }
    out = {
        "note": "all distances are HUMAN and unscaled; the trigger and the F1 "
        "'should touch' label both come from them",
        "human_distance": {
            k: {**series_stats(v, fps), "timeline": timeline(v, fps)} for k, v in series.items()
        },
        "current_trigger_window": {
            "tau_m": scn.tau_m,
            "k_frames": scn.k_frames,
            **_win_info(cur, T, fps),
        },
        "sweep": {
            "wrist_to_torso_box": trigger_sweep(d_h, scn, fps),
            "torso_to_torso_centre": trigger_sweep(dtt_h, scn, fps),
            "hand_to_hand_min4": trigger_sweep(dh_hand, scn, fps, HAND_SWEEP_TAUS_M),
        },
    }
    specs = [
        (
            "current (scenario): wrist-to-box",
            "wrist_to_torso_box",
            scn.tau_m,
            "scenario value (GUESS in hug.yaml)",
        ),
        (
            "tight: wrist-to-box",
            "wrist_to_torso_box",
            propose_tau(d_h),
            f"GUESS: tau = closest + {PROPOSAL_FRACTION:g} * (median - "
            "closest) of the human series",
        ),
        (
            "tight: torso-to-torso centre",
            "torso_to_torso_centre",
            propose_tau(dtt_h),
            "GUESS: same rule on the human torso-centre distance (centre to centre, not surface)",
        ),
    ]
    for tau in HAND_CANDIDATE_TAUS_M:
        specs.append(
            (
                f"candidate: hand-to-hand min4, tau {tau:g}",
                "hand_to_hand_min4",
                tau,
                "GUESS: hand-to-hand (min over the four wrist pairs, wrist link "
                "origins) as the trigger series; fixed tau from the sweep",
            )
        )
    trig = []
    for name, key, tau, how in specs:
        d = series[key]
        hand = key == "hand_to_hand_min4"
        w = find_contact_windows(
            d, tau, scn.k_frames, scn.margin_m, scn.hysteresis, scn.k_end_frames
        )
        mask = window_mask(T, w)
        entry = {
            "name": name,
            "distance": key,
            "tau_m": float(tau),
            "k_frames": scn.k_frames,
            "tau_source": how,
            **_win_info(w, T, fps),
            "f1_series": "hand_to_hand_min4 (human and robot)"
            if hand
            else "scenario wrist-to-box distance (human and robot)",
            **closest_info(d, mask, fps),
            "f1_whole_clip_at_trigger_tau": (
                contact_f1_by_tau(dh_hand, dr_hand, (tau,))
                if hand
                else contact_f1_by_tau(d_h, d_r, (tau,))
            )[f"tau_{tau:g}"],
            "hand_to_hand": hand_gap_block(dr_hand, dh_hand, mask, ratio, fps)["in_window"],
        }
        if mask.any():
            entry["f1_in_window"] = (
                contact_f1_by_tau(dh_hand, dr_hand, f1_taus, mask)
                if hand
                else contact_f1_by_tau(d_h, d_r, f1_taus, mask)
            )
            entry["f1_in_window_note"] = (
                "a window built from d_h < tau puts every frame at d_h < tau "
                "inside it, so in-window F1 at a "
                "label threshold >= tau has no negative-label frames: it is "
                "degenerate by construction"
            )
        trig.append(entry)
    out["triggers"] = trig
    out["hand_to_hand"] = {
        "whole_clip_and_closest": hand_gap_block(dr_hand, dh_hand, window_mask(T, cur), ratio, fps)
    }
    return out


def penetration_detail(
    pos_a,
    pos_b,
    radii_a,
    radii_b,
    contact_pairs,
    link_names,
    tol_cm: float,
    fps: float,
    radius_labels=None,
    top: int = 5,
) -> dict:
    """Which link pairs overlap, with radii and the exclusion status of each.

    Sphere model as in metrics.kinematic.inter_robot_penetration. Returns the `top` pairs by max
    depth over the clip,
    the worst excluded pair and the worst non-excluded pair, and the exclusion list. radius_labels:
    link -> VERIFIED /
    ESTIMATE.
    """
    a, b = np.asarray(pos_a, dtype=np.float64), np.asarray(pos_b, dtype=np.float64)
    ra, rb = np.asarray(radii_a, dtype=np.float64), np.asarray(radii_b, dtype=np.float64)
    names = list(link_names)
    d = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1)
    depth = ra[None, :, None] + rb[None, None, :] - d  # (T,Ja,Jb)
    excl = np.zeros(depth.shape[1:], dtype=bool)
    for i, j in contact_pairs:
        excl[i, j] = True
    lab = radius_labels or {}

    def row(i, j):
        t = int(np.argmax(depth[:, i, j]))
        return {
            "robot1_link": names[i],
            "robot2_link": names[j],
            "index": [int(i), int(j)],
            "radius1_m": float(ra[i]),
            "radius1_label": lab.get(names[i], "ESTIMATE"),
            "radius2_m": float(rb[j]),
            "radius2_label": lab.get(names[j], "ESTIMATE"),
            "max_depth_cm": float(depth[t, i, j] * 100.0),
            "frame": t,
            "t_s": float(t / fps),
            "centre_distance_cm_at_max": float(d[t, i, j] * 100.0),
            "n_frames_overlapping": int((depth[:, i, j] > 0).sum()),
            "excluded": bool(excl[i, j]),
            "excluded_depth_allowed_cm": float(tol_cm) if excl[i, j] else 0.0,
        }

    mx = depth.max(axis=0)
    flat = np.argsort(mx, axis=None)[::-1][:top]
    top_rows = [row(*np.unravel_index(k, mx.shape)) for k in flat if mx.flat[k] > 0]

    def worst(mask):
        m = np.where(mask, mx, -np.inf)
        return (
            row(*np.unravel_index(int(np.argmax(m)), m.shape))
            if mask.any() and m.max() > 0
            else None
        )

    return {
        "model": "sphere per link origin; radii are ESTIMATES unless labelled "
        "VERIFIED (configs/robots/g1.yaml)",
        "worst_pair_all": top_rows[0] if top_rows else None,
        "top_pairs": top_rows,
        "worst_excluded_pair": worst(excl),
        "worst_non_excluded_pair": worst(~excl),
        "n_excluded_pairs": int(excl.sum()),
        "excluded_pairs": [[names[i], names[j]] for i, j in zip(*np.nonzero(excl), strict=False)],
        "worst_pair_is_excluded": bool(top_rows and top_rows[0]["excluded"]),
    }


def exclusion_sets(
    scn_pairs, names, cfg_keypoints, torso_links, hand_roles=("left_wrist", "right_wrist")
):
    """The two labelled exclusion sets as sorted (robot1 link idx, robot2 link idx) lists.

    set1 = the scenario's own contact pairs on the profile's wrist links (anatomical: wrist_yaw x
    torso, both directions).
    set2 = set1 + rubber_hand x torso (both directions) for every scenario pair whose partner side
    is the torso.
    Links that are not in `names` are skipped. hand x head and hand x hand are in neither set.
    """
    names = list(names)
    idx = names.index
    set1 = set()
    for p in scn_pairs:
        a_l = cfg_keypoints[p.a]
        b_ls = list(torso_links) if p.b == "torso" else [cfg_keypoints[p.b]]
        for b_l in b_ls:
            set1.add((idx(a_l), idx(b_l)))
            if p.symmetric:
                set1.add((idx(b_l), idx(a_l)))
    set2 = set(set1)
    for p in scn_pairs:
        if p.b != "torso" or p.a not in hand_roles:
            continue
        rh = f"{p.a.split('_')[0]}_rubber_hand"
        if rh not in names:
            continue
        for t in torso_links:
            set2.add((idx(rh), idx(t)))
            if p.symmetric:
                set2.add((idx(t), idx(rh)))
    return sorted(set1), sorted(set2)


def counted_class_depths(pos_a, pos_b, radii_a, radii_b, names, fps: float, excluded_sets) -> dict:
    """Max depth (cm) of hand x head and hand x hand (wrist_yaw and rubber_hand links; head_point),
    both robots.
    Reports whether any of those pairs is inside an exclusion set (it must not be: they are always
    counted)."""
    names = list(names)
    hands = [n for n in names if n.endswith("wrist_yaw_link") or n.endswith("rubber_hand")]
    heads = [n for n in ("head_point",) if n in names]
    a, b = np.asarray(pos_a, dtype=np.float64), np.asarray(pos_b, dtype=np.float64)
    ra, rb = np.asarray(radii_a), np.asarray(radii_b)
    classes = {
        "hand_x_head": [(names.index(h), names.index(x)) for h in hands for x in heads]
        + [(names.index(x), names.index(h)) for h in hands for x in heads],
        "hand_x_hand": [(names.index(h), names.index(g)) for h in hands for g in hands],
    }
    out = {}
    for k, pairs in classes.items():
        if not pairs:
            out[k] = None
            continue
        best = None
        for i, j in pairs:
            dep = ra[i] + rb[j] - np.linalg.norm(a[:, i] - b[:, j], axis=-1)
            t = int(np.argmax(dep))
            if best is None or dep[t] > best[0]:
                best = (float(dep[t]), t, i, j)
        out[k] = {
            "max_depth_cm": max(best[0], 0.0) * 100.0 if best[0] > 0 else 0.0,
            "n_pairs": len(pairs),
            "frame": best[1],
            "t_s": best[1] / fps,
            "worst_pair": [names[best[2]], names[best[3]]],
            "any_pair_in_an_exclusion_set": bool(any(p in s for s in excluded_sets for p in pairs)),
            "counted": True,
        }
    return out


NOT_A_PALM = (
    "NEITHER definition is a palm point: the wrist link origin is at "
    "the wrist, and the rubber_hand body origin is only "
    "0.0415 m further along the wrist link x axis (VERIFIED in both "
    "MJCFs); the palm centre is probably further out (not measured)"
)
_SIDES = ("left", "right")


def _links(names, side, kind, fallback):
    names = list(names)
    if kind == "hand_body":
        n = f"{side}_rubber_hand"
        return n if n in names else None
    n = f"{side}_wrist_yaw_link"
    return n if n in names else fallback[f"{side}_wrist"]


def hand_gap_definitions(
    scenario: str,
    names,
    pos_r1,
    pos_r2,
    h1: dict,
    h2: dict,
    mask,
    ratio: float,
    fps: float,
    wrist_fallback: dict,
):
    """Hand gap under each labelled definition, for hug (min over the four wrist pairs) and
    handshake (right <-> right).

    wrist_link: `<side>_wrist_yaw_link` origins (else the config's wrist link). hand_body:
    `<side>_rubber_hand` origins.
    pdf_wrist_secondary: wrist links, min over the PDF's LL and RR pairs. The human reference is
    always the human WRIST JOINT
    (there is no human hand body), scaled by the height ratio for the error. Returns None for other
    scenarios.
    """
    if scenario not in ("hug", "handshake"):
        return None
    pairs = [(a, b) for a in _SIDES for b in _SIDES] if scenario == "hug" else [("right", "right")]
    dh = np.min(
        np.stack([np.linalg.norm(h1[f"{a}_wrist"] - h2[f"{b}_wrist"], axis=-1) for a, b in pairs]),
        axis=0,
    )
    pdf_pairs = [("left", "left"), ("right", "right")]
    dh_pdf = np.min(
        np.stack(
            [np.linalg.norm(h1[f"{a}_wrist"] - h2[f"{b}_wrist"], axis=-1) for a, b in pdf_pairs]
        ),
        axis=0,
    )
    idx = {n: i for i, n in enumerate(names)}

    def block(kind, prs, dh_ref, label):
        la = {s: _links(names, s, kind, wrist_fallback) for s in _SIDES}
        miss = [f"{s}_rubber_hand" for s in _SIDES if la[s] is None]
        if miss:
            return {
                "label": label,
                "status": "not run",
                "reason": f"link {miss[0]} is not in this clip's links",
            }
        dr = np.min(
            np.stack(
                [
                    np.linalg.norm(pos_r1[:, idx[la[a]]] - pos_r2[:, idx[la[b]]], axis=-1)
                    for a, b in prs
                ]
            ),
            axis=0,
        )
        blk = hand_gap_block(dr, dh_ref, mask, ratio, fps)
        blk.pop("definition", None)
        return {"label": label, "links": la, "pairs": [f"{a}-{b}" for a, b in prs], **blk}

    pdesc = (
        "min over the four wrist pairs LL, RR, LR, RL"
        if scenario == "hug"
        else "right wrist <-> right wrist (the scenario pair)"
    )
    return {
        "scenario": scenario,
        "headline_definition": pdesc,
        "human_reference": "human wrist joint (SMPL-X 20/21); there is no human hand body",
        "note": NOT_A_PALM,
        "wrist_link": block("wrist_link", pairs, dh, f"wrist-link origin, {pdesc}"),
        "hand_body": block("hand_body", pairs, dh, f"hand-body origin (rubber_hand), {pdesc}"),
        "pdf_wrist_secondary": block(
            "wrist_link",
            pdf_pairs,
            dh_pdf,
            "SECONDARY, PDF wrist definition: wrist-link origin, min over "
            "the PDF's LL and RR pairs",
        ),
    }
