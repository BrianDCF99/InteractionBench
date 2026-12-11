"""Keypoint roles shared by human and robot, so scenarios talk about roles, not indices."""

from __future__ import annotations

import numpy as np

ROLES = (
    "pelvis",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)

# GUESS: assumes the human array uses the standard SMPL-X body-joint order (first 22 joints).
# Adapters must confirm this for InterHuman; override with a different mapping if not.
DEFAULT_HUMAN_KEYPOINTS = {
    "pelvis": 0,
    "left_ankle": 7,
    "right_ankle": 8,
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}


def hand_point(cfg) -> dict:
    """What the robot side of every hand gap and hand-based success measures: the link (or derived
    point) the wrist roles map to, plus any
    palm offset in `cfg.hand_offset_m`. `short` is the label printed next to a hand-gap value. The
    default config maps the wrist roles to the
    wrist_yaw_link origins, so `short` is "wrist origin". The human side is always the SMPL wrist
    joint (the human data have no hand joint)."""
    links = {r: cfg.keypoints.get(r) for r in ("left_wrist", "right_wrist")}
    offset = {
        r: [float(x) for x in v]
        for r, v in (cfg.hand_offset_m or {}).items()
        if r in links and any(float(x) != 0.0 for x in v)
    }
    names = [n or "" for n in links.values()]
    if offset or any("palm" in n for n in names):
        short, point = "palm point", "palm point"
    elif any("hand" in n and "wrist" not in n for n in names):
        short, point = "hand body origin", "hand body origin"
    else:
        short, point = "wrist origin", "wrist link origin"
    return {
        "point": point,
        "short": short,
        "links": links,
        "offset_m": offset,
        "human": "SMPL wrist joint (the human data have no hand joint)",
    }


def human_keypoints(pos_h, mapping=None) -> dict:
    """role -> (T,3) from a (T,Jh,3) human array."""
    mapping = mapping or DEFAULT_HUMAN_KEYPOINTS
    pos_h = np.asarray(pos_h)
    if max(mapping.values()) >= pos_h.shape[1]:
        raise ValueError(
            f"human array has {pos_h.shape[1]} joints, mapping needs index {max(mapping.values())}"
        )
    return {role: pos_h[:, idx] for role, idx in mapping.items()}


# GUESS (same assumption as above): SMPL-X body-joint order, 10 = left_foot, 11 = right_foot
# (toe-base joints). VERIFIED on the converted
# clips: both exist in the (T,22,3) human arrays, lie below the ankle joints and 0.10-0.12 m from
# them in xy. Order matches cfg.foot_links.
HUMAN_FOOT_JOINTS = (10, 11)

AWD_ROLES = (
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)


def rotate_by_quat(q, v) -> np.ndarray:
    """Rotate vector v (3,) by quaternions q (T,4) in wxyz order -> (T,3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, u = q[:, :1], q[:, 1:]
    t = 2 * np.cross(u, np.asarray(v, dtype=np.float64))
    return np.asarray(v) + w * t + np.cross(u, t)


def robot_keypoints(pos_r, link_names, mapping, hand_offsets=None, link_quats=None) -> dict:
    """role -> (T,3) from (T,J,3) robot link positions; `mapping` is role -> link name.

    hand_offsets: optional role -> (3,) palm point in the wrist LINK frame (default: none,
    i.e. the link origin). A non-zero offset needs that link's orientation, which the common
    npz does not carry: pass link_quats (role -> (T,4) wxyz) or, better, have the adapter add
    the palm point as its own link and map the role to it. Raises otherwise.
    """
    names = list(link_names)
    missing = [ln for ln in mapping.values() if ln not in names]
    if missing:
        raise ValueError(f"keypoint links {missing} not in link_names")
    pos_r = np.asarray(pos_r)
    out = {role: pos_r[:, names.index(link)] for role, link in mapping.items()}
    for role, off in (hand_offsets or {}).items():
        off = np.asarray(off, dtype=np.float64)
        if not off.any() or role not in out:
            continue
        if link_quats is None or role not in link_quats:
            raise ValueError(
                f"hand_offset for {role!r} is non-zero but no link orientation is available "
                "(the common npz has none); add the palm as a link in the adapter instead"
            )
        out[role] = out[role] + rotate_by_quat(link_quats[role], off)
    return out


def check_keypoint_dict(kp: dict, check_lengths: bool = True) -> dict:
    """Plausibility check on a role -> (T,3) dict (median frame, Z-up).

    Always: head above shoulders above pelvis above ankles; per side the wrist is farther from the
    shoulder than the elbow. With check_lengths (human ranges; use False for a robot): shoulder
    width 0.2-0.6 m, upper arm 0.15-0.40 m, forearm 0.10-0.35 m. Catches swapped or shifted indices;
    it CANNOT detect a left/right swap. Returns {"ok": bool, "failures": [str]}.
    """
    m = {r: np.median(v, axis=0) for r, v in kp.items()}
    fails = []
    sh_z = (m["left_shoulder"][2] + m["right_shoulder"][2]) / 2
    an_z = (m["left_ankle"][2] + m["right_ankle"][2]) / 2
    if not m["head"][2] > sh_z > m["pelvis"][2] > an_z:
        fails.append("expected z order head > shoulders > pelvis > ankles")
    if check_lengths:
        width = np.linalg.norm(m["left_shoulder"] - m["right_shoulder"])
        if not 0.2 <= width <= 0.6:
            fails.append(f"shoulder width {width:.2f} m outside 0.2-0.6")
    for side in ("left", "right"):
        sh, el, wr = m[f"{side}_shoulder"], m[f"{side}_elbow"], m[f"{side}_wrist"]
        upper, fore = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
        if check_lengths and not 0.15 <= upper <= 0.40:
            fails.append(f"{side} shoulder-elbow {upper:.2f} m outside 0.15-0.40")
        if check_lengths and not 0.10 <= fore <= 0.35:
            fails.append(f"{side} elbow-wrist {fore:.2f} m outside 0.10-0.35")
        if not np.linalg.norm(wr - sh) > upper:
            fails.append(f"{side} wrist is not farther from the shoulder than the elbow")
    return {"ok": not fails, "failures": fails}


def check_human_keypoints(pos_h, mapping=None) -> dict:
    """check_keypoint_dict on a (T,Jh,3) human array through the joint-index mapping."""
    return check_keypoint_dict(human_keypoints(pos_h, mapping))
