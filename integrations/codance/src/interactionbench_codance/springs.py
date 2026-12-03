"""Operational-space wrist springs: validated settings, targets, and receipts.

A spring pulls one robot body toward a recorded target pose. The target track is
expressed relative to a reference anchor track (the torso in the released waltz).
When the spring first activates it captures the live anchor pose and the reference
anchor pose; the yaw difference and the horizontal offset between them move every
later target into the robot's actual frame. Forces are recomputed every
`update_period_ticks` and held in between, matching the upstream 50 Hz cadence.

Only the behaviours implemented here are accepted: `hold` endpoint policies,
`hold_left` target interpolation, `xy` translation capture, and `yaw` rotation capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import InteractionBenchError
from interactionbench.files import asset_path, fields

from .tracks import PoseTrack

SUPPORTED = {
    "endpoint_policy": "hold",
    "interpolation": "hold_left",
    "translation_axes": "xy",
    "rotation_mode": "yaw",
}


@dataclass(frozen=True)
class SpringEffect:
    effect_id: str
    actor: str
    body_name: str
    kp_lin: float
    kd_lin: float
    kp_rot: float
    kd_rot: float
    target_track: PoseTrack
    anchor_track: PoseTrack
    capture_actor: str
    capture_body: str
    active_from: float
    active_to: float
    update_period: int
    first_tick: int

    def describe(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "actor": self.actor,
            "body": self.body_name,
            "gains": {
                "kp_lin": self.kp_lin,
                "kd_lin": self.kd_lin,
                "kp_rot": self.kp_rot,
                "kd_rot": self.kd_rot,
            },
            "capture": {"actor": self.capture_actor, "body": self.capture_body, **SUPPORTED},
            "active_window_s": [self.active_from, self.active_to],
            "update_period_ticks": self.update_period,
            "first_update_tick": self.first_tick,
            "target_track_sha256": self.target_track.sha256,
            "anchor_track_sha256": self.anchor_track.sha256,
        }


@dataclass(frozen=True)
class SpringCapture:
    tick: int
    live_pos: np.ndarray
    live_quat: np.ndarray
    ref_pos: np.ndarray
    ref_quat: np.ndarray


# ---------------------------------------------------------------------------
# Quaternion helpers (WXYZ)
# ---------------------------------------------------------------------------


def yaw_quat(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in wxyz)
    half = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) / 2
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_conj(wxyz: np.ndarray) -> np.ndarray:
    return np.array([wxyz[0], -wxyz[1], -wxyz[2], -wxyz[3]], dtype=np.float64)


def quat_to_rot(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in wxyz)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n < 1e-10:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_error_world(q_cur: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """World-frame rotation error (log-map of q_cur * q_tgt^-1)."""
    q_err = quat_mul(q_cur, quat_conj(q_tgt))
    if q_err[0] < 0:
        q_err = -q_err
    vec = q_err[1:]
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-10:
        return np.zeros(3)
    angle = 2.0 * math.atan2(vec_norm, float(abs(q_err[0])))
    return np.asarray(vec * (angle / vec_norm))


def rot_to_wxyz(rot: Any) -> np.ndarray:
    """Convert a scipy Rotation to a WXYZ array."""
    xyzw = rot.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def spring_target(
    spring: SpringEffect, sim_time: float, capture: SpringCapture
) -> tuple[np.ndarray, np.ndarray]:
    """World-frame target position and orientation for a spring given its capture."""
    src_pos_raw, src_quat_rot = spring.target_track.at(sim_time, interpolate=False)
    src_pos = np.array(src_pos_raw, dtype=np.float64)
    src_quat = rot_to_wxyz(src_quat_rot)

    delta = quat_mul(yaw_quat(capture.live_quat), quat_conj(yaw_quat(capture.ref_quat)))
    n = float(np.linalg.norm(delta))
    if n > 1e-9:
        delta /= n
    rotation = quat_to_rot(delta)

    base = capture.ref_pos.copy()
    base[:2] = capture.live_pos[:2]
    world_pos = base + rotation @ (src_pos - capture.ref_pos)
    world_quat = quat_mul(delta, src_quat)
    n2 = float(np.linalg.norm(world_quat))
    if n2 > 1e-9:
        world_quat /= n2
    return world_pos, world_quat


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise InteractionBenchError(f"{label} must be a finite number")
    if minimum is not None and value < minimum:
        raise InteractionBenchError(f"{label} must be at least {minimum}")
    return float(value)


def _count(value: Any, label: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise InteractionBenchError(f"{label} must be an integer of at least {minimum}")
    return value


def _choice(data: dict[str, Any], key: str, label: str) -> None:
    value = data.get(key, SUPPORTED[key])
    if value != SUPPORTED[key]:
        raise InteractionBenchError(
            f"{label}.{key} {value!r} is not implemented; use {SUPPORTED[key]!r}"
        )


def _track(data: Any, label: str, directory: Path, *, interpolation: bool) -> PoseTrack:
    optional = ("endpoint_policy", "interpolation") if interpolation else ("endpoint_policy",)
    spec = fields(data, label, required=("data",), optional=optional)
    _choice(spec, "endpoint_policy", label)
    if interpolation:
        _choice(spec, "interpolation", label)
    path = asset_path(directory, spec["data"], f"{label}.data")
    if not path.is_file():
        raise InteractionBenchError(f"{label}.data does not exist: {path}")
    return PoseTrack(path)


def parse_spring(data: Any, directory: Path, bodies: dict[str, tuple[str, ...]]) -> SpringEffect:
    """Validate one spring effect against the scene's actors and bodies."""
    spec = fields(
        data,
        "spring_effect",
        required=("effect_id", "body_name", "target_pose_track", "capture_frame"),
        optional=(
            "actor_id",
            "kp_lin",
            "kd_lin",
            "kp_rot",
            "kd_rot",
            "active_from_s",
            "active_to_s",
            "update_period_ticks",
            "first_update_tick",
        ),
    )
    effect_id = spec["effect_id"]
    if not isinstance(effect_id, str) or not effect_id:
        raise InteractionBenchError("spring_effect.effect_id must be a non-empty string")
    label = f"spring_effect {effect_id}"
    actor = spec.get("actor_id", "robot")
    if actor != "robot":
        raise InteractionBenchError(f"{label}: springs act on the robot only, not {actor!r}")
    body_name = spec["body_name"]
    if not isinstance(body_name, str) or body_name not in bodies[actor]:
        raise InteractionBenchError(f"{label}: body_name {body_name!r} is not a {actor} body")
    gains = {
        key: _number(spec.get(key, 0.0), f"{label}.{key}", minimum=0.0)
        for key in ("kp_lin", "kd_lin", "kp_rot", "kd_rot")
    }
    active_from = _number(spec.get("active_from_s", 0.0), f"{label}.active_from_s")
    active_to = _number(spec.get("active_to_s", 0.0), f"{label}.active_to_s")
    if not active_from < active_to:
        raise InteractionBenchError(f"{label}: active_from_s must be earlier than active_to_s")
    period = _count(spec.get("update_period_ticks", 4), f"{label}.update_period_ticks", 1)
    first_tick = _count(spec.get("first_update_tick", 4), f"{label}.first_update_tick", 0)

    target_track = _track(
        spec["target_pose_track"], f"{label}.target_pose_track", directory, interpolation=True
    )
    capture = fields(
        spec["capture_frame"],
        f"{label}.capture_frame",
        required=("reference_pose_track",),
        optional=("actor_id", "body_name", "translation_axes", "rotation_mode"),
    )
    capture_actor = capture.get("actor_id", "robot")
    if capture_actor != "robot":
        raise InteractionBenchError(f"{label}.capture_frame: only the robot frame can be captured")
    capture_body = capture.get("body_name", "torso_link")
    if not isinstance(capture_body, str) or capture_body not in bodies[capture_actor]:
        raise InteractionBenchError(
            f"{label}.capture_frame.body_name {capture_body!r} is not a {capture_actor} body"
        )
    _choice(capture, "translation_axes", f"{label}.capture_frame")
    _choice(capture, "rotation_mode", f"{label}.capture_frame")
    anchor_track = _track(
        capture["reference_pose_track"],
        f"{label}.capture_frame.reference_pose_track",
        directory,
        interpolation=False,
    )
    return SpringEffect(
        effect_id=effect_id,
        actor=actor,
        body_name=body_name,
        kp_lin=gains["kp_lin"],
        kd_lin=gains["kd_lin"],
        kp_rot=gains["kp_rot"],
        kd_rot=gains["kd_rot"],
        target_track=target_track,
        anchor_track=anchor_track,
        capture_actor=capture_actor,
        capture_body=capture_body,
        active_from=active_from,
        active_to=active_to,
        update_period=period,
        first_tick=first_tick,
    )


def parse_springs(
    value: Any, directory: Path, bodies: dict[str, tuple[str, ...]]
) -> list[SpringEffect]:
    if not isinstance(value, list):
        raise InteractionBenchError("CoDance spring_effects must be a list")
    springs = [parse_spring(item, directory, bodies) for item in value]
    ids = [spring.effect_id for spring in springs]
    if len(set(ids)) != len(ids):
        raise InteractionBenchError("CoDance spring_effects must have unique effect_id values")
    return springs
