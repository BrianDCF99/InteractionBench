"""Pure geometry helpers: torso box, point-to-box distance, body height."""

from __future__ import annotations

import numpy as np


def _unit(v: np.ndarray, what: str) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if (n < 1e-9).any():
        raise ValueError(f"degenerate {what}: zero-length vector")
    return v / n


def torso_box(pelvis, l_shoulder, r_shoulder, depth_m: float, margin_m: float = 0.0):
    """Oriented torso box per frame -> (center (T,3), axes (T,3,3), half (T,3)).

    neck := midpoint of the shoulders (same on human and robot, so the two are comparable).
    Axes (rows): w = shoulder line made orthogonal to up, f = forward, u = pelvis->neck.
    Extents: pelvis->neck length along u, shoulder width along w, `depth_m` along f
    (the only absolute size: pass depth_m * height_ratio for a robot). `margin_m` inflates
    every half-extent.
    """
    pelvis, l_sh, r_sh = (np.asarray(x, dtype=np.float64) for x in (pelvis, l_shoulder, r_shoulder))
    neck = (l_sh + r_sh) / 2
    up = neck - pelvis
    u = _unit(up, "pelvis->neck")
    lat = r_sh - l_sh
    lat_perp = lat - (lat * u).sum(-1, keepdims=True) * u
    w = _unit(lat_perp, "shoulder line")
    f = np.cross(w, u)
    half = (
        np.stack(
            [
                np.linalg.norm(lat_perp, axis=-1) / 2,
                np.full(len(pelvis), depth_m / 2.0),
                np.linalg.norm(up, axis=-1) / 2,
            ],
            axis=-1,
        )
        + margin_m
    )
    return (pelvis + neck) / 2, np.stack([w, f, u], axis=-2), half


def point_to_box(points, box):
    """-> (distance (T,), inside (T,) bool). Distance is Euclidean to the box surface, 0 inside."""
    center, axes, half = box
    q = np.einsum("tij,tj->ti", axes, np.asarray(points, dtype=np.float64) - center)
    d = np.abs(q) - half
    return np.linalg.norm(np.clip(d, 0.0, None), axis=-1), (d <= 0).all(axis=-1)


def estimate_height(head, feet) -> float:
    """Median over frames of head z minus the lowest foot z. head (T,3), feet (T,F,3).
    Use the same definition on robot and human so only the ratio matters."""
    head, feet = np.asarray(head, dtype=np.float64), np.asarray(feet, dtype=np.float64)
    return float(np.median(head[:, 2] - feet[:, :, 2].min(axis=1)))


def height_ratio(robot_height: float, human_height: float) -> float:
    if human_height <= 0 or robot_height <= 0:
        raise ValueError("heights must be positive")
    return float(robot_height / human_height)
