"""Build the single-step observation shared by the policy and its history."""

import numpy as np


def _to_body(vector: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    scalar, *imaginary = quaternion
    inverse_axis = -np.asarray(imaginary)
    correction = 2.0 * np.cross(inverse_axis, vector)
    return np.asarray(vector + scalar * correction + np.cross(inverse_axis, correction))


def _roll_pitch(quaternion: np.ndarray) -> tuple[float, float]:
    w, x, y, z = quaternion
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return float(roll), float(pitch)


def observation_block(
    actual_q: np.ndarray,
    actual_v: np.ndarray,
    ref_q: np.ndarray,
    ref_v: np.ndarray,
    positions: list[int],
    velocities: list[int],
    default: np.ndarray,
    previous: np.ndarray,
) -> np.ndarray:
    reference_orientation = ref_q[3:7]
    # MuJoCo free-joint linear velocity is world-frame and angular velocity is local.
    return np.concatenate(
        (
            ref_q[positions],
            ref_v[velocities],
            _to_body(ref_v[:3], reference_orientation)[:2],
            ref_v[5:6],
            ref_q[2:3],
            _roll_pitch(reference_orientation),
            actual_v[3:6],
            _to_body(np.array([0.0, 0.0, -1.0]), actual_q[3:7]),
            actual_q[positions] - default,
            actual_v[velocities],
            previous,
        ),
        dtype=np.float32,
    )
