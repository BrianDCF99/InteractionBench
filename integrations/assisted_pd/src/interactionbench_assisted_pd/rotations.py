"""WXYZ quaternion helpers for the root assistance, all in world coordinates.

MuJoCo stores a floating root (free joint) as a world position, a unit WXYZ quaternion
that rotates body coordinates into world coordinates, the world linear velocity of the
body origin, and the angular velocity in body coordinates. References keep the same
layout. The assistance compares current and reference roots only in world coordinates:
angular velocities are rotated into the world by their own orientation, and the
orientation error is the world rotation vector of the shortest rotation from the current
orientation to the target.
"""

import math

import numpy as np

from interactionbench.api import InteractionBenchError


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product `a * b` of WXYZ quaternions: rotate by `b`, then by `a`."""
    aw, ax, ay, az = (float(value) for value in a)
    bw, bx, by, bz = (float(value) for value in b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def conjugate(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(value) for value in quaternion)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def matrix(quaternion: np.ndarray) -> np.ndarray:
    """Body-to-world rotation matrix of a WXYZ quaternion (normalized first)."""
    values = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm == 0.0:
        raise InteractionBenchError("A rotation needs a finite nonzero quaternion")
    w, x, y, z = (float(value) / norm for value in values)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def to_world(quaternion: np.ndarray, local: np.ndarray) -> np.ndarray:
    """A body-frame vector, such as a free joint's angular velocity, in world axes."""
    return np.asarray(matrix(quaternion) @ np.asarray(local, dtype=np.float64), dtype=np.float64)


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World rotation vector (unit axis times angle in radians, angle in [0, pi]).

    It is the shortest rotation `e` with `target = exp(e) * current`: applying `e` about
    world axes turns the current orientation into the target. A torque along `e` turns
    the body toward the target. `q` and `-q` describe the same orientation, so the
    error quaternion is taken in the hemisphere with a nonnegative scalar part.
    """
    error = multiply(np.asarray(target, dtype=np.float64), conjugate(current))
    if error[0] < 0.0:
        error = -error
    vector = error[1:]
    sine = float(np.linalg.norm(vector))
    if sine == 0.0:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sine, float(error[0]))
    return np.asarray(vector * (angle / sine), dtype=np.float64)


def limit_norm(vector: np.ndarray, limit: float) -> tuple[np.ndarray, float, bool]:
    """`vector` scaled down to Euclidean norm `limit` if longer, its original norm, and
    whether it was scaled. The direction is always kept."""
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm > limit:
        return np.asarray(values * (limit / norm), dtype=np.float64), norm, True
    return values, norm, False
