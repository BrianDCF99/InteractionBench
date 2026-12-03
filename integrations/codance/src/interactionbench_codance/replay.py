"""Sample the prescribed partner configuration from a recorded replay.

Positions and scalar joints interpolate linearly between the two bracketing frames.
Every unit quaternion in the configuration follows the shortest path on the rotation
manifold, so antipodal frames (`q` then `-q`) represent one orientation and never
collapse. Velocities interpolate linearly. Before the first frame or after the last
frame the sampler holds that frame with zero velocity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from interactionbench.api import InteractionBenchError
from interactionbench.reference import slerp

from .tracks import bracket, read_track

QUATERNION_TOLERANCE = 1e-6


class PartnerReplay:
    def __init__(self, path: Path, nq: int, nv: int, quaternion_indices: tuple[int, ...]):
        self.times, values, self.sha256 = read_track(
            path, "times_s", configurations=nq, velocities=nv
        )
        self.configurations = values["configurations"]
        self.velocities = values["velocities"]
        self.quaternion_indices = tuple(quaternion_indices)
        for index in self.quaternion_indices:
            norms = np.linalg.norm(self.configurations[:, index : index + 4], axis=1)
            if not np.allclose(norms, 1.0, rtol=0, atol=QUATERNION_TOLERANCE):
                raise InteractionBenchError(
                    f"{path.name}: partner replay quaternion at index {index} is not unit length"
                )

    @property
    def frames(self) -> int:
        return len(self.times)

    def sample(self, sim_time_s: float) -> tuple[np.ndarray, np.ndarray]:
        if sim_time_s < self.times[0] or sim_time_s > self.times[-1]:
            edge = 0 if sim_time_s < self.times[0] else -1
            return self.configurations[edge].copy(), np.zeros_like(self.velocities[edge])
        left, right, fraction = bracket(self.times, sim_time_s)
        q = self.configurations[left].copy()
        v = self.velocities[left].copy()
        if fraction > 0:
            q = q + fraction * (self.configurations[right] - q)
            v = v + fraction * (self.velocities[right] - v)
            for index in self.quaternion_indices:
                q[index : index + 4] = slerp(
                    self.configurations[left, index : index + 4],
                    self.configurations[right, index : index + 4],
                    float(fraction),
                )
        return q, v
