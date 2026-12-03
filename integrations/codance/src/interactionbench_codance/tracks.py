"""Read and sample the numeric tracks used by the CoDance deployment."""

import hashlib
import io
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from interactionbench.api import InteractionBenchError


def read_track(
    path: Path, time_key: str, **widths: int
) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
    try:
        captured = path.read_bytes()
        with np.load(io.BytesIO(captured), allow_pickle=False) as data:
            times = np.asarray(data[time_key], dtype=np.float64)
            values = {key: np.asarray(data[key], dtype=np.float64) for key in widths}
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        raise InteractionBenchError(f"Cannot read CoDance track {path}: {error}") from error
    if (
        times.ndim != 1
        or times.size == 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise InteractionBenchError(f"{path.name} needs increasing, finite sample times")
    for key, width in widths.items():
        if values[key].shape != (len(times), width) or not np.isfinite(values[key]).all():
            raise InteractionBenchError(f"{path.name}: invalid {key} samples")
    return times, values, hashlib.sha256(captured).hexdigest()


def bracket(times: np.ndarray, time_s: float) -> tuple[int, int, float]:
    """Indices of the frames around `time_s` after clamping into the track, and the fraction."""
    time_s = float(np.clip(time_s, times[0], times[-1]))
    left = int(np.searchsorted(times, time_s, side="right") - 1)
    right = min(left + 1, len(times) - 1)
    fraction = (
        0.0 if left == right else float((time_s - times[left]) / (times[right] - times[left]))
    )
    return left, right, fraction


def rotation(value: Any) -> Any:
    return Rotation.from_quat(value, scalar_first=True)


class PoseTrack:
    def __init__(self, path: Path):
        self.times, values, self.sha256 = read_track(path, "times_s", positions=3, quaternions=4)
        self.positions = values["positions"]
        try:
            self.orientations = rotation(values["quaternions"])
        except ValueError as error:
            raise InteractionBenchError(
                f"{path.name}: invalid pose-track quaternion: {error}"
            ) from error
        self.interpolate: Any = (
            Slerp(self.times, self.orientations) if len(self.times) > 1 else None
        )

    def at(self, time_s: float, *, interpolate: bool) -> tuple[np.ndarray, Any]:
        left, right, fraction = bracket(self.times, time_s)
        position = self.positions[left]
        orientation = self.orientations[left]
        if interpolate and fraction and self.interpolate is not None:
            position = position + fraction * (self.positions[right] - position)
            orientation = self.interpolate(float(np.clip(time_s, self.times[0], self.times[-1])))
        return position, orientation
