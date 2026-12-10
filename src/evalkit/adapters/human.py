"""Human reference loading. Only the file and key the caller names; nothing else is read."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import AdapterError

DEFAULT_HUMAN_KEY = "global_joint_positions"


def load_human_npz(path, key: str = DEFAULT_HUMAN_KEY) -> dict:
    """(T,Jh,3) float64 human joints from an npz, plus the optional scalar 'height' if present.

    Refuses hs_out paths (frozen outputs). No scaling, smoothing or axis changes are applied."""
    path = Path(path)
    if "hs_out" in path.parts:
        raise AdapterError(f"{path}: hs_out is not an accepted human source")
    with np.load(path, allow_pickle=False) as z:
        if key not in z.files:
            raise AdapterError(f"{path}: key {key!r} not found; has {z.files}")
        a = np.asarray(z[key])
        height = float(z["height"]) if "height" in z.files else None
    if a.ndim != 3 or a.shape[-1] != 3:
        raise AdapterError(f"{path}[{key}]: expected (T,Jh,3), got {a.shape}")
    if not np.isfinite(a).all():
        raise AdapterError(f"{path}[{key}]: contains NaN/inf")
    return {
        "pos": a.astype(np.float64),
        "height": height,
        "dtype": str(a.dtype),
        "path": str(path),
        "key": key,
    }
