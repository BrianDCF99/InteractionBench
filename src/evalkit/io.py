"""Load/save the common npz format. No pickles: npz is read with allow_pickle=False."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import ClipData

_ARRAYS = ("pos_r1", "pos_r2", "qpos_r1", "qpos_r2", "pos_h1", "pos_h2")
_OPTIONAL = ("contact_forces", "pos_h1_rescaled", "pos_h2_rescaled", "sole_z_r1", "sole_z_r2")
_META = ("clip_id", "method", "robot", "source")


def save_npz(clip: ClipData, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"fps": np.float64(clip.fps), "link_names": np.array(clip.link_names, dtype=str)}
    for n in _ARRAYS:
        data[n] = getattr(clip, n)
    for n in _OPTIONAL:
        if getattr(clip, n) is not None:
            data[n] = getattr(clip, n)
    for n in _META:
        data[n] = np.array(getattr(clip, n), dtype=str)
    data["root_pinned"] = np.array(clip.root_pinned)
    if clip.provenance:
        data["provenance"] = np.array(clip.provenance, dtype=str)
    np.savez_compressed(path, **data)
    return path


def load_npz(path) -> ClipData:
    with np.load(Path(path), allow_pickle=False) as z:
        missing = [k for k in ("fps", "link_names", *_ARRAYS, *_META) if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        kw = {n: z[n] for n in _ARRAYS}
        kw.update({n: z[n] for n in _OPTIONAL if n in z.files})
        kw.update({n: str(z[n]) for n in _META})
        if "root_pinned" in z.files:
            kw["root_pinned"] = bool(z["root_pinned"])
        if "provenance" in z.files:
            kw["provenance"] = str(z["provenance"])
        return ClipData(fps=float(z["fps"]), link_names=tuple(z["link_names"].tolist()), **kw)
