"""Shared adapter helpers: quaternion order, explicit resampling, restricted pickle loading."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

FPS_REL_TOL = 0.01  # 29.97 vs 30.0 is a 0.1% difference; accepted, and always recorded
REQUIRED_PKL_KEYS = ("fps", "root_pos", "root_rot", "dof_pos")


class AdapterError(ValueError):
    """Raised when an input file is not what an adapter expects."""


def xyzw_to_wxyz(q) -> np.ndarray:
    """(T,4) quaternions with w LAST -> w FIRST (the order qpos[3:7] uses)."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4:
        raise AdapterError(f"quaternion array must be (T,4), got {q.shape}")
    return np.concatenate([q[:, 3:4], q[:, :3]], axis=1)


def build_qpos(root_pos, root_rot_xyzw, dof_pos) -> np.ndarray:
    """(T,7+n_dof): base position, base quaternion (wxyz), joint angles in MJCF order."""
    rp, dp = np.asarray(root_pos, dtype=np.float64), np.asarray(dof_pos, dtype=np.float64)
    q = xyzw_to_wxyz(root_rot_xyzw)
    if not (rp.shape == (len(q), 3) and dp.ndim == 2 and dp.shape[0] == len(q)):
        raise AdapterError(
            f"inconsistent shapes: root_pos {rp.shape}, root_rot {q.shape}, dof_pos {dp.shape}"
        )
    n = np.linalg.norm(q, axis=1)
    if not np.allclose(n, 1.0, atol=1e-3):
        raise AdapterError(f"root_rot is not unit length (norm {n.min():.3f}..{n.max():.3f})")
    return np.concatenate([rp, q, dp], axis=1)


def stride_for(robot_fps: float, human_fps: float, rel_tol: float = FPS_REL_TOL) -> dict:
    """Integer stride that brings the robot clip to the human frame rate, or AdapterError.

    stride = round(robot_fps / human_fps); the resulting rate robot_fps / stride must be within
    rel_tol of human_fps. Never silent: the caller records all of the returned fields.
    """
    stride = max(1, int(round(robot_fps / human_fps)))
    out = robot_fps / stride
    rel = abs(out - human_fps) / human_fps
    if rel > rel_tol:
        raise AdapterError(
            f"cannot match {robot_fps} fps to {human_fps} fps with an integer stride "
            f"(stride {stride} gives {out:.3f} fps, {rel:.2%} off; tolerance {rel_tol:.2%})"
        )
    return {
        "stride": stride,
        "output_fps": out,
        "fps_rel_difference": rel,
        "fps_rel_tolerance": rel_tol,
    }


def stride_indices(n_frames: int, stride: int) -> np.ndarray:
    """Native frame indices kept: 0, stride, 2*stride, ... (output frame i = native frame
    i*stride)."""
    return np.arange(0, n_frames, stride)


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Allows plain containers and numpy arrays only, so a bad pkl cannot run code."""

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" or (module, name) in {
            ("builtins", "set"),
            ("collections", "OrderedDict"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to unpickle {module}.{name}")


def load_motion_pkl(path) -> dict:
    """Read a retargeted-motion pkl: {fps, root_pos, root_rot (xyzw), dof_pos, ...} -> clean dict.

    Refuses anything under a 'hs_out' directory (old, frozen outputs) and files whose joints do
    not move. Returns arrays as float64 plus `n_dof_moving`.
    """
    path = Path(path)
    if "hs_out" in path.parts:
        raise AdapterError(
            f"{path}: hs_out outputs are frozen (constant dof_pos) and must not be used"
        )
    with open(path, "rb") as f:
        d = _NumpyOnlyUnpickler(f).load()
    if not isinstance(d, dict):
        raise AdapterError(f"{path}: expected a dict, got {type(d).__name__}")
    missing = [k for k in REQUIRED_PKL_KEYS if k not in d]
    if missing:
        raise AdapterError(f"{path}: missing keys {missing}; has {sorted(d)}")
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    moving = int((np.ptp(dof, axis=0) > 1e-6).sum())
    if moving == 0:
        raise AdapterError(f"{path}: no joint moves (dof_pos is constant): frozen output")
    return {
        "fps": float(np.asarray(d["fps"])),
        "root_pos": np.asarray(d["root_pos"], dtype=np.float64),
        "root_rot": np.asarray(d["root_rot"], dtype=np.float64),
        "dof_pos": dof,
        "n_dof_moving": moving,
        "n_dof": int(dof.shape[1]),
    }
