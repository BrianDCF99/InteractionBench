"""ClipData: the common per-clip, per-method format, and its validation.

Conventions (fixed here so adapters cannot drift):
  * World frame is Z-up, metres, radians.
  * qpos is (T, 7 + n_dof): qpos[:, :3] floating-base position,
    qpos[:, 3:7] floating-base quaternion in **wxyz** order, then joint angles.
  * pos_r* are robot link world positions (T, J, 3), J == len(link_names).
  * pos_h* are human reference joints (T, Jh, 3).
  * source says what the robot arrays ARE: "reference" (kinematic replay /
    retargeter output) or "physics_output" (simulated). Physics metrics must
    check it; see evalkit.metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

SOURCES = ("reference", "physics_output")
FLOATING_BASE_DIMS = 7


class SchemaError(ValueError):
    """Raised when a ClipData is malformed."""


class SourceError(ValueError):
    """Raised when a metric gets data whose `source` it must not use."""


class PinnedRootError(ValueError):
    """Raised when a metric that depends on a free root is given a clip whose root is pinned to the
    reference."""


@dataclass(frozen=True)
class ClipData:
    fps: float
    link_names: tuple
    pos_r1: np.ndarray
    pos_r2: np.ndarray
    qpos_r1: np.ndarray
    qpos_r2: np.ndarray
    pos_h1: np.ndarray
    pos_h2: np.ndarray
    clip_id: str
    method: str
    robot: str
    source: str
    # Optional: (T, 2, 3) net robot-to-robot force on [r1, r2]; floor forces excluded.
    contact_forces: np.ndarray | None = None
    # Optional: human skeleton rescaled to robot bone lengths (needed for JPE).
    pos_h1_rescaled: np.ndarray | None = None
    pos_h2_rescaled: np.ndarray | None = None
    # Optional: per-frame true sole height (T,F), world z of the lowest foot collision point per
    # foot, in the
    # order of the robot config's foot_links. Primary foot height for skating/penetration when
    # present.
    sole_z_r1: np.ndarray | None = None
    sole_z_r2: np.ndarray | None = None
    # True when the simulator pinned the root to the reference (the PD runs do: root set to the
    # reference at every
    # substep, velocity zeroed). Fall rate, mutual fall rate and global tracking error are 0 by
    # construction then.
    root_pinned: bool = False
    # Optional JSON string: how this clip was built (source files, resampling, frame mapping, ...).
    provenance: str = ""

    def __post_init__(self):
        object.__setattr__(self, "link_names", tuple(str(n) for n in self.link_names))
        for name in (
            "pos_r1",
            "pos_r2",
            "qpos_r1",
            "qpos_r2",
            "pos_h1",
            "pos_h2",
            "contact_forces",
            "pos_h1_rescaled",
            "pos_h2_rescaled",
            "sole_z_r1",
            "sole_z_r2",
        ):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, np.asarray(v, dtype=np.float64))
        for name in ("clip_id", "method", "robot", "source"):
            object.__setattr__(self, name, str(getattr(self, name)))
        object.__setattr__(self, "fps", float(self.fps))
        object.__setattr__(self, "root_pinned", bool(self.root_pinned))
        validate(self)

    @property
    def n_frames(self) -> int:
        return self.pos_r1.shape[0]

    @property
    def n_links(self) -> int:
        return self.pos_r1.shape[1]

    def link_index(self, name: str) -> int:
        try:
            return self.link_names.index(name)
        except ValueError:
            raise SchemaError(f"link {name!r} not in link_names") from None

    def joint_angles(self, agent: int) -> np.ndarray:
        """(T, n_dof) joint angles with the floating base dropped."""
        q = self.qpos_r1 if agent == 1 else self.qpos_r2
        return q[:, FLOATING_BASE_DIMS:]


def _check(cond: bool, msg: str):
    if not cond:
        raise SchemaError(msg)


def validate(c: ClipData) -> None:
    """Raise SchemaError on the first problem found."""
    _check(np.isfinite(c.fps) and c.fps > 0, f"fps must be > 0, got {c.fps}")
    _check(c.source in SOURCES, f"source must be one of {SOURCES}, got {c.source!r}")
    for f in ("clip_id", "method", "robot"):
        _check(getattr(c, f) != "", f"{f} must be non-empty")
    if c.provenance:
        try:
            json.loads(c.provenance)
        except ValueError:
            raise SchemaError("provenance must be a JSON string") from None
    _check(
        len(c.link_names) > 0 and len(set(c.link_names)) == len(c.link_names),
        "link_names must be non-empty and unique",
    )

    T, J = c.pos_r1.shape[0], len(c.link_names)
    _check(T >= 1, "clip has no frames")
    for n in ("pos_r1", "pos_r2"):
        a = getattr(c, n)
        _check(a.shape == (T, J, 3), f"{n} must be (T={T}, J={J}, 3), got {a.shape}")
    for n in ("qpos_r1", "qpos_r2"):
        a = getattr(c, n)
        _check(
            a.ndim == 2 and a.shape[0] == T and a.shape[1] >= FLOATING_BASE_DIMS,
            f"{n} must be (T={T}, >=7), got {a.shape}",
        )
    _check(c.qpos_r1.shape == c.qpos_r2.shape, "qpos_r1 and qpos_r2 must have the same shape")
    for n in ("pos_h1", "pos_h2"):
        a = getattr(c, n)
        _check(
            a.ndim == 3 and a.shape[0] == T and a.shape[2] == 3,
            f"{n} must be (T={T}, Jh, 3), got {a.shape}",
        )
    _check(c.pos_h1.shape == c.pos_h2.shape, "pos_h1 and pos_h2 must have the same shape")

    if c.contact_forces is not None:
        _check(
            c.contact_forces.shape == (T, 2, 3),
            f"contact_forces must be (T={T}, 2, 3), got {c.contact_forces.shape}",
        )
    for n, ref in (("pos_h1_rescaled", c.pos_h1), ("pos_h2_rescaled", c.pos_h2)):
        a = getattr(c, n)
        if a is not None:
            _check(a.shape == ref.shape, f"{n} must match human shape {ref.shape}, got {a.shape}")

    for n in ("sole_z_r1", "sole_z_r2"):
        a = getattr(c, n)
        if a is not None:
            _check(
                a.ndim == 2 and a.shape[0] == T and a.shape[1] >= 1,
                f"{n} must be (T={T}, F), got {a.shape}",
            )
    for n in (
        "pos_r1",
        "pos_r2",
        "qpos_r1",
        "qpos_r2",
        "pos_h1",
        "pos_h2",
        "contact_forces",
        "pos_h1_rescaled",
        "pos_h2_rescaled",
        "sole_z_r1",
        "sole_z_r2",
    ):
        a = getattr(c, n)
        if a is not None:
            _check(bool(np.isfinite(a).all()), f"{n} contains NaN/inf")
    for n in ("qpos_r1", "qpos_r2"):
        qn = np.linalg.norm(getattr(c, n)[:, 3:7], axis=1)
        _check(
            bool(np.allclose(qn, 1.0, atol=1e-3)),
            f"{n}[:, 3:7] must be unit quaternions (wxyz); "
            f"norm range {qn.min():.3f}..{qn.max():.3f}",
        )
