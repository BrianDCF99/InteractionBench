"""Per-robot settings (foot links, sole offset, link radii) loaded from YAML.

File access lives here, not in evalkit.metrics: metrics receive plain arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .resources import ROBOTS_DIR


@dataclass(frozen=True)
class RobotConfig:
    robot: str
    foot_links: tuple
    foot_sole_offset_m: float = (
        None  # optional FIXED offset, reported only as a labelled secondary variant
    )
    default_radius_m: float = 0.05
    link_radii_m: dict = field(default_factory=dict)
    # links whose radius is VERIFIED from the MJCF; every other radius is an ESTIMATE
    verified_radius_links: tuple = ()
    keypoints: dict = field(default_factory=dict)  # role -> link name (see evalkit.keypoints)
    torso_links: tuple = ()  # links that make up the "torso" for wrist-to-torso contact pairs
    hand_offset_m: dict = field(default_factory=dict)  # role -> palm point in the wrist link frame
    keypoint_profiles: dict = field(
        default_factory=dict
    )  # name -> {role: link} overrides of `keypoints`
    keypoint_profile: str = "anatomical"  # name of the profile that `keypoints` holds
    emit_links: tuple = ()  # canonical link names an adapter emits (default: every MJCF body)
    derived_links: dict = field(
        default_factory=dict
    )  # name -> {parent, offset_m}: parent origin + R_parent @ offset
    body_aliases: dict = field(
        default_factory=dict
    )  # canonical name -> alternative body names in other models

    def profile_names(self) -> list:
        return [self.keypoint_profile, *self.keypoint_profiles]

    def with_profile(self, name: str) -> RobotConfig:
        """A copy whose `keypoints` are the default map overridden by profile `name`."""
        if name == self.keypoint_profile:
            return self
        if name not in self.keypoint_profiles:
            raise ValueError(f"keypoint profile {name!r} not defined; have {self.profile_names()}")
        import dataclasses

        return dataclasses.replace(
            self,
            keypoints={**self.keypoints, **self.keypoint_profiles[name]},
            keypoint_profile=name,
        )

    def foot_indices(self, link_names) -> list:
        names = list(link_names)
        missing = [n for n in self.foot_links if n not in names]
        if missing:
            raise ValueError(f"foot links {missing} not in link_names for robot {self.robot!r}")
        return [names.index(n) for n in self.foot_links]

    def radii_for(self, link_names) -> np.ndarray:
        """(J,) radii in link_names order; unlisted links get default_radius_m."""
        return np.array([self.link_radii_m.get(n, self.default_radius_m) for n in link_names])

    def radius_labels(self, link_names) -> dict:
        """link -> 'VERIFIED' (radius read from the MJCF) or 'ESTIMATE' (everything else, including
        the default radius)."""
        return {
            n: ("VERIFIED" if n in self.verified_radius_links else "ESTIMATE") for n in link_names
        }


def load_robot_config(path) -> RobotConfig:
    d = yaml.safe_load(Path(path).read_text())
    for k in ("robot", "foot_links"):
        if k not in d:
            raise ValueError(f"{path}: missing key {k!r}")
    return RobotConfig(
        robot=str(d["robot"]),
        foot_links=tuple(d["foot_links"]),
        foot_sole_offset_m=(
            None if d.get("foot_sole_offset_m") is None else float(d["foot_sole_offset_m"])
        ),
        default_radius_m=float(d.get("default_radius_m", 0.05)),
        link_radii_m={str(k): float(v) for k, v in (d.get("link_radii_m") or {}).items()},
        verified_radius_links=tuple(d.get("link_radii_verified") or ()),
        keypoints={str(k): str(v) for k, v in (d.get("keypoints") or {}).items()},
        torso_links=tuple(d.get("torso_links") or ()),
        hand_offset_m={
            str(k): tuple(float(x) for x in v) for k, v in (d.get("hand_offset_m") or {}).items()
        },
        keypoint_profile=str(d.get("default_profile", "anatomical")),
        keypoint_profiles={
            str(n): {str(k): str(v) for k, v in m.items()}
            for n, m in (d.get("keypoint_profiles") or {}).items()
        },
        emit_links=tuple(d.get("emit_links") or ()),
        derived_links={
            str(k): {"parent": str(v["parent"]), "offset_m": tuple(float(x) for x in v["offset_m"])}
            for k, v in (d.get("derived_links") or {}).items()
        },
        body_aliases={str(k): tuple(v) for k, v in (d.get("body_aliases") or {}).items()},
    )


def find_robot_config(robot: str, search_dirs=None) -> RobotConfig:
    """First configs/robots/*.yaml whose `robot:` key equals `robot`."""
    dirs = (
        [Path(d) for d in search_dirs]
        if search_dirs
        else [Path.cwd() / "configs" / "robots", ROBOTS_DIR]
    )
    for d in dirs:
        for f in sorted(d.glob("*.yaml")):
            if yaml.safe_load(f.read_text()).get("robot") == robot:
                return load_robot_config(f)
    raise FileNotFoundError(
        f"no robot config for {robot!r} in {[str(d) for d in dirs]}; pass --robot-config"
    )
