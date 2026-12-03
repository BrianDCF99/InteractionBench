"""Read, validate, and sample a synchronized target motion."""

import copy
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .api import InteractionBenchError, Model, Target
from .files import fields, integer, json_object, read_json

REFERENCE_SCHEMA = "interactionbench.reference.v1"
PROVENANCE_SCHEMA = "interactionbench.reference-provenance.v1"


@dataclass(frozen=True)
class Reference:
    """A sampled motion with an optional recipe describing how it was produced.

    `provenance` is an exact JSON object: objects with string keys, lists, strings, finite
    numbers, booleans and null. Values that JSON would silently convert, such as tuples or
    non-string keys, are rejected (`files.json_object`). Preparation fills it for
    retargeted references and preparation scripts fill it for converted ones. A reference
    without provenance is an imported reference whose regeneration recipe is not recorded.
    """

    times_ns: tuple[int, ...]
    tracks: Mapping[str, tuple[Target, ...]]
    provenance: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def at(self, time_ns: int, models: Mapping[str, Model]) -> Mapping[str, Target]:
        upper = bisect_right(self.times_ns, time_ns)
        if upper == 0:
            return MappingProxyType({name: track[0] for name, track in self.tracks.items()})
        if upper == len(self.times_ns):
            return MappingProxyType(
                {
                    name: (
                        track[-1]
                        if time_ns == self.times_ns[-1]
                        else Target(track[-1].qpos, (0.0,) * len(track[-1].qvel))
                    )
                    for name, track in self.tracks.items()
                }
            )
        lower = upper - 1
        fraction = (time_ns - self.times_ns[lower]) / (self.times_ns[upper] - self.times_ns[lower])
        sampled = {}
        for actor, track in self.tracks.items():
            a, b = track[lower], track[upper]
            q = np.array(a.qpos)
            q += fraction * (np.array(b.qpos) - q)
            for index in models[actor].quaternion_indices:
                qa, qb = np.array(a.qpos[index : index + 4]), np.array(b.qpos[index : index + 4])
                q[index : index + 4] = slerp(qa, qb, fraction)
            v = tuple(x + fraction * (y - x) for x, y in zip(a.qvel, b.qvel, strict=True))
            sampled[actor] = Target(tuple(map(float, q)), v)
        return MappingProxyType(sampled)

    def with_provenance(self, provenance: Mapping[str, Any]) -> "Reference":
        return Reference(self.times_ns, self.tracks, MappingProxyType(dict(provenance)))

    def serialize(
        self, models: Mapping[str, Model], *, motion_only: bool = False
    ) -> dict[str, Any]:
        document: dict[str, Any] = {
            "schema": REFERENCE_SCHEMA,
            "times_ns": self.times_ns,
            "actors": {
                actor: {
                    "model_sha256": models[actor].fingerprint,
                    "qpos": [pose.qpos for pose in track],
                    "qvel": [pose.qvel for pose in track],
                }
                for actor, track in self.tracks.items()
            },
        }
        if self.provenance and not motion_only:
            document["provenance"] = copy.deepcopy(dict(self.provenance))
        return document


def slerp(qa: np.ndarray, qb: np.ndarray, fraction: float) -> np.ndarray:
    """Shortest-path interpolation between unit WXYZ quaternions, returned normalized."""
    dot = float(np.dot(qa, qb))
    if dot < 0:
        qb, dot = -qb, -dot
    angle = np.arccos(np.clip(dot, -1, 1))
    if angle < 1e-6:
        rotation = (1 - fraction) * qa + fraction * qb
    else:
        rotation = (np.sin((1 - fraction) * angle) * qa + np.sin(fraction * angle) * qb) / np.sin(
            angle
        )
    return np.asarray(rotation / np.linalg.norm(rotation))


def _vector(value: Any, width: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != width:
        raise InteractionBenchError(f"{label} must contain {width} coordinates")
    if any(type(item) not in (int, float) for item in value):
        raise InteractionBenchError(f"{label} must contain numbers")
    try:
        values = tuple(map(float, value))
    except OverflowError as error:
        raise InteractionBenchError(f"{label} must contain finite numbers") from error
    if not np.isfinite(values).all():
        raise InteractionBenchError(f"{label} must contain finite numbers")
    return values


def _provenance(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise InteractionBenchError("Reference provenance must be a JSON object")
    return MappingProxyType(json_object(value, "Reference provenance"))


def parse_reference(data: Any, models: Mapping[str, Model]) -> Reference:
    data = fields(
        data, "reference", required=("schema", "times_ns", "actors"), optional=("provenance",)
    )
    if data["schema"] != REFERENCE_SCHEMA:
        raise InteractionBenchError(f"Expected reference schema {REFERENCE_SCHEMA}")
    if not isinstance(data["times_ns"], (list, tuple)) or not data["times_ns"]:
        raise InteractionBenchError("Reference needs at least one timestamp")
    times = tuple(integer(value, "reference timestamp", 0) for value in data["times_ns"])
    if times[0] != 0 or any(before >= after for before, after in pairwise(times)):
        raise InteractionBenchError("Reference timestamps must start at zero and increase")
    if not isinstance(data["actors"], dict) or set(data["actors"]) != set(models):
        raise InteractionBenchError("Reference must contain exactly the configured actors")
    tracks = {}
    for actor, model in models.items():
        row = fields(data["actors"][actor], actor, required=("model_sha256", "qpos", "qvel"))
        if row["model_sha256"] != model.fingerprint:
            raise InteractionBenchError(f"Reference for {actor} was prepared for a different model")
        if any(
            not isinstance(row[key], (list, tuple)) or len(row[key]) != len(times)
            for key in ("qpos", "qvel")
        ):
            raise InteractionBenchError(f"Reference track for {actor} does not match its time axis")
        track = []
        for position, velocity in zip(row["qpos"], row["qvel"], strict=True):
            q = _vector(position, model.nq, f"{actor}.qpos")
            v = _vector(velocity, model.nv, f"{actor}.qvel")
            if any(
                not np.isclose(np.linalg.norm(q[index : index + 4]), 1.0, atol=1e-6, rtol=0)
                for index in model.quaternion_indices
            ):
                raise InteractionBenchError(f"Reference for {actor} has a nonunit quaternion")
            track.append(Target(q, v))
        tracks[actor] = tuple(track)
    provenance = _provenance(data["provenance"]) if "provenance" in data else MappingProxyType({})
    return Reference(times, MappingProxyType(tracks), provenance)


def read_reference(path: Path, models: Mapping[str, Model]) -> Reference:
    return parse_reference(read_json(path), models)
