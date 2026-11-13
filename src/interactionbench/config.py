"""Parse the experiment document before loading a simulator or plugin."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .api import ExperimentError, Point
from .files import asset_path, fields, integer, read_json

EXPERIMENT_SCHEMA = "interactionbench.experiment.v1"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ExperimentError(f"{label} must be a short identifier")
    return value


@dataclass(frozen=True)
class Actor:
    model: Path
    translation: Point


@dataclass(frozen=True)
class Plugin:
    name: str
    settings: dict[str, Any]


@dataclass(frozen=True)
class Experiment:
    file: Path
    actors: Mapping[str, Actor]
    controller: Plugin
    retargeter: Plugin | None
    source: Path | None
    reference: Path | None
    timestep_ns: int
    ticks: int
    sample_every: int
    seed: int
    grouping: str
    runs: Path
    raw: dict[str, Any]
    physics: Plugin | None = None


def _plugin(data: Any, label: str) -> Plugin:
    spec = fields(data, label, required=("name",), optional=("settings",))
    settings = spec.get("settings", {})
    if not isinstance(settings, dict):
        raise ExperimentError(f"{label}.settings must be an object")
    return Plugin(identifier(spec["name"], f"{label}.name"), settings)


def _actor(root: Path, data: Any, name: str) -> Actor:
    spec = fields(data, name, required=("model",), optional=("translation",))
    position = spec.get("translation", [0, 0, 0])
    if not isinstance(position, list) or len(position) != 3:
        raise ExperimentError(f"{name}.translation must have three coordinates")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in position):
        raise ExperimentError(f"{name}.translation must contain finite numbers")
    model = asset_path(root, spec["model"], f"{name}.model")
    if not model.is_file():
        raise ExperimentError(f"Missing model file: {model}")
    return Actor(model, (float(position[0]), float(position[1]), float(position[2])))


def load_experiment(path: Path) -> Experiment:
    path = path.resolve()
    root = path.parent
    spec = fields(
        read_json(path),
        "experiment",
        required=("schema", "actors", "controller", "simulation"),
        optional=("source", "reference", "retargeter", "seed", "grouping", "runs"),
    )
    if spec["schema"] != EXPERIMENT_SCHEMA:
        raise ExperimentError(f"Expected experiment schema {EXPERIMENT_SCHEMA}")
    if not isinstance(spec["actors"], dict) or not spec["actors"]:
        raise ExperimentError("actors must be a nonempty object")
    actors = {
        identifier(name, "actor name"): _actor(root, value, f"actors.{name}")
        for name, value in spec["actors"].items()
    }
    sim = fields(
        spec["simulation"],
        "simulation",
        required=("timestep_ns", "ticks"),
        optional=("sample_every", "physics"),
    )
    physics = _plugin(sim["physics"], "simulation.physics") if "physics" in sim else None
    inputs = {
        name: asset_path(root, spec[name], name) if name in spec else None
        for name in ("source", "reference")
    }
    for item in inputs.values():
        if item is not None and not item.is_file():
            raise ExperimentError(f"Missing input file: {item}")
    if inputs["reference"] is not None and "retargeter" in spec:
        raise ExperimentError("Choose a prepared reference or a retargeter")
    if "retargeter" in spec and inputs["source"] is None:
        raise ExperimentError("A retargeter needs a source file")
    grouping = spec.get("grouping", "together")
    if grouping not in ("together", "per_actor"):
        raise ExperimentError("grouping must be together or per_actor")
    return Experiment(
        path,
        actors,
        _plugin(spec["controller"], "controller"),
        _plugin(spec["retargeter"], "retargeter") if "retargeter" in spec else None,
        inputs["source"],
        inputs["reference"],
        integer(sim["timestep_ns"], "timestep_ns"),
        integer(sim["ticks"], "ticks"),
        integer(sim.get("sample_every", 1), "sample_every"),
        integer(spec.get("seed", 0), "seed", 0),
        grouping,
        asset_path(root, spec.get("runs", "runs"), "runs"),
        spec,
        physics,
    )
