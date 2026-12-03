"""Parse a setup document before loading a simulation or plugin."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from .api import InteractionBenchError, Point
from .files import asset_path, fields, integer, read_json

SETUP_SCHEMA = "interactionbench.setup.v1"
# The simulation selected when a setup's `simulation` block names none.
DEFAULT_SIMULATION = "mujoco"
# "together": one controller instance for all actors; "per_actor": one per actor.
GROUPINGS = ("together", "per_actor")
# Outcome intervals become durable every this many ticks unless a setup chooses otherwise.
DEFAULT_COMMIT_EVERY = 64
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise InteractionBenchError(f"{label} must be a short identifier")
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
class SceneSelection:
    """The static scene parts a setup selects. An omitted part keeps the default.

    `physical` names an `interactionbench.physical_scenes` provider (floor material and
    static collision geometry); without it the simulation keeps its own historical floor.
    `visual` names an `interactionbench.visual_scenes` provider (room assets, floor
    appearance, background, lights); without it viewers draw their built-in world.
    """

    physical: Plugin | None
    visual: Plugin | None


@dataclass(frozen=True)
class Setup:
    """A resolved setup: actors, inputs, plugin selections, and the simulation clock."""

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
    simulation: Plugin = field(default_factory=lambda: Plugin(DEFAULT_SIMULATION, {}))
    # Outcome intervals become durable every `commit_every` ticks and at finalization.
    commit_every: int = DEFAULT_COMMIT_EVERY
    # The selected static scene parts; None keeps the simulation floor and viewer world.
    scene: SceneSelection | None = None


def plugin_spec(data: Any, label: str) -> Plugin:
    """Parse a ``{"name": ..., "settings": {...}}`` entry as the setup schema does."""
    spec = fields(data, label, required=("name",), optional=("settings",))
    settings = spec.get("settings", {})
    if not isinstance(settings, dict):
        raise InteractionBenchError(f"{label}.settings must be an object")
    return Plugin(identifier(spec["name"], f"{label}.name"), settings)


def grouping_name(value: Any) -> str:
    """Check a setup's ``grouping`` against the values an Environment supports."""
    if value not in GROUPINGS:
        raise InteractionBenchError("grouping must be together or per_actor")
    return cast(str, value)


def _actor(root: Path, data: Any, name: str) -> Actor:
    spec = fields(data, name, required=("model",), optional=("translation",))
    position = spec.get("translation", [0, 0, 0])
    if not isinstance(position, list) or len(position) != 3:
        raise InteractionBenchError(f"{name}.translation must have three coordinates")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in position):
        raise InteractionBenchError(f"{name}.translation must contain finite numbers")
    model = asset_path(root, spec["model"], f"{name}.model")
    if not model.is_file():
        raise InteractionBenchError(f"Missing model file: {model}")
    return Actor(model, (float(position[0]), float(position[1]), float(position[2])))


def _simulation(block: dict[str, Any]) -> Plugin:
    """The simulation implementation named in the clock block; built-in MuJoCo by default."""
    settings = block.get("settings", {})
    if not isinstance(settings, dict):
        raise InteractionBenchError("simulation.settings must be an object")
    name = identifier(block.get("name", DEFAULT_SIMULATION), "simulation.name")
    return Plugin(name, settings)


def scene_selection(data: Any) -> SceneSelection:
    """Parse a setup's ``scene`` block: optional ``physical`` and ``visual`` plugin specs."""
    spec = fields(data, "scene", required=(), optional=("physical", "visual"))
    if not spec:
        raise InteractionBenchError("scene must select a physical part, a visual part, or both")
    return SceneSelection(
        plugin_spec(spec["physical"], "scene.physical") if "physical" in spec else None,
        plugin_spec(spec["visual"], "scene.visual") if "visual" in spec else None,
    )


def load_setup(path: Path) -> Setup:
    path = path.resolve()
    root = path.parent
    spec = fields(
        read_json(path),
        "setup",
        required=("schema", "actors", "controller", "simulation"),
        optional=("source", "reference", "retargeter", "seed", "grouping", "runs", "scene"),
    )
    if spec["schema"] != SETUP_SCHEMA:
        raise InteractionBenchError(f"Expected setup schema {SETUP_SCHEMA}")
    if not isinstance(spec["actors"], dict) or not spec["actors"]:
        raise InteractionBenchError("actors must be a nonempty object")
    actors = {
        identifier(name, "actor name"): _actor(root, value, f"actors.{name}")
        for name, value in spec["actors"].items()
    }
    clock = fields(
        spec["simulation"],
        "simulation",
        required=("timestep_ns", "ticks"),
        optional=("sample_every", "commit_every", "name", "settings"),
    )
    inputs = {
        name: asset_path(root, spec[name], name) if name in spec else None
        for name in ("source", "reference")
    }
    for item in inputs.values():
        if item is not None and not item.is_file():
            raise InteractionBenchError(f"Missing input file: {item}")
    if inputs["reference"] is not None and "retargeter" in spec:
        raise InteractionBenchError("Choose a prepared reference or a retargeter")
    if "retargeter" in spec and inputs["source"] is None:
        raise InteractionBenchError("A retargeter needs a source file")
    grouping = grouping_name(spec.get("grouping", "together"))
    return Setup(
        path,
        actors,
        plugin_spec(spec["controller"], "controller"),
        plugin_spec(spec["retargeter"], "retargeter") if "retargeter" in spec else None,
        inputs["source"],
        inputs["reference"],
        integer(clock["timestep_ns"], "timestep_ns"),
        integer(clock["ticks"], "ticks"),
        integer(clock.get("sample_every", 1), "sample_every"),
        integer(spec.get("seed", 0), "seed", 0),
        grouping,
        asset_path(root, spec.get("runs", "runs"), "runs"),
        spec,
        _simulation(clock),
        integer(clock.get("commit_every", DEFAULT_COMMIT_EVERY), "commit_every"),
        scene_selection(spec["scene"]) if "scene" in spec else None,
    )
