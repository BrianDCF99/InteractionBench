"""Resolve built-ins and installed controller, retargeter, simulation, and scene plugins."""

import importlib
import math
import shutil
import subprocess
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, distribution, entry_points
from pathlib import Path
from typing import Any, cast

from .api import (
    Commands,
    Controller,
    ControllerContext,
    Impedance,
    InteractionBenchError,
    Observation,
    RetargetRequest,
    SceneState,
    Simulation,
)
from .files import fields, file_hash, integer, tree_hash
from .reference import Reference
from .scenes import SHAPE_KINDS, PhysicalScene
from .setup import Actor, Plugin

type ControllerFactory = Callable[[ControllerContext, dict[str, Any]], Controller]
type Retargeter = Callable[[RetargetRequest, dict[str, Any], Path], Reference]
# (actors, timestep_ns, seed, settings, setup directory) -> simulation. A factory that
# realizes physical scenes declares `physical_scene_shapes` and also accepts the keyword
# `physical_scene=`; it is only passed when a setup selects a physical scene.
# A factory declaring accepts_simulation_output also receives simulation_output= with
# the resolved setup root and configured runs directory, independently of physics settings.
type SimulationFactory = Callable[..., Simulation]
# (settings, setup or scene bundle directory) -> scenes.PhysicalScene or scenes.VisualScene
type SceneProvider = Callable[[dict[str, Any], Path], Any]

BUILTINS = {("controllers", "pd"), ("simulations", "mujoco")}
SCENE_GROUPS = {"physical": "physical_scenes", "visual": "visual_scenes"}


def _positive_gain(value: Any, label: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise InteractionBenchError(f"{label} must be a finite nonnegative number")
    return float(value)


class _PD:
    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(settings, "PD settings", required=(), optional=("kp", "kd", "period_ticks"))
        if not context.has_reference:
            raise InteractionBenchError("PD requires a prepared reference")
        self.period_ticks = integer(settings.get("period_ticks", 1), "period_ticks")
        self._kp = _positive_gain(settings.get("kp", 30), "kp")
        self._kd = _positive_gain(settings.get("kd", 2), "kd")
        self._joints = {actor: context.models[actor].joints for actor in context.actor_ids}
        self.provenance = {"kp": self._kp, "kd": self._kd, "period_ticks": self.period_ticks}

    def reset(self, state: SceneState) -> None:
        """PD has no episode history."""

    def step(self, observation: Observation) -> Commands:
        return {
            actor: {
                joint.name: Impedance(
                    observation.targets[actor].qpos[joint.qpos_index],
                    observation.targets[actor].qvel[joint.qvel_index],
                    self._kp,
                    self._kd,
                )
                for joint in joints
            }
            for actor, joints in self._joints.items()
        }


def _single(group: str, name: str) -> Any:
    matches = tuple(entry_points(group=f"interactionbench.{group}", name=name))
    if len(matches) != 1:
        detail = "not installed" if not matches else "registered more than once"
        raise InteractionBenchError(f"{group} plugin {name!r} is {detail}")
    return matches[0]


def _entry_point(group: str, name: str) -> Any:
    match = _single(group, name)
    try:
        factory = match.load()
    except (ImportError, AttributeError) as error:
        raise InteractionBenchError(f"Cannot load {group} plugin {name}: {error}") from error
    if not callable(factory):
        raise InteractionBenchError(f"{group} entry point {name!r} must be callable")
    return factory


def package_identity(module_name: str) -> dict[str, Any]:
    """Describe the installed code behind a top-level package.

    The distribution version identifies a release. The source hash identifies the exact
    Python files loaded at runtime, which also covers editable installs and local edits.
    """
    package = module_name.partition(".")[0]
    try:
        module = importlib.import_module(package)
    except ImportError as error:
        raise InteractionBenchError(f"Cannot import {package} for provenance: {error}") from error
    location = getattr(module, "__file__", None)
    root = Path(location).resolve().parent if location else None
    identity: dict[str, Any] = {
        "package": package,
        "source_sha256": tree_hash(root, (".py",)) if root is not None else None,
        "location": str(root) if root is not None else None,
        "git": git_state(root) if root is not None else None,
    }
    distributions = _distributions_for(package)
    identity["distribution"] = distributions[0] if distributions else None
    return identity


def code_identity(module_name: str) -> dict[str, Any]:
    """Portable identity of the code that generated a file, to store in it.

    Unlike `package_identity`, it names no local path: the module, the hash of its own
    source file, the hash of every Python file of its top-level package, the installed
    distribution, and the Git revision when the package runs from a work tree.
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise InteractionBenchError(
            f"Cannot import {module_name} for provenance: {error}"
        ) from error
    location = getattr(module, "__file__", None)
    package = package_identity(module_name)
    return {
        "module": module_name,
        "module_sha256": file_hash(Path(location)) if location else None,
        "package": package["package"],
        "source_sha256": package["source_sha256"],
        "distribution": package["distribution"],
        "git": package["git"],
    }


def git_state(path: Path) -> dict[str, Any] | None:
    """Revision of the Git work tree containing `path`, and whether it has local edits.

    `dirty` covers staged and unstaged changes to tracked files. A package with no
    tracked files here returns None, including wheels in an ignored virtual environment
    inside a checkout. Its source hash still identifies the code.
    """
    git = shutil.which("git")
    if git is None:
        return None

    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                [git, "-C", str(path), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    tracked = run("ls-files", "--cached", "--", ".")
    if not tracked:
        return None
    revision = run("rev-parse", "HEAD")
    if revision is None:
        return None
    status = run("status", "--porcelain", "--untracked-files=no", "--", ".")
    return {"revision": revision, "dirty": bool(status) if status is not None else None}


def _distributions_for(package: str) -> list[dict[str, str]]:
    from importlib.metadata import packages_distributions

    found = []
    for name in packages_distributions().get(package, []):
        try:
            found.append({"name": name, "version": distribution(name).version})
        except PackageNotFoundError:
            continue
    return sorted(found, key=lambda item: item["name"])


def plugin_identity(group: str, name: str) -> dict[str, Any]:
    """Identify the distribution and source behind a selected plugin."""
    if (group, name) in BUILTINS:
        return {"name": name, "builtin": True, **package_identity("interactionbench")}
    match = _single(group, name)
    identity = {"name": name, "builtin": False, "entry_point": match.value}
    return {**identity, **package_identity(match.module)}


def plugin_distribution(group: str, name: str) -> dict[str, str] | None:
    """Name and version of the distribution registering an entry point, without paths."""
    dist = getattr(_single(group, name), "dist", None)
    if dist is None:
        return None
    return {"name": str(dist.name), "version": str(dist.version)}


def scene_provider(part: str, plugin: Plugin) -> SceneProvider:
    """The installed provider for one scene part, `physical` or `visual`."""
    return cast(SceneProvider, _entry_point(SCENE_GROUPS[part], plugin.name))


def controller_factory(plugin: Plugin) -> ControllerFactory:
    match plugin.name:
        case "pd":
            return _PD
        case name:
            return cast(ControllerFactory, _entry_point("controllers", name))


def retargeter(plugin: Plugin) -> Retargeter:
    return cast(Retargeter, _entry_point("retargeters", plugin.name))


class _Mujoco:
    """The built-in MuJoCo simulation factory. It realizes every static shape kind."""

    physical_scene_shapes = SHAPE_KINDS

    def __call__(
        self,
        actors: Mapping[str, Actor],
        timestep_ns: int,
        seed: int,
        settings: dict[str, Any],
        root: Path,
        *,
        physical_scene: PhysicalScene | None = None,
    ) -> Simulation:
        from .mujoco_simulation import MujocoSimulation

        fields(settings, "mujoco settings", required=())
        return MujocoSimulation(actors, timestep_ns, physical_scene=physical_scene)


_mujoco = _Mujoco()


def simulation_factory(plugin: Plugin) -> SimulationFactory:
    match plugin.name:
        case "mujoco":
            return _mujoco
        case name:
            return cast(SimulationFactory, _entry_point("simulations", name))
