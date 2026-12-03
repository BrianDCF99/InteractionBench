"""Installed distributions expose their entry points and bundled worker scripts."""

from importlib.metadata import entry_points
from importlib.resources import files

import pytest

PLUGINS = {
    "interactionbench_codance": {
        "controllers": ("codance",),
        "simulations": ("codance-mujoco",),
        "files": (),
    },
    "interactionbench_yahmp": {"controllers": ("yahmp",), "files": ()},
    "interactionbench_omni": {
        "retargeters": ("omni",),
        "files": ("worker.py", "holosoma-joint-type-compat.patch"),
    },
    "interactionbench_gmr": {"retargeters": ("gmr",), "files": ()},
    "interactionbench_salsa": {
        "controllers": ("interaction-graph-salsa",),
        "simulations": ("interaction-graph-salsa",),
        "files": ("bullet_scene.py",),
    },
    "interactionbench_example_scenes": {
        "physical_scenes": ("walled-room",),
        "visual_scenes": ("dance-studio",),
        "files": (),
    },
}


@pytest.mark.parametrize("package", sorted(PLUGINS))
def test_plugin_entry_points_and_bundled_files(package: str) -> None:
    pytest.importorskip(package)
    expected = PLUGINS[package]
    for group, names in expected.items():
        if group == "files":
            continue
        registered = {point.name for point in entry_points(group=f"interactionbench.{group}")}
        for name in names:
            assert name in registered, f"{package} must register {group} entry point {name}"
            matches = tuple(entry_points(group=f"interactionbench.{group}", name=name))
            assert len(matches) == 1
            assert callable(matches[0].load())
    for name in expected["files"]:
        assert (files(package) / name).is_file(), f"{package} must ship {name}"


def test_core_entry_point() -> None:
    (point,) = entry_points(group="console_scripts", name="interactionbench")
    assert point.value == "interactionbench.cli:main"
    # The core distribution registers its scene providers like any other plugin.
    for group, name in (("physical_scenes", "flat-floor"), ("visual_scenes", "file")):
        (provider,) = entry_points(group=f"interactionbench.{group}", name=name)
        assert provider.dist is not None and provider.dist.name == "interactionbench"


def test_installed_simulations_declare_valid_scene_support() -> None:
    """A declared `physical_scene_shapes` names only contract shapes.

    The built-in MuJoCo, CoDance MuJoCo, and Salsa PyBullet simulations realize all four.
    """
    from pathlib import Path

    from interactionbench.scenes import SHAPE_KINDS, flat_floor, require_physical_support

    for point in entry_points(group="interactionbench.simulations"):
        declared = getattr(point.load(), "physical_scene_shapes", None)
        if declared is not None:
            require_physical_support(point.load(), point.name, flat_floor({}, Path(".")))
        if point.name in ("mujoco", "codance-mujoco", "interaction-graph-salsa"):
            assert declared is not None, f"{point.name} lacks physical_scene_shapes"
            assert set(declared) == set(SHAPE_KINDS), point.name


def test_installed_simulation_entry_points_are_callable() -> None:
    """Every installed simulation entry point resolves to a callable factory."""
    points = entry_points(group="interactionbench.simulations")
    for point in points:
        factory = point.load()
        assert callable(factory), point.name
        # Entry points may be classes or functions. The returned Simulation is checked
        # by preparation; a callable factory itself need not expose instance methods.


def test_missing_simulation_extra_has_an_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from interactionbench.api import InteractionBenchError
    from interactionbench.mujoco_simulation import _engine

    real_import = builtins.__import__

    def without_mujoco(name, *args, **kwargs):
        if name == "mujoco":
            raise ImportError("No module named 'mujoco'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_mujoco)
    with pytest.raises(InteractionBenchError, match=r"interactionbench\[simulation\]"):
        _engine()


def test_missing_and_duplicate_entry_points_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.metadata import EntryPoint

    from interactionbench import plugins
    from interactionbench.api import InteractionBenchError
    from interactionbench.setup import Plugin

    point = EntryPoint("twin", "json:dumps", "interactionbench.controllers")
    monkeypatch.setattr(plugins, "entry_points", lambda group, name: (point, point))
    with pytest.raises(InteractionBenchError, match="registered more than once"):
        plugins.controller_factory(Plugin("twin", {}))
    with pytest.raises(InteractionBenchError, match="registered more than once"):
        plugins.plugin_identity("controllers", "twin")
    monkeypatch.setattr(plugins, "entry_points", lambda group, name: ())
    with pytest.raises(InteractionBenchError, match="not installed"):
        plugins.retargeter(Plugin("absent", {}))
    broken = EntryPoint("broken", "interactionbench_no_such_module:create", "x")
    monkeypatch.setattr(plugins, "entry_points", lambda group, name: (broken,))
    with pytest.raises(InteractionBenchError, match="Cannot load controllers plugin broken"):
        plugins.controller_factory(Plugin("broken", {}))
