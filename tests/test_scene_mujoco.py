"""Physical scenes realized in the built-in MuJoCo simulation, and visual-only swaps."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scene_fixtures import box, glb_bytes, physical_document, room_asset, visual_document

from interactionbench.api import Effort, Target
from interactionbench.execution import execute, prepare, run_attempt
from interactionbench.files import read_json, write_json
from interactionbench.outcomes import OutcomeReader
from interactionbench.scenes import (
    BUNDLE_SCHEMA,
    Material,
    PhysicalScene,
    Shape,
    StaticObject,
    parse_physical_scene,
    resolve_scene,
)
from interactionbench.setup import Actor, Plugin, SceneSelection

mujoco = pytest.importorskip("mujoco")

from interactionbench.mujoco_simulation import MujocoSimulation  # noqa: E402

TIMESTEP_NS = 2_000_000
GRAVITY = 9.81

# A 10 cm box on a free joint with a tiny actuated tab, resting on the floor.
PUCK_XML = """
<mujoco>
  <worldbody>
    <body name="puck" pos="0 0 0.05">
      <freejoint name="root"/>
      <geom name="puck" type="box" size="0.05 0.05 0.05" mass="1"
            friction="{friction} 0.005 0.0001"/>
      <body name="tab" pos="0 0 0.06">
        <joint name="tab" axis="0 0 1"/>
        <geom type="sphere" size="0.01" mass="0.01" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="tab"/></actuator>
</mujoco>
"""

WALL = StaticObject("wall", Shape("box", half_extents=(0.05, 1.0, 0.5)), "wall", (1.0, 0.0, 0.5))


def puck(root: Path, friction: float = 1.0) -> Path:
    path = root / "puck" / "puck.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PUCK_XML.format(friction=friction))
    return path


def room(floor: float, *objects: StaticObject) -> PhysicalScene:
    return PhysicalScene({"floor": Material(floor), "wall": Material(0.5)}, "floor", objects)


def simulate(
    model: Path, physical: PhysicalScene | None, *, speed: float = 2.0, seconds: float = 2.0
) -> tuple[MujocoSimulation, list[Any]]:
    simulation = MujocoSimulation(
        {"puck": Actor(model, (0.0, 0.0, 0.0))}, TIMESTEP_NS, physical_scene=physical
    )
    qpos = (0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0)
    qvel = (speed, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    simulation.reset({"puck": Target(qpos, qvel)})
    command = {"puck": {"tab": Effort(0.0)}}
    steps = [simulation.advance(command) for _ in range(round(seconds * 1e9 / TIMESTEP_NS))]
    return simulation, steps


def x_of(step: Any) -> float:
    return float(step.state.actors["puck"].qpos[0])


def pairs(steps: list[Any]) -> set[frozenset[str]]:
    return {frozenset((c.body_a, c.body_b)) for step in steps for c in step.state.contacts}


def test_a_static_box_stops_a_sliding_body(tmp_path: Path) -> None:
    model = puck(tmp_path)
    _, open_floor = simulate(model, room(0.05))
    assert x_of(open_floor[-1]) > 2.5, "on a slippery floor the puck slides past x = 1 m"
    assert frozenset(("world", "puck/puck")) in pairs(open_floor)

    simulation, walled = simulate(model, room(0.05, WALL))
    stop = max(x_of(step) for step in walled)
    # The wall's near face is at x = 0.95 and the puck's half width is 0.05; soft contact
    # allows about a centimetre of penetration at 2 m/s.
    assert 0.85 < stop < 0.94
    assert frozenset(("scene:wall", "puck/puck")) in pairs(walled)
    hits = [
        contact
        for step in walled
        for contact in step.state.contacts
        if "scene:wall" in (contact.body_a, contact.body_b)
    ]
    assert all(abs(abs(c.normal[0]) - 1.0) < 1e-3 for c in hits), "the wall pushes along x"
    assert simulation.metadata["static_scene"]["static_bodies"] == ["scene:wall"]


def test_a_rotated_obstacle_has_the_requested_pose(tmp_path: Path) -> None:
    half = float(np.sqrt(0.5))
    turned = StaticObject(
        "wall",
        Shape("box", half_extents=(1.0, 0.05, 0.5)),
        "wall",
        position=(1.0, 0.0, 0.5),
        orientation=(half, 0.0, 0.0, half),
    )
    simulation, steps = simulate(puck(tmp_path), room(0.05, turned))
    model, data = simulation._model, simulation._data
    geom = model.geom("scene:wall").id
    rotation = data.geom_xmat[geom].reshape(3, 3)
    extents = np.abs(rotation) @ model.geom_size[geom]
    assert np.allclose(data.geom_xpos[geom], (1.0, 0.0, 0.5))
    assert np.allclose(extents, (0.05, 1.0, 0.5))
    assert 0.85 < max(x_of(step) for step in steps) < 0.94


def test_every_shape_kind_is_realized_at_its_pose(tmp_path: Path) -> None:
    half = float(np.sqrt(0.5))
    capsule = Shape("capsule", radius=0.1, half_length=0.5)
    objects = (
        StaticObject("ball", Shape("sphere", radius=0.2), "wall", (3.0, 0.0, 0.2)),
        StaticObject("beam", capsule, "wall", (0.0, 3.0, 0.1), (half, 0.0, half, 0.0)),
        StaticObject("post", Shape("cylinder", radius=0.15, half_length=1.0), "wall", (-3, 0, 1)),
    )
    simulation = MujocoSimulation(
        {"puck": Actor(puck(tmp_path), (0.0, 0.0, 0.0))},
        TIMESTEP_NS,
        physical_scene=room(1.0, *objects),
    )
    simulation.reset({})
    model, data = simulation._model, simulation._data
    kinds = mujoco.mjtGeom
    expected = {
        "ball": (kinds.mjGEOM_SPHERE, (0.2, 0.0, 0.0), (3.0, 0.0, 0.2)),
        "beam": (kinds.mjGEOM_CAPSULE, (0.1, 0.5, 0.0), (0.0, 3.0, 0.1)),
        "post": (kinds.mjGEOM_CYLINDER, (0.15, 1.0, 0.0), (-3.0, 0.0, 1.0)),
    }
    for name, (kind, size, position) in expected.items():
        geom = model.geom(f"scene:{name}").id
        assert model.geom_type[geom] == kind
        assert np.allclose(model.geom_size[geom], size)
        assert np.allclose(data.geom_xpos[geom], position)
        assert model.body(model.geom_bodyid[geom]).name == f"scene:{name}"
    # The capsule turned 90 degrees about +Y lies along world X.
    beam = model.geom("scene:beam").id
    assert np.allclose(np.abs(data.geom_xmat[beam].reshape(3, 3)[:, 2]), (1.0, 0.0, 0.0))


def test_the_floor_material_decides_sliding_friction(tmp_path: Path) -> None:
    """Scene surfaces outrank actor geoms, so a grippier actor cannot override the floor."""
    model = puck(tmp_path, friction=1.5)
    distances = {}
    for friction in (0.1, 0.4):
        _, steps = simulate(model, room(friction), seconds=2.5)
        distances[friction] = x_of(steps[-1])
        expected = 2.0**2 / (2 * friction * GRAVITY)
        assert distances[friction] == pytest.approx(expected, rel=0.2)
    assert 3.2 < distances[0.1] / distances[0.4] < 4.8


def test_without_a_scene_the_historical_floor_is_unchanged(tmp_path: Path) -> None:
    model = puck(tmp_path)
    plain, plain_steps = simulate(model, None)
    native = plain._model
    floor = native.geom("floor").id
    assert np.allclose(native.geom_friction[floor], (1.0, 0.005, 0.0001))
    assert native.geom_priority[floor] == 0 and native.geom_condim[floor] == 3
    assert native.nbody == 3, "world, puck, and tab only"
    assert "static_scene" not in plain.metadata
    assert plain.metadata["floor_friction"] == pytest.approx((1.0, 0.005, 0.0001))

    # A flat floor with the default sliding coefficient reproduces the default contacts.
    flat, flat_steps = simulate(model, room(1.0))
    assert flat.models == plain.models
    for a, b in zip(plain_steps, flat_steps, strict=True):
        assert np.allclose(a.state.actors["puck"].qpos, b.state.actors["puck"].qpos, atol=1e-9)


def test_a_scene_never_changes_the_actor_models(tmp_path: Path) -> None:
    model = puck(tmp_path)
    with_room, _ = simulate(model, room(0.3, WALL), seconds=0.01)
    plain, _ = simulate(model, None, seconds=0.01)
    assert with_room.models == plain.models
    assert with_room.models["puck"].fingerprint == plain.models["puck"].fingerprint


# ---------------------------------------------------------------------------
# Whole trials through prepare() and execute()
# ---------------------------------------------------------------------------


def _variant(setup_file: Path, name: str, visual: dict[str, Any], glb: bytes | None) -> Path:
    root = setup_file.parent
    physical = root / "physical.json"
    if not physical.exists():
        objects = [box("wall", [0.0, 2.0, 0.5], [2.0, 0.05, 0.5])]
        write_json(physical, physical_document(floor_friction=0.8, objects=objects))
    folder = root / name
    for asset in visual["assets"]:
        (folder / asset["file"]).parent.mkdir(parents=True, exist_ok=True)
        (folder / asset["file"]).write_bytes(glb or b"")
    write_json(folder / "visual.json", visual)
    document = read_json(setup_file)
    document["scene"] = {
        "physical": {"name": "file", "settings": {"file": "physical.json"}},
        "visual": {"name": "file", "settings": {"file": f"{name}/visual.json"}},
    }
    path = root / f"setup-{name}.json"
    write_json(path, document)
    return path


def test_a_visual_only_swap_leaves_every_interval_identical(setup_file: Path) -> None:
    room_a = _variant(setup_file, "ballroom", visual_document(assets=[room_asset()]), glb_bytes())
    room_b = _variant(setup_file, "studio", visual_document(color="#ffffff"), None)
    outcomes = []
    for path in (room_a, room_b):
        with prepare(path) as prepared:
            outcome, result = execute(prepared, path.stem)
        assert result["status"] == "completed"
        outcomes.append(outcome)
    (manifest_a, _), (manifest_b, _) = (OutcomeReader(o).metadata() for o in outcomes)
    assert manifest_a["scene"]["physical_sha256"] == manifest_b["scene"]["physical_sha256"]
    assert manifest_a["scene"]["visual_sha256"] != manifest_b["scene"]["visual_sha256"]
    for key in ("simulation", "models", "reference_sha256", "controllers", "source_sha256"):
        assert manifest_a[key] == manifest_b[key], key
    rows_a, rows_b = (list(OutcomeReader(o).intervals()) for o in outcomes)
    assert len(rows_a) == 1001
    assert rows_a == rows_b, "states, contacts, effects, commands, and efforts must match"


def _bundle(root: Path, name: str, visual: dict[str, Any], glb: bytes | None) -> Path:
    """A bundle outside the setup's folder with the physical data `_variant` uses."""
    folder = root / name
    objects = [box("wall", [0.0, 2.0, 0.5], [2.0, 0.05, 0.5])]
    write_json(folder / "physical.json", physical_document(floor_friction=0.8, objects=objects))
    for asset in visual["assets"]:
        (folder / asset["file"]).parent.mkdir(parents=True, exist_ok=True)
        (folder / asset["file"]).write_bytes(glb or b"")
    write_json(folder / "visual.json", visual)
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "name": name,
        "physical": {"name": "file", "settings": {"file": "physical.json"}},
        "visual": {"name": "file", "settings": {"file": "visual.json"}},
    }
    write_json(folder / "bundle.json", manifest)
    return folder


def test_mujoco_bundles_differing_only_visually_give_identical_intervals(
    setup_file: Path, tmp_path: Path
) -> None:
    """Run-time bundles reproduce the setup-selected scene's physics exactly."""
    original = setup_file.read_bytes()
    bundles = tmp_path / "bundles"
    ballroom = _bundle(bundles, "ballroom", visual_document(assets=[room_asset()]), glb_bytes())
    studio = _bundle(bundles, "studio", visual_document(color="#ffffff"), None)
    outcomes = [run_attempt(setup_file, path.name, scene=path)[0] for path in (ballroom, studio)]
    assert setup_file.read_bytes() == original
    embedded = _variant(setup_file, "embedded", visual_document(color="#ffffff"), None)
    with prepare(embedded) as prepared:
        outcomes.append(execute(prepared, "embedded")[0])
    manifests = [OutcomeReader(outcome).metadata()[0] for outcome in outcomes]
    assert len({m["scene"]["physical_sha256"] for m in manifests}) == 1
    assert manifests[0]["scene"]["visual_sha256"] != manifests[1]["scene"]["visual_sha256"]
    assert manifests[1]["scene"]["visual_sha256"] == manifests[2]["scene"]["visual_sha256"]
    for key in ("simulation", "models", "reference_sha256", "controllers"):
        assert manifests[0][key] == manifests[1][key] == manifests[2][key], key
    assert [m.get("scene_selection", {}).get("origin") for m in manifests] == [
        "bundle",
        "bundle",
        None,
    ]
    rows = [list(OutcomeReader(outcome).intervals()) for outcome in outcomes]
    assert len(rows[0]) == 1001
    assert rows[0] == rows[1] == rows[2], "visual choices and their origin never change physics"


def test_mujoco_scene_none_matches_a_setup_without_a_scene(setup_file: Path) -> None:
    path = _variant(setup_file, "studio", visual_document(), None)
    outcomes = [run_attempt(setup_file, "plain")[0], run_attempt(path, "none", scene="none")[0]]
    manifests = [OutcomeReader(outcome).metadata()[0] for outcome in outcomes]
    assert "scene" not in manifests[0] and "scene" not in manifests[1]
    assert manifests[1]["scene_selection"]["origin"] == "none"
    assert manifests[0]["simulation"] == manifests[1]["simulation"]
    rows = [list(OutcomeReader(outcome).intervals()) for outcome in outcomes]
    assert rows[0] == rows[1], "--scene none restores the simulation's own floor"


def test_the_same_physical_scene_serves_two_controllers(
    setup_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import interactionbench.environment as environment
    import interactionbench.execution as execution

    original_factory = environment.controller_factory
    original_identity = execution.plugin_identity

    def scripted(context, settings):
        return SimpleNamespace(
            period_ticks=1,
            reset=lambda state: None,
            step=lambda observation: {
                actor: {joint.name: Effort(0.5) for joint in context.models[actor].joints}
                for actor in context.actor_ids
            },
        )

    monkeypatch.setattr(
        environment,
        "controller_factory",
        lambda plugin: scripted if plugin.name == "test-effort" else original_factory(plugin),
    )
    monkeypatch.setattr(
        execution,
        "plugin_identity",
        lambda group, name: (
            {"name": name, "builtin": False, "test": True}
            if group == "controllers" and name == "test-effort"
            else original_identity(group, name)
        ),
    )
    path = _variant(setup_file, "studio", visual_document(), None)
    document = read_json(path)
    document["controller"] = {"name": "test-effort", "settings": {}}
    document.pop("reference")
    held_setup = setup_file.with_name("setup-effort.json")
    write_json(held_setup, document)
    manifests = []
    for candidate in (path, held_setup):
        with prepare(candidate) as prepared:
            outcome, result = execute(prepared, candidate.stem)
        assert result["status"] == "completed"
        manifests.append(OutcomeReader(outcome).metadata()[0])
    pd, held = manifests
    assert pd["plugins"]["controller"]["name"] == "pd"
    assert held["plugins"]["controller"]["name"] == "test-effort"
    assert pd["scene"]["physical_sha256"] == held["scene"]["physical_sha256"]
    assert pd["simulation"]["static_scene"] == held["simulation"]["static_scene"]
    assert pd["simulation"]["floor_friction"] == [0.8, 0.0, 0.0]


def test_example_plugins_are_discovered_and_realized(tmp_path: Path) -> None:
    pytest.importorskip("interactionbench_example_scenes")
    settings = {"width_m": 2.0, "depth_m": 2.0, "floor_friction": 0.05}
    selection = SceneSelection(Plugin("walled-room", settings), Plugin("dance-studio", {}))
    resolved = resolve_scene(selection, tmp_path)
    assert resolved is not None and resolved.physical is not None
    record = resolved.document()
    assert record["physical"]["provider"]["distribution"]["name"] == (
        "interactionbench-example-scenes"
    )
    assert record["visual"]["scene"]["physical_proxies"] == "hidden"
    # The provider's data round-trips through the public contract unchanged.
    assert parse_physical_scene(record["physical"]["scene"]) == resolved.physical
    _, steps = simulate(puck(tmp_path), resolved.physical)
    assert frozenset(("scene:wall_east", "puck/puck")) in pairs(steps)
    assert max(x_of(step) for step in steps) < 0.99
