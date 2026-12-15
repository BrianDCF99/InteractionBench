"""Settings, input identity, supported model layouts, and registration of `assisted-mujoco`."""

import math
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pytest
from assisted_pd_fixtures import (
    CRATE_XML,
    DETACHED_BODY_XML,
    FIXED_BASE_XML,
    NESTED_ROOT_XML,
    TIMESTEP_NS,
    TWO_ROOTS_XML,
    WALKER_XML,
    build,
    pose,
    start,
    still,
    write_model,
    write_reference,
)

from interactionbench.api import InteractionBenchError, Target
from interactionbench.environment import simulation_metadata
from interactionbench.execution import reference_identity
from interactionbench.files import directory_hash, file_hash
from interactionbench.mujoco_simulation import MujocoSimulation
from interactionbench.plugins import _mujoco, plugin_identity, simulation_factory
from interactionbench.reference import read_reference
from interactionbench.scenes import (
    SHAPE_KINDS,
    Material,
    PhysicalScene,
    Shape,
    StaticObject,
    flat_floor,
    require_physical_support,
)
from interactionbench.setup import Actor, Plugin

pytest.importorskip("mujoco")

from interactionbench_assisted_pd import (  # noqa: E402
    DEFAULTS,
    DISPLAY_LABEL,
    AssistedMujoco,
    assisted_mujoco,
    parse_settings,
    reference_path,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_defaults_are_explicit_and_documented() -> None:
    parsed = parse_settings({"reference": "reference.json"})
    assert parsed.document() == {
        "reference": "reference.json",
        "root_translation_kp": 7000.0,
        "root_translation_kd": 1000.0,
        "root_rotation_kp": 2000.0,
        "root_rotation_kd": 80.0,
        "root_force_limit_n": 1500.0,
        "root_torque_limit_nm": 250.0,
        "gravity_compensation_fraction": 0.5,
    }
    assert dict(DEFAULTS) == {k: v for k, v in parsed.document().items() if k != "reference"}
    assert parsed.root_assistance and parsed.gravity_compensation
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for name, value in DEFAULTS.items():
        assert f"`{name}` | {value:g}" in readme, name


def test_explicit_values_are_kept_and_everything_can_be_switched_off() -> None:
    off = parse_settings(
        {
            "reference": "motion/reference.json",
            "root_translation_kp": 0,
            "root_translation_kd": 0,
            "root_rotation_kp": 0,
            "root_rotation_kd": 0,
            "root_force_limit_n": 1,
            "root_torque_limit_nm": 0.5,
            "gravity_compensation_fraction": 0,
        }
    )
    assert not off.root_assistance and not off.gravity_compensation
    assert off.root_force_limit_n == 1.0 and type(off.root_force_limit_n) is float
    full = parse_settings({"reference": "r.json", "gravity_compensation_fraction": 1})
    assert full.gravity_compensation_fraction == 1.0
    assert parse_settings({"reference": "r.json", "root_rotation_kd": 1}).root_assistance


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"kp": 30}, r"unknown \['kp'\]"),
        ({"gravity": 0.5}, r"unknown \['gravity'\]"),
        ({"reference": None}, "reference must be a nonempty relative path"),
        ({"reference": ""}, "reference must be a nonempty relative path"),
        ({"reference": ["reference.json"]}, "reference must be a nonempty relative path"),
        ({"root_translation_kp": True}, "root_translation_kp must be a number, not bool"),
        ({"root_translation_kd": "1000"}, "root_translation_kd must be a number, not str"),
        ({"root_rotation_kp": None}, "root_rotation_kp must be a number, not NoneType"),
        ({"root_rotation_kd": [80]}, "root_rotation_kd must be a number, not list"),
        ({"root_force_limit_n": math.nan}, "root_force_limit_n must be a finite number"),
        ({"root_torque_limit_nm": math.inf}, "root_torque_limit_nm must be a finite number"),
        ({"root_translation_kp": -math.inf}, "root_translation_kp must be a finite number"),
        ({"root_translation_kp": 10**400}, "root_translation_kp must be a finite number"),
        ({"root_translation_kp": -1}, "root_translation_kp must be nonnegative"),
        ({"root_rotation_kd": -0.5}, "root_rotation_kd must be nonnegative"),
        ({"root_force_limit_n": 0}, "root_force_limit_n must be positive"),
        ({"root_torque_limit_nm": -1.0}, "root_torque_limit_nm must be positive"),
        ({"gravity_compensation_fraction": -0.01}, "between 0 and 1"),
        ({"gravity_compensation_fraction": 1.01}, "between 0 and 1"),
        ({"gravity_compensation_fraction": False}, "must be a number, not bool"),
    ],
)
def test_invalid_settings_are_rejected(change: dict[str, Any], match: str) -> None:
    with pytest.raises(InteractionBenchError, match=match):
        parse_settings({"reference": "reference.json", **change})


def test_settings_must_be_an_object_naming_a_reference() -> None:
    with pytest.raises(InteractionBenchError, match=r"missing \['reference'\]"):
        parse_settings({})
    with pytest.raises(InteractionBenchError, match="must be an object"):
        parse_settings(["reference.json"])


def test_reference_must_be_a_json_file_inside_the_setup_folder(tmp_path: Path) -> None:
    root = tmp_path / "setup"
    (root / "nested").mkdir(parents=True)
    for name in ("reference.json", "nested/motion.json"):
        (root / name).write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (root / "linked.json").symlink_to(outside)
    (root / "motion.pkl").write_bytes(b"\x80\x04K\x01.")
    (root / "motion.npz").write_bytes(b"PK")
    (root / "disguised.json").symlink_to(root / "motion.pkl")
    (root / "folder.json").mkdir()

    found = (root / "reference.json").resolve()
    assert reference_path(root, "reference.json") == found
    assert reference_path(root, "nested/../reference.json") == found
    assert reference_path(root, "nested/motion.json") == (root / "nested/motion.json").resolve()
    for value, match in (
        (str(outside), "must be a relative path"),
        ("../outside.json", "must stay within"),
        ("nested/../../outside.json", "must stay within"),
        ("linked.json", "must stay within"),
        ("motion.pkl", "JSON file"),
        ("motion.npz", "JSON file"),
        ("reference.py", "JSON file"),
        ("disguised.json", "not JSON"),
        ("missing.json", "does not exist"),
        ("folder.json", "does not exist"),
    ):
        with pytest.raises(InteractionBenchError, match=match):
            reference_path(root, value)


def test_the_factory_validates_settings_and_the_reference_path(tmp_path: Path) -> None:
    root = tmp_path / "setup"
    walker = write_model(root, "walker", WALKER_XML)
    actors = {"a": Actor(walker, (0.0, 0.0, 0.0))}
    (tmp_path / "elsewhere.json").write_text("{}", encoding="utf-8")
    for settings, match in (
        ({"reference": "../elsewhere.json"}, "must stay within"),
        ({"reference": "reference.json", "integrator": "rk4"}, r"unknown \['integrator'\]"),
        ({"reference": "reference.json"}, "does not exist"),
        ({}, r"missing \['reference'\]"),
    ):
        with pytest.raises(InteractionBenchError, match=match):
            assisted_mujoco(actors, TIMESTEP_NS, 0, settings, root)


# ---------------------------------------------------------------------------
# The reference is bound to the actors, their models, and the trial start
# ---------------------------------------------------------------------------


def _pair(root: Path) -> tuple[dict[str, Actor], Path, Path]:
    walker = write_model(root, "walker", WALKER_XML)
    crate = write_model(root, "crate", CRATE_XML)
    actors = {"a": Actor(walker, (0.0, 0.0, 0.0)), "b": Actor(crate, (2.0, 0.0, 0.0))}
    return actors, walker, crate


def test_reference_identity_is_bound_to_the_models_and_recorded(tmp_path: Path) -> None:
    actors, walker, crate = _pair(tmp_path)
    rows = {"a": [pose((0.0, 0.0, 1.2))], "b": [pose((0.0, 0.0, 1.1))]}
    path = write_reference(
        tmp_path / "reference.json",
        [0],
        {"a": (walker, rows["a"], [still()]), "b": (crate, rows["b"], [still()])},
    )
    simulation = build(tmp_path, actors)
    recorded = simulation.metadata["assistance"]["reference"]
    identity = reference_identity(read_reference(path, simulation.models), simulation.models)
    assert recorded["path"] == "reference.json"
    assert recorded["sha256"] == file_hash(path)
    assert recorded["document_sha256"] == identity["reference_sha256"]
    assert recorded["motion_sha256"] == identity["reference_motion_sha256"]
    assert recorded["model_sha256"] == {"a": directory_hash(walker), "b": directory_hash(crate)}
    assert (recorded["frames"], recorded["duration_ns"]) == (1, 0)

    higher = write_reference(
        tmp_path / "higher.json",
        [0],
        {"a": (walker, [pose((0.0, 0.0, 1.3))], [still()]), "b": (crate, rows["b"], [still()])},
    )
    other = build(tmp_path, actors, reference="higher.json").metadata["assistance"]["reference"]
    assert other["sha256"] == file_hash(higher) != recorded["sha256"]
    assert other["motion_sha256"] != recorded["motion_sha256"]

    swapped = {"a": (crate, rows["a"], [still()]), "b": (walker, rows["b"], [still()])}
    write_reference(tmp_path / "swapped.json", [0], swapped)
    write_reference(tmp_path / "partial.json", [0], {"a": (walker, rows["a"], [still()])})
    bent = {"a": (walker, [pose((0.0, 0.0, 1.2), (1.0, 0.1, 0.0, 0.0))], [still()])}
    write_reference(tmp_path / "bent.json", [0], {**bent, "b": (crate, rows["b"], [still()])})
    (tmp_path / "pickled.json").write_bytes(b"\x80\x04K\x01.")
    for name, match in (
        ("swapped.json", "prepared for a different model"),
        ("partial.json", "exactly the configured actors"),
        ("bent.json", "nonunit quaternion"),
        ("pickled.json", "Cannot read"),
    ):
        with pytest.raises(InteractionBenchError, match=match):
            build(tmp_path, actors, reference=name)


def test_reset_must_start_at_the_assistance_reference(tmp_path: Path) -> None:
    actors, walker, crate = _pair(tmp_path)
    path = write_reference(
        tmp_path / "reference.json",
        [0, 100_000_000],
        {
            "a": (walker, [pose((0.0, 0.0, 1.2)), pose((0.1, 0.0, 1.2))], [still(), still()]),
            "b": (crate, [pose((0.0, 0.0, 1.1))] * 2, [still(), still()]),
        },
    )
    simulation = build(tmp_path, actors)
    targets = start(simulation, path)
    moved = Target((targets["a"].qpos[0] + 1e-6, *targets["a"].qpos[1:]), targets["a"].qvel)
    spun = Target(targets["a"].qpos, (*targets["a"].qvel[:5], 0.1, targets["a"].qvel[6]))
    for candidate, match in (
        ({}, "resets every actor to its assistance reference start"),
        ({"a": targets["a"]}, "resets every actor to its assistance reference start"),
        ({**targets, "a": moved}, "reset qpos of a differs from the assistance reference"),
        ({**targets, "a": spun}, "reset qvel of a differs from the assistance reference"),
    ):
        with pytest.raises(InteractionBenchError, match=match):
            simulation.reset(candidate)
        with pytest.raises(InteractionBenchError, match="Reset the MuJoCo simulation"):
            simulation.get_state()
    assert simulation.reset(targets).tick == 0


# ---------------------------------------------------------------------------
# Supported floating-root layouts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("xml", "qpos", "qvel", "match"),
    [
        (FIXED_BASE_XML, [0.0], [0.0], "needs one floating root"),
        (TWO_ROOTS_XML, [0.0], [0.0], "multiple floating roots"),
        (DETACHED_BODY_XML, pose((0, 0, 1)), still(), r"hang below floating root pelvis.*post"),
        # MuJoCo may refuse a free joint below another body itself; either way it never runs.
        (NESTED_ROOT_XML, pose((0, 0, 1.5)), still(), "direct child of the world|Cannot load"),
    ],
)
def test_unsupported_root_layouts_are_rejected(
    tmp_path: Path, xml: str, qpos: list[float], qvel: list[float], match: str
) -> None:
    model = write_model(tmp_path, "model", xml)
    write_reference(tmp_path / "reference.json", [0], {"a": (model, [qpos], [qvel])})
    with pytest.raises(InteractionBenchError, match=match):
        build(tmp_path, {"a": Actor(model, (0.0, 0.0, 0.0))})


def test_each_actor_root_is_found_by_its_own_free_joint(tmp_path: Path) -> None:
    actors, walker, crate = _pair(tmp_path)
    write_reference(
        tmp_path / "reference.json",
        [0],
        {
            "a": (walker, [pose((0.0, 0.0, 1.2))], [still()]),
            "b": (crate, [pose((0.0, 0.0, 1.1))], [still()]),
        },
    )
    root = build(tmp_path, actors).metadata["assistance"]["root"]
    assert root["actors"] == {
        "a": {"body": "pelvis", "translation": [0.0, 0.0, 0.0]},
        "b": {"body": "hips", "translation": [2.0, 0.0, 0.0]},
    }
    assert root["effect_ids"] == {"a": "a/root_assistance", "b": "b/root_assistance"}


# ---------------------------------------------------------------------------
# Metadata, registration, and scenes
# ---------------------------------------------------------------------------


def test_metadata_declares_assisted_tracking_and_keeps_native_declarations(tmp_path: Path) -> None:
    actors, walker, crate = _pair(tmp_path)
    write_reference(
        tmp_path / "reference.json",
        [0],
        {
            "a": (walker, [pose((0.0, 0.0, 1.2))], [still()]),
            "b": (crate, [pose((0.0, 0.0, 1.1))], [still()]),
        },
    )
    simulation = build(tmp_path, actors, root_force_limit_n=900)
    metadata, native = simulation.metadata, MujocoSimulation(actors, TIMESTEP_NS).metadata
    assert native["capabilities"]["external_effects"] == "none"
    assert metadata["capabilities"] == {**native["capabilities"], "external_effects": "per_tick"}
    assert metadata["capabilities"]["effort_receipts"] == "per_tick"
    assert metadata["capabilities"]["contact_observation"] == "solver_step"
    for key in ("engine", "version", "integrator", "solver", "gravity_m_s2", "floor_friction"):
        assert metadata[key] == native[key], key
    assert metadata["placement"] == native["placement"]
    assert metadata["body_gravity_compensation"] is True

    assistance = metadata["assistance"]
    assert assistance["simulation"] == "assisted-mujoco"
    assert assistance["display_label"] == DISPLAY_LABEL == "Assisted PD"
    assert assistance["autonomous_balance"] is False
    assert assistance["statement"].startswith("Assisted tracking, not autonomous balance.")
    assert assistance["settings"] == {
        "reference": "reference.json",
        **DEFAULTS,
        "root_force_limit_n": 900.0,
    }
    assert assistance["root"]["enabled"] is True
    assert assistance["root"]["gains"] == {
        "root_translation_kp": 7000.0,
        "root_translation_kd": 1000.0,
        "root_rotation_kp": 2000.0,
        "root_rotation_kd": 80.0,
    }
    assert assistance["root"]["limits"] == {"force_norm_n": 900.0, "torque_norm_nm": 250.0}
    gravity = assistance["gravity_compensation"]
    assert gravity["enabled"] is True and gravity["fraction"] == 0.5
    # The massless marker is not listed: there is no weight to offset.
    assert gravity["bodies"] == {"a": ["pelvis", "thigh"], "b": ["hips", "arm"]}
    assert gravity["compensated_mass_kg"] == pytest.approx({"a": 13.0, "b": 7.5})
    # The Environment accepts the declaration.
    assert simulation_metadata(simulation).capabilities["external_effects"] == "per_tick"

    quiet = build(tmp_path, actors, gravity_compensation_fraction=0).metadata
    assert quiet["body_gravity_compensation"] is False
    assert quiet["assistance"]["gravity_compensation"]["enabled"] is False


def test_entry_point_is_registered_and_the_builtin_stays_the_default() -> None:
    (point,) = entry_points(group="interactionbench.simulations", name="assisted-mujoco")
    factory = point.load()
    assert factory is assisted_mujoco and isinstance(factory, AssistedMujoco)
    assert point.dist is not None and point.dist.name == "interactionbench-assisted-pd"
    identity = plugin_identity("simulations", "assisted-mujoco")
    assert identity["builtin"] is False
    assert identity["package"] == "interactionbench_assisted_pd"
    assert simulation_factory(Plugin("assisted-mujoco", {})) is assisted_mujoco
    # Installing the plugin changes nothing about the built-in simulation.
    assert simulation_factory(Plugin("mujoco", {})) is _mujoco
    assert set(factory.physical_scene_shapes) == set(SHAPE_KINDS)
    require_physical_support(factory, "assisted-mujoco", flat_floor({}, Path(".")))


def test_the_physical_scene_reaches_the_shared_static_world(tmp_path: Path) -> None:
    actors, walker, crate = _pair(tmp_path)
    write_reference(
        tmp_path / "reference.json",
        [0],
        {
            "a": (walker, [pose((0.0, 0.0, 1.2))], [still()]),
            "b": (crate, [pose((0.0, 0.0, 1.1))], [still()]),
        },
    )
    wall = StaticObject("wall", Shape("box", half_extents=(0.05, 1.0, 0.5)), "wall", (5, 0, 0.5))
    scene = PhysicalScene({"floor": Material(0.3), "wall": Material(0.5)}, "floor", (wall,))
    require_physical_support(assisted_mujoco, "assisted-mujoco", scene)
    simulation = assisted_mujoco(
        actors, TIMESTEP_NS, 0, {"reference": "reference.json"}, tmp_path, physical_scene=scene
    )
    metadata = simulation.metadata
    assert metadata["static_scene"]["static_bodies"] == ["scene:wall"]
    assert metadata["floor_friction"][0] == pytest.approx(0.3)
    assert "static_scene" not in build(tmp_path, actors).metadata
