"""Salsa contract tests. Docker-backed checks run only when an upstream checkout is given."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import os
import shutil
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import numpy as np
import pytest
from interactionbench_salsa import contract, controller, simulation

from interactionbench.api import InteractionBenchError, Joint, JointOrientation, Model
from interactionbench.scenes import (
    COORDINATES,
    PHYSICAL_SCENE_SCHEMA,
    SHAPE_KINDS,
    Material,
    PhysicalScene,
    Shape,
    StaticObject,
)

PACKAGE = Path(simulation.__file__).parent


def _model(actor: str) -> Model:
    names = tuple(f"joint{i}" for i in range(contract.JOINTS))
    return Model(
        path=Path(f"{actor}.urdf"),
        fingerprint=actor,
        nq=7 + 4 * contract.JOINTS,
        nv=6 + 3 * contract.JOINTS,
        joints=tuple(Joint(n, 7 + 4 * i, 6 + 3 * i, None) for i, n in enumerate(names)),
        bodies=("root", *(f"link{i}" for i in range(contract.JOINTS))),
        default_configuration=(0.0,) * (7 + 4 * contract.JOINTS),
        quaternion_indices=(3, *(7 + 4 * i for i in range(contract.JOINTS))),
    )


def test_controller_and_simulation_share_one_actor_contract() -> None:
    assert (
        controller.check_actor_model is simulation.check_actor_model is contract.check_actor_model
    )
    assert controller.ACTORS == simulation.ACTORS == contract.ACTORS
    assert controller.TIMESTEP_NS == simulation.TIMESTEP_NS == contract.TIMESTEP_NS
    assert contract.check_actor_model("player1", _model("player1")) == contract.JOINTS
    bad = Model(Path("x"), "x", 10, 9, (), (), (0.0,) * 10)
    with pytest.raises(InteractionBenchError, match="20 spherical joints"):
        contract.check_actor_model("player1", bad)


# Scripts that run inside the Python 3.7 containers (the PyBullet worker and the ONNX
# exporter). They are shipped in the package but must parse as Python 3.7 and must not
# import the modern core or this plugin, which those containers cannot install.
PYTHON37_SCRIPTS = ("bullet_scene.py", "export_policies.py")


def _python37_tree(script: str) -> tuple[str, ast.Module]:
    source = (PACKAGE / script).read_text()
    return source, ast.parse(source, filename=script, feature_version=(3, 7))


@pytest.mark.parametrize("script", PYTHON37_SCRIPTS)
def test_container_scripts_stay_python37_and_independent(script: str) -> None:
    source, tree = _python37_tree(script)
    imports = {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "interactionbench" not in imports and "interactionbench_salsa" not in imports
    # Relative imports would also reach into the package from inside the container.
    relative = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level]
    assert not relative, script
    if script == "bullet_scene.py":
        assert "legacy" not in source.lower()


def test_python37_syntax_check_rejects_newer_syntax() -> None:
    """Guards the guard: the 3.7 parse really refuses syntax added after 3.7."""
    for newer in ("if (x := 1):\n    pass\n", "def f(a, /):\n    pass\n"):
        with pytest.raises(SyntaxError):
            ast.parse(newer, feature_version=(3, 7))


def test_exporter_writes_the_schema_the_controller_reads() -> None:
    """The exporter cannot import the controller, so the shared constant is compared here."""
    _, tree = _python37_tree("export_policies.py")
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "EXPORT_SCHEMA" for t in node.targets)
        and isinstance(node.value, ast.Constant)
    ]
    assert values == [controller.EXPORT_SCHEMA]


def test_residual_orientations_apply_axis_angle_on_the_reference() -> None:
    reference = np.array([[1.0, 0.0, 0.0, 0.0], [math.cos(0.25), 0.0, 0.0, math.sin(0.25)]])
    action = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    result = controller.residual_orientations(reference, action)
    assert result[0] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert result[1] == pytest.approx([math.cos(0.5), 0.0, 0.0, math.sin(0.5)])
    with pytest.raises(InteractionBenchError, match="unit quaternions"):
        controller.residual_orientations(np.array([[2.0, 0.0, 0.0, 0.0]]), np.zeros((1, 3)))


def _simulation_shell() -> simulation.NativeSalsaSimulation:
    """A simulation object without a Docker worker; any worker request would fail."""
    shell = simulation.NativeSalsaSimulation.__new__(simulation.NativeSalsaSimulation)
    shell.timestep_ns = contract.TIMESTEP_NS
    shell.models = MappingProxyType({actor: _model(actor) for actor in contract.ACTORS})
    shell._last_effects = ()
    shell._finalizer = None
    shell._closed = False
    shell._reset_done = False
    shell._state = None
    shell._tick = 0
    shell._static_scene = None
    shell._static_names = frozenset()
    return shell


def _state_document(tick: int, effects: list | None = None) -> dict:
    actors = {}
    for actor in contract.ACTORS:
        model = _model(actor)
        qpos = [0.0] * model.nq
        for index in model.quaternion_indices:
            qpos[index] = 1.0
        actors[actor] = {
            "qpos": qpos,
            "qvel": [0.0] * model.nv,
            "poses": {body: [0, 0, 0, 1, 0, 0, 0] for body in model.bodies},
            "sensors": {
                "policy_observation": [0.0] * contract.OBSERVATION_SIZE,
                "reference_orientation": [1.0, 0.0, 0.0, 0.0] * contract.JOINTS,
            },
        }
    document = {"tick": tick, "actors": actors, "contacts": []}
    if effects is not None:
        document["effects"] = effects
    return document


def test_state_parser_accepts_grasp_effects_and_rejects_malformed_ones() -> None:
    shell = _simulation_shell()
    effect = {
        "effect_id": "grasp-0",
        "kind": "fixed_constraint",
        "actor": "player1",
        "body": "link3",
        "active": True,
        "detail": {"child_actor": "player2", "child_body": "link5", "bullet_constraint_id": 4},
    }
    state, termination = shell._parse_state(_state_document(1, [effect]), 1)
    assert termination is None
    assert state.tick == 1
    (parsed,) = shell._last_effects
    assert parsed.effect_id == "grasp-0" and parsed.active is True
    assert parsed.actor == "player1" and parsed.body == "link3"
    assert parsed.force is None and dict(parsed.detail)["child_body"] == "link5"
    for broken, match in (
        ({**effect, "kind": "magic"}, "supported kind"),
        ({**effect, "actor": "ghost"}, "unknown actor"),
        ({**effect, "body": "nowhere"}, "unknown body"),
        ({**effect, "active": 1}, "boolean"),
        ({**effect, "force": [1, 2]}, "3 finite numbers"),
    ):
        with pytest.raises(InteractionBenchError, match=match):
            shell._parse_state(_state_document(1, [broken]), 1)
    state, _ = shell._parse_state(_state_document(2), 2)
    assert shell._last_effects == ()


def test_get_state_reads_memory_only_and_keeps_effect_evidence() -> None:
    shell = _simulation_shell()
    effect = {
        "effect_id": "grasp-0",
        "kind": "fixed_constraint",
        "actor": "player1",
        "body": "link3",
        "active": False,
    }
    shell._initial, _ = shell._parse_state(_state_document(0, [effect]), 0)
    evidence = shell._last_effects
    with pytest.raises(InteractionBenchError, match="Reset the native salsa simulation"):
        shell.get_state()
    state = shell.reset({})
    # The shell has no worker process: a request to the scene would raise AttributeError.
    for _ in range(3):
        assert shell.get_state() is state
    assert shell._tick == 0 and shell._last_effects is evidence
    with pytest.raises(InteractionBenchError, match="exactly one trial"):
        shell.reset({})
    shell.close()
    shell.close()
    with pytest.raises(InteractionBenchError, match="closed"):
        shell.get_state()
    with pytest.raises(InteractionBenchError, match="open simulation after reset"):
        shell.advance({})


def test_metadata_declares_capabilities() -> None:
    assert simulation.CAPABILITIES == {
        "effort_receipts": "none",
        "contact_observation": "interval_endpoint",
        "external_effects": "per_tick",
    }


def test_policy_export_lineage_is_bound_to_the_loaded_policy(tmp_path: Path) -> None:
    from interactionbench_salsa.controller import EXPORT_SCHEMA, export_lineage

    from interactionbench.files import file_hash, write_json

    path = tmp_path / "policy_1.onnx"
    path.write_bytes(b"policy identity fixture; this test does not execute ONNX")
    digest = file_hash(path)
    assert export_lineage(path, digest) is None
    record = {
        "schema": EXPORT_SCHEMA,
        "exporter": {"sha256": "a" * 64},
        "upstream": {"checkpoint": {"files": {"checkpoint": "b" * 64}}},
        "environment": {},
        "opset": 13,
        "policy_mapping": {"player1": "policy_1"},
        "policies": {"policy_1": {"file": path.name, "sha256": digest}},
        "verification": {"trace_sha256": None},
    }
    write_json(tmp_path / "export.json", record)
    lineage = export_lineage(path, digest)
    assert lineage["upstream"] == record["upstream"]
    assert lineage["manifest_sha256"] == file_hash(tmp_path / "export.json")
    path.write_bytes(b"changed policy")
    with pytest.raises(InteractionBenchError, match="differs from the file recorded"):
        export_lineage(path, file_hash(path))


def _worker() -> ModuleType:
    """Import the Python 3.7 worker script as a module; it needs only the standard library."""
    spec = importlib.util.spec_from_file_location("salsa_worker", PACKAGE / "bullet_scene.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _all_shapes(position: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> PhysicalScene:
    """One object of every contract shape around `position`, plus a rotated box."""
    x, y, _ = position
    quarter_turn_z = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    shapes = {
        "step": (Shape("box", half_extents=(0.5, 0.5, 0.015)), (x, y, 0.015)),
        "post": (Shape("box", half_extents=(0.1, 0.4, 0.5)), (x + 5.0, y, 0.5)),
        "ball": (Shape("sphere", radius=0.2), (x - 5.0, y, 1.0)),
        "pillar": (Shape("capsule", radius=0.1, half_length=0.5), (x, y + 5.0, 0.6)),
        "drum": (Shape("cylinder", radius=0.3, half_length=0.2), (x, y - 5.0, 0.2)),
    }
    objects = tuple(
        StaticObject(
            name,
            shape,
            "plaster",
            place,
            quarter_turn_z if name == "post" else (1.0, 0.0, 0.0, 0.0),
        )
        for name, (shape, place) in shapes.items()
    )
    return PhysicalScene(
        {"parquet": Material(1.0), "plaster": Material(0.5, 0.01, 0.002)}, "parquet", objects
    )


def test_host_and_worker_share_the_physical_scene_wire_contract() -> None:
    worker = _worker()
    assert worker.SCENE_FLAG == simulation.SCENE_FLAG
    assert worker.STATIC_PREFIX == simulation.STATIC_PREFIX
    assert worker.FLOOR == simulation.FLOOR
    assert worker.PHYSICAL_SCENE_SCHEMA == PHYSICAL_SCENE_SCHEMA
    assert worker.COORDINATES == COORDINATES
    assert set(worker.SHAPE_SIZES) == set(SHAPE_KINDS) == set(simulation.SHAPE_KINDS)
    assert simulation.NativeSalsaSimulation.physical_scene_shapes == SHAPE_KINDS

    scene = _all_shapes()
    line = json.dumps({"physical_scene": scene.document()})
    parsed = worker.parse_physical_scene(line)
    assert parsed["floor_material"] == "parquet"
    assert parsed["materials"]["plaster"] == {
        "sliding_friction": 0.5,
        "torsional_friction": 0.01,
        "rolling_friction": 0.002,
    }
    names = [item["name"] for item in parsed["objects"]]
    assert names == ["scene:step", "scene:post", "scene:ball", "scene:pillar", "scene:drum"]
    post = parsed["objects"][1]
    # WXYZ on the wire becomes Bullet's XYZW.
    eighth = math.pi / 4
    assert post["orientation_xyzw"] == pytest.approx([0, 0, math.sin(eighth), math.cos(eighth)])
    assert parsed["objects"][3]["size"] == {"radius": 0.1, "half_length": 0.5}
    assert parsed["objects"][0]["size"] == {"half_extents": [0.5, 0.5, 0.015]}

    document = scene.document()
    for mutate, message in (
        (lambda d: d.update(schema="other"), "schema"),
        (lambda d: d.update(coordinates="y_up"), "coordinates"),
        (lambda d: d["objects"][0].update(collision=False), "collision proxy"),
        (lambda d: d["objects"][0]["shape"].update(kind="mesh"), "shape kind"),
        (lambda d: d["objects"][2]["shape"].update(radius=0), "positive"),
        (lambda d: d["objects"][1].update(orientation=[1, 1, 0, 0]), "unit WXYZ"),
        (lambda d: d["objects"][1].update(id="step"), "unique"),
        (lambda d: d["objects"][1].update(material="ice"), "unknown material"),
        (lambda d: d["materials"]["plaster"].update(sliding_friction=-1), "at least"),
        (lambda d: d["objects"][0].update(position=[0, 0, True]), "finite"),
        (lambda d: d["objects"][0].update(mass=1), "unknown"),
    ):
        broken = json.loads(json.dumps(document))
        mutate(broken)
        with pytest.raises(worker.RequestError, match=message):
            worker.parse_physical_scene(json.dumps({"physical_scene": broken}))
    with pytest.raises(worker.RequestError, match="non-finite"):
        worker.parse_physical_scene('{"physical_scene": NaN}')


class _Stdin(io.BytesIO):
    """A worker stdin that keeps what was written after the simulation closes it."""

    def close(self) -> None:
        self.was_closed = True


class _FakeWorker:
    """Stands in for `docker run`: records the command and stdin, replies with `ready`."""

    def __init__(self, ready: dict[str, Any]) -> None:
        self.ready = ready
        self.command: list[str] = []
        self.stdin = _Stdin()
        self.returncode = 0

    def __call__(self, command: list[str], **kwargs: Any) -> _FakeWorker:
        self.command = list(command)
        self.stdout = iter([b"IB " + json.dumps(self.ready).encode() + b"\n"])
        return self

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


def _upstream_tree(root: Path) -> dict[str, Any]:
    from interactionbench.setup import Actor

    for name in (*simulation.URDFS.values(), *simulation.UPSTREAM_FILES):
        (root / "upstream" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "upstream" / name).write_text(name)
    return {
        actor: Actor(root / "upstream" / simulation.URDFS[actor], (0.0, 0.0, 0.0))
        for actor in contract.ACTORS
    }


def _ready(report: dict[str, Any] | None = None) -> dict[str, Any]:
    models = {}
    for actor in contract.ACTORS:
        model = _model(actor)
        qpos = [0.0] * model.nq
        for index in model.quaternion_indices:
            qpos[index] = 1.0
        models[actor] = {
            "joints": [joint.name for joint in model.joints],
            "bodies": list(model.bodies),
            "qpos": qpos,
        }
    state = _state_document(0)
    state["contacts"] = [
        {
            "body_a": "scene:step",
            "body_b": "player1/link0",
            "point": [0, 0, 0.03],
            "normal": [0, 0, 1],
            "force_on_b": [0, 0, 5],
        }
    ]
    ready: dict[str, Any] = {
        "type": "ready",
        "engine_version": simulation.PYBULLET_VERSION,
        "models": models,
        "state": state,
    }
    if report is not None:
        ready["physical_scene"] = report
    return ready


def _report(scene: PhysicalScene) -> dict[str, Any]:
    """What the worker reports after realizing `scene` faithfully."""
    bodies = []
    for index, item in enumerate(scene.objects):
        reach = 1.0
        bodies.append(
            {
                "name": f"scene:{item.id}",
                "bullet_body": 10 + index,
                "kind": item.shape.kind,
                "material": scene.materials[item.material].document(),
                "aabb": [[p - reach for p in item.position], [p + reach for p in item.position]],
            }
        )
    return {
        "floor_contact_body": "floor",
        "ground": {
            "plane_probes": [[6, 6], [-6, 6], [6, -6], [-6, -6]],
            "gravity": [0.0, 0.0, -9.8],
            "bullet_body": 0,
            "upstream_material": {
                "sliding_friction": 0.9,
                "torsional_friction": 0.0,
                "rolling_friction": 0.0,
            },
            "material": scene.materials[scene.floor_material].document(),
        },
        "static_bodies": bodies,
        "actor_link_sliding_friction": {
            actor: {"min": 0.8, "max": 0.8} for actor in contract.ACTORS
        },
    }


def _launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ready: dict[str, Any], **scene: Any
) -> tuple[_FakeWorker, simulation.NativeSalsaSimulation]:
    actors = _upstream_tree(tmp_path)
    worker = _FakeWorker(ready)
    monkeypatch.setattr(simulation.subprocess, "Popen", worker)
    monkeypatch.setattr(simulation.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(simulation, "_git_revision", lambda root: None)
    monkeypatch.setattr(
        simulation, "_image_identity", lambda docker, image: {"image_id": "sha256:fake"}
    )
    built = simulation.NativeSalsaSimulation(
        actors, contract.TIMESTEP_NS, 0, {"upstream": "upstream"}, tmp_path, **scene
    )
    return worker, built


def test_a_physical_scene_is_the_workers_first_input_and_its_report_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = _all_shapes()
    worker, built = _launch(tmp_path, monkeypatch, _ready(_report(scene)), physical_scene=scene)
    try:
        assert worker.command[-2:] == [simulation.CONTAINER_SCENE, simulation.SCENE_FLAG]
        first = worker.stdin.getvalue().decode().splitlines()[0]
        assert json.loads(first) == {"physical_scene": json.loads(json.dumps(scene.document()))}
        # The line the host wrote is exactly what the worker parses.
        parsed = _worker().parse_physical_scene(first)
        assert [item["name"] for item in parsed["objects"]] == [
            f"scene:{item.id}" for item in scene.objects
        ]
        static = built.metadata["static_scene"]
        names = [body["name"] for body in static["static_bodies"]]
        assert names == [f"scene:{item.id}" for item in scene.objects]
        assert static["ground"]["upstream_material"]["sliding_friction"] == 0.9
        assert "product" in static["material_rule"]
        state = built.reset({})
        assert state.contacts[0].body_a == "scene:step"
    finally:
        built.close()

    # The worker's report must match the request exactly.
    for mutate, message in (
        (lambda r: r.pop("static_bodies"), "missing"),
        (lambda r: r["static_bodies"].pop(), "did not realize exactly"),
        (lambda r: r["static_bodies"][0].update(kind="sphere"), "realized as"),
        (lambda r: r["ground"]["material"].update(sliding_friction=0.2), "floor material"),
        (lambda r: r["static_bodies"][1]["material"].update(rolling_friction=1), "material"),
        (lambda r: r["static_bodies"][2].update(aabb=[[9, 9, 9], [10, 10, 10]]), "bounding box"),
        (lambda r: r.update(floor_contact_body="ground"), "floor contacts"),
    ):
        report = _report(scene)
        mutate(report)
        folder = tmp_path / message.replace(" ", "-")
        with pytest.raises(InteractionBenchError, match=message):
            _launch(folder, monkeypatch, _ready(report), physical_scene=scene)
    # A worker without scene support (no report) is refused with a remedy.
    with pytest.raises(InteractionBenchError, match="did not report the physical scene"):
        _launch(tmp_path / "old", monkeypatch, _ready(), physical_scene=scene)


def test_without_a_scene_the_worker_command_and_input_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready = _ready()
    ready["state"]["contacts"][0]["body_a"] = "floor"
    worker, built = _launch(tmp_path, monkeypatch, ready)
    try:
        image = simulation.DEFAULT_IMAGE
        assert worker.command[-3:] == [image, "python", simulation.CONTAINER_SCENE]
        assert simulation.SCENE_FLAG not in worker.command
        assert worker.stdin.getvalue() == b"", "nothing is sent before the first step"
        assert "static_scene" not in built.metadata
    finally:
        built.close()
    # Without a requested scene, scene bodies and scene reports are protocol errors.
    with pytest.raises(InteractionBenchError, match="unknown static body 'scene:step'"):
        _launch(tmp_path / "a", monkeypatch, _ready())
    with pytest.raises(InteractionBenchError, match=r"unknown \['physical_scene'\]"):
        _launch(tmp_path / "b", monkeypatch, {**ready, "physical_scene": {}})


def test_scene_selection_reaches_the_salsa_factory_through_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A physical part is passed as the neutral PhysicalScene; a visual part never is."""
    from interactionbench.execution import prepare
    from interactionbench.files import write_json

    for urdf in simulation.URDFS.values():
        (tmp_path / "upstream" / urdf).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "upstream" / urdf).write_text("<robot/>")
    write_json(tmp_path / "visual.json", {"schema": "interactionbench.visual_scene.v1"})
    document = json.loads((Path(__file__).resolve().parents[1] / "salsa.json").read_text())
    visual = {"name": "file", "settings": {"file": "visual.json"}}
    started: list[dict[str, object]] = []

    def record(self: object, *args: object, **kwargs: object) -> None:
        started.append(kwargs)

    monkeypatch.setattr(simulation.NativeSalsaSimulation, "__init__", record)
    floor = {"name": "flat-floor", "settings": {"sliding_friction": 0.6}}
    both = {"physical": floor, "visual": visual}
    write_json(tmp_path / "physical.json", {**document, "scene": both})
    with pytest.raises(InteractionBenchError, match="exactly the configured actors"):
        prepare(tmp_path / "physical.json")
    (kwargs,) = started
    physical = kwargs["physical_scene"]
    assert isinstance(physical, PhysicalScene)
    assert physical.materials[physical.floor_material] == Material(0.6)

    started.clear()
    write_json(tmp_path / "visual-only.json", {**document, "scene": {"visual": visual}})
    with pytest.raises(InteractionBenchError, match="exactly the configured actors"):
        prepare(tmp_path / "visual-only.json")
    assert len(started) == 1 and set(started[0]) == {"simulation_output"}
    output = started[0]["simulation_output"]
    assert output.root == tmp_path
    assert output.runs == tmp_path / "runs"


@pytest.mark.parametrize("runs", ["runs", "artifacts/custom"])
@pytest.mark.parametrize("broken_start", [False, True])
def test_worker_logs_follow_configured_runs_through_real_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: str, broken_start: bool
) -> None:
    from interactionbench.execution import prepare
    from interactionbench.files import write_json

    _upstream_tree(tmp_path)
    ready = _ready()
    ready["state"]["contacts"][0]["body_a"] = "floor"
    if broken_start:
        ready.pop("state")
    worker = _FakeWorker(ready)
    monkeypatch.setattr(simulation.subprocess, "Popen", worker)
    monkeypatch.setattr(simulation.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(simulation, "_git_revision", lambda root: None)
    monkeypatch.setattr(
        simulation, "_image_identity", lambda docker, image: {"image_id": "sha256:fixture"}
    )
    document = json.loads((Path(__file__).resolve().parents[1] / "salsa.json").read_text())
    document["runs"] = runs
    write_json(tmp_path / "setup.json", document)
    before = (tmp_path / "setup.json").read_bytes()
    if broken_start:
        with pytest.raises(InteractionBenchError):
            prepare(tmp_path / "setup.json")
    else:
        with prepare(tmp_path / "setup.json") as prepared:
            path = prepared.simulation.metadata["worker_log"]
            assert path.startswith(runs + "/logs/")
            assert (tmp_path / path).is_file()
    assert len(list((tmp_path / runs / "logs").glob("*.log"))) == 1
    if runs != "runs":
        assert not (tmp_path / "runs").exists()
    assert (tmp_path / "setup.json").read_bytes() == before


def _reference_commands(
    native: simulation.NativeSalsaSimulation, state: Any
) -> dict[str, dict[str, JointOrientation]]:
    """One step's commands: every actor's joints set to its own reference orientations."""
    commands: dict[str, dict[str, JointOrientation]] = {}
    for actor, model in native.models.items():
        reference = np.asarray(state.actors[actor].sensors["reference_orientation"])
        commands[actor] = {
            joint.name: JointOrientation(tuple(float(v) for v in q))
            for joint, q in zip(model.joints, reference.reshape(-1, 4), strict=True)
        }
    return commands


def test_reference_commands_follow_each_actors_own_reference() -> None:
    """The helper the Docker tests use maps reference quaternion i to joint i, per actor."""
    shell = _simulation_shell()
    document = _state_document(1)
    expected: dict[str, list[tuple[float, float, float, float]]] = {}
    for offset, actor in enumerate(contract.ACTORS):
        quaternions = [
            (math.cos(angle), 0.0, 0.0, math.sin(angle))
            for angle in (0.01 * (i + 1) + offset for i in range(contract.JOINTS))
        ]
        document["actors"][actor]["sensors"]["reference_orientation"] = [
            value for q in quaternions for value in q
        ]
        expected[actor] = quaternions
    state, _ = shell._parse_state(document, 1)
    commands = _reference_commands(shell, state)
    assert set(commands) == set(contract.ACTORS)
    for actor, model in shell.models.items():
        assert list(commands[actor]) == [joint.name for joint in model.joints]
        for joint, q in zip(model.joints, expected[actor], strict=True):
            assert commands[actor][joint.name].orientation == pytest.approx(q)


@pytest.mark.docker
def test_scene_reports_grasp_constraints_through_docker(tmp_path: Path) -> None:
    """Three real ticks against the built image, driven by the reference orientations."""
    upstream_dir = os.environ.get("SALSA_UPSTREAM_DIR")
    if not upstream_dir or shutil.which("docker") is None:
        pytest.skip("set SALSA_UPSTREAM_DIR to an Interaction Graph checkout with Docker running")
    from interactionbench.setup import Actor

    # The simulation keeps every path inside the setup directory, so the setup root is
    # the parent of the upstream checkout, as in the generated salsa.json.
    upstream = Path(upstream_dir).resolve()
    root = upstream.parent
    actors = {
        actor: Actor(upstream / simulation.URDFS[actor], (0.0, 0.0, 0.0))
        for actor in contract.ACTORS
    }
    scene = simulation.NativeSalsaSimulation(
        actors, contract.TIMESTEP_NS, 0, {"upstream": upstream.name}, root
    )
    try:
        assert scene.metadata["image_id"].startswith("sha256:")
        state = scene.reset({})
        assert scene.get_state() is state
        for _ in range(3):
            step = scene.advance(_reference_commands(scene, state))
            state = step.state
            assert scene.get_state() is state
            assert len(step.effects) == contract.GRASP_CONSTRAINTS
            assert {e.kind for e in step.effects} == {"fixed_constraint"}
            assert all(e.actor in contract.ACTORS and e.body for e in step.effects)
        assert state.tick == 3
    finally:
        scene.close()


# ---------------------------------------------------------------------------
# Physical scenes in the real worker (Docker image with Python 3.7 and PyBullet 3.0.8)
# ---------------------------------------------------------------------------


def _docker_upstream() -> Path:
    upstream_dir = os.environ.get("SALSA_UPSTREAM_DIR")
    if not upstream_dir or shutil.which("docker") is None:
        pytest.skip("set SALSA_UPSTREAM_DIR to an Interaction Graph checkout with Docker running")
    return Path(upstream_dir).resolve()


def _native(
    upstream: Path, physical: PhysicalScene | None = None
) -> simulation.NativeSalsaSimulation:
    from interactionbench.setup import Actor

    actors = {
        actor: Actor(upstream / simulation.URDFS[actor], (0.0, 0.0, 0.0))
        for actor in contract.ACTORS
    }
    scene = {} if physical is None else {"physical_scene": physical}
    return simulation.NativeSalsaSimulation(
        actors, contract.TIMESTEP_NS, 0, {"upstream": upstream.name}, upstream.parent, **scene
    )


def _follow_reference(native: simulation.NativeSalsaSimulation, ticks: int) -> list[Any]:
    """Reset, then command each actor's own reference orientations for `ticks` steps."""
    state = native.reset({})
    states = [state]
    for _ in range(ticks):
        state = native.advance(_reference_commands(native, state)).state
        states.append(state)
    return states


def _contact_names(states: list[Any]) -> set[str]:
    return {name for state in states for c in state.contacts for name in (c.body_a, c.body_b)}


def _is_actor_link(name: str) -> bool:
    return name.split("/", 1)[0] in contract.ACTORS and "/" in name


@pytest.mark.docker
def test_static_objects_collide_and_keep_their_poses_in_the_native_worker() -> None:
    """A low platform under player1 pushes the feet up; four distant shapes keep their poses.

    Contact softness in Bullet is finite, so the check is on contact rows and the direction
    of the force on the dancers, not on a perfectly rigid boundary.
    """
    upstream = _docker_upstream()
    default = _native(upstream)
    try:
        assert "static_scene" not in default.metadata
        plain = _follow_reference(default, 3)
        models = dict(default.models)
    finally:
        default.close()
    assert all(name == "floor" or _is_actor_link(name) for name in _contact_names(plain))

    root = plain[0].actors["player1"].qpos
    scene = _all_shapes((root[0], root[1], 0.0))
    staged = _native(upstream, scene)
    try:
        # The scene changes neither the actor models nor the reset state.
        assert dict(staged.models) == models
        report = staged.metadata["static_scene"]
        states = _follow_reference(staged, 5)
    finally:
        staged.close()
    for actor in contract.ACTORS:
        first, reference = states[0].actors[actor], plain[0].actors[actor]
        assert first.qpos == reference.qpos and first.qvel == reference.qvel
        assert dict(first.poses) == dict(reference.poses)

    # Every requested body exists with its shape, material, position, and orientation.
    expected_half = {
        "step": (0.5, 0.5, 0.015),
        "post": (0.4, 0.1, 0.5),  # the 90 degree yaw swaps the x and y extents
        "ball": (0.2, 0.2, 0.2),
        "pillar": (0.1, 0.1, 0.6),  # the caps extend the radius beyond half_length
        "drum": (0.3, 0.3, 0.2),
    }
    assert report["floor_contact_body"] == "floor"
    assert report["ground"]["material"] == scene.materials["parquet"].document()
    for body, item in zip(report["static_bodies"], scene.objects, strict=True):
        assert body["name"] == f"scene:{item.id}" and body["kind"] == item.shape.kind
        lower, upper = (np.asarray(corner) for corner in body["aabb"])
        assert (lower + upper) / 2 == pytest.approx(item.position, abs=1e-6), item.id
        half = (upper - lower) / 2
        assert np.all(half >= np.asarray(expected_half[item.id]) - 1e-6), (item.id, half)
        assert np.all(half <= np.asarray(expected_half[item.id]) + 0.05), (item.id, half)

    names = _contact_names(states)
    assert all(name in ("floor", "scene:step") or _is_actor_link(name) for name in names), names
    touching = [
        contact
        for state in states[1:]
        for contact in state.contacts
        if "scene:step" in (contact.body_a, contact.body_b)
    ]
    assert touching, "the platform under player1 must be touched within five ticks"
    assert all(_is_actor_link(c.body_b if c.body_a == "scene:step" else c.body_a) for c in touching)
    # Upward force on the dancers from the platform (force on A is minus force_on_b).
    lift = sum(-c.force_on_b[2] if c.body_b == "scene:step" else c.force_on_b[2] for c in touching)
    assert lift > 0.0


def _tangential(contact: Any) -> float:
    force, normal = np.asarray(contact.force_on_b), np.asarray(contact.normal)
    return float(np.linalg.norm(force - force.dot(normal) * normal))


@pytest.mark.docker
def test_floor_material_sets_the_friction_bullet_applies() -> None:
    """A frictionless floor transmits only normal force; a unit-friction floor does not."""
    upstream = _docker_upstream()
    largest: dict[float, float] = {}
    for friction in (0.0, 1.0):
        native = _native(upstream, PhysicalScene({"floor": Material(friction)}, "floor"))
        try:
            report = native.metadata["static_scene"]
            assert report["static_bodies"] == []
            assert report["ground"]["material"]["sliding_friction"] == pytest.approx(friction)
            assert all(span["min"] > 0 for span in report["actor_link_sliding_friction"].values())
            states = _follow_reference(native, 6)
        finally:
            native.close()
        on_floor = [c for s in states[1:] for c in s.contacts if "floor" in (c.body_a, c.body_b)]
        assert on_floor, "the dancers stand on the floor"
        largest[friction] = max(_tangential(contact) for contact in on_floor)
    assert largest[0.0] <= 1e-6, largest
    assert largest[1.0] > 1e-3, largest
