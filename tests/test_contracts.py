import math
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from core_fixtures import (
    FAKE_CAPABILITIES,
    fake_model,
    fake_setup,
    install_fakes,
    scene,
)

from interactionbench.api import (
    ActorState,
    AppliedEffort,
    Effort,
    ExternalEffect,
    InteractionBenchError,
    Joint,
    Model,
    SceneState,
    Step,
    Target,
    Termination,
)
from interactionbench.execution import execute, prepare
from interactionbench.files import file_hash, json_text, read_json, write_json
from interactionbench.outcomes import OutcomeReader, inspect_outcome
from interactionbench.reference import REFERENCE_SCHEMA, Reference, parse_reference
from interactionbench.setup import Plugin


def test_floating_reference_interpolation_and_endpoint_hold() -> None:
    model = Model(Path("robot.xml"), "model", 4, 3, (), (), (1, 0, 0, 0), (0,))
    reference = parse_reference(
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": [0, 10],
            "actors": {
                "a": {
                    "model_sha256": "model",
                    "qpos": [[1, 0, 0, 0], [-1, 0, 0, 0]],
                    "qvel": [[0, 0, 0], [4, 0, 0]],
                },
            },
        },
        {"a": model},
    )
    assert reference.at(5, {"a": model})["a"] == Target((1, 0, 0, 0), (2, 0, 0))
    assert reference.at(10, {"a": model})["a"].qvel == (4, 0, 0)
    assert reference.at(11, {"a": model})["a"].qvel == (0, 0, 0)


def test_invalid_plugin_command_preserves_last_verified_interval(
    setup_file: Path, monkeypatch: pytest.MonkeyPatch, mock_identity: None
) -> None:
    pytest.importorskip("mujoco")
    document = read_json(setup_file)
    document["grouping"] = "per_actor"
    document["controller"] = {"name": "probe"}
    path = setup_file.with_name("probe.json")
    write_json(path, document)
    expected_groups = []

    def controller_factory(plugin: Plugin):
        assert plugin.name == "probe"

        def factory(context, settings):
            expected_groups.append(context.actor_ids)
            actor = context.actor_ids[0]

            def step(observation):
                if actor == "b" and observation.state.tick == 1:
                    return {}
                return {actor: {"hinge": Effort(0)}}

            return SimpleNamespace(period_ticks=1, step=step, reset=lambda state: None)

        return factory

    monkeypatch.setattr("interactionbench.environment.controller_factory", controller_factory)
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "fault")
    assert expected_groups == [("a",), ("b",)]
    assert result["status"] == "failed"
    assert result["last_verified_tick"] == 1
    assert result["failure"]["phase"] == "controller"
    assert result["failure"]["type"] == "InteractionBenchError"
    assert (outcome / result["failure"]["diagnostics"]).read_text().count("Traceback") == 1
    reader = OutcomeReader(outcome)
    assert reader.metadata()[1] == result
    assert [row["tick"] for row in reader.intervals()] == [0, 1]
    assert inspect_outcome(outcome)["classification"] == "failed"


class FakeSimulation:
    """A one-actor simulation whose per-tick behaviour is scripted by the test."""

    def __init__(self, path: Path, *, capabilities: dict[str, str] | None = None) -> None:
        self.models = {"solo": fake_model(path)}
        self.metadata = {
            "engine": "fake",
            "version": "1.0",
            "capabilities": dict(capabilities or FAKE_CAPABILITIES),
        }
        self.events: list[str] = []
        self.reset_state: Any = scene(0)
        self.steps: dict[int, Any] = {}
        self.default = lambda tick: Step(scene(tick), {})
        self.latest: Any = None

    def reset(self, targets):
        self.latest = self.reset_state
        return self.reset_state

    def advance(self, commands):
        tick = len(self.events) + 1
        self.events.append("advance")
        step = self.steps.get(tick, self.default)(tick)
        self.latest = getattr(step, "state", None)
        return step

    def get_state(self):
        return self.latest

    def close(self) -> None:
        self.events.append("closed")


def _probe(observed: list[int]):
    def factory(context, settings):
        def step(observation):
            observed.append(observation.state.tick)
            return {"solo": {"motor": Effort(0.0)}}

        return SimpleNamespace(period_ticks=1, step=step, reset=lambda state: None)

    return factory


def test_installed_simulation_terminates_successfully_on_unsampled_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    simulation.steps[1] = lambda tick: Step(scene(1), {}, Termination(True, "goal reached"))
    observed: list[int] = []
    install_fakes(monkeypatch, lambda *args: simulation, _probe(observed))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "early")
        # The trial's Environment owned the simulation and closed it before finalizing.
        assert simulation.events == ["advance", "closed"]
    assert simulation.events.count("closed") == 1
    assert observed == [0]
    assert result["status"] == "terminated"
    assert result["task_result"] == "not_evaluated"
    assert result["last_verified_tick"] == 1
    assert result["termination"] == {"success": True, "reason": "goal reached"}
    assert result["cleanup"] == {"status": "closed"}
    reader = OutcomeReader(outcome)
    manifest, stored = reader.metadata()
    assert manifest["schema"] == "interactionbench.outcome.sqlite.v3"
    assert manifest["simulation"]["capabilities"] == FAKE_CAPABILITIES
    assert manifest["plugins"]["simulation"]["name"] == "fake"
    assert manifest["setup"]["simulation"]["name"] == "fake"
    assert stored == result
    intervals = list(reader.intervals())
    assert [row["tick"] for row in intervals] == [0, 1]
    assert intervals[1]["state"]["tick"] == 1
    assert intervals[1]["effects"] == []


# ---------------------------------------------------------------------------
# Simulation states are validated before any tick is certified
# ---------------------------------------------------------------------------


def test_invalid_simulation_reset_is_not_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    simulation.reset_state = SceneState(99, 999, {}, ())
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "bad-reset")
    assert result["status"] == "failed"
    assert result["last_verified_tick"] is None
    assert result["failure"]["phase"] == "reset"
    assert list(OutcomeReader(outcome).intervals()) == []
    assert simulation.events == ["closed"]


def test_missing_actor_fails_before_verified_tick_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    simulation.steps[1] = lambda tick: Step(SceneState(1, 1000, {}, ()), {})
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "no-actor")
    assert result["status"] == "failed"
    assert result["last_verified_tick"] == 0
    assert result["failure"]["phase"] == "validate"
    assert "exactly the configured actors" in result["reason"]
    assert [row["tick"] for row in OutcomeReader(outcome).intervals()] == [0]


@pytest.mark.parametrize(
    ("label", "bad"),
    [
        ("nonfinite", lambda t: Step(_actor_state(t, qpos=(math.nan,)), {})),
        ("short_qpos", lambda t: Step(_actor_state(t, qpos=()), {})),
        ("long_qvel", lambda t: Step(_actor_state(t, qvel=(0.0, 0.0)), {})),
        ("stale_tick", lambda t: Step(scene(t - 1), {})),
        ("bad_time", lambda t: Step(SceneState(t, t * 999, scene(t).actors, ()), {})),
        ("extra_pose", lambda t: Step(_actor_state(t, poses={"ghost": (0,) * 6 + (1,)}), {})),
        ("bad_contact", lambda t: Step(SceneState(t, t * 1000, scene(t).actors, ("x",)), {})),
        ("not_a_step", lambda t: scene(t)),
    ],
)
def test_invalid_unsampled_state_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, bad: Any
) -> None:
    path = fake_setup(tmp_path, sample_every=4)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    simulation.steps[3] = bad  # tick 3 is not a sampled tick
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, label)
    assert result["status"] == "failed", label
    assert result["last_verified_tick"] == 2
    assert result["failure"]["phase"] == "validate"
    assert [row["tick"] for row in OutcomeReader(outcome).intervals()] == [0, 1, 2]


def _actor_state(
    tick: int,
    *,
    qpos: tuple[float, ...] = (0.0,),
    qvel: tuple[float, ...] = (0.0,),
    poses: dict[str, Any] | None = None,
) -> SceneState:
    return SceneState(tick, tick * 1000, {"solo": ActorState(qpos, qvel, poses or {})}, ())


@pytest.mark.parametrize(
    ("label", "models"),
    [
        ("not_a_model", lambda path: {"solo": "robot.xml"}),
        ("extra_actor", lambda path: {"solo": fake_model(path), "ghost": fake_model(path)}),
        ("missing_actor", lambda path: {}),
    ],
)
def test_malformed_simulation_descriptors_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, models: Any
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    simulation.models = models(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with pytest.raises(InteractionBenchError, match="exactly the configured actors"):
        prepare(path)
    assert simulation.events == ["closed"]


def test_simulation_without_get_state_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)

    class Stateless(FakeSimulation):
        get_state = None  # type: ignore[assignment]

    simulation = Stateless(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with pytest.raises(InteractionBenchError, match=r"implement get_state\(\)"):
        prepare(path)
    assert simulation.events == ["closed"]


def test_unit_quaternions_are_required_in_states_and_poses(tmp_path: Path) -> None:
    from interactionbench.validation import validate_state

    model = Model(tmp_path, "m", 4, 3, (), ("base",), (1.0, 0.0, 0.0, 0.0), (0,))
    good = SceneState(
        1, 5, {"a": ActorState((1.0, 0, 0, 0), (0.0,) * 3, {"base": (0, 0, 0, 1, 0, 0, 0)})}, ()
    )
    validate_state(good, {"a": model}, 1, 5)
    for state in (
        SceneState(1, 5, {"a": ActorState((2.0, 0, 0, 0), (0.0,) * 3, good.actors["a"].poses)}, ()),
        SceneState(1, 5, {"a": ActorState((1.0, 0, 0, 0), (0.0,) * 3, {"base": (0,) * 7})}, ()),
    ):
        with pytest.raises(InteractionBenchError, match="unit quaternion"):
            validate_state(state, {"a": model}, 1, 5)


# ---------------------------------------------------------------------------
# Declared capabilities bound what a simulation may report
# ---------------------------------------------------------------------------


def test_simulation_without_capabilities_is_rejected_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    del simulation.metadata["capabilities"]
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with pytest.raises(InteractionBenchError, match="capabilities"):
        prepare(path)
    assert simulation.events == ["closed"]
    simulation.metadata["capabilities"] = {**FAKE_CAPABILITIES, "effort_receipts": "sometimes"}
    with pytest.raises(InteractionBenchError, match="effort_receipts"):
        prepare(path)


@pytest.mark.parametrize(
    ("capabilities", "step", "match"),
    [
        (
            {**FAKE_CAPABILITIES, "effort_receipts": "none"},
            lambda t: Step(scene(t), {"solo": {"motor": AppliedEffort(1.0, 1.0, 1.0)}}),
            "without effort receipts",
        ),
        (
            {**FAKE_CAPABILITIES, "effort_receipts": "per_tick"},
            lambda t: Step(scene(t), {}),
            "cover every actuated joint",
        ),
        (
            {**FAKE_CAPABILITIES, "effort_receipts": "per_tick"},
            lambda t: Step(scene(t), {"solo": {"motor": AppliedEffort(1, 1, 1)}}),
            "three finite floats",
        ),
        (
            {**FAKE_CAPABILITIES, "external_effects": "none"},
            lambda t: Step(
                scene(t), {}, effects=(ExternalEffect("s", "prescribed_wrench", None, None, True),)
            ),
            "without external effects",
        ),
        (
            {**FAKE_CAPABILITIES, "external_effects": "per_tick"},
            lambda t: Step(scene(t), {}, effects=(ExternalEffect("s", "magic", None, None, True),)),
            "unsupported kind",
        ),
        (
            {**FAKE_CAPABILITIES, "external_effects": "per_tick"},
            lambda t: Step(
                scene(t),
                {},
                effects=(ExternalEffect("s", "fixed_constraint", "ghost", None, True),),
            ),
            "unknown actor",
        ),
    ],
)
def test_reported_efforts_and_effects_must_match_capabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: dict[str, str],
    step: Any,
    match: str,
) -> None:
    path = fake_setup(tmp_path)
    simulation = FakeSimulation(tmp_path / "robot.xml", capabilities=capabilities)
    simulation.default = step
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "caps")
    assert result["status"] == "failed"
    assert match in result["reason"]
    assert result["last_verified_tick"] == 0


def test_external_effects_are_saved_per_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=2)
    simulation = FakeSimulation(
        tmp_path / "robot.xml",
        capabilities={**FAKE_CAPABILITIES, "external_effects": "per_tick"},
    )
    effect = ExternalEffect(
        "spring-0",
        "prescribed_wrench",
        "solo",
        None,
        True,
        force=(0.0, 0.0, 1.5),
        torque=(0.0, 0.0, 0.0),
        detail=MappingProxyType({"target": [0, 0, 1], "capture_tick": 1}),
    )
    simulation.default = lambda t: Step(scene(t), {}, effects=(effect,) if t == 2 else ())
    install_fakes(monkeypatch, lambda *args: simulation, _probe([]))
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "effects")
    assert result["status"] == "completed"
    rows = list(OutcomeReader(outcome).intervals())
    assert rows[1]["effects"] == []
    assert rows[2]["effects"] == [
        {
            "effect_id": "spring-0",
            "kind": "prescribed_wrench",
            "actor": "solo",
            "body": None,
            "active": True,
            "force": [0.0, 0.0, 1.5],
            "torque": [0.0, 0.0, 0.0],
            "point": None,
            "detail": {"target": [0, 0, 1], "capture_tick": 1},
        }
    ]


# ---------------------------------------------------------------------------
# Execution dependency identity
# ---------------------------------------------------------------------------


def test_checkpoint_content_changes_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=3)
    checkpoint = tmp_path / "policy.bin"

    def controller(context, settings):
        gain = float(checkpoint.read_text())
        return SimpleNamespace(
            period_ticks=1,
            reset=lambda state: None,
            step=lambda observation: {"solo": {"motor": Effort(gain)}},
            provenance={"checkpoint": "policy.bin", "checkpoint_sha256": file_hash(checkpoint)},
        )

    manifests = []
    for run_id, content in (("zero", "0"), ("five", "5"), ("again", "5")):
        checkpoint.write_text(content)
        simulation = FakeSimulation(tmp_path / "robot.xml")
        install_fakes(monkeypatch, lambda *args, _s=simulation: _s, controller)
        with prepare(path) as prepared:
            outcome, result = execute(prepared, run_id)
        assert result["status"] == "completed"
        manifest, _ = OutcomeReader(outcome).metadata()
        manifest.pop("run_id")
        manifests.append(manifest)
    zero, five, again = manifests
    assert zero != five
    assert five == again
    assert (
        zero["controllers"][0]["provenance"]["checkpoint_sha256"]
        != (five["controllers"][0]["provenance"]["checkpoint_sha256"])
    )
    assert zero["controllers"][0]["actors"] == ["solo"]
    assert zero["plugins"]["controller"]["name"] == "probe"
    assert "numpy" in zero["dependencies"]
    assert zero["interactionbench"]["package"] == "interactionbench"
    git = zero["interactionbench"]["git"]
    assert git is None or (len(git["revision"]) == 40 and isinstance(git["dirty"], bool))
    assert len(zero["interactionbench"]["source_sha256"]) == 64
    assert len(zero["setup_sha256"]) == 64


def test_controller_provenance_must_be_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=1)
    simulation = FakeSimulation(tmp_path / "robot.xml")

    def controller(context, settings):
        return SimpleNamespace(
            period_ticks=1, reset=lambda s: None, step=lambda o: {}, provenance={"x": object()}
        )

    install_fakes(monkeypatch, lambda *args: simulation, controller)
    with prepare(path) as prepared, pytest.raises(InteractionBenchError, match="provenance"):
        execute(prepared, "bad-provenance")
    # The Environment had already taken the simulation, so it closed it exactly once.
    assert simulation.events == ["closed"]
    report = inspect_outcome(tmp_path / "runs" / "bad-provenance")
    assert report["classification"] == "initialization_failed"
    assert report["attempt"]["failure"]["phase"] == "initialize"


# JSON serialization would silently turn these into different data than the plugin gave.
COERCED_PROVENANCE = {
    "tuple": ({"gains": (1.0, 2.0)}, "only objects with string keys"),
    "integer key": ({"joints": {1: "hip"}}, "only objects with string keys"),
    "non-finite": ({"gain": float("nan")}, "finite JSON data"),
}


@pytest.mark.parametrize("case", sorted(COERCED_PROVENANCE))
def test_controller_provenance_is_never_coerced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    provenance, message = COERCED_PROVENANCE[case]
    path = fake_setup(tmp_path, ticks=1)
    simulation = FakeSimulation(tmp_path / "robot.xml")

    def controller(context, settings):
        return SimpleNamespace(
            period_ticks=1,
            reset=lambda s: None,
            step=lambda o: {"solo": {"motor": Effort(0.0)}},
            provenance=provenance,
        )

    install_fakes(monkeypatch, lambda *args: simulation, controller)
    with prepare(path) as prepared, pytest.raises(InteractionBenchError, match=message):
        execute(prepared, "coerced")
    report = inspect_outcome(tmp_path / "runs" / "coerced")
    assert report["classification"] == "initialization_failed"
    assert "Controller provenance" in report["attempt"]["failure"]["message"]


@pytest.mark.parametrize("case", sorted(COERCED_PROVENANCE))
def test_retargeter_provenance_is_never_coerced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    provenance, message = COERCED_PROVENANCE[case]
    path = fake_setup(tmp_path, ticks=1)
    (tmp_path / "joints.json").write_text('{"frames": 1}')
    document = read_json(path)
    document["source"] = "joints.json"
    document["retargeter"] = {"name": "fake-retargeter"}
    retarget = tmp_path / "retarget.json"
    write_json(retarget, document)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, lambda context, settings: None)

    def fake_retargeter(plugin: Plugin):
        def solve(request, settings, directory):
            tracks = {actor: (Target((0.0,), (0.0,)),) for actor in request.models}
            return Reference((0,), MappingProxyType(tracks), MappingProxyType(provenance))

        return solve

    monkeypatch.setattr("interactionbench.execution.retargeter", fake_retargeter)
    with pytest.raises(InteractionBenchError, match=f"Retargeter provenance.*{message}"):
        prepare(retarget)
    assert simulation.events == ["closed"], "the simulation is released after the failure"


def test_exact_json_provenance_is_recorded_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=1)
    simulation = FakeSimulation(tmp_path / "robot.xml")
    provenance = {"gains": [1, 2.5], "names": {"hip": None}, "ok": True}

    def controller(context, settings):
        return SimpleNamespace(
            period_ticks=1,
            reset=lambda s: None,
            step=lambda o: {"solo": {"motor": Effort(0.0)}},
            provenance=MappingProxyType(provenance),
        )

    install_fakes(monkeypatch, lambda *args: simulation, controller)
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "exact")
    assert result["status"] == "completed"
    manifest, _ = OutcomeReader(outcome).metadata()
    assert manifest["controllers"][0]["provenance"] == provenance


def test_real_trial_manifest_identifies_builtin_plugins(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    with prepare(setup_file) as prepared:
        outcome, result = execute(prepared, "identity")
    manifest, _ = OutcomeReader(outcome).metadata()
    assert manifest["plugins"]["controller"]["builtin"] is True
    assert manifest["plugins"]["simulation"]["name"] == "mujoco"
    assert manifest["plugins"]["simulation"]["builtin"] is True
    assert manifest["plugins"]["retargeter"] is None
    assert manifest["dependencies"]["mujoco"] is not None
    assert manifest["controllers"] == [
        {"actors": ["a", "b"], "provenance": {"kp": 27.0, "kd": 3.0, "period_ticks": 3}}
    ]
    assert manifest["models"]["a"]["joints"]["hinge"]["effort_limit"] == [-10.0, 10.0]
    assert manifest["simulation"]["engine"] == "mujoco"
    assert manifest["simulation"]["capabilities"]["effort_receipts"] == "per_tick"
    assert manifest["reference_provenance"] is None
    assert manifest["reference_sha256"] == manifest["reference_motion_sha256"]


# ---------------------------------------------------------------------------
# References keep their regeneration recipe
# ---------------------------------------------------------------------------


def test_prepared_reference_keeps_regeneration_recipe(
    setup_file: Path, monkeypatch: pytest.MonkeyPatch, mock_identity: None, tmp_path: Path
) -> None:
    pytest.importorskip("mujoco")
    from interactionbench import cli

    root = setup_file.parent
    source = root / "joints.json"
    source.write_text('{"frames": 1}')
    document = read_json(setup_file)
    document.pop("reference")
    document["source"] = "joints.json"
    document["retargeter"] = {"name": "fake-retargeter", "settings": {"scale": 2}}
    retarget = root / "retarget.json"
    write_json(retarget, document)
    calls = []

    def fake_retargeter(plugin: Plugin):
        assert plugin.name == "fake-retargeter"

        def solve(request, settings, directory):
            calls.append(settings)
            tracks = {
                actor: (Target((0.1,), (0.0,)), Target((0.2,), (0.0,))) for actor in request.models
            }
            return Reference((0, 1_000_000_000), MappingProxyType(tracks), {"solver": "fake"})

        return solve

    monkeypatch.setattr("interactionbench.execution.retargeter", fake_retargeter)
    with prepare(retarget) as prepared:
        provenance = dict(prepared.reference.provenance)
    assert calls == [{"scale": 2}]
    assert provenance["schema"] == "interactionbench.reference-provenance.v1"
    assert provenance["kind"] == "retargeted"
    assert provenance["source"] == {"path": "joints.json", "sha256": file_hash(source)}
    assert provenance["retargeter"]["name"] == "fake-retargeter"
    assert provenance["retargeter"]["settings"] == {"scale": 2}
    assert provenance["details"] == {"solver": "fake"}
    assert set(provenance["targets"]) == {"a", "b"}

    prepared_file = root / "prepared.json"
    monkeypatch.setattr(
        "sys.argv", ["interactionbench", "prepare", str(retarget), str(prepared_file)]
    )
    assert cli.main() == 0
    reference_document = read_json(prepared_file)
    assert reference_document["provenance"] == provenance

    document = read_json(setup_file)
    document["reference"] = "prepared.json"
    tracking = root / "tracking.json"
    write_json(tracking, document)
    with prepare(tracking) as prepared_trial:
        outcome, result = execute(prepared_trial, "recipe")
    assert result["status"] == "completed"
    manifest, _ = OutcomeReader(outcome).metadata()
    assert manifest["reference_provenance"] == provenance
    assert manifest["reference_sha256"] != manifest["reference_motion_sha256"]
    copied = read_json(outcome / "reference.json")
    assert copied["provenance"] == provenance

    # Changing only the source bytes changes the provenance identity, not the motion.
    source.write_text('{"frames": 1, "edited": true}')
    with prepare(retarget) as changed:
        changed_document = changed.reference.serialize(changed.simulation.models)
    assert changed_document["provenance"]["source"]["sha256"] != provenance["source"]["sha256"]
    motion = {key: value for key, value in reference_document.items() if key != "provenance"}
    changed_motion = {key: value for key, value in changed_document.items() if key != "provenance"}
    assert json_text(motion) == json_text(changed_motion)


def test_reference_without_provenance_is_imported(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    with prepare(setup_file) as prepared:
        assert dict(prepared.reference.provenance) == {}
        serialized = prepared.reference.serialize(prepared.simulation.models)
    assert "provenance" not in serialized
    model = Model(Path("robot.xml"), "model", 1, 1, (), (), (0.0,))
    with pytest.raises(InteractionBenchError, match="JSON object"):
        parse_reference(
            {
                "schema": REFERENCE_SCHEMA,
                "times_ns": [0],
                "actors": {"a": {"model_sha256": "model", "qpos": [[0]], "qvel": [[0]]}},
                "provenance": [],
            },
            {"a": model},
        )


def test_reject_nonfinite_json_number(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"gain": 1e400}')
    with pytest.raises(InteractionBenchError, match="finite float"):
        read_json(path)


def test_invalid_reference_quaternion() -> None:
    model = Model(Path("robot.xml"), "model", 4, 3, (), (), (1, 0, 0, 0), (0,))
    with pytest.raises(InteractionBenchError, match="nonunit"):
        parse_reference(
            {
                "schema": REFERENCE_SCHEMA,
                "times_ns": [0],
                "actors": {
                    "a": {
                        "model_sha256": "model",
                        "qpos": [np.zeros(4).tolist()],
                        "qvel": [[0] * 3],
                    },
                },
            },
            {"a": model},
        )


def test_joint_descriptor_keeps_its_effort_limit() -> None:
    joint = Joint("hinge", 0, 0, (-1.0, 1.0))
    assert joint.effort_limit == (-1.0, 1.0)
