"""Prepare a setup once, then execute one trial through an Environment into an Outcome.

A trial is one execution of a setup. Its result reports execution status only
(`completed`, `terminated`, `failed`, `cancelled`); `task_result` stays `not_evaluated`
because no task evaluator ships with InteractionBench.
"""

import hashlib
import platform
import time
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .api import (
    InteractionBenchError,
    Model,
    RetargetRequest,
    SceneState,
    Simulation,
    SimulationOutput,
    Termination,
)
from .environment import Environment, StageClock, close_after, simulation_metadata
from .files import file_hash, json_object, json_text, write_json
from .motion_import.receipt import import_lineage
from .outcomes import (
    OutcomeWriter,
    finish_attempt,
    frame,
    reserve_outcome,
    update_attempt,
    write_diagnostics,
)
from .plugins import (
    SCENE_GROUPS,
    package_identity,
    plugin_identity,
    retargeter,
    simulation_factory,
)
from .reference import PROVENANCE_SCHEMA, Reference, parse_reference, read_reference
from .scenes import (
    PhysicalScene,
    ResolvedScene,
    SceneChoice,
    SceneOverride,
    choose_scene,
    persist_scene,
    requested_scene,
    require_physical_support,
)
from .setup import Setup, identifier, load_setup
from .viewer import scene_announcement

# Runtime packages whose versions are recorded with every trial when installed.
DEPENDENCIES = ("numpy", "mujoco", "onnx", "onnxruntime", "scipy", "websockets", "trimesh")


class Prepared:
    """A loaded setup, its resolved static scene, its simulation, and its reference.

    The Prepared object owns the simulation until `environment()` hands it to an
    Environment. Closing a Prepared whose simulation was handed over does nothing, so
    `with prepare(path) as prepared:` is safe around `execute(prepared, ...)`. `scene` is
    None when the trial uses no scene; the Environment never sees it. `selection` says
    whether the scene is the setup's own or a run-time choice (None means the setup's).
    """

    def __init__(
        self,
        setup: Setup,
        simulation: Simulation,
        reference: Reference | None,
        scene: ResolvedScene | None = None,
        selection: SceneChoice | None = None,
    ):
        self.setup = setup
        self.simulation = simulation
        self.reference = reference
        self.scene = scene
        self.selection = selection
        self._owner = True

    @property
    def owns_simulation(self) -> bool:
        return self._owner

    def environment(self, clock: StageClock | None = None) -> Environment:
        """Create the trial's Environment and transfer simulation ownership to it.

        If the Environment cannot be built, for example because a controller factory
        fails, the Prepared object keeps ownership; `close()` or leaving its `with` block
        then releases the simulation.
        """
        if not self._owner:
            raise InteractionBenchError("This prepared setup has already been executed")
        environment = Environment(self.setup, self.simulation, self.reference, clock=clock)
        self._owner = False
        return environment

    def close(self) -> None:
        """Release the simulation if this object still owns it."""
        if self._owner:
            self._owner = False
            self.simulation.close()

    def __enter__(self) -> "Prepared":
        return self

    def __exit__(self, kind: object, error: object, trace: object) -> None:
        if isinstance(error, BaseException):
            if self._owner:
                self._owner = False
                close_after(self.simulation, error, "simulation")
        else:
            self.close()


def _validate_simulation(simulation: Simulation, setup: Setup) -> None:
    models = getattr(simulation, "models", None)
    if (
        not isinstance(models, Mapping)
        or set(models) != set(setup.actors)
        or not all(isinstance(model, Model) for model in models.values())
    ):
        raise InteractionBenchError("A simulation must describe exactly the configured actors")
    for method in ("reset", "advance", "get_state", "close"):
        if not callable(getattr(simulation, method, None)):
            raise InteractionBenchError(f"A simulation must implement {method}()")
    simulation_metadata(simulation)


def _simulation(setup: Setup, scene: ResolvedScene | None) -> Simulation:
    plugin = setup.simulation
    factory = simulation_factory(plugin)
    physical = scene.physical if scene is not None else None
    # Unsupported static geometry fails here, before the factory starts any engine.
    require_physical_support(factory, plugin.name, physical)
    arguments = (
        MappingProxyType(dict(setup.actors)),
        setup.timestep_ns,
        setup.seed,
        dict(plugin.settings),
        setup.file.parent,
    )
    # Keywords reach only factories that declare them, so older factories keep working.
    keywords: dict[str, Any] = {}
    if physical is not None:
        keywords["physical_scene"] = physical
    if getattr(factory, "accepts_simulation_output", False) is True:
        keywords["simulation_output"] = SimulationOutput(setup.file.parent, setup.runs)
    simulation = factory(*arguments, **keywords)
    try:
        _validate_simulation(simulation, setup)
    except BaseException as error:
        close_after(simulation, error, "simulation")
        raise
    return simulation


def _reference(setup: Setup, simulation: Simulation) -> Reference | None:
    if setup.reference is not None:
        return read_reference(setup.reference, simulation.models)
    if setup.retargeter is None:
        return None
    assert setup.source is not None
    plugin = setup.retargeter
    source_sha256 = file_hash(setup.source)
    request = RetargetRequest(setup.source, simulation.models)
    candidate = retargeter(plugin)(request, dict(plugin.settings), setup.file.parent)
    if file_hash(setup.source) != source_sha256:
        raise InteractionBenchError("The source changed during retargeting; prepare it again")
    if not isinstance(candidate, Reference):
        raise InteractionBenchError("A retargeter must return a Reference")
    # load_setup confines `source` to the setup's folder, so the path is always relative.
    source: dict[str, Any] = {
        "path": setup.source.relative_to(setup.file.parent).as_posix(),
        "sha256": source_sha256,
    }
    lineage = import_lineage(setup.source, source["sha256"])
    if lineage is not None:
        source["import"] = lineage
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "kind": "retargeted",
        "source": source,
        "retargeter": {
            "name": plugin.name,
            "settings": plugin.settings,
            "identity": plugin_identity("retargeters", plugin.name),
        },
        "targets": {actor: model.fingerprint for actor, model in simulation.models.items()},
        "details": json_object(candidate.provenance, "Retargeter provenance"),
        "interactionbench": package_identity("interactionbench"),
    }
    document = candidate.with_provenance(provenance).serialize(simulation.models)
    return parse_reference(document, simulation.models)


def physical_support_check(setup: Setup) -> Callable[[PhysicalScene | None], None]:
    """Fail on an unsupported physical part before visual assets are read or fetched.

    Shared by preparation and `interactionbench check-scene`, so both apply one rule. The
    simulation factory is looked up but never called.
    """

    def check(physical: PhysicalScene | None) -> None:
        if physical is not None:
            factory = simulation_factory(setup.simulation)
            require_physical_support(factory, setup.simulation.name, physical)

    return check


def _prepare_loaded(setup: Setup, choice: SceneChoice, receipt: Path | None = None) -> Prepared:
    scene = choice.resolve(physical_support_check(setup))
    if receipt is not None and choice.origin != "setup":
        update_attempt(receipt, scene_selection=choice.receipt(scene))
    simulation = _simulation(setup, scene)
    try:
        reference = _reference(setup, simulation)
    except BaseException as error:
        close_after(simulation, error, "simulation")
        raise
    return Prepared(setup, simulation, reference, scene, choice)


def prepare(path: Path, *, scene: SceneOverride = None) -> Prepared:
    """Load the setup, resolve its static scene, build its simulation, and its reference.

    `scene` is a run-time choice that leaves the setup unchanged: None uses the setup's
    own `scene` block (or none), `"none"` runs without a scene, and a path selects a
    scene bundle folder or manifest that replaces the setup's scene (see
    `scenes.choose_scene`). The scene is resolved and validated once, before the
    simulation is built: an invalid bundle, a missing provider, an invalid scene, a
    missing or corrupt asset, or static geometry the simulation cannot realize fails here
    without starting an engine.

    The caller owns the result until it is executed; use it as a context manager or call
    close().
    """
    setup = load_setup(path)
    return _prepare_loaded(setup, choose_scene(setup, scene))


def _model_metadata(models: Mapping[str, Model]) -> dict[str, Any]:
    return {
        name: {
            "sha256": model.fingerprint,
            "nq": model.nq,
            "nv": model.nv,
            "joints": {
                joint.name: {
                    "qpos": joint.qpos_index,
                    "qvel": joint.qvel_index,
                    "effort_limit": joint.effort_limit,
                }
                for joint in model.joints
            },
            "bodies": model.bodies,
            "quaternion_indices": model.quaternion_indices,
        }
        for name, model in models.items()
    }


def _dependencies() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def reference_identity(reference: Reference | None, models: Mapping[str, Model]) -> dict[str, Any]:
    """Hashes separating the numerical motion from its provenance."""
    if reference is None:
        return {
            "reference_sha256": None,
            "reference_motion_sha256": None,
            "reference_provenance": None,
        }
    document = reference.serialize(models)
    motion = reference.serialize(models, motion_only=True)
    return {
        "reference_sha256": _document_hash(document),
        "reference_motion_sha256": _document_hash(motion),
        "reference_provenance": document.get("provenance"),
    }


def _document_hash(document: dict[str, Any]) -> str:
    return hashlib.sha256((json_text(document) + "\n").encode()).hexdigest()


def _manifest(
    run_id: str,
    environment: Environment,
    scene: ResolvedScene | None,
    scene_record: dict[str, Any] | None,
    selection: dict[str, Any] | None,
) -> dict[str, Any]:
    setup, models, reference = environment.setup, environment.models, environment.reference
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "setup": setup.raw,
        "setup_sha256": file_hash(setup.file),
        "models": _model_metadata(models),
        "timestep_ns": setup.timestep_ns,
        "commit_every": setup.commit_every,
        "controller_period_ticks": environment.controller_periods,
        "source_sha256": file_hash(setup.source) if setup.source else None,
        **reference_identity(reference, models),
        "interactionbench_version": version("interactionbench"),
        "interactionbench": package_identity("interactionbench"),
        "dependencies": _dependencies(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "simulation": environment.metadata,
        "plugins": {
            "controller": plugin_identity("controllers", setup.controller.name),
            "simulation": plugin_identity("simulations", setup.simulation.name),
            "retargeter": (
                plugin_identity("retargeters", setup.retargeter.name)
                if setup.retargeter is not None
                else None
            ),
        },
        "controllers": [
            {
                "actors": list(group),
                "provenance": json_object(
                    getattr(controller, "provenance", {}), "Controller provenance"
                ),
            }
            for group, controller in environment.groups
        ],
    }
    # A trial without a scene keeps the manifest exactly as before; older readers and
    # replays treat the missing record as the default world. Provider identities come
    # from the parts actually resolved, whether the setup or a run-time bundle chose them.
    if scene is not None and scene_record is not None:
        manifest["scene"] = scene_record
        for part, resolved in (("physical", scene.physical_part), ("visual", scene.visual_part)):
            if resolved is not None:
                identity = plugin_identity(SCENE_GROUPS[part], resolved.provider.name)
                manifest["plugins"][f"{part}_scene"] = identity
    # Only a run-time choice adds this record; `setup` above stays the original document.
    if selection is not None:
        manifest["scene_selection"] = selection
    return manifest


def _failure(error: BaseException, phase: str, diagnostics: str) -> dict[str, Any]:
    return {"type": type(error).__name__, "phase": phase, "diagnostics": diagnostics}


def _cleanup(
    environment: Environment | Prepared, directory: Path, clock: StageClock
) -> dict[str, Any]:
    """Close the environment and describe the result without masking the trial's result."""
    try:
        with clock.stage("cleanup", phase=False):
            environment.close()
    except (Exception, KeyboardInterrupt) as error:
        diagnostics = write_diagnostics(directory, error)
        return {
            "status": "cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
            "type": type(error).__name__,
            "message": str(error),
            "diagnostics": diagnostics,
        }
    return {"status": "closed"}


def execute(
    prepared: Prepared,
    run_id: str,
    *,
    publish: Callable[[dict[str, Any]], None] | None = None,
    announce_scene: Callable[[dict[str, Any]], None] | None = None,
    directory: Path | None = None,
    preparation_s: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run one trial and persist every validated interval before returning.

    Returns the outcome directory and the execution result stored in it. Initialization
    failures leave an attempt receipt and propagate. Failures after the outcome opened are
    finalized in the outcome and returned as a failed result. The Environment is closed
    before the result is stored, and the cleanup result is stored beside the execution
    result under `cleanup`, so a failing close never hides or replaces the trial's status.

    A resolved scene is copied into the outcome (`scene/`) during initialization.
    `announce_scene` then receives the viewer scene message once, before reset and before
    the first frame reaches `publish`; it receives `{"scene": None, ...}` without a scene.
    """
    setup = prepared.setup
    if directory is None:
        directory = reserve_outcome(setup.runs, run_id, setup.file)
    clock = StageClock()
    update_attempt(directory, phase="initialize")
    environment: Environment | None = None
    try:
        with clock.stage("initialize"):
            environment = prepared.environment(clock)
            reference = environment.reference
            reference_document = (
                reference.serialize(environment.models) if reference is not None else None
            )
            scene = prepared.scene
            scene_record = persist_scene(scene, directory) if scene is not None else None
            selection = prepared.selection.record() if prepared.selection is not None else None
            manifest = _manifest(run_id, environment, scene, scene_record, selection)
            if announce_scene is not None:
                announce_scene(scene_announcement(scene, directory))
            # The writer opens last, so a failure above never leaves a database open.
            writer = OutcomeWriter(directory, manifest, commit_every=setup.commit_every)
    except BaseException as error:
        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        diagnostics = write_diagnostics(directory, error)
        cleanup = _cleanup(environment if environment is not None else prepared, directory, clock)
        if cleanup["status"] != "closed":
            error.add_note(f"Cleanup also failed: {cleanup['type']}: {cleanup['message']}")
        finish_attempt(
            directory,
            status,
            phase="initialize",
            last_verified_tick=None,
            error=error,
            diagnostics=diagnostics,
            cleanup=cleanup,
        )
        raise
    assert environment is not None

    update_attempt(directory, phase="execute")
    frames_published = 0
    loop_started: float | None = None
    verified_tick: int | None = None
    termination: Termination | None = None
    interrupted: BaseException | None = None
    failure: dict[str, Any] | None = None

    def record_reset(state: SceneState) -> None:
        nonlocal verified_tick
        with clock.stage("record"):
            writer.write_reset(state)
        verified_tick = state.tick

    with writer:
        try:
            with clock.stage("reset"):
                if reference_document is not None:
                    write_json(directory / "reference.json", reference_document)
            state = environment.reset(on_reset=record_reset)
            if publish is not None:
                with clock.stage("publish"):
                    publish(frame(state))
                    frames_published += 1
            started = loop_started = time.perf_counter()
            for tick in range(setup.ticks):
                if publish is not None:
                    remaining = tick * setup.timestep_ns / 1e9 - (time.perf_counter() - started)
                    if remaining > 0:
                        with clock.stage("pacing", phase=False):
                            time.sleep(remaining)
                transition = environment.step()
                state = transition.state
                # The terminating interval is always recorded, sampled, and published first.
                sample = (
                    transition.termination is not None
                    or state.tick % setup.sample_every == 0
                    or state.tick == setup.ticks
                )
                with clock.stage("record"):
                    writer.write_transition(transition, sample=sample)
                verified_tick = state.tick
                if publish is not None and sample:
                    with clock.stage("publish"):
                        publish(frame(state))
                        frames_published += 1
                if transition.termination is not None:
                    termination = transition.termination
                    break
        except (Exception, KeyboardInterrupt) as error:
            interrupted = error
            failure = _failure(error, clock.phase, write_diagnostics(directory, error))
        loop_s = time.perf_counter() - loop_started if loop_started is not None else None
        cleanup = _cleanup(environment, directory, clock)
        timing = clock.summary(
            ticks=verified_tick,
            timestep_ns=setup.timestep_ns,
            loop_s=loop_s,
            paced=publish is not None,
            frames_published=frames_published,
            preparation_s=preparation_s,
        )
        if interrupted is not None:
            cancelled = isinstance(interrupted, KeyboardInterrupt)
            status = "cancelled" if cancelled else "failed"
            reason = "Interrupted" if cancelled else str(interrupted)
            result = writer.finish(
                status, verified_tick, reason, failure=failure, timing=timing, cleanup=cleanup
            )
        elif termination is not None:
            result = writer.finish(
                "terminated",
                verified_tick,
                termination.reason,
                termination,
                timing=timing,
                cleanup=cleanup,
            )
        else:
            result = writer.finish("completed", verified_tick, timing=timing, cleanup=cleanup)
    if interrupted is not None and failure is not None:
        finish_attempt(
            directory,
            result["status"],
            phase=failure["phase"],
            last_verified_tick=verified_tick,
            error=interrupted,
            diagnostics=failure["diagnostics"],
            cleanup=cleanup,
        )
    else:
        finish_attempt(
            directory,
            result["status"],
            phase="finalize",
            last_verified_tick=verified_tick,
            cleanup=cleanup,
        )
    return directory, result


def run_attempt(
    path: Path,
    run_id: str,
    *,
    scene: SceneOverride = None,
    publish: Callable[[dict[str, Any]], None] | None = None,
    announce_scene: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Reserve an outcome directory, prepare the setup, and execute one trial.

    `scene` is the run-time scene choice described in `prepare()`. A preparation failure
    leaves `attempt.json` and `diagnostics.log` in the reserved directory and propagates
    the error. A preparation failure occurs before the outcome writer opens a database;
    reset failures can have a finalized database result. Scene choice and resolution
    (including fetching a bundle's pinned assets) are part of preparation, so an invalid
    bundle or scene is reported the same way. With a run-time choice, the receipt's
    `scene_selection` records what was requested, then the bundle and assets used.
    """
    setup = load_setup(path)
    directory = reserve_outcome(setup.runs, identifier(run_id, "run ID"), setup.file)
    started = time.perf_counter()
    try:
        requested = requested_scene(scene)
        if requested is not None:
            update_attempt(directory, scene_selection=requested)
        prepared = _prepare_loaded(setup, choose_scene(setup, scene), directory)
    except BaseException as error:
        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        diagnostics = write_diagnostics(directory, error)
        finish_attempt(
            directory,
            status,
            phase="prepare",
            last_verified_tick=None,
            error=error,
            diagnostics=diagnostics,
        )
        raise
    with prepared:
        return execute(
            prepared,
            run_id,
            publish=publish,
            announce_scene=announce_scene,
            directory=directory,
            preparation_s=time.perf_counter() - started,
        )
