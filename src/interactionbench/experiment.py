"""Resolve preparation once and schedule controllers against a shared clock."""

import hashlib
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .api import (
    Command,
    Controller,
    ControllerContext,
    ExperimentError,
    Model,
    Observation,
    Physics,
    RetargetRequest,
    Termination,
)
from .config import Experiment, identifier, load_experiment
from .files import file_hash, integer, json_text, write_json
from .mujoco_backend import MujocoPhysics
from .plugins import controller_factory, physics_factory, retargeter
from .recording import Recorder, frame
from .reference import Reference, parse_reference, read_reference


def _close_after(backend: Physics, error: BaseException) -> None:
    """Best-effort release of a possibly invalid backend, keeping the original failure."""
    close = getattr(backend, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as close_error:
        error.add_note(f"Closing the physics backend also failed: {close_error}")


@dataclass(frozen=True)
class Prepared:
    experiment: Experiment
    backend: Physics
    reference: Reference | None

    def close(self) -> None:
        """Release the physics backend."""
        self.backend.close()

    def __enter__(self) -> "Prepared":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _physics_metadata(backend: Physics) -> dict[str, Any]:
    metadata = getattr(backend, "metadata", None)
    if not isinstance(metadata, Mapping) or not all(
        isinstance(metadata.get(key), str) for key in ("engine", "version")
    ):
        raise ExperimentError("Physics metadata must be an object with string engine and version")
    document = dict(metadata)
    try:
        json_text(document)
    except (TypeError, ValueError) as error:
        raise ExperimentError(f"Physics metadata must be JSON data: {error}") from error
    return document


def _validate_backend(backend: Physics, experiment: Experiment) -> None:
    models = getattr(backend, "models", None)
    if (
        not isinstance(models, Mapping)
        or set(models) != set(experiment.actors)
        or not all(isinstance(model, Model) for model in models.values())
    ):
        raise ExperimentError("A physics backend must describe exactly the configured actors")
    for method in ("reset", "advance", "close"):
        if not callable(getattr(backend, method, None)):
            raise ExperimentError(f"A physics backend must implement {method}()")
    _physics_metadata(backend)


def _backend(experiment: Experiment) -> Physics:
    plugin = experiment.physics
    if plugin is None:
        return MujocoPhysics(experiment.actors, experiment.timestep_ns)
    backend = physics_factory(plugin)(
        MappingProxyType(dict(experiment.actors)),
        experiment.timestep_ns,
        experiment.seed,
        dict(plugin.settings),
        experiment.file.parent,
    )
    try:
        _validate_backend(backend, experiment)
    except BaseException as error:
        _close_after(backend, error)
        raise
    return backend


def _reference(experiment: Experiment, backend: Physics) -> Reference | None:
    if experiment.reference is not None:
        return read_reference(experiment.reference, backend.models)
    if experiment.retargeter is None:
        return None
    assert experiment.source is not None
    plugin = experiment.retargeter
    request = RetargetRequest(experiment.source, backend.models)
    candidate = retargeter(plugin)(request, dict(plugin.settings), experiment.file.parent)
    if not isinstance(candidate, Reference):
        raise ExperimentError("A retargeter must return a Reference")
    return parse_reference(candidate.serialize(backend.models), backend.models)


def prepare(path: Path) -> Prepared:
    """Load the experiment, build its backend, and resolve the reference.

    The caller owns the result; use it as a context manager or call close().
    """
    experiment = load_experiment(path)
    backend = _backend(experiment)
    try:
        reference = _reference(experiment, backend)
    except BaseException as error:
        _close_after(backend, error)
        raise
    return Prepared(experiment, backend, reference)


def _groups(prepared: Prepared) -> list[tuple[tuple[str, ...], Controller]]:
    experiment = prepared.experiment
    models = prepared.backend.models
    names = tuple(models)
    groups = [(name,) for name in names] if experiment.grouping == "per_actor" else [names]
    factory = controller_factory(experiment.controller)
    controllers = []
    for members in groups:
        context = ControllerContext(
            models,
            members,
            experiment.timestep_ns,
            experiment.seed,
            experiment.file.parent,
            experiment.source,
            prepared.reference is not None,
        )
        controller = factory(context, dict(experiment.controller.settings))
        integer(controller.period_ticks, "controller period")
        controllers.append((members, controller))
    return controllers


def _model_metadata(models: Mapping[str, Model]) -> dict[str, Any]:
    return {
        name: {
            "sha256": model.fingerprint,
            "nq": model.nq,
            "nv": model.nv,
            "joints": {
                joint.name: {"qpos": joint.qpos_index, "qvel": joint.qvel_index}
                for joint in model.joints
            },
            "bodies": model.bodies,
        }
        for name, model in models.items()
    }


def execute(
    prepared: Prepared,
    run_id: str,
    *,
    publish: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run one episode and persist every completed interval before returning."""
    experiment, backend, reference = prepared.experiment, prepared.backend, prepared.reference
    directory = experiment.runs / identifier(run_id, "run ID")
    groups = _groups(prepared)
    period = {actor: controller.period_ticks for group, controller in groups for actor in group}
    reference_document = reference.serialize(backend.models) if reference is not None else None
    reference_hash = (
        hashlib.sha256((json_text(reference_document) + "\n").encode()).hexdigest()
        if reference_document is not None
        else None
    )
    manifest = {
        "run_id": run_id,
        "experiment": experiment.raw,
        "models": _model_metadata(backend.models),
        "timestep_ns": experiment.timestep_ns,
        "controller_period_ticks": period,
        "source_sha256": file_hash(experiment.source) if experiment.source else None,
        "reference_sha256": reference_hash,
        "interactionbench_version": version("interactionbench"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "physics": _physics_metadata(backend),
    }

    with Recorder(directory, manifest) as recorder:
        verified_tick: int | None = None
        termination: Termination | None = None
        try:
            if reference_document is not None:
                write_json(directory / "reference.json", reference_document)
            initial = reference.at(0, backend.models) if reference is not None else {}
            state = backend.reset(initial)
            recorder.record_reset(state)
            verified_tick = state.tick
            for _, controller in groups:
                controller.reset(state)
            commands: dict[str, dict[str, Command]] = {}
            command_ticks: dict[str, int] = {}
            if publish is not None:
                publish(frame(state))
            started = time.monotonic()
            for tick in range(experiment.ticks):
                if publish is not None:
                    remaining = tick * experiment.timestep_ns / 1e9 - (time.monotonic() - started)
                    if remaining > 0:
                        time.sleep(remaining)
                if any(tick % controller.period_ticks == 0 for _, controller in groups):
                    targets = reference.at(state.time_ns, backend.models) if reference else {}
                    observation = Observation(state, targets)
                    for group, controller in groups:
                        if tick % controller.period_ticks != 0:
                            continue
                        output = controller.step(observation)
                        if set(output) != set(group):
                            raise ExperimentError(f"Controller output must cover group {group}")
                        commands.update(
                            {actor: dict(channels) for actor, channels in output.items()}
                        )
                        command_ticks.update(dict.fromkeys(group, tick))
                step = backend.advance(commands)
                state = step.state
                if state.tick != tick + 1 or state.time_ns != state.tick * experiment.timestep_ns:
                    raise ExperimentError("Physics step returned an invalid tick or timestamp")
                if step.termination is not None and not isinstance(step.termination, Termination):
                    raise ExperimentError("Physics step returned an invalid termination")
                # The terminating interval is always recorded, sampled, and published first.
                sample = (
                    step.termination is not None
                    or state.tick % experiment.sample_every == 0
                    or state.tick == experiment.ticks
                )
                recorder.record_step(step, commands, command_ticks, sample=sample)
                verified_tick = state.tick
                if publish is not None and sample:
                    publish(frame(state))
                if step.termination is not None:
                    termination = step.termination
                    break
        except KeyboardInterrupt:
            return directory, recorder.finish("cancelled", verified_tick, "Interrupted")
        except Exception as error:
            result = recorder.finish("failed", verified_tick, str(error))
            return directory, result
        if termination is not None:
            return directory, recorder.finish(
                "terminated", verified_tick, termination.reason, termination
            )
        return directory, recorder.finish("completed", verified_tick)
