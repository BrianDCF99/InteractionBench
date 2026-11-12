"""Resolve preparation once and schedule controllers against a shared clock."""

import hashlib
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .api import (
    Controller,
    ControllerContext,
    Effort,
    ExperimentError,
    Impedance,
    Model,
    Observation,
    Physics,
    RetargetRequest,
)
from .config import Experiment, identifier, load_experiment
from .files import file_hash, integer, json_text, write_json
from .mujoco_backend import MujocoPhysics
from .plugins import controller_factory, retargeter
from .recording import Recorder, frame
from .reference import Reference, parse_reference, read_reference


@dataclass(frozen=True)
class Prepared:
    experiment: Experiment
    backend: Physics
    reference: Reference | None


def prepare(path: Path) -> Prepared:
    experiment = load_experiment(path)
    backend = MujocoPhysics(experiment.actors, experiment.timestep_ns)
    reference = None
    if experiment.reference is not None:
        reference = read_reference(experiment.reference, backend.models)
    elif experiment.retargeter is not None:
        assert experiment.source is not None
        plugin = experiment.retargeter
        request = RetargetRequest(experiment.source, backend.models)
        candidate = retargeter(plugin)(request, dict(plugin.settings), experiment.file.parent)
        if not isinstance(candidate, Reference):
            raise ExperimentError("A retargeter must return a Reference")
        reference = parse_reference(candidate.serialize(backend.models), backend.models)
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
    }
    if isinstance(backend, MujocoPhysics):
        manifest["physics"] = backend.metadata

    with Recorder(directory, manifest) as recorder:
        verified_tick: int | None = None
        try:
            if reference_document is not None:
                write_json(directory / "reference.json", reference_document)
            initial = reference.at(0, backend.models) if reference is not None else {}
            state = backend.reset(initial)
            recorder.record_reset(state)
            verified_tick = state.tick
            for _, controller in groups:
                controller.reset(state)
            commands: dict[str, dict[str, Effort | Impedance]] = {}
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
                sample = state.tick % experiment.sample_every == 0 or state.tick == experiment.ticks
                recorder.record_step(step, commands, command_ticks, sample=sample)
                verified_tick = state.tick
                if publish is not None and sample:
                    publish(frame(state))
        except KeyboardInterrupt:
            return directory, recorder.finish("cancelled", verified_tick, "Interrupted")
        except Exception as error:
            result = recorder.finish("failed", verified_tick, str(error))
            return directory, result
        return directory, recorder.finish("completed", verified_tick)
