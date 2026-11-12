"""Worked examples of the two installed plugin interfaces."""

from pathlib import Path
from typing import Any

from interactionbench.api import (
    Commands,
    ControllerContext,
    ExperimentError,
    Impedance,
    Observation,
    RetargetRequest,
    SceneState,
)
from interactionbench.files import fields, read_json
from interactionbench.reference import REFERENCE_SCHEMA, Reference, parse_reference


class Centering:
    """Bring each observed joint back to its model's default angle."""

    period_ticks = 4

    def __init__(self, context: ControllerContext, settings: dict[str, Any]):
        fields(settings, "centering settings", required=())
        self.models = {name: context.models[name] for name in context.actor_ids}

    def reset(self, state: SceneState) -> None:
        """No state carries between episodes."""

    def step(self, observation: Observation) -> Commands:
        return {
            actor: {
                joint.name: Impedance(model.default_configuration[joint.qpos_index], 0.0, 16, 2)
                for joint in model.joints
            }
            for actor, model in self.models.items()
        }


def named_angles(request: RetargetRequest, settings: dict[str, Any], root: Path) -> Reference:
    """Map an analytic joint-angle file into each target model's coordinate order."""
    fields(settings, "named_angles settings", required=())
    source = fields(read_json(request.source), "angle source", required=("times_ns", "actors"))
    actors = fields(source["actors"], "source actors", required=request.models)
    tracks = {}
    for actor, model in request.models.items():
        samples = actors[actor]
        if not isinstance(samples, list):
            raise ExperimentError(f"{actor} must provide an array of poses")
        position = []
        for pose in samples:
            row = fields(pose, "joint sample", required=[joint.name for joint in model.joints])
            values = list(model.default_configuration)
            for joint in model.joints:
                values[joint.qpos_index] = row[joint.name]
            position.append(values)
        tracks[actor] = {
            "model_sha256": model.fingerprint,
            "qpos": position,
            "qvel": [[0.0] * model.nv for _ in position],
        }
    return parse_reference(
        {"schema": REFERENCE_SCHEMA, "times_ns": source["times_ns"], "actors": tracks},
        request.models,
    )
