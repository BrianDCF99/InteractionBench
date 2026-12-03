"""Constants and checks shared by the salsa controller and simulation.

`bullet_scene.py` runs inside the Python 3.7 container and must not import this
module; it carries its own copies of the wire-level constants.
"""

from __future__ import annotations

from typing import Any

from interactionbench.api import InteractionBenchError

ACTORS = ("player1", "player2")
TIMESTEP_NS = 33_333_333
JOINTS = 20
OBSERVATION_SIZE = 1830
SENSORS = ("policy_observation", "reference_orientation")
GRASP_CONSTRAINTS = 7
UPSTREAM_COMMIT = "2907ea577faf5de847dffe236dae265dab046ccc"


def check_actor_model(actor: str, model: Any) -> int:
    """Each salsa actor is a floating base with twenty spherical joints."""
    count = len(model.joints)
    if count != JOINTS or model.nq != 7 + 4 * count or model.nv != 6 + 3 * count:
        raise InteractionBenchError(
            f"{actor} model must have {JOINTS} spherical joints on a floating base"
        )
    return count
