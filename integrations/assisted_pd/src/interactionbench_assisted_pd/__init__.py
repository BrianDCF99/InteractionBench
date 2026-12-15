"""Optional InteractionBench simulation `assisted-mujoco` for root-assisted PD tracking.

The built-in MuJoCo simulation has no root assistance and is unchanged by this package.
Selecting `assisted-mujoco` runs the same MuJoCo world, commands, contacts, and effort
receipts, and adds a reported world-frame wrench on each actor's floating root toward a
saved reference, plus optional partial gravity compensation. See the README.
"""

from .settings import DEFAULTS, AssistanceSettings, parse_settings, reference_path
from .simulation import (
    DISPLAY_LABEL,
    NAME,
    AssistedMujoco,
    AssistedMujocoSimulation,
    assisted_mujoco,
)

__all__ = [
    "DEFAULTS",
    "DISPLAY_LABEL",
    "NAME",
    "AssistanceSettings",
    "AssistedMujoco",
    "AssistedMujocoSimulation",
    "assisted_mujoco",
    "parse_settings",
    "reference_path",
]
