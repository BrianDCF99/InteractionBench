"""Validated `simulation.settings` of the `assisted-mujoco` simulation.

`reference` is required: the setup-relative path of a saved
`interactionbench.reference.v1` JSON file inside the setup folder. Every other key is
optional and takes the default below; the effective values are recorded in the
simulation metadata. Numbers must be finite JSON numbers (booleans are rejected). Gains
are nonnegative, norm limits are positive, and the gravity compensation fraction is
between 0 and 1. Unknown keys are rejected.

| Key | Default | Unit |
| --- | --- | --- |
| `root_translation_kp` | 7000 | N/m |
| `root_translation_kd` | 1000 | N s/m |
| `root_rotation_kp` | 2000 | N m/rad |
| `root_rotation_kd` | 80 | N m s/rad |
| `root_force_limit_n` | 1500 | N (Euclidean norm of the root force) |
| `root_torque_limit_nm` | 250 | N m (Euclidean norm of the root torque) |
| `gravity_compensation_fraction` | 0.5 | share of each body's weight offset |
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from interactionbench.api import InteractionBenchError
from interactionbench.files import asset_path, fields

LABEL = "assisted-mujoco settings"
DEFAULTS: Mapping[str, float] = MappingProxyType(
    {
        "root_translation_kp": 7000.0,
        "root_translation_kd": 1000.0,
        "root_rotation_kp": 2000.0,
        "root_rotation_kd": 80.0,
        "root_force_limit_n": 1500.0,
        "root_torque_limit_nm": 250.0,
        "gravity_compensation_fraction": 0.5,
    }
)
GAINS = ("root_translation_kp", "root_translation_kd", "root_rotation_kp", "root_rotation_kd")
LIMITS = ("root_force_limit_n", "root_torque_limit_nm")
# Motion is only ever read from saved reference JSON; no pickled or archived format.
REFERENCE_SUFFIX = ".json"


@dataclass(frozen=True)
class AssistanceSettings:
    """Effective assistance settings. `reference` is the path exactly as written."""

    reference: str
    root_translation_kp: float
    root_translation_kd: float
    root_rotation_kp: float
    root_rotation_kd: float
    root_force_limit_n: float
    root_torque_limit_nm: float
    gravity_compensation_fraction: float

    @property
    def root_assistance(self) -> bool:
        """Whether any root gain is positive, so a root wrench is applied each interval."""
        return max(self.gains().values()) > 0.0

    @property
    def gravity_compensation(self) -> bool:
        return self.gravity_compensation_fraction > 0.0

    def gains(self) -> dict[str, float]:
        return {
            "root_translation_kp": self.root_translation_kp,
            "root_translation_kd": self.root_translation_kd,
            "root_rotation_kp": self.root_rotation_kp,
            "root_rotation_kd": self.root_rotation_kd,
        }

    def document(self) -> dict[str, Any]:
        """Every effective setting, including the defaults that were not written."""
        return {
            "reference": self.reference,
            **self.gains(),
            "root_force_limit_n": self.root_force_limit_n,
            "root_torque_limit_nm": self.root_torque_limit_nm,
            "gravity_compensation_fraction": self.gravity_compensation_fraction,
        }


def _number(settings: dict[str, Any], name: str) -> float:
    value = settings.get(name, DEFAULTS[name])
    label = f"{LABEL}: {name}"
    if type(value) not in (int, float):
        raise InteractionBenchError(f"{label} must be a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as error:
        raise InteractionBenchError(f"{label} must be a finite number") from error
    if not math.isfinite(number):
        raise InteractionBenchError(f"{label} must be a finite number")
    return number


def parse_settings(settings: Any) -> AssistanceSettings:
    """Validate the whole settings object before any engine or file is touched."""
    fields(settings, LABEL, required=("reference",), optional=tuple(DEFAULTS))
    reference = settings["reference"]
    if not isinstance(reference, str) or not reference:
        raise InteractionBenchError(f"{LABEL}: reference must be a nonempty relative path")
    values = {name: _number(settings, name) for name in DEFAULTS}
    for name in GAINS:
        if values[name] < 0.0:
            raise InteractionBenchError(f"{LABEL}: {name} must be nonnegative")
    for name in LIMITS:
        if values[name] <= 0.0:
            raise InteractionBenchError(f"{LABEL}: {name} must be positive")
    fraction = values["gravity_compensation_fraction"]
    if not 0.0 <= fraction <= 1.0:
        raise InteractionBenchError(
            f"{LABEL}: gravity_compensation_fraction must be between 0 and 1"
        )
    return AssistanceSettings(
        reference=reference,
        root_translation_kp=values["root_translation_kp"],
        root_translation_kd=values["root_translation_kd"],
        root_rotation_kp=values["root_rotation_kp"],
        root_rotation_kd=values["root_rotation_kd"],
        root_force_limit_n=values["root_force_limit_n"],
        root_torque_limit_nm=values["root_torque_limit_nm"],
        gravity_compensation_fraction=fraction,
    )


def reference_path(root: Path, value: str) -> Path:
    """The saved reference file named by `value`, confined to the setup folder `root`.

    Absolute paths, paths that leave the folder (including through `..` or a symbolic
    link), missing files, and anything other than a `.json` file are rejected.
    """
    label = f"{LABEL}: reference"
    folder = Path(root).resolve()
    if Path(value).suffix.lower() != REFERENCE_SUFFIX:
        raise InteractionBenchError(
            f"{label} must name a saved interactionbench.reference.v1 JSON file, not {value!r}"
        )
    path = asset_path(folder, value, label)
    if path.suffix.lower() != REFERENCE_SUFFIX:
        raise InteractionBenchError(f"{label} {value!r} resolves to a file that is not JSON")
    if not path.is_file():
        raise InteractionBenchError(f"{label} does not exist: {value}")
    return path
