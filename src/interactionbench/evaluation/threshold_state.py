"""JSON-only validation for saved threshold state; catalogue readers need no scoring extras."""

import math
from typing import Any

KEYS = frozenset(
    {
        "skating.theta_m_s",
        "skating.near_ground_m",
        "floor.height_m",
        "contact.tolerance_cm",
        "f1.taus_m",
        "fall.rule_a.pelvis_z_m",
        "fall.rule_a.min_duration_s",
        "fall.rule_a.torso_force_n",
        "fall.rule_c.height_error_m",
        "fall.rule_c.rotation_error_rad",
        "fall.custom.pelvis_z_m",
        "fall.custom.min_duration_s",
        "fall.custom.torso_force_n",
    }
)
BASES = ("guess", "reported", "observed", "calibrated")
OPTIONAL_KEYS = frozenset({"large_angle.threshold_rad"})


def number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def origin(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("kind") not in ("default", "user"):
        return False
    return all(v is None or isinstance(v, str | bool) for v in value.values())


def problem(state: Any) -> str | None:
    if not isinstance(state, dict) or state.get("schema") != "evalkit.threshold-settings.v1":
        return "invalid threshold settings schema"
    if state.get("fall_rule") not in ("A", "C", "custom"):
        return "invalid selected fall rule"
    entries = state.get("entries")
    if not isinstance(entries, dict) or not KEYS <= set(entries) <= KEYS | OPTIONAL_KEYS:
        return "incomplete or unknown threshold entries"
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            return f"invalid threshold entry {key}"
        value = entry.get("value")
        valid = (value is None and key.startswith("fall.custom.")) or number(value)
        if key == "f1.taus_m":
            valid = (
                isinstance(value, list) and bool(value) and all(number(v) and v > 0 for v in value)
            )
        if key == "large_angle.threshold_rad":
            valid = value is not None and number(value) and value > 0
        if not valid:
            return f"invalid threshold value {key}"
        if entry.get("basis") not in BASES or not isinstance(entry.get("basis_source"), str):
            return f"invalid threshold basis {key}"
        if not isinstance(entry.get("unit"), str) or not origin(entry.get("origin")):
            return f"invalid threshold metadata {key}"
    if state["fall_rule"] == "custom" and any(
        entries[k]["value"] is None
        for k in ("fall.custom.pelvis_z_m", "fall.custom.min_duration_s")
    ):
        return "custom fall rule has no height or duration"
    if state.get("fall_rule_origin") is not None and not origin(state["fall_rule_origin"]):
        return "invalid fall-rule origin"
    basis = state.get("fall_rule_basis")
    if basis is not None and (
        not isinstance(basis, dict)
        or basis.get("basis") not in BASES
        or not isinstance(basis.get("source"), str)
    ):
        return "invalid fall-rule basis"
    file = state.get("file")
    if file is not None and (
        not isinstance(file, dict)
        or not isinstance(file.get("name"), str)
        or not (file.get("sha256") is None or isinstance(file["sha256"], str))
    ):
        return "invalid threshold-file identity"
    return None
