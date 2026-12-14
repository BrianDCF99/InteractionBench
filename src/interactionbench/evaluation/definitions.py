"""Effective scoring definitions retained beside reports and included in results exports."""

import json
from pathlib import Path
from typing import Any

from . import artifacts


def scenario_document(raw: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    """Represent a resolved Scenario in its runnable YAML schema, including catalogue overrides."""
    doc = dict(raw)
    for key in ("name", "tuned", "expect_contact", "contact_pairs", "success"):
        if key in resolved:
            doc[key] = resolved[key]
    doc["trigger"] = {
        key: resolved[key]
        for key in ("tau_m", "k_frames", "margin_m", "hysteresis", "k_end_frames")
        if key in resolved
    }
    doc["phases"] = {"hold_trim_frac": resolved["hold_trim_frac"]}
    doc["torso_box"] = {
        "depth_m": resolved["torso_depth_m"],
        "margin_m": resolved["torso_margin_m"],
    }
    doc["metric_scope"] = {
        "whole_clip": resolved["whole_clip_metrics"],
        "in_window": resolved["in_window_metrics"],
    }
    doc["sanity"] = {
        "forbidden_pairs": resolved["forbidden_pairs"],
        "tau_m": resolved["forbidden_tau_m"],
    }
    doc["basis"] = resolved.get("basis", doc.get("basis", {}))
    return doc


def normalization(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Actual fixed height ratios and their estimation sources, by evaluated keypoint profile."""
    fields = (
        "height_ratio_robot_over_human",
        "height_ratio_source",
        "height_ratio_estimated_from_this_clip",
    )
    return {
        str(record.get("keypoint_profile")): {
            key: (record.get("result", {}).get("meta") or {}).get(key) for key in fields
        }
        for record in records
    }


def thresholds_yaml(state: dict[str, Any] | None) -> str | None:
    """A runnable thresholds configuration freezing the scored values and stated bases."""
    import yaml

    if state is None:
        return None
    values = {
        key: {"value": entry["value"], "basis": entry["basis"], "source": entry["basis_source"]}
        for key, entry in state["entries"].items()
        if not key.startswith("fall.custom.")
        or state["fall_rule"] == "custom"
        and (entry["value"] is not None or key.endswith("torso_force_n"))
    }
    return yaml.safe_dump(
        {"thresholds_version": 1, "fall_rule": state["fall_rule"], "values": values},
        sort_keys=False,
    )


def saved_settings(folder: Path, results: dict[str, Any]) -> dict[str, Any]:
    """Read only contained, already verified evaluation inputs; never substitute packaged
    defaults."""
    import yaml

    from evalkit.schemas import check_records

    def text(name: str) -> str | None:
        path = artifacts.contained_file(folder, name)
        return path.read_text(encoding="utf-8") if path is not None else None

    scenario = text("inputs/scenario.yaml")
    resolved = text("inputs/scenario-resolved.json")
    if scenario is not None and resolved is not None:
        scenario = yaml.safe_dump(
            scenario_document(yaml.safe_load(scenario), json.loads(resolved)), sort_keys=False
        )
    return {
        "schema": "interactionbench.scored-settings.v1",
        "scenario_yaml": scenario,
        "robot_yaml": text("inputs/robot.yaml"),
        "options": results.get("options", {}),
        "profiles": results.get("profiles", []),
        "metrics": results.get("metrics", []),
        "thresholds": results.get("thresholds"),
        "thresholds_yaml": thresholds_yaml(results.get("thresholds")),
        "normalization": normalization(check_records(json.loads(text("report.json") or "[]"))),
    }
