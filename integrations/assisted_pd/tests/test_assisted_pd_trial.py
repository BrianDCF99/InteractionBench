"""Whole trials with the built-in PD controller and the installed `assisted-mujoco` plugin."""

import math
from pathlib import Path

import pytest
from assisted_pd_fixtures import (
    CRATE_XML,
    TIMESTEP_NS,
    WALKER_XML,
    pose,
    still,
    write_model,
    write_reference,
)

from interactionbench.execution import execute, prepare
from interactionbench.files import file_hash, write_json
from interactionbench.outcomes import OutcomeReader
from interactionbench.setup import SETUP_SCHEMA

pytest.importorskip("mujoco")

TICKS = 150
EFFECTS = {
    "a/root_assistance",
    "b/root_assistance",
    "a/gravity_compensation/pelvis",
    "a/gravity_compensation/thigh",
    "b/gravity_compensation/hips",
    "b/gravity_compensation/arm",
}


def _setup(root: Path, *, setup_reference: str = "reference.json") -> Path:
    """Two actors on the floor with different embodiments and placements."""
    walker = write_model(root, "walker", WALKER_XML)
    crate = write_model(root, "crate", CRATE_XML)
    for name, lift in (("reference.json", 0.0), ("lifted.json", 0.05)):
        write_reference(
            root / name,
            [0, 200_000_000],
            {
                "a": (
                    walker,
                    [pose((0.0, 0.0, 0.54 + lift)), pose((0.1, 0.0, 0.56 + lift))],
                    [still(), still()],
                ),
                "b": (crate, [pose((0.0, 0.0, 0.11 + lift))] * 2, [still(), still()]),
            },
        )
    path = root / "setup.json"
    write_json(
        path,
        {
            "schema": SETUP_SCHEMA,
            "actors": {
                "a": {"model": "walker/walker.xml", "translation": [-1.0, 0.0, 0.0]},
                "b": {"model": "crate/crate.xml", "translation": [1.0, 0.5, 0.0]},
            },
            "reference": setup_reference,
            "controller": {"name": "pd", "settings": {"kp": 40, "kd": 3, "period_ticks": 1}},
            "simulation": {
                "name": "assisted-mujoco",
                "timestep_ns": TIMESTEP_NS,
                "ticks": TICKS,
                "sample_every": 10,
                "settings": {"reference": "reference.json", "gravity_compensation_fraction": 0.5},
            },
        },
    )
    return path


def test_pd_trial_records_identity_and_every_applied_wrench(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "assisted")
    assert result["status"] == "completed"
    assert result["last_verified_tick"] == TICKS
    reader = OutcomeReader(outcome)
    manifest, _ = reader.metadata()

    plugins = manifest["plugins"]
    assert plugins["simulation"]["name"] == "assisted-mujoco"
    assert plugins["simulation"]["builtin"] is False
    assert plugins["controller"]["name"] == "pd" and plugins["controller"]["builtin"] is True
    # The PD gains stay explicit in the setup and in the controller provenance.
    assert manifest["controllers"] == [
        {"actors": ["a", "b"], "provenance": {"kp": 40.0, "kd": 3.0, "period_ticks": 1}}
    ]
    simulation = manifest["simulation"]
    assert simulation["capabilities"] == {
        "effort_receipts": "per_tick",
        "contact_observation": "solver_step",
        "external_effects": "per_tick",
    }
    assistance = simulation["assistance"]
    assert assistance["display_label"] == "Assisted PD"
    assert assistance["autonomous_balance"] is False
    # The simulation's reference is the trial's reference, byte for byte and by motion.
    assert assistance["reference"]["sha256"] == file_hash(tmp_path / "reference.json")
    assert assistance["reference"]["document_sha256"] == manifest["reference_sha256"]
    assert assistance["reference"]["motion_sha256"] == manifest["reference_motion_sha256"]
    assert assistance["settings"]["gravity_compensation_fraction"] == 0.5
    assert assistance["settings"]["root_translation_kp"] == 7000.0

    rows = list(reader.intervals())
    assert len(rows) == TICKS + 1
    assert rows[0]["effects"] == []
    for row in rows[1:]:
        effects = {effect["effect_id"]: effect for effect in row["effects"]}
        assert set(effects) == EFFECTS
        for effect in effects.values():
            assert effect["kind"] == "prescribed_wrench" and effect["active"] is True
            values = effect["force"] + effect["torque"] + effect["point"]
            assert len(values) == 9 and all(math.isfinite(value) for value in values)
        root = effects["a/root_assistance"]
        assert root["body"] == "pelvis" and effects["b/root_assistance"]["body"] == "hips"
        assert root["detail"]["tick"] == row["tick"] - 1
        assert root["detail"]["reference_time_ns"] == (row["tick"] - 1) * TIMESTEP_NS
        assert math.hypot(*root["force"]) <= 1500.0 + 1e-9
        assert set(row["efforts"]) == {"a", "b"}
        assert set(row["efforts"]["a"]) == {"hip"} and set(row["efforts"]["b"]) == {"shoulder"}
    assert sum(bool(row["contacts"]) for row in rows[1:]) >= TICKS // 2


def test_a_setup_whose_reference_differs_fails_at_reset(tmp_path: Path) -> None:
    path = _setup(tmp_path, setup_reference="lifted.json")
    with prepare(path) as prepared:
        _, result = execute(prepared, "mismatched")
    assert result["status"] == "failed"
    assert result["last_verified_tick"] is None
    assert "differs from the assistance reference" in result["reason"]
