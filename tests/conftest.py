"""Build a small MuJoCo setup for testing control, outcomes, and viewing."""

from pathlib import Path
from typing import Any

import pytest
from core_fixtures import HINGE_XML

from interactionbench.files import directory_hash, write_json
from interactionbench.reference import REFERENCE_SCHEMA
from interactionbench.setup import SETUP_SCHEMA


@pytest.fixture
def setup_file(tmp_path: Path) -> Path:
    root = tmp_path / "joint_models"
    model = root / "model" / "joint_model.xml"
    model.parent.mkdir(parents=True)
    model.write_text(HINGE_XML, encoding="utf-8")
    fingerprint = directory_hash(model)
    positions = {"a": [0, 0.65, 0], "b": [0, -0.65, 0]}
    write_json(
        root / "reference.json",
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": [0, 500_000_000, 2_000_000_000],
            "actors": {
                name: {
                    "model_sha256": fingerprint,
                    "qpos": [[point] for point in track],
                    "qvel": [[0], [0], [0]],
                }
                for name, track in positions.items()
            },
        },
    )

    path = root / "setup.json"
    write_json(
        path,
        {
            "schema": SETUP_SCHEMA,
            "actors": {
                "a": {"model": "model/joint_model.xml", "translation": [-0.5, 0, 0]},
                "b": {"model": "model/joint_model.xml", "translation": [0.5, 0, 0]},
            },
            "reference": "reference.json",
            "controller": {"name": "pd", "settings": {"kp": 27, "kd": 3, "period_ticks": 3}},
            "simulation": {"timestep_ns": 2_000_000, "ticks": 1_000, "sample_every": 10},
        },
    )
    return path


@pytest.fixture
def mock_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let tests that monkeypatch plugin factories run without installed entry points."""

    def identity(group: str, name: str) -> dict[str, Any]:
        return {"name": name, "builtin": False, "mocked": True, "group": group}

    monkeypatch.setattr("interactionbench.execution.plugin_identity", identity)
