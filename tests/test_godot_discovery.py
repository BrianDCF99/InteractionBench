"""An installed Godot is resolved identically for the demo and registered viewers."""

from pathlib import Path

import pytest

from interactionbench import viewer
from interactionbench.api import InteractionBenchError


def _executable(tmp_path: Path) -> Path:
    binary = tmp_path / "Godot Tools" / "Godot.exe"
    binary.parent.mkdir()
    binary.write_bytes(b"executable test fixture")
    binary.chmod(0o755)
    return binary


def test_explicit_godot_path_with_spaces(tmp_path, monkeypatch):
    binary = _executable(tmp_path)
    monkeypatch.setenv("GODOT", str(binary))
    assert viewer.find_godot() == str(binary.absolute())


def test_invalid_explicit_godot_is_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("GODOT", str(tmp_path / "missing"))
    with pytest.raises(InteractionBenchError, match="GODOT does not name"):
        viewer.find_godot()


@pytest.mark.parametrize("command", ["godot", "godot4"])
def test_godot_on_path(tmp_path, monkeypatch, command):
    binary = _executable(tmp_path)
    monkeypatch.delenv("GODOT", raising=False)
    monkeypatch.setattr(
        viewer.shutil, "which", lambda name: str(binary) if name == command else None
    )
    assert viewer.find_godot() == str(binary.absolute())
