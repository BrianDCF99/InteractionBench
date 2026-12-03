"""Atomic file and directory publication helpers. No simulation engine is needed."""

import errno
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from interactionbench import files
from interactionbench.files import publish_directory, read_json, replace_json, write_json


def _leftovers(folder: Path, name: str) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(f".{name}."))


# ---------------------------------------------------------------------------
# replace_json
# ---------------------------------------------------------------------------


def test_replace_json_replaces_the_whole_document(tmp_path: Path) -> None:
    path = tmp_path / "attempt.json"
    write_json(path, {"status": "running"})
    replace_json(path, {"status": "completed", "tick": 3})
    assert read_json(path) == {"status": "completed", "tick": 3}
    assert _leftovers(tmp_path, path.name) == []


@pytest.mark.parametrize("failure", [OSError(errno.EXDEV, "replace failed"), KeyboardInterrupt()])
def test_replace_json_removes_its_temporary_file_when_replacing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    path = tmp_path / "attempt.json"
    write_json(path, {"status": "running"})

    def refuse(source: Any, target: Any) -> None:
        assert Path(source).is_file(), "the complete document is written before replacing"
        raise failure

    monkeypatch.setattr(files.os, "replace", refuse)
    with pytest.raises(type(failure)) as raised:
        replace_json(path, {"status": "completed"})
    assert raised.value is failure, "the original error propagates unchanged"
    monkeypatch.undo()
    assert read_json(path) == {"status": "running"}
    assert _leftovers(tmp_path, path.name) == []


def test_replace_json_removes_its_temporary_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attempt.json"
    write_json(path, {"status": "running"})
    real = tempfile.NamedTemporaryFile

    def full_disk(*args: Any, **kwargs: Any) -> Any:
        stream = real(*args, **kwargs)

        def write(data: str) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        stream.write = write
        return stream

    monkeypatch.setattr(files.tempfile, "NamedTemporaryFile", full_disk)
    with pytest.raises(OSError, match="No space left"):
        replace_json(path, {"status": "completed"})
    monkeypatch.undo()
    assert read_json(path) == {"status": "running"}
    assert _leftovers(tmp_path, path.name) == []


def test_a_failing_cleanup_does_not_mask_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attempt.json"
    write_json(path, {"status": "running"})
    original = OSError(errno.EIO, "replace failed")

    def refuse(source: Any, target: Any) -> None:
        raise original

    def stuck(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(errno.EACCES, "cannot remove")

    monkeypatch.setattr(files.os, "replace", refuse)
    monkeypatch.setattr(Path, "unlink", stuck)
    with pytest.raises(OSError) as raised:
        replace_json(path, {"status": "completed"})
    monkeypatch.undo()
    assert raised.value is original
    assert any("also failed" in note for note in getattr(original, "__notes__", []))
    for name in _leftovers(tmp_path, path.name):
        (tmp_path / name).unlink()


# ---------------------------------------------------------------------------
# publish_directory
# ---------------------------------------------------------------------------


def _staged(parent: Path) -> Path:
    staging = parent / ".clip.partial"
    staging.mkdir()
    (staging / "joint-motion.json").write_text("{}", encoding="utf-8")
    return staging


def test_publish_directory_renames_a_complete_directory(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    destination = tmp_path / "clip"
    publish_directory(staging, destination)
    assert not staging.exists()
    assert sorted(p.name for p in destination.iterdir()) == ["joint-motion.json"]


def test_publish_directory_never_replaces_an_empty_directory_that_appeared(tmp_path: Path) -> None:
    """A plain POSIX rename would silently replace an empty destination directory."""
    staging = _staged(tmp_path)
    destination = tmp_path / "clip"
    destination.mkdir()  # another process created it after any earlier existence check
    marker = os.stat(destination)
    with pytest.raises(FileExistsError):
        publish_directory(staging, destination)
    assert list(destination.iterdir()) == [], "the other owner's directory is untouched"
    assert os.stat(destination).st_ino == marker.st_ino
    assert sorted(p.name for p in staging.iterdir()) == ["joint-motion.json"]


def test_publish_directory_never_replaces_a_file(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    destination = tmp_path / "clip"
    destination.write_text("someone else's", encoding="utf-8")
    with pytest.raises(FileExistsError):
        publish_directory(staging, destination)
    assert destination.read_text(encoding="utf-8") == "someone else's"
    assert staging.is_dir()


def test_publish_directory_refuses_platforms_without_a_no_replace_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = _staged(tmp_path)
    destination = tmp_path / "clip"
    monkeypatch.setattr(files, "sys", SimpleNamespace(platform="plan9"))
    with pytest.raises(OSError, match="not supported on plan9") as raised:
        publish_directory(staging, destination)
    assert raised.value.errno == errno.ENOSYS
    assert not destination.exists() and staging.is_dir()
