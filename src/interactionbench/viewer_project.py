"""The Godot pose viewer project shipped with the package, and a writable copy for launching it.

The project files (`viewer.gd`, `avatar.gd`, `viewer.tscn`, `project.godot`) are package data, so
installed wheels can open live streams and replays without a repository checkout. Godot writes an
import cache (`.godot/`) into the project folder it runs, so viewers launch a verified copy in a
per-user cache folder instead of the installed package directory.
"""

import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .api import InteractionBenchError
from .files import publish_directory
from .locks import file_lock

PROJECT_FILES = ("project.godot", "viewer.tscn", "viewer.gd", "avatar.gd")
CACHE_ENVIRONMENT = "INTERACTIONBENCH_CACHE_DIR"
LOCK_TIMEOUT_S = 120.0


def project_dir() -> Path:
    """The packaged Godot project folder (read only)."""
    folder = Path(__file__).resolve().parent / "godot"
    missing = [name for name in PROJECT_FILES if not (folder / name).is_file()]
    if missing:
        raise InteractionBenchError(
            f"The installed Godot viewer project lacks {', '.join(missing)}"
        )
    return folder


def project_digest(folder: Path | None = None) -> str:
    """SHA-256 over the project files' names and bytes, in a fixed order."""
    root = folder if folder is not None else project_dir()
    digest = hashlib.sha256()
    for name in PROJECT_FILES:
        data = (root / name).read_bytes()
        digest.update(f"{name}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def cache_root() -> Path:
    """The per-user cache folder, absolute: INTERACTIONBENCH_CACHE_DIR (a relative value is taken
    relative to the current folder when this is called, before any program changes folder), else
    the platform's user cache."""
    configured = os.environ.get(CACHE_ENVIRONMENT)
    if configured:
        return Path(configured).expanduser().resolve()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (
            (Path(base) if base else Path.home() / "AppData" / "Local") / "interactionbench"
        ).resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Caches" / "interactionbench").resolve()
    base = os.environ.get("XDG_CACHE_HOME")
    return ((Path(base) if base else Path.home() / ".cache") / "interactionbench").resolve()


def prepared_project(root: Path | None = None) -> Path:
    """An absolute path to a writable copy of the packaged project, named by its digest and reused
    while it matches.

    The copy is assembled in a hidden staging folder and published with an atomic rename that never
    replaces anything, under an operating-system lock: concurrent launches build it once, and a
    valid copy another process may be running is never deleted. Only a copy whose project files no
    longer match their digest (damaged) is moved aside and rebuilt.
    """
    source = project_dir()
    digest = project_digest(source)
    parent = (
        Path(root).expanduser().resolve() if root is not None else cache_root()
    ) / "godot-viewer"
    target = parent / digest[:16]
    if _matches(target, digest):
        return target
    parent.mkdir(parents=True, exist_ok=True)
    with file_lock(parent / f".{digest[:16]}.lock", LOCK_TIMEOUT_S, "Another viewer launch"):
        if _matches(target, digest):
            return target
        if target.exists() or target.is_symlink():
            _retire(target)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))
        try:
            for name in PROJECT_FILES:
                shutil.copyfile(source / name, staging / name)
            publish_directory(staging, target)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    return target


def _retire(folder: Path) -> None:
    """Move a damaged copy aside (a running viewer keeps its open files) and delete it."""
    if folder.is_symlink() or not folder.is_dir():
        folder.unlink()
        return
    aside = folder.with_name(f".{folder.name}-damaged-{os.getpid()}-{time.monotonic_ns()}")
    os.replace(folder, aside)
    shutil.rmtree(aside, ignore_errors=True)


def _matches(folder: Path, digest: str) -> bool:
    if folder.is_symlink() or not folder.is_dir():
        return False
    try:
        return project_digest(folder) == digest
    except OSError:
        return False
