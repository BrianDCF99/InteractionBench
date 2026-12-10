"""Catalog of saved Outcomes and their evaluations under configured run folders.

The catalog maps every Outcome found below the configured roots to an opaque, stable ID: a digest
of the root's resolved location and the Outcome's folder relative to it. URLs never carry file
system paths, the order of `--runs` options does not change an ID, and two Outcomes that recorded
the same run ID in different folders (for example `gmr/runs/pd` and `omni/runs/pd`) always have
different IDs.

It is rescanned on every listing: new trials appear as soon as their attempt receipt exists, and
nothing is written to the run folders to list them. Classification results are cached by the
size and modification time of `run.sqlite3` and `attempt.json`.

Safety: scanning never follows symbolic links, never descends into an Outcome's own folders and
skips the derived folders (`evaluations`, `replay`). Before every read the Outcome's folder is
checked again: it must still be a real folder (not a link) resolving inside its root, and its
markers must be regular files, so a folder swapped for a link after the scan is never read. A
folder that disappears or cannot be read while it is listed is reported as `unreadable` instead of
breaking the listing.

Depth: Outcomes are found up to `max_depth` folders below a root (default 8, enough for
study/session/controller/runs/<id> layouts). Folders below that depth are not searched, and the
listing says so (`truncated`) instead of silently omitting runs.
"""

import hashlib
import os
import stat
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..api import InteractionBenchError
from ..outcomes import ATTEMPT_FILE, OUTCOME_FILE
from . import artifacts
from .context import outcome_summary

DEFAULT_MAX_DEPTH = 8
REFERENCE_FILE = "reference.json"
SKIP = {"evaluations", "replay", "scene", "__pycache__", "node_modules"}


@dataclass(frozen=True)
class Root:
    index: int
    path: Path
    label: str


@dataclass(frozen=True)
class Entry:
    run_key: str
    root: Root
    directory: Path

    @property
    def relative(self) -> str:
        return self.directory.relative_to(self.root.path).as_posix()


@dataclass
class ScanResult:
    entries: list[Entry] = field(default_factory=list)
    truncated: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


def validate_roots(paths: Iterable[Path]) -> list[Root]:
    """Resolve and check configured run folders: each must be an existing folder, listed once,
    and not inside another listed folder (which would list its Outcomes twice)."""
    roots: list[Root] = []
    seen: list[Path] = []
    for index, given in enumerate(paths):
        path = Path(given).expanduser()
        if not path.is_dir():
            raise InteractionBenchError(f"Run folder does not exist: {path}")
        resolved = path.resolve()
        for other in seen:
            if resolved == other:
                raise InteractionBenchError(f"Run folder listed twice: {path}")
            if resolved.is_relative_to(other) or other.is_relative_to(resolved):
                raise InteractionBenchError(
                    f"Run folders overlap: {path} and {other} (list the outer folder only)"
                )
        seen.append(resolved)
        name = resolved.name or "runs"
        roots.append(Root(index, resolved, name))
    if not roots:
        raise InteractionBenchError("Give at least one --runs folder")
    labels = [root.label for root in roots]
    return [
        Root(
            r.index, r.path, f"{r.label} ({r.index + 1})" if labels.count(r.label) > 1 else r.label
        )
        for r in roots
    ]


def run_key(root: Root, directory: Path) -> str:
    relative = directory.relative_to(root.path).as_posix()
    return "r" + hashlib.sha256(f"{root.path}\0{relative}".encode()).hexdigest()[:24]


def _regular(path: Path) -> bool:
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode)


def _real_folder(path: Path) -> bool:
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return stat.S_ISDIR(mode)


# Every file of an Outcome that a reader opens. Each one that exists must be a regular file, never
# a link (or anything else), whichever of them makes the folder an Outcome.
MARKERS = (
    OUTCOME_FILE,
    ATTEMPT_FILE,
    REFERENCE_FILE,
    f"{OUTCOME_FILE}-wal",
    f"{OUTCOME_FILE}-shm",
    f"{OUTCOME_FILE}-journal",
)


def _present(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True  # unreadable: present, and checked (and refused) below
    return True


def unsafe_markers(folder: Path) -> list[str]:
    """The Outcome files of `folder` that exist but are not regular files (links included)."""
    return [name for name in MARKERS if _present(folder / name) and not _regular(folder / name)]


def is_outcome(folder: Path) -> bool:
    """A folder with a regular (not linked) `run.sqlite3` or `attempt.json`, none of whose
    Outcome files (`MARKERS`) is a link or anything but a regular file."""
    if not (_regular(folder / OUTCOME_FILE) or _regular(folder / ATTEMPT_FILE)):
        return False
    return not unsafe_markers(folder)


def _rejected(root: Root, folder: Path) -> dict[str, Any] | None:
    """The listing note of a folder that looks like an Outcome but has an unsafe Outcome file."""
    if not any(_present(folder / name) for name in (OUTCOME_FILE, ATTEMPT_FILE)):
        return None
    unsafe = unsafe_markers(folder)
    if not unsafe:
        return None
    return {
        "root": root.label,
        "folder": folder.relative_to(root.path).as_posix(),
        "reason": f"not read: {', '.join(unsafe)} must be regular files, not links",
    }


def scan(roots: Iterable[Root], max_depth: int = DEFAULT_MAX_DEPTH) -> ScanResult:
    result = ScanResult()
    for root in roots:
        if is_outcome(root.path):
            result.entries.append(Entry(run_key(root, root.path), root, root.path))
            continue
        note = _rejected(root, root.path)
        if note is not None:
            result.rejected.append(note)
            continue
        pending = [(root.path, 0)]
        while pending:
            folder, depth = pending.pop()
            try:
                children = sorted(folder.iterdir())
            except OSError:
                continue
            for child in children:
                if child.name.startswith(".") or not _real_folder(child):
                    continue
                # An Outcome is listed whatever its folder is called (a run ID may be `scene`);
                # the derived and asset folder names are only never searched below.
                if is_outcome(child):
                    result.entries.append(Entry(run_key(root, child), root, child))
                elif (note := _rejected(root, child)) is not None:
                    result.rejected.append(note)
                elif child.name in SKIP:
                    continue
                elif depth + 1 < max_depth:
                    pending.append((child, depth + 1))
                else:
                    result.truncated.append(
                        {"root": root.label, "folder": child.relative_to(root.path).as_posix()}
                    )
    result.entries.sort(key=lambda e: (e.root.index, e.relative))
    return result


class Catalog:
    """Outcomes and evaluations below the configured roots (thread safe)."""

    def __init__(self, roots: Iterable[Path], max_depth: int = DEFAULT_MAX_DEPTH):
        if max_depth < 1:
            raise InteractionBenchError("The discovery depth must be at least 1")
        self.roots = validate_roots(roots)
        self.max_depth = max_depth
        self.verifier = artifacts.OutputVerifier()
        self._lock = threading.Lock()
        self._summaries: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self._entries: dict[str, Entry] = {}
        self.truncated: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []

    def entries(self) -> list[Entry]:
        found = scan(self.roots, self.max_depth)
        with self._lock:
            self._entries = {entry.run_key: entry for entry in found.entries}
            self.truncated = found.truncated
            self.rejected = found.rejected
        return found.entries

    def entry(self, key: str) -> Entry | None:
        """The Outcome with this ID, revalidated (see the module docstring); None if unknown."""
        with self._lock:
            known = self._entries.get(key)
        if known is None:
            known = next((e for e in self.entries() if e.run_key == key), None)
        if known is None or not self.valid(known):
            return None
        return known

    def valid(self, entry: Entry) -> bool:
        """The Outcome's folder is still a real folder inside its root with a real marker."""
        if entry.directory != entry.root.path:
            # Every folder from the root down must be a real folder, never a link.
            path = entry.root.path
            for part in entry.directory.relative_to(entry.root.path).parts:
                path = path / part
                if not _real_folder(path):
                    return False
        try:
            if not entry.directory.resolve(strict=True).is_relative_to(entry.root.path):
                return False
        except OSError:
            return False
        return is_outcome(entry.directory)

    def _stamp(self, entry: Entry) -> tuple[Any, ...]:
        stamps: list[Any] = []
        for name in (OUTCOME_FILE, ATTEMPT_FILE, f"{OUTCOME_FILE}-wal"):
            try:
                info = os.lstat(entry.directory / name)
                stamps.append((info.st_mtime_ns, info.st_size))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def summary(self, entry: Entry) -> dict[str, Any]:
        if not self.valid(entry):
            return {"classification": "unreadable", "reason": "the folder changed or vanished"}
        key = self._stamp(entry)
        with self._lock:
            cached = self._summaries.get(entry.run_key)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            summary = outcome_summary(entry.directory)
        except (InteractionBenchError, OSError, ValueError) as error:
            summary = {"classification": "unreadable", "reason": str(error)}
        except Exception as error:  # noqa: BLE001 - one damaged database never breaks the list
            summary = {"classification": "unreadable", "reason": f"{type(error).__name__}: {error}"}
        with self._lock:
            self._summaries[entry.run_key] = (key, summary)
        return summary

    def evaluations(self, entry: Entry) -> list[dict[str, Any]]:
        """Every result of the Outcome; one whose record is damaged is listed as `invalid` with
        its problems (and nothing read from it), never breaking the list."""
        if not self.valid(entry):
            return []
        found = []
        for folder, record, damage in artifacts.scan_results(entry.directory):
            if record is None:
                found.append(_damaged_row(evaluation_key(entry, folder.name), damage))
                continue
            status = record.get("status")
            problems = self.verifier.problems(folder, record) if status == "completed" else []
            results = record.get("results") or {}
            found.append(
                {
                    "evaluation_key": evaluation_key(entry, folder.name),
                    "name": record.get("name"),
                    "evaluation_id": record.get("evaluation_id"),
                    "status": "invalid" if problems else status,
                    "reason": "; ".join(problems) if problems else record.get("reason"),
                    "started_at": record.get("started_at"),
                    "finished_at": record.get("finished_at"),
                    "duration_s": record.get("duration_s"),
                    "clip": (record.get("outcome") or {}).get("clip"),
                    "method": (record.get("outcome") or {}).get("method"),
                    "scenario": results.get("scenario"),
                    "physics": results.get("physics"),
                    "viewer": results.get("viewer"),
                    "frames": results.get("frames"),
                    "curves": results.get("curves"),
                    "outputs": sorted((record.get("outputs") or {}).keys()),
                }
            )
        return found

    def evaluation_folder(self, entry: Entry, key: str) -> tuple[Path, dict[str, Any]] | None:
        """The result with this key when its record is sound; None otherwise."""
        found = self.find_evaluation(entry, key)
        if found is None or found[1] is None:
            return None
        return found[0], found[1]

    def find_evaluation(
        self, entry: Entry, key: str
    ) -> tuple[Path, dict[str, Any] | None, list[str]] | None:
        """(folder, record or None, record problems) of the result with this key."""
        if not self.valid(entry):
            return None
        for folder, record, damage in artifacts.scan_results(entry.directory):
            if evaluation_key(entry, folder.name) == key:
                return folder, record, damage
        return None


def _damaged_row(key: str, problems: list[str]) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(
        (
            "name", "evaluation_id", "started_at", "finished_at", "duration_s", "clip", "method",
            "scenario", "physics", "viewer", "frames", "curves",
        )
    )  # fmt: skip
    row.update(
        evaluation_key=key,
        status="invalid",
        reason="the evaluation record is damaged: " + "; ".join(problems),
        outputs=[],
    )
    return row


def evaluation_key(entry: Entry, folder: str) -> str:
    return "e" + hashlib.sha256(f"{entry.run_key}\0{folder}".encode()).hexdigest()[:24]
