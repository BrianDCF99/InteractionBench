"""Hand a finished live view over to the trial's saved replay.

After a trial finalizes, `deliver_replay()` exports the Outcome's sampled frames once into
`<outcome>/replay/replay.json` (with `replay.assets/` when the trial had a scene) and offers that
file on the live stream. A viewer then switches from the live view to the saved replay: the same
scene, models and frames at their recorded times, with play, pause, seek and loop. The replay is
offered only after its folder is complete; a trial without a state sample gets a `replay` message
with no file and the reason. This module never runs a simulation or an evaluation.

The replay folder is a derived artifact. It is assembled in a hidden staging folder and published
with an atomic rename that never replaces anything, together with `replay-receipt.json`: the
SHA-256 of the `run.sqlite3` it was exported from and of every file it holds. A folder is reused
only while its receipt still matches the database and its files; a partial, edited or stale one
is moved aside and exported again. Concurrent first requests hold an operating-system lock, so the
export runs once. `saved_replay(outcome, cache=...)` keeps the folder in another place (the results
server's cache) instead of beside the Outcome.
"""

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Protocol

from .api import InteractionBenchError
from .files import file_hash, json_text, publish_directory, read_json
from .locks import file_lock
from .outcomes import OUTCOME_FILE
from .viewer import export_replay

REPLAY_DIRECTORY = "replay"
REPLAY_FILE = "replay.json"
RECEIPT_FILE = "replay-receipt.json"
RECEIPT_SCHEMA = "interactionbench.replay-receipt.v1"
LOCK_TIMEOUT_S = 600.0


class ReplayStream(Protocol):
    def offer_replay(
        self, replay: str | None, *, frames: int | None = None, reason: str | None = None
    ) -> bool: ...


def _regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _listing(folder: Path) -> dict[str, str]:
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise InteractionBenchError(f"The replay folder contains a link: {path.name}")
        if path.is_file() and path.name != RECEIPT_FILE:
            files[path.relative_to(folder).as_posix()] = file_hash(path)
    return files


def verified_replay(folder: Path, database_sha256: str) -> Path | None:
    """`folder/replay.json` when the folder's receipt matches the database and every file; else
    None. Links anywhere in the folder make it invalid."""
    if folder.is_symlink() or not folder.is_dir():
        return None
    try:
        receipt = json.loads((folder / RECEIPT_FILE).read_text(encoding="utf-8"))
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema") != RECEIPT_SCHEMA
            or receipt.get("database_sha256") != database_sha256
            or REPLAY_FILE not in (receipt.get("files") or {})
        ):
            return None
        if _listing(folder) != receipt["files"]:
            return None
    except (OSError, ValueError, InteractionBenchError):
        return None
    return folder / REPLAY_FILE


def saved_replay(outcome: Path, cache: Path | None = None) -> Path:
    """The finalized replay file of an Outcome, exported on first use and reused while valid.

    `cache`: the folder to keep the replay in (default `<outcome>/replay`)."""
    outcome = Path(outcome).resolve()
    database = outcome / OUTCOME_FILE
    if not _regular(database):
        raise InteractionBenchError(f"No outcome database in {outcome.name}")
    folder = Path(cache) if cache is not None else outcome / REPLAY_DIRECTORY
    digest = file_hash(database)
    found = verified_replay(folder, digest)
    if found is not None:
        return found
    folder.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(folder.parent / f".{folder.name}.lock", LOCK_TIMEOUT_S, "A replay export"):
        found = verified_replay(folder, digest)
        if found is not None:
            return found
        staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}-staging-", dir=folder.parent))
        try:
            export_replay(outcome, staging / REPLAY_FILE)
            if file_hash(database) != digest:
                raise InteractionBenchError("The outcome database changed during the export")
            receipt = {
                "schema": RECEIPT_SCHEMA,
                "database_sha256": digest,
                "files": _listing(staging),
            }
            (staging / RECEIPT_FILE).write_text(json_text(receipt) + "\n", encoding="utf-8")
            if folder.exists() or folder.is_symlink():
                _retire(folder)
            publish_directory(staging, folder)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    return folder / REPLAY_FILE


def _retire(folder: Path) -> None:
    """Move an invalid replay folder (partial, stale or edited) out of the way and delete it."""
    if folder.is_symlink() or not folder.is_dir():
        folder.unlink()
        return
    stamp = hashlib.sha256(os.urandom(8)).hexdigest()[:8]
    trash = folder.with_name(f".{folder.name}-invalid-{stamp}")
    os.replace(folder, trash)
    shutil.rmtree(trash, ignore_errors=True)


def deliver_replay(stream: ReplayStream, outcome: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Export and offer the replay of a finalized trial; never raises for export problems.

    Returns {"status": "offered", "replay": path, "frames": n} or {"status": "unavailable",
    "reason": ...}. Cancelled trials are not handed over: their viewer is closed by the caller.
    """
    if result.get("status") == "cancelled":
        reason = "the trial was cancelled"
        stream.offer_replay(None, reason=reason)
        return {"status": "unavailable", "reason": reason}
    try:
        path = saved_replay(outcome)
        frames = len(read_json(path)["frames"])
    except (InteractionBenchError, OSError, KeyError, TypeError) as error:
        reason = str(error)
        stream.offer_replay(None, reason=reason)
        return {"status": "unavailable", "reason": reason}
    stream.offer_replay(str(path), frames=frames)
    return {"status": "offered", "replay": str(path), "frames": frames}
