"""Saved trial outcomes: transactional SQLite storage, attempt receipts, and a reader.

An Outcome is the saved directory of one trial: `attempt.json`, the SQLite database
`run.sqlite3`, the exact `reference.json` when one was used, the resolved static scene
and its asset copies under `scene/` when the setup selected one, and `diagnostics.log`
after a failure. The reader needs only the standard library and NumPy; no simulation is
loaded.
"""

import datetime
import json
import os
import socket
import sqlite3
import traceback
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .api import ExternalEffect, InteractionBenchError, SceneState, Termination
from .files import json_text, read_json, replace_json, write_json
from .setup import DEFAULT_COMMIT_EVERY, identifier

if TYPE_CHECKING:
    from .environment import Transition

OUTCOME_SCHEMA = "interactionbench.outcome.sqlite.v3"
# Saved outcomes written before 0.2.0 keep their original schema identifiers. Their
# manifest and result objects are returned as stored; nothing is rewritten.
READABLE_SCHEMAS = (
    "interactionbench.run.sqlite.v1",
    "interactionbench.run.sqlite.v2",
    OUTCOME_SCHEMA,
)
ATTEMPT_SCHEMA = "interactionbench.attempt.v2"
READABLE_ATTEMPT_SCHEMAS = ("interactionbench.attempt.v1", ATTEMPT_SCHEMA)
OUTCOME_FILE = "run.sqlite3"
ATTEMPT_FILE = "attempt.json"
DIAGNOSTICS_FILE = "diagnostics.log"


def frame(state: SceneState) -> dict[str, Any]:
    return {
        "tick": state.tick,
        "time_s": state.time_ns / 1_000_000_000,
        "actors": {
            actor: {"configuration": sample.qpos, "body_poses": dict(sample.poses)}
            for actor, sample in state.actors.items()
        },
    }


def _state_document(state: SceneState) -> dict[str, Any]:
    document = frame(state)
    for name, sample in state.actors.items():
        actor = document["actors"][name]
        actor["velocity"] = sample.qvel
        # Sensors belong to stored state only; frame() keeps replay and live views free of them.
        if sample.sensors:
            actor["sensors"] = {key: tuple(values) for key, values in sample.sensors.items()}
    return document


def _effect_document(effect: ExternalEffect) -> dict[str, Any]:
    return {
        "effect_id": effect.effect_id,
        "kind": effect.kind,
        "actor": effect.actor,
        "body": effect.body,
        "active": effect.active,
        "force": effect.force,
        "torque": effect.torque,
        "point": effect.point,
        "detail": dict(effect.detail),
    }


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Attempt lifecycle
# ---------------------------------------------------------------------------


def reserve_outcome(runs: Path, run_id: str, setup: Path) -> Path:
    """Claim an outcome directory and leave a receipt saying that an attempt is running."""
    identifier(run_id, "run ID")
    runs.mkdir(parents=True, exist_ok=True)
    directory = runs / run_id
    try:
        directory.mkdir()
    except FileExistsError as error:
        raise InteractionBenchError(f"Run ID {run_id!r} already exists in {runs}") from error
    write_json(
        directory / ATTEMPT_FILE,
        {
            "schema": ATTEMPT_SCHEMA,
            "run_id": run_id,
            "status": "running",
            "phase": "prepare",
            "setup": str(setup),
            "started_at": _now(),
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "last_verified_tick": None,
        },
    )
    return directory


def read_attempt(directory: Path) -> dict[str, Any] | None:
    """The attempt receipt as stored, or None when the directory has none."""
    path = directory / ATTEMPT_FILE
    if not path.is_file():
        return None
    receipt = read_json(path)
    if not isinstance(receipt, dict) or receipt.get("schema") not in READABLE_ATTEMPT_SCHEMAS:
        raise InteractionBenchError(f"Unsupported attempt receipt: {path}")
    return receipt


def update_attempt(directory: Path, **changes: Any) -> None:
    receipt = read_attempt(directory)
    if receipt is None:
        return
    receipt.update(changes)
    replace_json(directory / ATTEMPT_FILE, receipt)


def write_diagnostics(directory: Path, error: BaseException) -> str:
    """Append the traceback of a failure to the outcome's diagnostics log."""
    text = "".join(traceback.format_exception(error))
    with (directory / DIAGNOSTICS_FILE).open("a", encoding="utf-8") as log:
        log.write(f"--- {_now()} {type(error).__name__}\n{text}\n")
    return DIAGNOSTICS_FILE


def finish_attempt(
    directory: Path,
    status: str,
    *,
    phase: str,
    last_verified_tick: int | None,
    error: BaseException | None = None,
    diagnostics: str | None = None,
    cleanup: dict[str, Any] | None = None,
) -> None:
    failure = None
    if error is not None:
        failure = {"type": type(error).__name__, "message": str(error), "phase": phase}
        if diagnostics is not None:
            failure["diagnostics"] = diagnostics
    changes: dict[str, Any] = {
        "status": status,
        "phase": phase,
        "finished_at": _now(),
        "last_verified_tick": last_verified_tick,
        "failure": failure,
    }
    if cleanup is not None:
        changes["cleanup"] = cleanup
    update_attempt(directory, **changes)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


class OutcomeWriter:
    """Persist a reset row, validated transitions, and one terminal result.

    Rows become durable at every `commit_every` ticks and when the trial finalizes. A
    process that dies between commits keeps the last committed prefix only.
    """

    def __init__(
        self, path: Path, manifest: dict[str, Any], *, commit_every: int = DEFAULT_COMMIT_EVERY
    ):
        if type(commit_every) is not int or commit_every < 1:
            raise InteractionBenchError("commit_every must be a positive integer")
        path.mkdir(parents=True, exist_ok=True)
        database = path / OUTCOME_FILE
        if database.exists():
            raise InteractionBenchError(f"Outcome already exists: {database}")
        self.path = path
        self.commit_every = commit_every
        self._db = sqlite3.connect(database)
        try:
            self._db.executescript(
                """
                CREATE TABLE run (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    manifest TEXT NOT NULL,
                    result TEXT,
                    timing TEXT
                );
                CREATE TABLE step (
                    tick INTEGER PRIMARY KEY,
                    state TEXT,
                    contacts TEXT NOT NULL,
                    effects TEXT NOT NULL,
                    commands TEXT NOT NULL,
                    efforts TEXT NOT NULL
                );
                """
            )
            with self._db:
                self._db.execute(
                    "INSERT INTO run (id, manifest) VALUES (1, ?)",
                    (json_text({"schema": OUTCOME_SCHEMA, **manifest}),),
                )
        except BaseException:
            self._db.close()
            raise

    def write_reset(self, state: SceneState) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO step VALUES (0, ?, ?, '[]', '{}', '{}')",
                (
                    json_text(_state_document(state)),
                    json_text([asdict(contact) for contact in state.contacts]),
                ),
            )

    def write_transition(self, transition: "Transition", *, sample: bool) -> None:
        step = transition.step
        state = step.state
        self._db.execute(
            "INSERT INTO step VALUES (?, ?, ?, ?, ?, ?)",
            (
                state.tick,
                json_text(_state_document(state)) if sample else None,
                json_text([asdict(contact) for contact in state.contacts]),
                json_text([_effect_document(effect) for effect in step.effects]),
                json_text(
                    {
                        actor: {
                            "tick": transition.command_ticks[actor],
                            "joints": {
                                joint: asdict(command) for joint, command in channels.items()
                            },
                        }
                        for actor, channels in transition.commands.items()
                    }
                ),
                json_text(
                    {
                        actor: {name: asdict(receipt) for name, receipt in joints.items()}
                        for actor, joints in step.efforts.items()
                    }
                ),
            ),
        )
        if state.tick % self.commit_every == 0:
            self._db.commit()

    def finish(
        self,
        status: str,
        tick: int | None,
        reason: str | None = None,
        termination: Termination | None = None,
        *,
        failure: dict[str, Any] | None = None,
        timing: dict[str, Any] | None = None,
        cleanup: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store the execution result. `status` describes execution, never task success."""
        result: dict[str, Any] = {
            "status": status,
            "last_verified_tick": tick,
            "task_result": "not_evaluated",
            "reason": reason,
        }
        if termination is not None:
            result["termination"] = asdict(termination)
        if failure is not None:
            result["failure"] = failure
        if cleanup is not None:
            result["cleanup"] = dict(cleanup)
        with self._db:
            self._db.execute(
                "UPDATE run SET result = ?, timing = ? WHERE id = 1",
                (json_text(result), json_text(timing) if timing is not None else None),
            )
        return result

    def __enter__(self) -> "OutcomeWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self._db.close()


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class OutcomeReader:
    """Read a saved outcome with SQLite in read-only mode."""

    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.path = self.directory / OUTCOME_FILE

    def _connect(self) -> sqlite3.Connection:
        if not self.path.is_file():
            raise InteractionBenchError(f"No outcome database at {self.path}")
        try:
            return sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        except sqlite3.Error as error:
            raise InteractionBenchError(f"Cannot open outcome {self.path}: {error}") from error

    def _columns(self, db: sqlite3.Connection, table: str) -> set[str]:
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}

    def metadata(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """The manifest and result exactly as stored, for any readable schema."""
        with closing(self._connect()) as db:
            try:
                row = db.execute("SELECT manifest, result FROM run WHERE id = 1").fetchone()
                if row is None:
                    raise InteractionBenchError("Outcome has no manifest")
                manifest = json.loads(row[0])
                result = json.loads(row[1]) if row[1] is not None else None
                if manifest["schema"] not in READABLE_SCHEMAS:
                    raise InteractionBenchError("Unsupported outcome schema")
                return manifest, result
            except (sqlite3.Error, ValueError, KeyError) as error:
                raise InteractionBenchError(f"Cannot read outcome metadata: {error}") from error

    def timing(self) -> dict[str, Any] | None:
        """Wall-clock stage measurements saved at finalization, or None when unavailable."""
        with closing(self._connect()) as db:
            try:
                if "timing" not in self._columns(db, "run"):
                    return None
                row = db.execute("SELECT timing FROM run WHERE id = 1").fetchone()
                if row is None or row[0] is None:
                    return None
                value = json.loads(row[0])
                return value if isinstance(value, dict) else None
            except (sqlite3.Error, ValueError) as error:
                raise InteractionBenchError(f"Cannot read outcome timing: {error}") from error

    def last_durable_tick(self) -> int | None:
        with closing(self._connect()) as db:
            try:
                row = db.execute("SELECT MAX(tick) FROM step").fetchone()
            except sqlite3.Error as error:
                raise InteractionBenchError(f"Cannot read outcome intervals: {error}") from error
        return int(row[0]) if row is not None and row[0] is not None else None

    def intervals(self) -> Iterator[dict[str, Any]]:
        db = self._connect()
        try:
            has_effects = "effects" in self._columns(db, "step")
            effects_column = "effects" if has_effects else "'[]'"
            query = (
                f"SELECT tick, state, contacts, {effects_column}, commands, efforts "
                "FROM step ORDER BY tick"
            )
            for tick, state, contacts, effects, commands, efforts in db.execute(query):
                yield {
                    "tick": tick,
                    "state": json.loads(state) if state is not None else None,
                    "contacts": json.loads(contacts),
                    "effects": json.loads(effects),
                    "commands": json.loads(commands),
                    "efforts": json.loads(efforts),
                }
        except (sqlite3.Error, ValueError) as error:
            raise InteractionBenchError(f"Cannot read outcome intervals: {error}") from error
        finally:
            db.close()


def _scene_report(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Whether the saved scene and its asset copies still match the manifest."""
    from .scenes import read_saved_scene

    try:
        saved = read_saved_scene(directory, manifest)
    except InteractionBenchError as error:
        return {"status": "invalid", "error": str(error)}
    assert saved is not None
    return {"status": "verified", **saved.identity(), "assets": len(saved.asset_files())}


def inspect_outcome(directory: Path) -> dict[str, Any]:
    """Classify an outcome directory without a simulation.

    Classifications: `completed`, `terminated`, `failed`, and `cancelled` are finalized
    results. `unfinished` means a database exists without a result, so the attempt is
    running or was abandoned; `last_durable_tick` names the last committed interval.
    `initialization_failed` and `initialization_cancelled` come from the attempt receipt
    of a trial that ended before its database opened. `missing` means neither exists.
    """
    directory = directory.resolve()
    attempt = read_attempt(directory)
    reader = OutcomeReader(directory)
    report: dict[str, Any] = {
        "directory": str(directory),
        "attempt": attempt,
        "manifest": None,
        "result": None,
        "timing": None,
        "last_durable_tick": None,
    }
    if reader.path.is_file():
        manifest, result = reader.metadata()
        report.update(
            manifest=manifest,
            result=result,
            timing=reader.timing(),
            last_durable_tick=reader.last_durable_tick(),
        )
        if result is not None:
            report["classification"] = result["status"]
        else:
            report["classification"] = "unfinished"
        if manifest.get("scene") is not None:
            report["scene"] = _scene_report(directory, manifest)
        return report
    if attempt is None:
        report["classification"] = "missing"
    elif attempt.get("status") == "running":
        report["classification"] = "unfinished"
    else:
        report["classification"] = f"initialization_{attempt.get('status')}"
    return report
