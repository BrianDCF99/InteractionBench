"""Transactional run storage with a simulator-free reader."""

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .api import Commands, ExperimentError, SceneState, Step, Termination
from .files import json_text

RUN_SCHEMA = "interactionbench.run.sqlite.v1"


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


class Recorder:
    """Persist a reset row, physics intervals, and one terminal outcome."""

    def __init__(self, path: Path, manifest: dict[str, Any]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        self.path = path
        self._db = sqlite3.connect(path / "run.sqlite3")
        try:
            self._db.executescript(
                """
                CREATE TABLE run (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    manifest TEXT NOT NULL,
                    result TEXT
                );
                CREATE TABLE step (
                    tick INTEGER PRIMARY KEY,
                    state TEXT,
                    contacts TEXT NOT NULL,
                    commands TEXT NOT NULL,
                    efforts TEXT NOT NULL
                );
                """
            )
            with self._db:
                self._db.execute(
                    "INSERT INTO run (id, manifest) VALUES (1, ?)",
                    (json_text({"schema": RUN_SCHEMA, **manifest}),),
                )
        except BaseException:
            self._db.close()
            raise

    def record_reset(self, state: SceneState) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO step VALUES (0, ?, '[]', '{}', '{}')",
                (json_text(_state_document(state)),),
            )

    def record_step(
        self,
        step: Step,
        commands: Commands,
        command_ticks: Mapping[str, int],
        *,
        sample: bool,
    ) -> None:
        state = step.state
        self._db.execute(
            "INSERT INTO step VALUES (?, ?, ?, ?, ?)",
            (
                state.tick,
                json_text(_state_document(state)) if sample else None,
                json_text([asdict(contact) for contact in state.contacts]),
                json_text(
                    {
                        actor: {
                            "tick": command_ticks[actor],
                            "joints": {
                                joint: asdict(command) for joint, command in channels.items()
                            },
                        }
                        for actor, channels in commands.items()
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
        if state.tick % 64 == 0:
            self._db.commit()

    def finish(
        self,
        status: str,
        tick: int | None,
        reason: str | None = None,
        termination: Termination | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": status,
            "last_verified_tick": tick,
            "task_result": "not_evaluated",
            "reason": reason,
        }
        if termination is not None:
            result["termination"] = asdict(termination)
        with self._db:
            self._db.execute("UPDATE run SET result = ? WHERE id = 1", (json_text(result),))
        return result

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self._db.close()


class RunReader:
    """Read a run with SQLite in read-only mode."""

    def __init__(self, directory: Path):
        self.path = directory.resolve() / "run.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        try:
            return sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        except sqlite3.Error as error:
            raise ExperimentError(f"Cannot open recording {self.path}: {error}") from error

    def metadata(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        with closing(self._connect()) as db:
            try:
                row = db.execute("SELECT manifest, result FROM run WHERE id = 1").fetchone()
                if row is None:
                    raise ExperimentError("Recording has no manifest")
                manifest = json.loads(row[0])
                result = json.loads(row[1]) if row[1] is not None else None
                if manifest["schema"] != RUN_SCHEMA:
                    raise ExperimentError("Unsupported recording schema")
                return manifest, result
            except (sqlite3.Error, ValueError, KeyError) as error:
                raise ExperimentError(f"Cannot read recording metadata: {error}") from error

    def intervals(self) -> Iterator[dict[str, Any]]:
        db = self._connect()
        try:
            query = "SELECT tick, state, contacts, commands, efforts FROM step ORDER BY tick"
            for tick, state, contacts, commands, efforts in db.execute(query):
                yield {
                    "tick": tick,
                    "state": json.loads(state) if state is not None else None,
                    "contacts": json.loads(contacts),
                    "commands": json.loads(commands),
                    "efforts": json.loads(efforts),
                }
        except (sqlite3.Error, ValueError) as error:
            raise ExperimentError(f"Cannot read recording intervals: {error}") from error
        finally:
            db.close()
