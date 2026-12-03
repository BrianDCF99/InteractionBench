"""Outcome durability and reader compatibility. These tests need no simulation engine."""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from interactionbench.api import ActorState, Effort, InteractionBenchError, SceneState, Step
from interactionbench.environment import Transition
from interactionbench.files import json_text, write_json
from interactionbench.outcomes import (
    OUTCOME_FILE,
    OUTCOME_SCHEMA,
    OutcomeReader,
    OutcomeWriter,
    inspect_outcome,
    read_attempt,
    reserve_outcome,
)
from interactionbench.viewer import export_replay

WORKER = """
import os, sys
from pathlib import Path
from interactionbench.api import SceneState, Step
from interactionbench.environment import Transition
from interactionbench.outcomes import OutcomeWriter

commit_every = int(sys.argv[2])
writer = OutcomeWriter(Path(sys.argv[1]), {"run_id": "crash-probe"}, commit_every=commit_every)
writer.write_reset(SceneState(0, 0, {}, ()))
for tick in range(1, int(sys.argv[3]) + 1):
    step = Step(SceneState(tick, tick * 1_000_000, {}, ()), {})
    writer.write_transition(Transition(step, {}, {}, ()), sample=True)
os._exit(23)
"""


def _transition(tick: int, value: float = 1.0) -> Transition:
    state = SceneState(tick, tick * 10, {"a": ActorState((value,), (0.0,), {})}, ())
    commands = MappingProxyType({"a": MappingProxyType({"motor": Effort(0.5)})})
    return Transition(Step(state, {}), commands, MappingProxyType({"a": tick - 1}), ("a",))


@pytest.mark.parametrize(
    ("commit_every", "intervals", "durable"),
    [(64, 90, 64), (10, 90, 90), (10, 95, 90), (1, 7, 7)],
)
def test_abrupt_exit_retains_documented_committed_prefix(
    tmp_path: Path, commit_every: int, intervals: int, durable: int
) -> None:
    outcome = tmp_path / "outcome"
    process = subprocess.run(
        [sys.executable, "-c", WORKER, str(outcome), str(commit_every), str(intervals)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=False,
    )
    assert process.returncode == 23
    reader = OutcomeReader(outcome)
    manifest, result = reader.metadata()
    assert manifest["schema"] == OUTCOME_SCHEMA
    assert result is None
    assert reader.last_durable_tick() == durable
    assert [row["tick"] for row in reader.intervals()] == list(range(durable + 1))
    with sqlite3.connect(f"{reader.path.as_uri()}?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    report = inspect_outcome(outcome)
    assert report["classification"] == "unfinished"
    assert report["last_durable_tick"] == durable
    assert report["attempt"] is None


def test_transitions_store_issuing_ticks_commands_and_results(tmp_path: Path) -> None:
    outcome = tmp_path / "outcome"
    with OutcomeWriter(outcome, {"run_id": "rows"}, commit_every=1) as writer:
        writer.write_reset(SceneState(0, 0, {"a": ActorState((0.0,), (0.0,), {})}, ()))
        writer.write_transition(_transition(1), sample=False)
        result = writer.finish("completed", 1, cleanup={"status": "closed"})
    assert OUTCOME_FILE == "run.sqlite3" and (outcome / OUTCOME_FILE).is_file()
    assert result == {
        "status": "completed",
        "last_verified_tick": 1,
        "task_result": "not_evaluated",
        "reason": None,
        "cleanup": {"status": "closed"},
    }
    rows = list(OutcomeReader(outcome).intervals())
    assert rows[1]["state"] is None
    assert rows[1]["commands"] == {"a": {"tick": 0, "joints": {"motor": {"torque": 0.5}}}}


def test_unfinished_outcome_export_requires_consent(tmp_path: Path) -> None:
    outcome = tmp_path / "outcome"
    with OutcomeWriter(outcome, {"run_id": "partial"}, commit_every=1) as writer:
        writer.write_reset(SceneState(0, 0, {"a": ActorState((0.0,), (0.0,), {})}, ()))
        for tick in (1, 2):
            writer.write_transition(_transition(tick), sample=True)
    replay = tmp_path / "replay.json"
    with pytest.raises(InteractionBenchError, match="--unfinished"):
        export_replay(outcome, replay)
    export_replay(outcome, replay, unfinished=True)
    document = json.loads(replay.read_text())
    assert document["execution_status"] == "unfinished"
    assert document["last_durable_tick"] == 2
    assert [frame["tick"] for frame in document["frames"]] == [0, 1, 2]


def test_reserved_attempt_without_outcome_database_is_unfinished(tmp_path: Path) -> None:
    directory = reserve_outcome(tmp_path / "runs", "pending", tmp_path / "setup.json")
    report = inspect_outcome(directory)
    assert report["classification"] == "unfinished"
    assert report["attempt"]["status"] == "running"
    assert report["attempt"]["setup"] == str(tmp_path / "setup.json")
    assert report["attempt"]["pid"] == os.getpid()
    assert report["manifest"] is None
    assert inspect_outcome(tmp_path / "nowhere")["classification"] == "missing"
    with pytest.raises(InteractionBenchError, match="already exists"):
        reserve_outcome(tmp_path / "runs", "pending", tmp_path / "setup.json")


def test_reader_accepts_sqlite_v1_outcomes(tmp_path: Path) -> None:
    outcome = tmp_path / "sqlite-v1"
    outcome.mkdir()
    with sqlite3.connect(outcome / "run.sqlite3") as db:
        db.executescript(
            """
            CREATE TABLE run (id INTEGER PRIMARY KEY, manifest TEXT NOT NULL, result TEXT);
            CREATE TABLE step (tick INTEGER PRIMARY KEY, state TEXT, contacts TEXT NOT NULL,
                               commands TEXT NOT NULL, efforts TEXT NOT NULL);
            """
        )
        manifest = {"schema": "interactionbench.run.sqlite.v1", "run_id": "sqlite-v1"}
        result = {"status": "completed", "last_verified_tick": 1, "task_result": "not_evaluated"}
        db.execute("INSERT INTO run VALUES (1, ?, ?)", (json_text(manifest), json_text(result)))
        db.execute("INSERT INTO step VALUES (0, '{}', '[]', '{}', '{}')")
        db.execute("INSERT INTO step VALUES (1, NULL, '[]', '{}', '{}')")
    reader = OutcomeReader(outcome)
    assert reader.metadata() == (manifest, result)
    assert reader.timing() is None
    rows = list(reader.intervals())
    assert [row["tick"] for row in rows] == [0, 1]
    assert rows[0]["effects"] == [] and rows[1]["effects"] == []
    assert inspect_outcome(outcome)["classification"] == "completed"


def test_reader_returns_sqlite_v2_metadata_and_v1_receipts_as_stored(tmp_path: Path) -> None:
    """Outcomes saved before 0.2.0 stay readable; their documents are never rewritten."""
    outcome = tmp_path / "sqlite-v2"
    with OutcomeWriter(outcome, {"run_id": "v2"}) as writer, writer._db:
        stored = {"schema": "interactionbench.run.sqlite.v2", "run_id": "v2", "extra": [1, 2]}
        writer._db.execute("UPDATE run SET manifest = ?", (json_text(stored),))
    receipt = {"schema": "interactionbench.attempt.v1", "run_id": "v2", "status": "completed"}
    write_json(outcome / "attempt.json", receipt)
    before = (outcome / "run.sqlite3").read_bytes()
    manifest, result = OutcomeReader(outcome).metadata()
    assert manifest == stored and result is None
    assert read_attempt(outcome) == receipt
    report = inspect_outcome(outcome)
    assert report["manifest"] == stored and report["attempt"] == receipt
    assert (outcome / "run.sqlite3").read_bytes() == before


def test_reader_rejects_unknown_schema(tmp_path: Path) -> None:
    outcome = tmp_path / "future"
    with OutcomeWriter(outcome, {"run_id": "x"}) as writer, writer._db:
        writer._db.execute(
            "UPDATE run SET manifest = ?", (json_text({"schema": "something.else"}),)
        )
    with pytest.raises(InteractionBenchError, match="Unsupported outcome schema"):
        OutcomeReader(outcome).metadata()
    write_json(tmp_path / "receipt" / "attempt.json", {"schema": "something.else"})
    with pytest.raises(InteractionBenchError, match="Unsupported attempt receipt"):
        read_attempt(tmp_path / "receipt")


def test_writer_rejects_existing_outcome_and_bad_cadence(tmp_path: Path) -> None:
    outcome = tmp_path / "outcome"
    with OutcomeWriter(outcome, {"run_id": "x"}):
        pass
    with pytest.raises(InteractionBenchError, match="already exists"):
        OutcomeWriter(outcome, {"run_id": "x"})
    with pytest.raises(InteractionBenchError, match="commit_every"):
        OutcomeWriter(tmp_path / "other", {"run_id": "x"}, commit_every=0)


def test_reader_requires_an_outcome_database(tmp_path: Path) -> None:
    directory = tmp_path / "missing-database"
    directory.mkdir()
    (directory / "manifest.json").write_text("{}")
    with pytest.raises(InteractionBenchError, match="No outcome database"):
        OutcomeReader(directory).metadata()
    with pytest.raises(InteractionBenchError, match="No outcome database"):
        OutcomeReader(tmp_path / "empty").metadata()


def test_cli_inspect_and_export_take_an_outcome_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from interactionbench import cli

    outcome = tmp_path / "outcome"
    with OutcomeWriter(outcome, {"run_id": "cli"}, commit_every=1) as writer:
        writer.write_reset(SceneState(0, 0, {"a": ActorState((0.0,), (0.0,), {})}, ()))
        writer.write_transition(_transition(1), sample=True)
        writer.finish("completed", 1, cleanup={"status": "closed"})
    monkeypatch.setattr(sys, "argv", ["interactionbench", "inspect", str(outcome)])
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["classification"] == "completed"
    assert report["manifest"]["schema"] == OUTCOME_SCHEMA
    replay = tmp_path / "replay.json"
    monkeypatch.setattr(sys, "argv", ["interactionbench", "export", str(outcome), str(replay)])
    assert cli.main() == 0
    assert json.loads(replay.read_text())["execution_status"] == "completed"
