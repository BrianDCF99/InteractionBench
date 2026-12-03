"""Attempt receipts, failure diagnostics, cleanup results, cancellation, and timing."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from core_fixtures import FAKE_CAPABILITIES, fake_model, fake_setup, install_fakes, scene

from interactionbench.api import Effort, InteractionBenchError, Step
from interactionbench.execution import execute, prepare, run_attempt
from interactionbench.files import read_json, write_json
from interactionbench.outcomes import OutcomeReader, inspect_outcome, read_attempt


class ScriptedSimulation:
    def __init__(self, path: Path, *, fail_close: bool = False, fail_advance: int | None = None):
        self.models = {"solo": fake_model(path)}
        self.metadata = {"engine": "fake", "version": "1.0", "capabilities": FAKE_CAPABILITIES}
        self.fail_close = fail_close
        self.fail_advance = fail_advance
        self.tick = 0
        self.closed = 0
        self.latest: Any = None

    def reset(self, targets):
        self.tick = 0
        self.latest = scene(0)
        return self.latest

    def advance(self, commands):
        self.tick += 1
        if self.fail_advance == self.tick:
            raise RuntimeError("engine exploded")
        self.latest = scene(self.tick)
        return Step(self.latest, {})

    def get_state(self):
        return self.latest

    def close(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("close exploded")


def _controller(
    *,
    fail_reset: bool = False,
    fail_step: int | None = None,
    slow: float = 0.0,
    closes: list[str] | None = None,
):
    def factory(context, settings):
        def reset(state):
            if fail_reset:
                raise ValueError("reset exploded")

        def step(observation):
            if slow:
                time.sleep(slow)
            if fail_step == observation.state.tick:
                raise ValueError("inference exploded")
            return {"solo": {"motor": Effort(0.0)}}

        controller = SimpleNamespace(period_ticks=1, reset=reset, step=step)
        if closes is not None:
            controller.close = lambda: closes.append("controller")
        return controller

    return factory


# ---------------------------------------------------------------------------
# Initialization failures leave a durable receipt
# ---------------------------------------------------------------------------


def test_unreadable_policy_metadata_has_failed_attempt_receipt(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("interactionbench_yahmp")
    document = read_json(setup_file)
    document["grouping"] = "per_actor"
    document["controller"] = {"name": "yahmp", "settings": {"model": "policies/broken.onnx"}}
    (setup_file.parent / "policies").mkdir()
    (setup_file.parent / "policies" / "broken.onnx").write_bytes(b"not an onnx model")
    path = setup_file.with_name("broken.json")
    write_json(path, document)
    with pytest.raises(InteractionBenchError, match="Cannot load nominal YAHMP policy"):
        run_attempt(path, "broken")
    receipt = read_attempt(setup_file.parent / "runs" / "broken")
    assert receipt["status"] == "failed" and receipt["phase"] == "initialize"
    assert not (setup_file.parent / "runs" / "broken" / "run.sqlite3").exists()


def test_missing_checkpoint_has_failed_attempt_receipt(
    setup_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The installed YAHMP plugin fails before the outcome opens; the attempt is kept."""
    pytest.importorskip("mujoco")
    pytest.importorskip("interactionbench_yahmp")
    from interactionbench import cli

    document = read_json(setup_file)
    document["grouping"] = "per_actor"
    document["controller"] = {"name": "yahmp", "settings": {"model": "policies/missing.onnx"}}
    path = setup_file.with_name("yahmp.json")
    write_json(path, document)
    monkeypatch.setattr(sys, "argv", ["interactionbench", "run", str(path), "--run-id", "lost"])
    assert cli.main() == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Missing YAHMP policy" in captured.err
    directory = path.parent / "runs" / "lost"
    assert not (directory / "run.sqlite3").exists()
    receipt = read_attempt(directory)
    assert receipt["schema"] == "interactionbench.attempt.v2"
    assert receipt["setup"] == str(path)
    assert receipt["status"] == "failed"
    assert receipt["phase"] == "initialize"
    assert receipt["last_verified_tick"] is None
    assert receipt["failure"]["type"] == "InteractionBenchError"
    assert "Missing YAHMP policy" in receipt["failure"]["message"]
    assert "Traceback" in (directory / receipt["failure"]["diagnostics"]).read_text()
    report = inspect_outcome(directory)
    assert report["classification"] == "initialization_failed"
    assert report["result"] is None


def test_bad_reference_leaves_prepare_receipt(setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    reference = setup_file.parent / "reference.json"
    document = read_json(reference)
    document["actors"]["a"]["model_sha256"] = "stale"
    reference.unlink()
    write_json(reference, document)
    with pytest.raises(InteractionBenchError, match="different model"):
        run_attempt(setup_file, "stale")
    receipt = read_attempt(setup_file.parent / "runs" / "stale")
    assert receipt["status"] == "failed"
    assert receipt["phase"] == "prepare"
    assert inspect_outcome(setup_file.parent / "runs" / "stale")["classification"] == (
        "initialization_failed"
    )


def test_simulation_startup_failure_is_receipted_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)

    def simulation(*args):
        raise InteractionBenchError("no engine")

    install_fakes(monkeypatch, simulation, _controller())
    with pytest.raises(InteractionBenchError, match="no engine"):
        run_attempt(path, "boom")
    receipt = read_attempt(tmp_path / "runs" / "boom")
    assert receipt["phase"] == "prepare"
    assert receipt["failure"]["message"] == "no engine"


def test_duplicate_run_id_is_rejected_and_keeps_the_first_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=2)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _controller())
    directory, result = run_attempt(path, "twice")
    assert result["status"] == "completed"
    before = (directory / "attempt.json").read_bytes()
    with pytest.raises(InteractionBenchError, match="already exists"):
        run_attempt(path, "twice")
    assert (directory / "attempt.json").read_bytes() == before
    assert simulation.closed == 1


def test_cancellation_during_initialization_is_receipted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")

    def controller(context, settings):
        raise KeyboardInterrupt

    install_fakes(monkeypatch, lambda *args: simulation, controller)
    with pytest.raises(KeyboardInterrupt):
        run_attempt(path, "ctrl-c")
    receipt = read_attempt(tmp_path / "runs" / "ctrl-c")
    assert receipt["status"] == "cancelled"
    assert receipt["phase"] == "initialize"
    assert inspect_outcome(tmp_path / "runs" / "ctrl-c")["classification"] == (
        "initialization_cancelled"
    )
    assert simulation.closed == 1


# ---------------------------------------------------------------------------
# Structured failure phases with diagnostics beside the outcome
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "simulation_kwargs", "controller_kwargs", "phase", "prefix", "message"),
    [
        ("reset", {}, {"fail_reset": True}, "controller", [0], "reset exploded"),
        ("inference", {}, {"fail_step": 2}, "controller", [0, 1, 2], "inference exploded"),
        ("advance", {"fail_advance": 3}, {}, "advance", [0, 1, 2], "engine exploded"),
    ],
)
def test_failures_report_phase_and_keep_the_verified_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    label: str,
    simulation_kwargs: dict[str, Any],
    controller_kwargs: dict[str, Any],
    phase: str,
    prefix: list[int],
    message: str,
) -> None:
    from interactionbench import cli

    path = fake_setup(tmp_path, ticks=5, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml", **simulation_kwargs)
    install_fakes(monkeypatch, lambda *args: simulation, _controller(**controller_kwargs))
    monkeypatch.setattr(sys, "argv", ["interactionbench", "run", str(path), "--run-id", label])
    assert cli.main() == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["result"]["status"] == "failed"
    assert summary["result"]["failure"]["phase"] == phase
    assert summary["result"]["reason"] == message
    assert summary["result"]["cleanup"] == {"status": "closed"}
    assert message in captured.err and "diagnostics.log" in captured.err
    directory = Path(summary["outcome"])
    reader = OutcomeReader(directory)
    assert [row["tick"] for row in reader.intervals()] == prefix
    assert summary["result"]["last_verified_tick"] == prefix[-1]
    assert "Traceback" in (directory / "diagnostics.log").read_text()
    receipt = read_attempt(directory)
    assert receipt["status"] == "failed" and receipt["phase"] == phase
    assert receipt["cleanup"] == {"status": "closed"}
    assert reader.timing()["ticks"] == prefix[-1]
    assert simulation.closed == 1


def test_publish_failure_is_a_failed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=4, sample_every=2)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _controller())

    def publish(frame: dict[str, Any]) -> None:
        if frame["tick"] == 2:
            raise OSError("viewer vanished")

    with prepare(path) as prepared:
        outcome, result = execute(prepared, "publish", publish=publish)
    assert result["status"] == "failed"
    assert result["failure"] == {
        "type": "OSError",
        "phase": "publish",
        "diagnostics": "diagnostics.log",
    }
    assert result["last_verified_tick"] == 2
    assert [row["tick"] for row in OutcomeReader(outcome).intervals()] == [0, 1, 2]


def test_outcome_write_failure_is_a_failed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench.outcomes import OutcomeWriter

    path = fake_setup(tmp_path, ticks=5, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _controller())
    original = OutcomeWriter.write_transition

    def write_transition(self, transition, *, sample):
        if transition.state.tick == 3:
            raise OSError("disk full")
        original(self, transition, sample=sample)

    monkeypatch.setattr(OutcomeWriter, "write_transition", write_transition)
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "disk")
    assert result["status"] == "failed"
    assert result["failure"]["phase"] == "record"
    assert result["reason"] == "disk full"
    assert result["last_verified_tick"] == 2
    assert [row["tick"] for row in OutcomeReader(outcome).intervals()] == [0, 1, 2]


@pytest.mark.parametrize("failure_point", ["controller", "outcome"])
def test_close_failure_during_initialization_keeps_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    path = fake_setup(tmp_path)
    simulation = ScriptedSimulation(tmp_path / "robot.xml", fail_close=True)

    def fail(*args, **kwargs):
        raise InteractionBenchError("initialization is broken")

    install_fakes(
        monkeypatch,
        lambda *args: simulation,
        fail if failure_point == "controller" else _controller(),
    )
    if failure_point == "outcome":
        monkeypatch.setattr("interactionbench.execution.OutcomeWriter", fail)
    with pytest.raises(InteractionBenchError, match="initialization is broken") as info:
        run_attempt(path, "close")
    assert any("close exploded" in note for note in getattr(info.value, "__notes__", []))
    assert simulation.closed == 1
    directory = tmp_path / "runs" / "close"
    receipt = read_attempt(directory)
    assert receipt["failure"]["message"] == "initialization is broken"
    assert receipt["cleanup"]["status"] == "failed"
    assert receipt["cleanup"]["message"] == "close exploded"
    log = (directory / "diagnostics.log").read_text()
    assert log.index("initialization is broken") < log.index("close exploded")
    # Without an error in flight, a failing close is the caller's problem to see.
    with pytest.raises(RuntimeError, match="close exploded"), prepare(path):
        pass
    assert simulation.closed == 2


def test_cleanup_failure_after_completion_keeps_both_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A completed trial whose simulation fails to close reports both facts."""
    from interactionbench import cli

    path = fake_setup(tmp_path, ticks=3, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml", fail_close=True)
    closes: list[str] = []
    install_fakes(monkeypatch, lambda *args: simulation, _controller(closes=closes))
    monkeypatch.setattr(sys, "argv", ["interactionbench", "run", str(path), "--run-id", "leaky"])
    assert cli.main() == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    result = summary["result"]
    assert result["status"] == "completed"
    assert result["last_verified_tick"] == 3
    assert result["task_result"] == "not_evaluated"
    assert result["cleanup"] == {
        "status": "failed",
        "type": "RuntimeError",
        "message": "close exploded",
        "diagnostics": "diagnostics.log",
    }
    assert "cleanup failed after a completed trial" in captured.err
    directory = Path(summary["outcome"])
    assert OutcomeReader(directory).metadata()[1] == result
    receipt = read_attempt(directory)
    assert receipt["status"] == "completed" and receipt["phase"] == "finalize"
    assert receipt["cleanup"] == result["cleanup"]
    assert "close exploded" in (directory / "diagnostics.log").read_text()
    assert inspect_outcome(directory)["classification"] == "completed"
    # Controllers are released before the simulation, each exactly once.
    assert closes == ["controller"]
    assert simulation.closed == 1


def test_cleanup_failure_after_a_failed_trial_keeps_the_primary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=5, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml", fail_close=True, fail_advance=2)
    install_fakes(monkeypatch, lambda *args: simulation, _controller())
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "both")
    assert result["status"] == "failed"
    assert result["reason"] == "engine exploded"
    assert result["failure"]["phase"] == "advance"
    assert result["failure"]["type"] == "RuntimeError"
    assert result["cleanup"]["status"] == "failed"
    assert result["cleanup"]["message"] == "close exploded"
    log = (outcome / "diagnostics.log").read_text()
    assert log.index("engine exploded") < log.index("close exploded")
    receipt = read_attempt(outcome)
    assert receipt["failure"]["message"] == "engine exploded"
    assert receipt["cleanup"]["message"] == "close exploded"
    assert simulation.closed == 1


def test_a_prepared_setup_runs_one_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = fake_setup(tmp_path, ticks=2)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _controller())
    with prepare(path) as prepared:
        assert prepared.owns_simulation
        execute(prepared, "first")
        assert not prepared.owns_simulation
        with pytest.raises(InteractionBenchError, match="already been executed"):
            execute(prepared, "second")
    assert simulation.closed == 1
    assert read_attempt(tmp_path / "runs" / "second")["status"] == "failed"


def test_keyboard_interrupt_during_execution_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=5, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")

    def factory(context, settings):
        def step(observation):
            if observation.state.tick == 2:
                raise KeyboardInterrupt
            return {"solo": {"motor": Effort(0.0)}}

        return SimpleNamespace(period_ticks=1, reset=lambda s: None, step=step)

    install_fakes(monkeypatch, lambda *args: simulation, factory)
    with prepare(path) as prepared:
        outcome, result = execute(prepared, "interrupt")
    assert result["status"] == "cancelled"
    assert result["last_verified_tick"] == 2
    assert result["failure"]["phase"] == "controller"
    assert result["cleanup"] == {"status": "closed"}
    assert read_attempt(outcome)["status"] == "cancelled"
    assert inspect_outcome(outcome)["classification"] == "cancelled"
    assert simulation.closed == 1


# ---------------------------------------------------------------------------
# Wall-clock stages are measured separately from simulated time
# ---------------------------------------------------------------------------


def test_timing_is_saved_outside_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=4, sample_every=1)
    simulation = ScriptedSimulation(tmp_path / "robot.xml")
    install_fakes(monkeypatch, lambda *args: simulation, _controller(slow=0.01))
    frames: list[int] = []
    with prepare(path) as prepared:
        outcome, result = execute(
            prepared, "timed", publish=lambda frame: frames.append(frame["tick"])
        )
    assert "timing" not in result
    timing = OutcomeReader(outcome).timing()
    assert timing["ticks"] == 4
    assert timing["simulated_s"] == 4 * 1000 / 1e9
    assert timing["paced_to_wall_clock"] is True
    assert timing["frames_published"] == len(frames) == 5
    assert timing["stages_s"]["controller"] >= 0.04
    assert timing["loop_s"] >= timing["stages_s"]["controller"]
    assert timing["real_time_factor"] < 1
    assert set(timing["stages_s"]) >= {
        "initialize",
        "reset",
        "advance",
        "validate",
        "record",
        "cleanup",
    }
    assert inspect_outcome(outcome)["timing"] == timing
