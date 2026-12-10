"""Integrated evaluation of saved Outcomes: configuration, identity, reuse, honest statuses, CLI."""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

from evaluation_fixtures import write_trial  # noqa: E402

from interactionbench import cli  # noqa: E402
from interactionbench.evaluation import (  # noqa: E402
    CONFIG_SCHEMA,
    EvaluationConfigError,
    EvaluationError,
    evaluate,
    list_evaluations,
    load_evaluation_config,
    parse_evaluation_config,
    run_and_evaluate,
)
from interactionbench.evaluation.artifacts import RECORD_FILE  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402
from interactionbench.outcomes import ATTEMPT_FILE, OUTCOME_FILE  # noqa: E402

SPACES = "work dir with spaces"


@pytest.fixture(scope="module")
def trial(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    paths = write_trial(tmp_path_factory.mktemp("evaluation") / SPACES)
    outcome, result = run_attempt(paths["setup"], "complete")
    assert result["status"] == "completed"
    return {**paths, "outcome": outcome}


def _bytes(outcome: Path) -> dict[str, bytes]:
    return {name: (outcome / name).read_bytes() for name in (OUTCOME_FILE, ATTEMPT_FILE)}


def _copy_config(config: Path, target: Path, **changes: Any) -> Path:
    import yaml

    document = yaml.safe_load(config.read_text())
    for key, value in changes.items():
        if value is None:
            document.pop(key, None)
        else:
            document[key] = value
    target.write_text(yaml.safe_dump(document))
    return target


# ---- configuration -------------------------------------------------------------------------------


def test_config_resolves_paths_against_its_file_and_keeps_builtin_names(trial: dict[str, Path]):
    config = load_evaluation_config(trial["config"])
    assert config.name == "handshake-mini" and config.scenario == "handshake"
    assert config.robot == trial["robot"].resolve()
    assert config.human_import == trial["import"].resolve()
    assert config.statuses == ("completed", "terminated")
    assert config.options["theta_m_s"] == 0.2 and config.options["plots"] is True
    document = config.document()
    assert document["robot"] == "file:mini.yaml" and SPACES not in json.dumps(document)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema": "other"}, "schema must be"),
        ({"surprise": 1}, "unknown fields"),
        ({"robot": None}, "robot is required"),
        ({"statuses": ["unfinished"]}, "statuses must list"),
        ({"options": {"theta_m_s": -1}}, "must be zero or positive"),
        ({"options": {"height_ratio": 0}}, "must be positive"),
        ({"clip": "../escape"}, "clip must be"),
        ({"method": "a b"}, "method must be"),
        ({"options": {"colour": "red"}}, "unknown options"),
        ({"human": {"import": "x", "rate": 3}}, "unknown human fields"),
        ({"name": "../escape"}, "name must be"),
        ({"metrics": []}, "metrics must be names"),
    ],
)
def test_invalid_configs_are_rejected_with_the_reason(tmp_path: Path, change, message):
    document: dict[str, Any] = {"schema": CONFIG_SCHEMA, "robot": "g1_mjlab"}
    for key, value in change.items():
        if value is None:
            document.pop(key)
        else:
            document[key] = value
    with pytest.raises(EvaluationConfigError, match=message):
        parse_evaluation_config(document, tmp_path)


def test_json_configs_need_no_yaml_and_yaml_values_must_be_json(tmp_path: Path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"schema": CONFIG_SCHEMA, "robot": "g1_mjlab"}))
    assert load_evaluation_config(path).robot == "g1_mjlab"
    bad = tmp_path / "c.yaml"
    bad.write_text(f"schema: {CONFIG_SCHEMA}\nrobot: g1_mjlab\nclip: 2026-12-08\n")
    with pytest.raises(EvaluationConfigError, match="JSON-compatible"):
        load_evaluation_config(bad)


# ---- evaluation, identity and reuse --------------------------------------------------------------


def test_evaluation_writes_derived_reports_and_never_the_outcome(trial: dict[str, Path]):
    before = _bytes(trial["outcome"])
    result = evaluate(trial["outcome"], trial["config"])
    assert result.status == "completed" and not result.reused, result.reason
    assert result.directory.parent == trial["outcome"] / "evaluations"
    assert result.directory.name == f"handshake-mini-{result.evaluation_id[:16]}"
    outputs = set(result.record["outputs"])
    assert {"report.json", "report.csv", "report.txt", "metrics_long.csv"} <= outputs
    assert {"summary.txt", "summary.json", "gap_curves.json", "grouped_bars.png"} <= outputs
    report = json.loads((result.directory / "report.json").read_text())
    physics = report[0]["result"]["physics_ib"]["pd"]
    assert (
        physics["source"]["run_id"] == "complete"
        and physics["source"]["lineage"]["status"] == "verified"
    )
    assert physics["source"]["coverage"]["complete"] is True
    # effort receipts are per tick for the built-in MuJoCo simulation, so effort is measured
    assert physics["contact_force"]["joint_effort"]["status"] == "available"
    curves = json.loads((result.directory / "gap_curves.json").read_text())
    assert "ib_fixture_physics_pd" in curves["candidates"]
    assert _bytes(trial["outcome"]) == before
    record = json.loads((result.directory / RECORD_FILE).read_text())
    assert record["schema"] == "interactionbench.evaluation.v1"
    assert record["outcome"]["execution_status"] == "completed"
    assert "task_result" not in record["outcome"]
    text = (result.directory / "report.txt").read_text()
    assert "SMPL-X import by synthetic_test_import 1.0" not in text or "STAND-IN" not in text


def test_identical_calls_reuse_and_changed_settings_create_new_results(
    trial: dict[str, Path], tmp_path: Path
):
    first = evaluate(trial["outcome"], trial["config"])
    stamp = (first.directory / "report.json").stat().st_mtime_ns
    again = evaluate(trial["outcome"], trial["config"])
    assert again.reused and again.evaluation_id == first.evaluation_id
    assert (again.directory / "report.json").stat().st_mtime_ns == stamp
    changed = _copy_config(
        trial["config"],
        trial["config"].parent / "theta.yaml",
        options={"theta_m_s": 0.3, "plots": False},
    )
    other = evaluate(trial["outcome"], changed)
    assert other.status == "completed" and other.evaluation_id != first.evaluation_id
    assert other.directory != first.directory and "grouped_bars.png" not in other.record["outputs"]
    names = {entry["folder"] for entry in list_evaluations(trial["outcome"])}
    assert {first.directory.name, other.directory.name} <= names


def test_a_tampered_result_is_not_reused(trial: dict[str, Path]):
    config = _copy_config(
        trial["config"],
        trial["config"].parent / "tamper.yaml",
        name="tamper",
        options={"plots": False},
    )
    first = evaluate(trial["outcome"], config)
    (first.directory / "report.csv").write_text("edited\n")
    listed = {e["folder"]: e for e in list_evaluations(trial["outcome"])}
    assert listed[first.directory.name]["status"] == "invalid"
    before = _bytes(trial["outcome"])
    # Re-evaluating repairs the result: the damaged folder is quarantined (kept, with the reason)
    # and the same identity is computed again; the Outcome's own files are untouched.
    repaired = evaluate(trial["outcome"], config)
    assert repaired.status == "completed" and not repaired.reused
    assert repaired.evaluation_id == first.evaluation_id
    assert repaired.directory == first.directory
    assert "report.csv changed" in repaired.record["replaced"]["reason"]
    quarantine = trial["outcome"] / "evaluations" / ".quarantine"
    kept = quarantine / repaired.record["replaced"]["quarantined_as"]
    assert (kept / "report.csv").read_text() == "edited\n"
    assert "report.csv changed" in kept.with_name(kept.name + ".reason.txt").read_text()
    assert (repaired.directory / "report.csv").read_text() != "edited\n"
    assert evaluate(trial["outcome"], config).reused
    assert _bytes(trial["outcome"]) == before


def test_concurrent_identical_evaluations_compute_once(trial: dict[str, Path]):
    config = _copy_config(
        trial["config"],
        trial["config"].parent / "parallel.yaml",
        name="parallel",
        options={"plots": False},
    )
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda: results.append(evaluate(trial["outcome"], config)))
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert len(results) == 3 and {r.evaluation_id for r in results} == {results[0].evaluation_id}
    assert sorted(r.reused for r in results) == [False, True, True]
    # Only the operating-system lock files (never deleted, see artifacts) and the quarantine of an
    # earlier test stay; no staging folder or partial result is left behind.
    leftovers = [
        p.name
        for p in (trial["outcome"] / "evaluations").iterdir()
        if p.name.startswith(".")
        and not (p.is_file() and p.name.endswith(".lock"))
        and p.name != ".quarantine"
    ]
    assert leftovers == []


# ---- statuses: unfinalized, unsupported, failed, short ------------------------------------


def test_unfinished_outcomes_are_never_evaluated(trial: dict[str, Path], tmp_path: Path):
    from interactionbench.outcomes import reserve_outcome

    running = reserve_outcome(tmp_path / "runs", "running", trial["setup"])
    with pytest.raises(EvaluationError, match="unfinished"):
        evaluate(running, trial["config"])
    assert not (running / "evaluations").exists()


def _failing_controller(monkeypatch: pytest.MonkeyPatch, after: int) -> None:
    """The built-in PD controller, raising at its step number `after` (a failed trial)."""
    from interactionbench import plugins

    real = plugins.controller_factory

    def factory(plugin: Any) -> Any:
        make = real(plugin)

        def create(context: Any, settings: Any) -> Any:
            controller = make(context, settings)
            calls = [0]

            def step(observation: Any) -> Any:
                calls[0] += 1
                if calls[0] > after:
                    raise RuntimeError("the controller broke")
                return controller.step(observation)

            return SimpleNamespace(
                period_ticks=controller.period_ticks,
                reset=controller.reset,
                step=step,
                provenance=controller.provenance,
            )

        return create

    monkeypatch.setattr("interactionbench.environment.controller_factory", factory)


def test_failed_trials_and_missing_context_are_recorded_as_unsupported(
    trial: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = write_trial(tmp_path / "failing")
    _failing_controller(monkeypatch, after=30)
    outcome, result = run_attempt(paths["setup"], "breaks")
    assert result["status"] == "failed" and result["last_verified_tick"] == 30
    evaluation = evaluate(outcome, paths["config"])
    assert evaluation.status == "unsupported" and "'failed'" in str(evaluation.reason)
    # Allowed explicitly, a failed trial gets the reference metrics and an explicit physics gap.
    allowed = _copy_config(
        paths["config"],
        paths["config"].parent / "failed.yaml",
        statuses=["completed", "terminated", "failed"],
        options={"plots": False},
    )
    kinematic = evaluate(outcome, allowed)
    assert kinematic.status == "completed", kinematic.reason
    physics = kinematic.record["results"]["physics"]
    assert physics["status"] == "not_available" and "failed" in physics["reason"]
    report = json.loads((kinematic.directory / "report.json").read_text())
    assert "physics_ib" not in report[0]["result"]
    no_import = _copy_config(paths["config"], paths["config"].parent / "noimport.yaml", human=None)
    missing = evaluate(trial["outcome"], no_import)
    assert missing.status == "unsupported" and "human.import" in str(missing.reason)
    assert missing.record["outputs"] == {}
    # an unsupported record is retried, not reused
    assert not evaluate(trial["outcome"], no_import).reused


def test_a_trajectory_shorter_than_its_reference_is_measured_on_observed_frames(tmp_path: Path):
    paths = write_trial(tmp_path / "short", ticks=120)
    outcome, result = run_attempt(paths["setup"], "short")
    assert result["status"] == "completed" and result["last_verified_tick"] == 120
    evaluation = evaluate(outcome, paths["config"])
    assert evaluation.status == "completed", evaluation.reason
    coverage = evaluation.summary()["coverage"]
    assert coverage["complete"] is False and coverage["frames_observed"] < coverage["frames_total"]
    assert "NOT OBSERVED" in coverage["note"]
    curves = json.loads((evaluation.directory / "gap_curves.json").read_text())
    physics = curves["candidates"]["ib_fixture_physics_pd"]
    assert len(physics["values"]) == coverage["frames_observed"]  # never padded with the last pose


def test_a_model_changed_after_the_run_fails_with_the_identity_mismatch(tmp_path: Path):
    paths = write_trial(tmp_path / "moved")
    outcome, _ = run_attempt(paths["setup"], "moved")
    paths["model"].write_text(paths["model"].read_text() + "<!-- edited -->")
    evaluation = evaluate(outcome, paths["config"])
    assert evaluation.status == "failed" and "bundle" in str(evaluation.reason)
    assert (evaluation.directory / "diagnostics.log").is_file()


def test_the_human_import_must_be_the_one_the_reference_came_from(tmp_path: Path):
    paths = write_trial(tmp_path / "lineage")
    outcome, _ = run_attempt(paths["setup"], "lineage")
    other = tmp_path / "other import"
    shutil.copytree(paths["import"], other)
    motion = json.loads((other / "joint-motion.json").read_text())
    motion["actors"]["person1"]["positions"][0][0][0] += 0.5
    (other / "joint-motion.json").write_text(json.dumps(motion))
    config = _copy_config(
        paths["config"], paths["config"].parent / "other.yaml", human={"import": str(other)}
    )
    evaluation = evaluate(outcome, config)
    assert evaluation.status == "failed" and "not the one this reference came from" in str(
        evaluation.reason
    )


def test_stand_in_human_provenance_is_carried_into_the_report(tmp_path: Path):
    paths = write_trial(tmp_path / "standin", stand_in=True)
    outcome, _ = run_attempt(paths["setup"], "standin")
    config = _copy_config(
        paths["config"], paths["config"].parent / "s.yaml", options={"plots": False}
    )
    evaluation = evaluate(outcome, config)
    assert evaluation.status == "completed", evaluation.reason
    assert "WARNING SMPL-X STAND-IN" in (evaluation.directory / "report.txt").read_text()


# ---- Python orchestration and CLI ----------------------------------------------------------------


def test_run_and_evaluate_validates_first_and_keeps_the_execution_result(tmp_path: Path):
    paths = write_trial(tmp_path / "api")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": CONFIG_SCHEMA}))
    with pytest.raises(EvaluationConfigError):
        run_and_evaluate(paths["setup"], "never", bad)
    assert not (paths["runs"] / "never").exists()
    outcome, result, evaluation = run_and_evaluate(paths["setup"], "api", paths["config"])
    assert result["status"] == "completed" and result["task_result"] == "not_evaluated"
    assert evaluation["status"] == "completed" and evaluation["execution_status"] == "completed"


def test_cli_evaluate_and_run_evaluate(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    paths = write_trial(tmp_path / "cli")
    assert cli.main(["run", str(paths["setup"]), "--run-id", "x", "--evaluate"]) == 2
    assert "must be given together" in capsys.readouterr().err
    assert not (paths["runs"] / "x").exists()
    code = cli.main(
        ["run", str(paths["setup"]), "--run-id", "cli", "--evaluate", "--evaluation-config"]
        + [str(paths["config"])]
    )
    printed = json.loads(capsys.readouterr().out)
    assert code == 0 and printed["result"]["status"] == "completed"
    assert printed["evaluation"]["status"] == "completed" and "replay" not in printed
    outcome = Path(printed["outcome"])
    assert cli.main(["evaluate", str(outcome), "--config", str(paths["config"])]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["reused"] and summary["evaluation_id"] == printed["evaluation"]["evaluation_id"]
    unsupported = _copy_config(paths["config"], paths["config"].parent / "u.yaml", human=None)
    assert cli.main(["evaluate", str(outcome), "--config", str(unsupported)]) == 1
    assert "unsupported" in capsys.readouterr().err
    code = cli.main(
        ["run", str(paths["setup"]), "--run-id", "cli2", "--evaluate", "--evaluation-config"]
        + [str(unsupported)]
    )
    out = capsys.readouterr()
    assert (
        code == cli.EVALUATION_INCOMPLETE
        and json.loads(out.out)["evaluation"]["status"] == "unsupported"
    )


def test_metrics_command_delegates_to_the_evaluator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert cli.main(["metrics", "list-metrics", "--metrics", "quick"]) == 0
    assert "hand_gap" in capsys.readouterr().out
    clip = tmp_path / "synthetic clip.npz"
    assert cli.main(["metrics", "synth", "--out", str(clip)]) == 0 and clip.is_file()
    assert (
        cli.main(
            [
                "metrics",
                "run",
                "--clip",
                str(clip),
                "--scenario",
                "hug",
                "--out",
                str(tmp_path / "r"),
            ]
        )
        == 0
    )
    assert cli.main(["metrics", "no-such-command"]) == 2


def test_trial_execution_imports_no_evaluator_or_web_dependency(tmp_path: Path):
    paths = write_trial(tmp_path / "imports")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from interactionbench.execution import run_attempt\n"
        f"run_attempt(Path({str(paths['setup'])!r}), 'imports')\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
        "('evalkit', 'matplotlib', 'yaml', 'trimesh', 'scipy', 'interactionbench.evaluation'))\n"
        "heavy += sorted(m for m in sys.modules if m.startswith('interactionbench.evaluation'))\n"
        "print(heavy)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout


def test_run_cli_does_not_import_the_evaluator_without_evaluate(tmp_path: Path):
    paths = write_trial(tmp_path / "cli imports")
    code = (
        "import sys\n"
        "from interactionbench import cli\n"
        f"cli.main(['run', {str(paths['setup'])!r}, '--run-id', 'plain'])\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('evalkit', 'matplotlib')))\n"
    )
    env = {**os.environ, "MPLBACKEND": "Agg"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"
