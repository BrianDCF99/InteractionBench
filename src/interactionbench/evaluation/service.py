"""`evaluate()`: evaluate one finalized Outcome with one configuration, once per identity.

The result is a derived artifact beside the Outcome (see `artifacts`). Calling `evaluate()` again
with the same Outcome, inputs, configuration, evaluator and runtime reuses the completed result;
any change (including an upgraded dependency or a newly installed optional extra, which can make
an output that was not available before) gives a new identity and a new result folder. Every
call re-resolves and re-verifies the inputs (reference, model bundle, human import, robot profile,
scenario) before it looks for a reusable result, so a changed input is never answered with a
stale report.

An evaluation that cannot run (`unsupported`), that raised (`failed`) or that was interrupted
(`cancelled`) is recorded with its reason, and the next call tries again. A completed result whose
files no longer match its record is quarantined and evaluated again; `force=True` re-evaluates a
valid one the same way. The Outcome's own files and its execution result are never modified: an
evaluation result is not task success.
"""

import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import artifacts
from .config import EvaluationConfig, load_evaluation_config
from .context import ContextMismatch, RunContext, file_sha256, resolve_context
from .errors import EvaluationError, require_evaluator


@dataclass(frozen=True)
class EvaluationResult:
    """What `evaluate()` produced. `reused` is True when a completed result already existed."""

    status: str
    reused: bool
    evaluation_id: str
    directory: Path
    record: dict[str, Any] = field(repr=False)

    @property
    def reason(self) -> str | None:
        reason = self.record.get("reason")
        return str(reason) if reason is not None else None

    def summary(self) -> dict[str, Any]:
        """A JSON summary for the CLI: status, identity, folder, reason and the output names."""
        return {
            "status": self.status,
            "reused": self.reused,
            "evaluation_id": self.evaluation_id,
            "name": self.record.get("name"),
            "directory": str(self.directory),
            "reason": self.record.get("reason"),
            "outputs": sorted((self.record.get("outputs") or {}).keys()),
            "coverage": ((self.record.get("results") or {}).get("physics") or {}).get("coverage"),
        }


def _load(config: EvaluationConfig | Path | str) -> EvaluationConfig:
    if isinstance(config, EvaluationConfig):
        return config
    return load_evaluation_config(Path(config))


def _identity_document(
    config: EvaluationConfig, context: RunContext | None, partial: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    from .engine import input_files

    inputs: dict[str, str] = {}
    if context is not None:
        try:
            for role, path in input_files(config, context).items():
                inputs[role] = file_sha256(path) if path.is_file() else f"missing:{path.name}"
        except (OSError, ValueError) as error:
            inputs["error"] = f"{type(error).__name__}: {error}"
    document = {
        "evaluator": artifacts.evaluator_identity(),
        "outcome": context.identity() if context is not None else partial,
        "inputs": inputs,
        "config": config.document(),
    }
    return document, inputs


def evaluate(
    outcome_directory: Path | str,
    evaluation_config: EvaluationConfig | Path | str,
    *,
    evaluations_root: Path | None = None,
    force: bool = False,
) -> EvaluationResult:
    """Evaluate a finalized Outcome. See the module docstring.

    Raises EvaluationError when the configuration is invalid, the evaluator's dependencies are
    missing, or the Outcome is not finalized (nothing is written then). Every other problem is
    returned as a recorded `unsupported` or `failed` result. KeyboardInterrupt records a
    `cancelled` result and propagates.
    """
    config = _load(evaluation_config)
    require_evaluator()
    from .engine import preflight

    preflight(config)
    outcome = Path(outcome_directory).resolve()
    context: RunContext | None = None
    mismatch: ContextMismatch | None = None
    try:
        context = resolve_context(outcome, config)
    except ContextMismatch as error:
        mismatch = error
    partial = {
        "outcome_database": file_sha256(outcome / "run.sqlite3")
        if (outcome / "run.sqlite3").is_file()
        else None,
        "attempt": file_sha256(outcome / "attempt.json")
        if (outcome / "attempt.json").is_file()
        else None,
    }
    document, inputs = _identity_document(config, context, partial)
    identity = artifacts.evaluation_id(document)
    base = artifacts.evaluations_root(outcome, evaluations_root)
    target = base / artifacts.folder_name(config.name, identity)
    if not force:
        reused = _reusable(target, identity)
        if reused is not None:
            return reused
    with artifacts.identity_lock(base, identity) as first:
        # A caller that waited reuses what the holder produced, even when it asked to force.
        if not force or not first:
            reused = _reusable(target, identity)
            if reused is not None:
                return reused
        replaced = _retire(target, identity, force and first)
        record = _compute(
            config, context, mismatch, document, identity, base, target, inputs, replaced
        )
    return EvaluationResult(record["status"], False, identity, target, record)


def _reusable(target: Path, identity: str) -> EvaluationResult | None:
    record = artifacts.read_record(target)
    if (
        record is not None
        and record.get("status") == "completed"
        and record.get("evaluation_id") == identity
        and not artifacts.verify_outputs(target, record)
    ):
        return EvaluationResult("completed", True, identity, target, record)
    return None


def _retire(target: Path, identity: str, forced: bool) -> dict[str, Any] | None:
    """Move a completed result that must be recomputed into quarantine (under the identity lock):
    one whose files no longer match its record, or any when forced. Returns what was replaced."""
    record, damage = artifacts.inspect_record(target)
    damaged = record is None and damage and target.is_dir() and not target.is_symlink()
    if damaged and any(target.iterdir()):
        # A damaged record is kept for inspection, like a result whose files changed.
        reason = "the record is damaged: " + "; ".join(damage)
        moved = artifacts.quarantine(target, reason)
        return {"reason": reason, "quarantined_as": moved.name}
    if record is None or record.get("status") != "completed":
        return None
    problems = artifacts.verify_outputs(target, record)
    if record.get("evaluation_id") != identity:
        problems = [f"the folder holds evaluation {record.get('evaluation_id')}", *problems]
    if not problems and not forced:
        return None
    reason = "; ".join(problems) if problems else "replaced by an explicit re-evaluation (force)"
    moved = artifacts.quarantine(target, reason)
    return {"reason": reason, "quarantined_as": moved.name}


def _compute(
    config: EvaluationConfig,
    context: RunContext | None,
    mismatch: ContextMismatch | None,
    document: dict[str, Any],
    identity: str,
    base: Path,
    target: Path,
    inputs: dict[str, str],
    replaced: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started, clock = artifacts.now(), time.perf_counter()
    staging = artifacts.staging_folder(base, identity)
    record: dict[str, Any] = {
        "schema": artifacts.RECORD_SCHEMA,
        "evaluation_id": identity,
        "name": config.name,
        "started_at": started,
        "identity": document,
        "config_file": config.source.name if config.source is not None else None,
        "task_result_note": "evaluation results are metrics; the outcome's execution result and "
        "task_result are unchanged",
    }
    if replaced is not None:
        record["replaced"] = replaced
    interrupted: BaseException | None = None
    try:
        if mismatch is not None:
            raise mismatch
        assert context is not None
        record["outcome"] = context.identity()
        if context.unsupported is not None:
            record.update(status="unsupported", reason=context.unsupported)
        else:
            from .engine import run_metrics

            record["results"] = run_metrics(context, config, staging)
            record["status"] = "completed"
            record["reason"] = None
    except Exception as error:  # noqa: BLE001 - every evaluation failure is recorded, never lost
        (staging / "diagnostics.log").write_text(
            "".join(traceback.format_exception(error)), encoding="utf-8"
        )
        record.update(
            status="failed",
            reason=f"{type(error).__name__}: {error}",
            error={"type": type(error).__name__, "message": str(error)},
        )
    except BaseException as error:  # KeyboardInterrupt, SystemExit: recorded, then re-raised
        interrupted = error
        # Partial outputs are discarded; only the record says the evaluation was cancelled.
        for child in list(staging.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        record.update(
            status="cancelled",
            reason=f"interrupted ({type(error).__name__}) before the evaluation finished",
        )
    record["outputs"] = artifacts.output_listing(staging)
    record["finished_at"] = artifacts.now()
    record["duration_s"] = round(time.perf_counter() - clock, 3)
    record["inputs"] = inputs
    try:
        artifacts.publish(staging, target, record)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if interrupted is not None:
        raise interrupted
    return record


def evaluate_finalized(
    outcome: Path,
    result: dict[str, Any],
    evaluation_config: EvaluationConfig | Path | str,
    *,
    evaluations_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate an Outcome that a trial just finalized; never raises for evaluation problems.

    Returns the evaluation summary, with status `failed` and the reason when the evaluation could
    not even start. The trial's own result is not changed.
    """
    try:
        evaluation = evaluate(outcome, evaluation_config, evaluations_root=evaluations_root)
    except KeyboardInterrupt:
        raise
    except EvaluationError as error:
        return {"status": "failed", "reused": False, "reason": str(error), "evaluation_id": None}
    except Exception as error:  # noqa: BLE001 - the trial result must still be reported
        return {
            "status": "failed",
            "reused": False,
            "reason": f"{type(error).__name__}: {error}",
            "evaluation_id": None,
        }
    summary = evaluation.summary()
    summary["execution_status"] = result.get("status")
    return summary


def run_and_evaluate(
    setup: Path,
    run_id: str,
    evaluation_config: EvaluationConfig | Path | str,
    **run_options: Any,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Run one trial (`execution.run_attempt`), then evaluate its finalized, closed Outcome.

    The configuration, the evaluator's dependencies, the robot profile, scenario and metric
    selection are checked before the trial starts (`preflight`), so a mistake there never costs a
    simulation. Returns the Outcome directory, the execution result exactly as stored, and the
    evaluation summary.
    """
    from ..execution import run_attempt
    from .engine import preflight

    config = _load(evaluation_config)
    require_evaluator()
    preflight(config)
    outcome, result = run_attempt(Path(setup), run_id, **run_options)
    return outcome, result, evaluate_finalized(outcome, result, config)


def list_evaluations(outcome: Path, evaluations_root: Path | None = None) -> list[dict[str, Any]]:
    """The recorded evaluations of an Outcome, newest first: name, identity, status, reason."""
    found = []
    for folder, record, damage in artifacts.scan_results(Path(outcome), evaluations_root):
        if record is None:
            found.append(
                {
                    "folder": folder.name,
                    "name": None,
                    "evaluation_id": None,
                    "status": "invalid",
                    "reason": "; ".join(damage),
                    "finished_at": None,
                }
            )
            continue
        problems = (
            artifacts.verify_outputs(folder, record) if record.get("status") == "completed" else []
        )
        found.append(
            {
                "folder": folder.name,
                "name": record.get("name"),
                "evaluation_id": record.get("evaluation_id"),
                "status": "invalid" if problems else record.get("status"),
                "reason": "; ".join(problems) if problems else record.get("reason"),
                "finished_at": record.get("finished_at"),
            }
        )
    return found
