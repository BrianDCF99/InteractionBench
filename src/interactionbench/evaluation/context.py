"""Resolve what an evaluation of one Outcome needs, and check that it belongs together.

The saved Outcome alone is not enough for the legacy metrics: they compare the simulated robots
with the reference they tracked and with the human motion the reference was retargeted from, and
they need the robot model for forward kinematics. This module finds each input and verifies its
recorded identity before anything is computed:

- the Outcome must be finalized (`inspect_outcome`), never a running or abandoned attempt;
- `reference.json` beside the database must hash to the manifest's `reference_sha256`;
- each actor's model resolves from the configuration's `models`, else from the recorded setup
  (`attempt.json` names it; the configuration's `setup` can point at a moved copy), and its bundle
  digest must equal the manifest's `models[actor].sha256`;
- the human import folder comes from the configuration, else from the setup's `source` when that
  is an import's `joint-motion.json` (the legacy adapter then checks its receipt and lineage).

A missing input makes the evaluation `unsupported` with the reason; a contradicting identity
raises `ContextMismatch`, which the evaluation records as `failed`.

The clip label groups evaluations of the same human motion: unless the configuration names a
`clip`, it is the import's source name and the first digits of its `joint-motion.json` hash
(`synthetic-1a2b3c4d`). Trials of one motion with different controllers or simulations therefore
share a clip and appear side by side; the run ID only names the physics run.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..api import InteractionBenchError
from ..files import directory_hash
from ..outcomes import OUTCOME_FILE, OutcomeReader, inspect_outcome
from .config import EvaluationConfig
from .errors import EvaluationError

JOINT_MOTION = "joint-motion.json"
IMPORT_RECEIPT = "import-receipt.json"
NOT_FINALIZED = ("unfinished", "missing")


class ContextMismatch(EvaluationError):
    """An input exists but its identity contradicts what the Outcome recorded."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RunContext:
    """Everything resolved for one evaluation. `unsupported` names why it cannot run, else None."""

    outcome: Path
    run_id: str
    classification: str
    execution_status: str | None
    last_verified_tick: int | None
    database_sha256: str | None
    attempt_sha256: str | None
    reference: Path | None
    reference_sha256: str | None
    actors: tuple[str, ...]
    model: Path | None
    model_bundle_sha256: str | None
    human_import: Path | None
    joint_motion_sha256: str | None
    receipt_sha256: str | None
    setup: Path | None
    clip: str
    method: str
    unsupported: str | None

    def identity(self) -> dict[str, Any]:
        """The recorded identities that enter the evaluation identity (no local paths)."""
        return {
            "run_id": self.run_id,
            "classification": self.classification,
            "execution_status": self.execution_status,
            "last_verified_tick": self.last_verified_tick,
            "database_sha256": self.database_sha256,
            "attempt_sha256": self.attempt_sha256,
            "reference_sha256": self.reference_sha256,
            "actors": list(self.actors),
            "model_bundle_sha256": self.model_bundle_sha256,
            "joint_motion_sha256": self.joint_motion_sha256,
            "import_receipt_sha256": self.receipt_sha256,
            "clip": self.clip,
            "method": self.method,
        }


def _setup_path(
    outcome: Path, config: EvaluationConfig, attempt: dict[str, Any] | None
) -> Path | None:
    if config.setup is not None:
        return config.setup
    recorded = (attempt or {}).get("setup")
    if isinstance(recorded, str) and recorded:
        candidate = Path(recorded)
        if not candidate.is_absolute():
            candidate = (outcome / candidate).resolve()
        if candidate.is_file():
            return candidate
    return None


def _retargeter(reference_document: dict[str, Any]) -> str | None:
    provenance = reference_document.get("provenance")
    if not isinstance(provenance, dict):
        return None
    retargeter = provenance.get("retargeter")
    if not isinstance(retargeter, dict):
        return None
    identity = retargeter.get("identity")
    name = identity.get("name") if isinstance(identity, dict) else retargeter.get("name")
    return str(name) if isinstance(name, str) and name else None


def safe_label(text: str, fallback: str) -> str:
    """`text` as a file-name-safe label: letters, digits, `_`, `-` and `.`, starting with a letter
    or digit, at most 48 characters."""
    label = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "_-.") else "_" for ch in text)
    label = label.lstrip("._-")[:48].rstrip("._-")
    return label or fallback


def source_clip(receipt: Path, joint_motion_sha256: str) -> str:
    """The default clip label of a human import (see the module docstring)."""
    name = ""
    try:
        import json

        document = json.loads(receipt.read_text(encoding="utf-8"))
        source = document.get("source") if isinstance(document, dict) else None
        if isinstance(source, dict) and isinstance(source.get("name"), str):
            name = Path(source["name"]).stem
    except (OSError, ValueError):
        name = ""
    return f"{safe_label(name, 'motion')}-{joint_motion_sha256[:8]}"


def resolve_context(outcome: Path, config: EvaluationConfig) -> RunContext:
    """Resolve and verify the inputs of an evaluation (see the module docstring).

    Raises EvaluationError when the Outcome is not finalized: an attempt that is still running or
    was abandoned is never evaluated.
    """
    outcome = Path(outcome).resolve()
    report = inspect_outcome(outcome)
    classification = str(report["classification"])
    if classification in NOT_FINALIZED:
        raise EvaluationError(
            f"The outcome is {classification}: only finalized outcomes are evaluated"
            + (
                f" (last durable tick {report['last_durable_tick']})"
                if report.get("last_durable_tick") is not None
                else ""
            )
        )
    attempt = report.get("attempt")
    attempt_sha = (
        file_sha256(outcome / "attempt.json") if (outcome / "attempt.json").is_file() else None
    )
    manifest = report.get("manifest") or {}
    result = report.get("result") or {}
    run_id = str(manifest.get("run_id") or (attempt or {}).get("run_id") or outcome.name)
    database = outcome / OUTCOME_FILE
    database_sha = file_sha256(database) if database.is_file() else None
    execution_status = result.get("status") if result else None
    base: dict[str, Any] = {
        "outcome": outcome,
        "run_id": run_id,
        "classification": classification,
        "execution_status": execution_status,
        "last_verified_tick": result.get("last_verified_tick") if result else None,
        "database_sha256": database_sha,
        "attempt_sha256": attempt_sha,
        "reference": None,
        "reference_sha256": None,
        "actors": tuple(sorted((manifest.get("models") or {}).keys())),
        "model": None,
        "model_bundle_sha256": None,
        "human_import": None,
        "joint_motion_sha256": None,
        "receipt_sha256": None,
        "setup": None,
        "clip": config.clip or safe_label(run_id, "run"),
        "method": config.method or "ib_reference",
    }

    def unsupported(reason: str, **values: Any) -> RunContext:
        return RunContext(**{**base, **values, "unsupported": reason})

    if classification.startswith("initialization_"):
        return unsupported(
            f"the attempt ended during initialization ({classification}); there is no executed "
            "trajectory to evaluate"
        )
    if execution_status not in config.statuses:
        return unsupported(
            f"execution status {execution_status!r} is not among the configured statuses "
            f"{list(config.statuses)}"
        )
    if result.get("last_verified_tick") is None:
        return unsupported("the outcome has no verified state sample")
    schema = manifest.get("schema")
    if schema != "interactionbench.outcome.sqlite.v3":
        return unsupported(
            f"the outcome database schema is {schema!r}; the evaluator reads "
            "interactionbench.outcome.sqlite.v3 only (run the setup again to regenerate it)"
        )
    recorded_reference = manifest.get("reference_sha256")
    if recorded_reference is None:
        return unsupported(
            "the trial used no reference; the evaluator compares the executed trajectory with the "
            "reference and the human motion it was retargeted from"
        )
    reference = outcome / "reference.json"
    if not reference.is_file():
        return unsupported("the outcome folder has no reference.json")
    reference_sha = file_sha256(reference)
    if reference_sha != recorded_reference:
        raise ContextMismatch(
            f"reference.json ({reference_sha[:16]}) is not the reference the manifest records "
            f"({str(recorded_reference)[:16]}); the folder was changed after the trial"
        )
    base.update(reference=reference, reference_sha256=reference_sha)
    try:
        import json

        reference_document = json.loads(reference.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContextMismatch(f"reference.json cannot be read: {error}") from error
    retargeter = _retargeter(reference_document if isinstance(reference_document, dict) else {})
    if config.method is None and retargeter is not None:
        base["method"] = f"ib_{safe_label(retargeter, 'reference')}"
    actors = base["actors"]
    if len(actors) != 2:
        return unsupported(
            f"the evaluator's metrics compare exactly two actors; this outcome has {len(actors)}"
        )
    setup = _setup_path(outcome, config, attempt if isinstance(attempt, dict) else None)
    base["setup"] = setup
    recorded_models = {a: (manifest["models"][a] or {}).get("sha256") for a in actors}
    if len(set(recorded_models.values())) != 1:
        return unsupported(
            "the actors were simulated with different models; the evaluator's reference adapter "
            "converts both actors with one model"
        )
    setup_actors = (manifest.get("setup") or {}).get("actors") or {}
    model_paths: dict[str, Path] = {}
    for actor in actors:
        if actor in config.models:
            model_paths[actor] = config.models[actor]
        elif setup is not None and isinstance((setup_actors.get(actor) or {}).get("model"), str):
            model_paths[actor] = (setup.parent / setup_actors[actor]["model"]).resolve()
        else:
            return unsupported(
                f"the model of actor {actor!r} cannot be found: the recorded setup is not "
                "available on this machine; set `setup` or `models` in the evaluation config"
            )
    for actor, path in model_paths.items():
        if not path.is_file():
            return unsupported(
                f"the model of actor {actor!r} is missing ({path.name}); set `setup` or "
                "`models` in the evaluation config"
            )
        try:
            digest = directory_hash(path)
        except InteractionBenchError as error:
            raise ContextMismatch(f"model of actor {actor!r}: {error}") from error
        if digest != recorded_models[actor]:
            raise ContextMismatch(
                f"the model folder of actor {actor!r} is bundle {digest[:16]}, but the outcome was "
                f"simulated with bundle {str(recorded_models[actor])[:16]}; pass the model folder "
                "the run used"
            )
    model = model_paths[actors[0]]
    base.update(model=model, model_bundle_sha256=recorded_models[actors[0]])
    human_import = config.human_import
    if human_import is None and setup is not None:
        source = (manifest.get("setup") or {}).get("source")
        if isinstance(source, str):
            candidate = (setup.parent / source).resolve()
            if candidate.name == JOINT_MOTION and (candidate.parent / IMPORT_RECEIPT).is_file():
                human_import = candidate.parent
    if human_import is None:
        return unsupported(
            "the human motion import (a folder with joint-motion.json and import-receipt.json) is "
            "needed for the metrics that compare with the human; set human.import in the "
            "evaluation config"
        )
    motion, receipt = human_import / JOINT_MOTION, human_import / IMPORT_RECEIPT
    if not (motion.is_file() and receipt.is_file()):
        return unsupported(
            f"the human import folder {human_import.name} lacks {JOINT_MOTION} or {IMPORT_RECEIPT}"
        )
    joint_sha = file_sha256(motion)
    base.update(
        human_import=human_import,
        joint_motion_sha256=joint_sha,
        receipt_sha256=file_sha256(receipt),
        clip=config.clip or source_clip(receipt, joint_sha),
    )
    return RunContext(**{**base, "unsupported": None})


def outcome_summary(outcome: Path) -> dict[str, Any]:
    """Classification and execution facts of an outcome, without local paths."""
    report = inspect_outcome(Path(outcome))
    result = report.get("result") or {}
    manifest = report.get("manifest") or {}
    timing = report.get("timing") or {}
    summary: dict[str, Any] = {
        "run_id": manifest.get("run_id") or (report.get("attempt") or {}).get("run_id"),
        "classification": report["classification"],
        "execution_status": result.get("status"),
        "task_result": result.get("task_result"),
        "reason": result.get("reason"),
        "termination": result.get("termination"),
        "last_verified_tick": result.get("last_verified_tick"),
        "last_durable_tick": report.get("last_durable_tick"),
        "cleanup": (result.get("cleanup") or {}).get("status"),
        "failure_phase": (result.get("failure") or {}).get("phase"),
        "timestep_ns": manifest.get("timestep_ns"),
        "actors": sorted((manifest.get("models") or {}).keys()),
        "controller": ((manifest.get("setup") or {}).get("controller") or {}).get("name"),
        "simulation": ((manifest.get("simulation") or {}).get("engine")),
        "has_reference": manifest.get("reference_sha256") is not None,
        "has_scene": manifest.get("scene") is not None,
        "schema": manifest.get("schema"),
        "simulated_s": timing.get("simulated_s"),
    }
    if report["classification"].startswith("initialization_"):
        failure = (report.get("attempt") or {}).get("failure") or {}
        summary["failure_phase"] = failure.get("phase")
        summary["reason"] = failure.get("message")
    return summary


def outcome_reader(outcome: Path) -> OutcomeReader:
    return OutcomeReader(Path(outcome))
