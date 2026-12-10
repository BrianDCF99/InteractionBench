"""Integrated evaluation of saved Outcomes.

`evaluate(outcome_directory, evaluation_config)` runs the evaluator's metrics on one finalized
Outcome and stores the result as a derived artifact beside it; `run_and_evaluate()` runs a trial
and then evaluates it. The evaluator itself is the `evalkit` package, installed with
`interactionbench[evaluation]`. Importing this package needs only the base install, so the CLI can
validate a configuration and report a missing extra before anything runs.
"""

from .config import CONFIG_SCHEMA, EvaluationConfig, load_evaluation_config, parse_evaluation_config
from .errors import (
    EvaluationBackendError,
    EvaluationConfigError,
    EvaluationError,
    EvaluationUnavailable,
    require_evaluator,
)
from .service import (
    EvaluationResult,
    evaluate,
    evaluate_finalized,
    list_evaluations,
    run_and_evaluate,
)

__all__ = [
    "CONFIG_SCHEMA",
    "EvaluationBackendError",
    "EvaluationConfig",
    "EvaluationConfigError",
    "EvaluationError",
    "EvaluationResult",
    "EvaluationUnavailable",
    "evaluate",
    "evaluate_finalized",
    "list_evaluations",
    "load_evaluation_config",
    "parse_evaluation_config",
    "require_evaluator",
    "run_and_evaluate",
]
