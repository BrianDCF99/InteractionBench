"""Errors of the integrated evaluation.

All derive from `InteractionBenchError`, so the CLI reports them with exit status 2 like every
other usage or input problem. An evaluation that ran and failed is not an exception: it is a
recorded result with status `failed` (see `artifacts`).
"""

from ..api import InteractionBenchError


class EvaluationError(InteractionBenchError):
    """An evaluation could not be started: missing dependency, unfinalized outcome, bad input."""


class EvaluationConfigError(EvaluationError):
    """The evaluation configuration is invalid."""


class EvaluationUnavailable(EvaluationError):
    """The evaluator's optional dependencies are not installed."""


class EvaluationBackendError(EvaluationUnavailable):
    """An evaluator dependency is installed but cannot start in this environment: MUJOCO_GL names
    an OpenGL backend this platform does not have, or a native library (a DLL, a shared object)
    fails to load or initialise."""


def _first_line(error: BaseException) -> str:
    text = str(error).strip().splitlines()
    return (text[0] if text else type(error).__name__)[:300]


def require_evaluator(*, simulation: bool = True) -> None:
    """Raise an actionable error when the evaluator's dependencies are missing: the
    `evaluation` extra (with MuJoCo) to evaluate, or only `evaluation-core` (`simulation=False`)
    to read and show saved evaluations.

    A dependency that is installed but cannot start here raises `EvaluationBackendError` with
    the cause and what to change: for MuJoCo the backend MUJOCO_GL names (an explicit choice is
    reported, never replaced) or a native library that failed to load."""
    modules = ("yaml", "matplotlib", "mujoco", "evalkit") if simulation else ("yaml", "matplotlib")
    missing = []
    broken: list[tuple[str, BaseException]] = []
    for module in modules:
        try:
            __import__(module)
        except ModuleNotFoundError as error:
            if error.name == module:
                missing.append({"yaml": "pyyaml"}.get(module, module))
            else:  # the package is there, a part of it (or one it needs) is not
                broken.append((module, error))
        except ImportError as error:  # a native library that does not load (Windows: a DLL)
            broken.append((module, error))
        except Exception as error:  # noqa: BLE001 - e.g. RuntimeError for an invalid MUJOCO_GL
            broken.append((module, error))
    extra = "evaluation" if simulation else "evaluation-core"
    if missing:
        raise EvaluationUnavailable(
            f"The evaluator needs {', '.join(missing)}: install interactionbench[{extra}]"
        )
    if broken:
        name, failure = broken[0]
        cause = f"{type(failure).__name__}: {_first_line(failure)}"
        if name == "mujoco":
            from evalkit.gl_backend import backend_hint

            raise EvaluationBackendError(
                f"MuJoCo is installed but cannot start here ({cause}); {backend_hint()}. "
                "MUJOCO_GL is used exactly as set: change or unset it; if a native library "
                f"failed to load, reinstall interactionbench[{extra}] for this Python and platform"
            ) from failure
        raise EvaluationBackendError(
            f"{name} cannot be imported ({cause}): install or reinstall "
            f"interactionbench[{extra}] for this Python and platform"
        ) from failure
