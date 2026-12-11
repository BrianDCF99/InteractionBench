"""Evaluation configuration: schema `interactionbench.evaluation-config.v1`.

A configuration names what an evaluation needs beyond the saved Outcome: the human motion import
the reference was retargeted from, the robot profile and scenario the legacy metrics use, the
metric selection and the numerical options. It is JSON or YAML (YAML needs PyYAML from the
`evaluation` extra). Relative paths resolve against the configuration file's folder; built-in
names (`robot: g1_mjlab`, `scenario: handshake`) select resources packaged with the evaluator.

A bare identifier (`g1_mjlab`, `handshake`) is always a built-in name, even when a file or folder
of that name happens to sit beside the configuration; a file is written with its suffix or a path
separator (`robots/mini.yaml`, `./handshake.yaml`), so incidental files never change how a
configuration is read.

Every field is validated here. Unknown fields are rejected so that a misspelled option never
silently falls back to a default. `clip` and `method` become file names of the result, so they must
be names (letters, digits, `_`, `-`, `.`). The numerical options take the same values as the
evaluator's `report` command: the speed threshold, contact tolerance and plot threshold may be
zero (a strict test), never negative.
"""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from ..files import json_text, parse_json
from .errors import EvaluationConfigError

CONFIG_SCHEMA = "interactionbench.evaluation-config.v1"
FINALIZED_STATUSES = ("completed", "terminated", "failed", "cancelled")
DEFAULT_STATUSES = ("completed", "terminated")
THEMES = ("light", "dark")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
TOP_LEVEL = {
    "schema",
    "name",
    "clip",
    "method",
    "scenario",
    "clips_config",
    "robot",
    "keypoint_profiles",
    "metrics",
    "human",
    "setup",
    "models",
    "statuses",
    "options",
    "thresholds",
}
HUMAN_FIELDS = {"import", "fps"}
OPTION_DEFAULTS: dict[str, Any] = {
    "floor_height_m": 0.0,
    "theta_m_s": 0.2,
    "contact_tolerance_cm": 2.0,
    "height_ratio": None,
    "plots": True,
    "theme": "light",
    "plot_tau_m": 0.35,
    "expect_f1": None,
    "viewer_mesh_group": 2,
    "frames": True,
}


@dataclass(frozen=True)
class EvaluationConfig:
    """A validated evaluation configuration with paths resolved against its file.

    `name` labels the result folders. `robot` and `scenario` are either a built-in name or a
    resolved path. `human_import`, `setup` and `models` are None when the context should come from
    the Outcome's recorded setup. `options` holds every numerical option with its default.
    """

    source: Path | None
    name: str
    clip: str | None
    method: str | None
    scenario: str | Path | None
    clips_config: Path | None
    robot: str | Path
    keypoint_profiles: tuple[str, ...] | None
    metrics: str | None
    human_import: Path | None
    human_fps: float
    setup: Path | None
    models: Mapping[str, Path] = field(default_factory=dict)
    statuses: tuple[str, ...] = DEFAULT_STATUSES
    options: Mapping[str, Any] = field(default_factory=dict)
    thresholds: Path | None = None
    option_overrides: tuple[str, ...] = ()

    def document(self) -> dict[str, Any]:
        """The configuration as a path-free JSON object (file inputs are identified separately)."""
        return {
            "schema": CONFIG_SCHEMA,
            "name": self.name,
            "clip": self.clip,
            "method": self.method,
            "scenario": _label(self.scenario),
            "clips_config": _label(self.clips_config),
            "robot": _label(self.robot),
            "keypoint_profiles": list(self.keypoint_profiles)
            if self.keypoint_profiles is not None
            else None,
            "metrics": self.metrics,
            "human": {"import": _label(self.human_import), "fps": self.human_fps},
            "setup": _label(self.setup),
            "models": {actor: _label(path) for actor, path in sorted(self.models.items())},
            "statuses": list(self.statuses),
            "options": dict(sorted(self.options.items())),
            "thresholds": _label(self.thresholds),
            "option_overrides": list(self.option_overrides),
        }

    def digest(self) -> str:
        """SHA-256 of `document()`; it changes with every semantic setting."""
        return hashlib.sha256(json_text(self.document()).encode()).hexdigest()


def _label(value: str | Path | None) -> str | None:
    """A built-in name as given; a file as its name only (its bytes are hashed elsewhere)."""
    if value is None:
        return None
    if isinstance(value, Path):
        return f"file:{value.name}"
    return value


def _text(document: Mapping[str, Any], key: str, where: str) -> str | None:
    value = document.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, str | int) or str(value).strip() == "":
        raise EvaluationConfigError(f"{where}: {key} must be a non-empty string")
    return str(value).strip()


def _path(base: Path, value: str, where: str) -> Path:
    if "\0" in value:
        raise EvaluationConfigError(f"{where}: a path contains a NUL character")
    return (base / Path(value).expanduser()).resolve()


BUILTIN = re.compile(r"[A-Za-z0-9_-]+")


def _name_or_path(base: Path, value: str, where: str) -> str | Path:
    """A bare identifier (letters, digits, `_`, `-`) is a built-in name, whatever files exist
    beside the configuration; anything with a suffix or a separator is a path."""
    if BUILTIN.fullmatch(value):
        return value
    return _path(base, value, where)


def _file_label(document: Mapping[str, Any], key: str, where: str) -> str | None:
    value = _text(document, key, where)
    if value is not None and not NAME.fullmatch(value):
        raise EvaluationConfigError(
            f"{where}: {key} must be 1-64 letters, digits, '_', '-' or '.', starting with a letter "
            f"or digit (it names result files), got {value!r}"
        )
    return value


def _number(
    value: Any, key: str, where: str, *, positive: bool = False, non_negative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise EvaluationConfigError(f"{where}: options.{key} must be a finite number")
    if positive and value <= 0:
        raise EvaluationConfigError(f"{where}: options.{key} must be positive")
    if non_negative and value < 0:
        raise EvaluationConfigError(f"{where}: options.{key} must be zero or positive")
    return float(value)


def _options(raw: Any, where: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise EvaluationConfigError(f"{where}: options must be an object")
    unknown = sorted(set(raw) - set(OPTION_DEFAULTS))
    if unknown:
        raise EvaluationConfigError(f"{where}: unknown options {unknown}")
    options = dict(OPTION_DEFAULTS)
    for key, value in raw.items():
        if key in ("floor_height_m",):
            options[key] = _number(value, key, where)
        elif key in ("theta_m_s", "contact_tolerance_cm", "plot_tau_m"):
            options[key] = _number(value, key, where, non_negative=True)
        elif key == "height_ratio":
            options[key] = None if value is None else _number(value, key, where, positive=True)
        elif key in ("plots", "frames"):
            if not isinstance(value, bool):
                raise EvaluationConfigError(f"{where}: options.{key} must be true or false")
            options[key] = value
        elif key == "theme":
            if value not in THEMES:
                raise EvaluationConfigError(f"{where}: options.theme must be one of {THEMES}")
            options[key] = value
        elif key == "viewer_mesh_group":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 31:
                raise EvaluationConfigError(
                    f"{where}: options.viewer_mesh_group must be an MJCF geom group 0..31"
                )
            options[key] = value
        elif key == "expect_f1":
            if value is not None and (
                not isinstance(value, str)
                or not re.fullmatch(r"[^@=]+@[0-9.]+=[0-9.]+", value.strip())
            ):
                raise EvaluationConfigError(
                    f"{where}: options.expect_f1 must be METHOD@TAU=VALUE or null"
                )
            options[key] = value.strip() if isinstance(value, str) else None
    return options


def parse_evaluation_config(
    document: Any, base: Path, source: Path | None = None
) -> EvaluationConfig:
    """Validate a configuration object; relative paths resolve against `base`."""
    where = str(source) if source is not None else "evaluation config"
    if not isinstance(document, Mapping):
        raise EvaluationConfigError(f"{where}: the configuration must be an object")
    if document.get("schema") != CONFIG_SCHEMA:
        raise EvaluationConfigError(
            f"{where}: schema must be {CONFIG_SCHEMA!r}, got {document.get('schema')!r}"
        )
    unknown = sorted(set(document) - TOP_LEVEL)
    if unknown:
        raise EvaluationConfigError(f"{where}: unknown fields {unknown}")
    name = _text(document, "name", where) or "evaluation"
    if not NAME.fullmatch(name):
        raise EvaluationConfigError(
            f"{where}: name must be 1-64 letters, digits, '_', '-' or '.', starting with a letter "
            "or digit"
        )
    robot = _text(document, "robot", where)
    if robot is None:
        raise EvaluationConfigError(
            f"{where}: robot is required: a built-in robot profile name (for example g1_mjlab) or "
            "a robot YAML file"
        )
    scenario = _text(document, "scenario", where)
    clips_config = _text(document, "clips_config", where)
    profiles = document.get("keypoint_profiles")
    if profiles is not None and (
        not isinstance(profiles, list)
        or not profiles
        or not all(isinstance(p, str) and p for p in profiles)
    ):
        raise EvaluationConfigError(f"{where}: keypoint_profiles must be a list of names")
    metrics = document.get("metrics")
    if isinstance(metrics, list):
        if not metrics or not all(isinstance(m, str) and m for m in metrics):
            raise EvaluationConfigError(f"{where}: metrics must be names")
        metrics = ",".join(metrics)
    elif metrics is not None and (not isinstance(metrics, str) or not metrics.strip()):
        raise EvaluationConfigError(f"{where}: metrics must be a preset or a list of metric keys")
    human = document.get("human") or {}
    if not isinstance(human, Mapping):
        raise EvaluationConfigError(f"{where}: human must be an object")
    unknown = sorted(set(human) - HUMAN_FIELDS)
    if unknown:
        raise EvaluationConfigError(f"{where}: unknown human fields {unknown}")
    human_import = _text(human, "import", where)
    fps = human.get("fps", 30.0)
    if isinstance(fps, bool) or not isinstance(fps, int | float) or not 0 < fps < 1000:
        raise EvaluationConfigError(f"{where}: human.fps must be a frame rate in (0, 1000)")
    models_raw = document.get("models") or {}
    if not isinstance(models_raw, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in models_raw.items()
    ):
        raise EvaluationConfigError(f"{where}: models must map actor IDs to model files")
    statuses = document.get("statuses", list(DEFAULT_STATUSES))
    if (
        not isinstance(statuses, list)
        or not statuses
        or any(s not in FINALIZED_STATUSES for s in statuses)
        or len(set(statuses)) != len(statuses)
    ):
        raise EvaluationConfigError(
            f"{where}: statuses must list finalized execution statuses from {FINALIZED_STATUSES}"
        )
    setup = _text(document, "setup", where)
    thresholds_name = _text(document, "thresholds", where)
    return EvaluationConfig(
        source=source,
        name=name,
        clip=_file_label(document, "clip", where),
        method=_file_label(document, "method", where),
        scenario=_name_or_path(base, scenario, where) if scenario is not None else None,
        clips_config=_path(base, clips_config, where) if clips_config is not None else None,
        robot=_name_or_path(base, robot, where),
        keypoint_profiles=tuple(profiles) if profiles is not None else None,
        metrics=metrics.strip() if isinstance(metrics, str) else None,
        human_import=_path(base, human_import, where) if human_import is not None else None,
        human_fps=float(fps),
        setup=_path(base, setup, where) if setup is not None else None,
        models={actor: _path(base, path, where) for actor, path in models_raw.items()},
        statuses=tuple(cast(list[str], statuses)),
        options=_options(document.get("options"), where),
        thresholds=_path(base, thresholds_name, where) if thresholds_name is not None else None,
        option_overrides=tuple(sorted((document.get("options") or {}).keys())),
    )


def load_evaluation_config(path: Path) -> EvaluationConfig:
    """Read and validate a JSON or YAML configuration file."""
    path = Path(path).expanduser().resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise EvaluationConfigError(f"Cannot read evaluation config {path}: {error}") from error
    if path.suffix.lower() == ".json":
        document = parse_json(text, str(path))
    else:
        try:
            import yaml
        except ImportError as error:
            raise EvaluationConfigError(
                "YAML evaluation configs need PyYAML: install interactionbench[evaluation], or "
                "write the configuration as JSON"
            ) from error
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise EvaluationConfigError(f"{path}: not valid YAML: {error}") from error
        # Round-trip through JSON so the YAML holds only JSON values (no dates, tags or NaN).
        try:
            document = json.loads(json.dumps(document, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise EvaluationConfigError(f"{path}: only JSON-compatible values: {error}") from error
    return parse_evaluation_config(document, path.parent, path)
