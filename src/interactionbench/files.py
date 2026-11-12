"""Deterministic JSON, safe relative paths, and model input identities."""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .api import ExperimentError


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate key {name!r}")
        result[name] = value
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value} is outside the finite float range")
    return number


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON number")


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (OSError, ValueError) as error:
        raise ExperimentError(f"Cannot read {path}: {error}") from error


def json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write_json(path: Path, value: Any) -> None:
    """Publish a complete new file. Concurrent writers cannot replace it."""
    data = json_text(value) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / "payload"
        pending.write_text(data, encoding="utf-8")
        os.link(pending, path)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_hash(entrypoint: Path) -> str:
    root = entrypoint.parent
    members = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ExperimentError(f"Model bundle contains a symlink: {path}")
        if path.is_file():
            members[path.relative_to(root).as_posix()] = file_hash(path)
    payload = {"entrypoint": entrypoint.name, "files": members}
    return hashlib.sha256(json_text(payload).encode()).hexdigest()


def asset_path(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ExperimentError(f"{label} must be a relative path")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ExperimentError(f"{label} must stay within the experiment directory")
    return path


def fields(
    value: Any, label: str, *, required: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExperimentError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ExperimentError(f"{label}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return value


def integer(value: Any, label: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ExperimentError(f"{label} must be an integer greater than or equal to {minimum}")
    return value
