"""Evaluation results as derived artifacts beside an Outcome.

Layout: `<outcome>/evaluations/<name>-<id16>/` holds `evaluation.json` (schema
`interactionbench.evaluation.v1`) and the output files it lists with their SHA-256. The folder is
assembled in a hidden staging folder and renamed into place, so readers never see a partial result.
Nothing in the Outcome itself (`run.sqlite3`, `attempt.json`, `reference.json`, `scene/`) is ever
written.

The evaluation identity is the SHA-256 of the evaluator's code identity, the runtime it runs in
(Python, platform, the installed versions of the evaluation's dependencies, which optional outputs
can be made and the off-screen OpenGL backend: `evaluator_identity`), the Outcome's recorded
identities, the hashes of every input file and the configuration's semantic document. The same
call with the same inputs in the same environment therefore finds and reuses a completed result;
any changed setting, input, evaluator version or runtime (an upgraded dependency, a newly
installed optional extra such as `interactionbench[evaluation-web]`) gives a new identity and a
new folder, and the earlier result stays as it was.

A completed result is never overwritten while it is valid. A result whose files no longer match
its record (edited, deleted or replaced by a link) is moved to `evaluations/.quarantine/` with the
problems found, and the evaluation runs again; `force=True` does the same for a valid result.

Concurrency: callers evaluating the same identity hold an operating-system lock on
`.<id>.lock` (`fcntl.flock`, or `msvcrt.locking` on Windows), so the result is computed once and
the others wait and reuse it. The operating system releases the lock when its holder exits, even
after a crash, so no stale-lock cleanup (and no race between cleaners) exists.
"""

import datetime
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..files import json_text, read_bytes, shared_read
from ..locks import file_lock
from .config import NAME as _NAME
from .errors import EvaluationError

RECORD_SCHEMA = "interactionbench.evaluation.v1"
RECORD_FILE = "evaluation.json"
EVALUATIONS = "evaluations"
QUARANTINE = ".quarantine"
LOCK_TIMEOUT_S = 3600.0
STATUSES = ("completed", "unsupported", "failed", "cancelled")


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="microseconds")


# The distributions whose code an evaluation runs, or whose presence changes what it writes (the
# optional ones: trimesh and SciPy export the model's meshes, Pillow writes the rendered frames).
# Their installed versions are part of every evaluation's identity.
RUNTIME_DISTRIBUTIONS = (
    "numpy", "mujoco", "PyYAML", "matplotlib", "pillow", "trimesh", "scipy",
)  # fmt: skip
# Optional outputs and the imports they need, probed in the running process (a distribution can
# be installed and still not importable). An output that was not available when a result was
# computed is part of its identity, so the result is never reused once the output can be made.
CAPABILITY_IMPORTS = {
    "model_glb": ("trimesh",),  # engine.write_viewer: evalkit.third_party.ib_viewer.visuals
    "rendered_frames": ("PIL",),  # frames.render_clip
}


def evaluator_identity() -> dict[str, Any]:
    """What produced an evaluation: the evaluator's version and code digest (`code_identity`)
    and the runtime it ran in (`runtime_identity`). Both enter the evaluation identity, so a
    changed metric definition, an upgraded dependency or a newly installed optional extra never
    reuses an older result."""
    return {**code_identity(), "runtime": runtime_identity()}


@lru_cache(maxsize=1)
def code_identity() -> dict[str, Any]:
    """Versions and a digest of every source and configuration file the evaluation runs.

    The digest covers the legacy `evalkit` package (code, configs, scenarios) and this integration
    package, so a changed metric definition or default never reuses an older result. The files of
    an installed package do not change while it runs, so this is computed once per process.
    """
    import evalkit

    roots = [Path(evalkit.__file__).resolve().parent, Path(__file__).resolve().parent]
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            if (
                path.suffix not in (".py", ".yaml", ".json")
                or "web" in path.relative_to(root).parts
            ):
                continue
            digest.update(f"{root.name}/{path.relative_to(root).as_posix()}\0".encode())
            digest.update(path.read_bytes())
    return {
        "interactionbench": distribution_version("interactionbench"),
        "code_sha256": digest.hexdigest(),
    }


def distribution_version(name: str) -> str | None:
    """The installed version of a distribution, or None when it is not installed."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def capability(modules: tuple[str, ...]) -> str:
    """`available` when every module imports in this process, else `not_available: <module>`.
    Imported as the evaluation imports them (an `import` statement), so whatever stops the
    evaluation's import (a missing distribution, a broken one, an import hook) is seen here."""
    for module in modules:
        try:
            __import__(module)
        except ImportError:
            return f"not_available: {module}"
    return "available"


def runtime_identity() -> dict[str, Any]:
    """The runtime an evaluation runs in, computed on every call (an extra installed while a
    process runs is seen by its next evaluation): the Python version, the platform, the installed
    versions of `RUNTIME_DISTRIBUTIONS`, which optional outputs can be made
    (`CAPABILITY_IMPORTS`) and the off-screen OpenGL backend MuJoCo renders the frames with."""
    import platform
    import sys

    return {
        "python": f"{platform.python_implementation()} {sys.version_info[0]}.{sys.version_info[1]}",
        "platform": sys.platform,
        "distributions": {name: distribution_version(name) for name in RUNTIME_DISTRIBUTIONS},
        "capabilities": {name: capability(mods) for name, mods in CAPABILITY_IMPORTS.items()},
        "offscreen_gl": os.environ.get("MUJOCO_GL") or None,
        "replay_renderer": os.environ.get("IB_REPLAY_RENDERER", "auto"),
    }


def evaluation_id(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(json_text(dict(document)).encode()).hexdigest()


def folder_name(name: str, identity: str) -> str:
    return f"{name}-{identity[:16]}"


def evaluations_root(outcome: Path, root: Path | None = None) -> Path:
    return Path(root) if root is not None else Path(outcome) / EVALUATIONS


def inspect_record(folder: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """(record, []) for a structurally sound evaluation record of a result folder, else
    (None, the problems). A record that is a link, or in a folder that is a link, is not read."""
    path = folder / RECORD_FILE
    if folder.is_symlink() or path.is_symlink():
        return None, ["the result folder or its record is a link"]
    try:
        record = json.loads(read_bytes(path).decode("utf-8"))
    except FileNotFoundError:
        return None, [f"the result has no {RECORD_FILE}"]
    except (OSError, ValueError) as error:
        return None, [f"{RECORD_FILE} is unreadable ({type(error).__name__})"]
    problems = record_problems(record)
    return (record, []) if not problems else (None, problems)


def read_record(folder: Path) -> dict[str, Any] | None:
    """The evaluation record of a result folder, or None when it has none, it is unreadable or
    it is not structurally sound (`record_problems`)."""
    return inspect_record(folder)[0]


def _optional(value: Any, kind: type | tuple[type, ...]) -> bool:
    return value is None or isinstance(value, kind)


# Result blocks and viewer parts a reader of a completed record opens as objects (or finds absent).
_RESULT_BLOCKS = (
    "viewer", "frames", "physics", "curves", "human", "retargeter", "clip", "inputs", "options",
)  # fmt: skip
_VIEWER_PARTS = ("kinematic", "physics", "model", "scene")


def record_problems(record: Any) -> list[str]:
    """Structural problems of an evaluation record: every field a reader of the record relies on
    must have its type. [] when the record is sound. The outputs' bytes are checked separately
    (`verify_outputs`)."""
    if not isinstance(record, dict):
        return [f"{RECORD_FILE} is not a JSON object"]
    if record.get("schema") != RECORD_SCHEMA:
        return [f"{RECORD_FILE} is not {RECORD_SCHEMA}"]
    problems = []
    status = record.get("status")
    if status not in STATUSES:
        problems.append(f"unknown status {str(status)[:40]!r}")
    identity = record.get("evaluation_id")
    if not isinstance(identity, str) or len(identity) != 64 or not _hex(identity):
        problems.append("evaluation_id is not a SHA-256")
    name = record.get("name")
    if not isinstance(name, str) or not name:
        problems.append("name is not text")
    for key in ("started_at", "finished_at", "reason", "config_file"):
        if not _optional(record.get(key), str):
            problems.append(f"{key} is not text")
    duration = record.get("duration_s")
    if not _optional(duration, (int, float)) or isinstance(duration, bool):
        problems.append("duration_s is not a number")
    if not isinstance(record.get("identity"), dict):
        problems.append("identity is not an object")
    outputs = record.get("outputs")
    if not isinstance(outputs, dict):
        problems.append("outputs is not an object")
    else:
        for output, entry in outputs.items():
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("sha256"), str)
                or not _hex(entry["sha256"])
            ):
                problems.append(f"output {str(output)[:80]!r} has no SHA-256")
                break
    outcome = record.get("outcome")
    if outcome is not None or status == "completed":
        if not isinstance(outcome, dict):
            problems.append("outcome is not an object")
        elif status == "completed" and not all(
            isinstance(outcome.get(key), str) and outcome[key] for key in ("clip", "method")
        ):
            problems.append("outcome has no clip or method")
        elif status == "completed":
            # Both become URL components and file names of the pages (frames/CLIP/METHOD/...).
            for key in ("clip", "method"):
                if not _NAME.fullmatch(outcome[key]):
                    problems.append(f"outcome.{key} is not a name")
            if not _optional(outcome.get("reference_sha256"), str):
                problems.append("outcome.reference_sha256 is not text")
    results = record.get("results")
    if results is not None or status == "completed":
        problems += _results_problems(results)
    return problems


def _count(value: Any) -> bool:
    """A whole number from 0 (not a boolean)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _rate(value: Any) -> bool:
    """A finite number above 0 (not a boolean)."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and value == value
        and 0 < value < float("inf")
    )


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value == value


# Text fields of the result blocks that the pages, the static site and Apply read; each may be
# absent (a block that is unavailable says why in `reason`).
_TEXT_FIELDS = {
    "viewer": (),
    "frames": ("status", "reason"),
    "physics": ("status", "reason"),
    "curves": ("status", "file", "reason"),
    "human": ("label",),
    "retargeter": ("name",),
    "clip": (),
    "inputs": ("robot", "robot_file", "scenario_file", "scenario_origin"),
    "options": (),
}
_VIEWER_TEXT = {
    "kinematic": ("status", "file", "reason"),
    "physics": ("status", "file", "reason", "execution_status"),
    "model": ("status", "file", "reason"),
    "scene": ("status", "assets", "reason"),
}


def _results_problems(results: Any) -> list[str]:
    """Every nested field a reader of a completed record uses must have its type (absent is
    allowed: a block that was not made, or is unavailable, is not malformed)."""
    if not isinstance(results, dict):
        return ["results is not an object"]
    problems = [
        f"results.{key} is not an object"
        for key in _RESULT_BLOCKS
        if not _optional(results.get(key), dict)
    ]
    if not _optional(results.get("scenario"), str):
        problems.append("results.scenario is not text")
    for key in ("metrics", "profiles"):
        value = results.get(key)
        if not _optional(value, list):
            problems.append(f"results.{key} is not a list")
        elif isinstance(value, list) and not all(isinstance(v, str) for v in value):
            problems.append(f"results.{key} lists something that is not text")
    for section, fields in _TEXT_FIELDS.items():
        found = results.get(section)
        if isinstance(found, dict):
            for name in fields:
                if not _optional(found.get(name), str):
                    problems.append(f"results.{section}.{name} is not text")
    viewer = results.get("viewer")
    if isinstance(viewer, dict):
        if not (viewer.get("frames") is None or _count(viewer.get("frames"))):
            problems.append("results.viewer.frames is not a whole number")
        if not (viewer.get("fps") is None or _rate(viewer.get("fps"))):
            problems.append("results.viewer.fps is not a frame rate")
        if not _optional(viewer.get("actors"), list):
            problems.append("results.viewer.actors is not a list")
        for part in _VIEWER_PARTS:
            block = viewer.get(part)
            if not _optional(block, dict):
                problems.append(f"results.viewer.{part} is not an object")
                continue
            if not isinstance(block, dict):
                continue
            for name in _VIEWER_TEXT[part]:
                if not _optional(block.get(name), str):
                    problems.append(f"results.viewer.{part}.{name} is not text")
            if (
                part in ("kinematic", "physics")
                and block.get("status") == "available"
                and not _count(block.get("frames"))
            ):
                problems.append(f"results.viewer.{part} has no frame count")
            elif block.get("frames") is not None and not _count(block.get("frames")):
                problems.append(f"results.viewer.{part}.frames is not a whole number")
            if part == "model" and not (
                block.get("mesh_group") is None or _count(block.get("mesh_group"))
            ):
                problems.append("results.viewer.model.mesh_group is not a whole number")
            if part == "scene" and not (block.get("files") is None or _count(block.get("files"))):
                problems.append("results.viewer.scene.files is not a whole number")
    clip = results.get("clip")
    if isinstance(clip, dict):
        if not (clip.get("fps") is None or _rate(clip.get("fps"))):
            problems.append("results.clip.fps is not a number")
        if not (clip.get("frames") is None or _count(clip.get("frames"))):
            problems.append("results.clip.frames is not a whole number")
    physics = results.get("physics")
    if isinstance(physics, dict) and not _optional(physics.get("coverage"), dict):
        problems.append("results.physics.coverage is not an object")
    if results.get("thresholds") is not None:
        from .threshold_state import problem

        damage = problem(results["thresholds"])
        if damage is not None:
            problems.append("results.thresholds: " + damage)
    options = results.get("options")
    if isinstance(options, dict):
        for name, value in options.items():
            if not (value is None or _number(value)):
                problems.append(f"results.options.{str(name)[:40]} is not a number")
                break
    return problems


def _hex(text: str) -> bool:
    return all(c in "0123456789abcdef" for c in text)


def safe_relative(name: str) -> bool:
    """A relative POSIX name without empty, `.` or `..` parts, drive letters or backslashes."""
    parts = name.split("/")
    return (
        bool(name)
        and "\\" not in name
        and ":" not in name
        and "\0" not in name
        and not name.startswith("/")
        and all(part not in ("", ".", "..") for part in parts)
    )


def contained_file(folder: Path, name: str) -> Path | None:
    """`folder/name` when it is a regular file reached without any symbolic link (the folder
    itself, an intermediate folder or the file) and resolves inside `folder`; else None."""
    if not safe_relative(name) or folder.is_symlink():
        return None
    path = folder
    for part in name.split("/"):
        path = path / part
        if path.is_symlink():
            return None
    try:
        resolved = path.resolve(strict=True)
        base = folder.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(base) or not resolved.is_file():
        return None
    return path


def verify_outputs(folder: Path, record: Mapping[str, Any]) -> list[str]:
    """Problems with the outputs a record lists (missing, changed, linked or unsafe names); []
    when every output is valid."""
    problems = []
    outputs = record.get("outputs")
    if not isinstance(outputs, dict):
        return ["the record lists no outputs"]
    for name, entry in outputs.items():
        if not isinstance(name, str) or not safe_relative(name):
            problems.append(f"unsafe output name {name!r}")
            continue
        path = contained_file(folder, name)
        if path is None:
            problems.append(f"{name} is missing or not a regular file inside the result")
            continue
        try:
            digest = file_digest(path)
        except OSError:
            # The owner may remove or replace a result after containment was
            # checked but before/during the read. Isolate it like any missing
            # output, including when this scan races a whole-run deletion.
            problems.append(f"{name} is missing or unreadable inside the result")
            continue
        if not isinstance(entry, dict) or entry.get("sha256") != digest:
            problems.append(f"{name} changed after the evaluation")
    return problems


class OutputVerifier:
    """`verify_outputs` with a memory, for readers that check the same results again and again
    (the results server). The outputs of a result are hashed again only when the file-system
    signature of a listed file or of a folder on its way (device, inode, type, size, modification
    and change times) or the record's listing changed since they were last hashed; any edit,
    replacement, deletion or link swap changes that signature. Thread safe."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._seen: dict[str, tuple[Any, list[str]]] = {}

    def problems(self, folder: Path, record: Mapping[str, Any]) -> list[str]:
        key = str(folder)
        stamp = (_listing_digest(record), _signature(folder, record))
        with self._lock:
            cached = self._seen.get(key)
        if cached is not None and cached[0] == stamp:
            return list(cached[1])
        problems = verify_outputs(folder, record)
        # Signed again after hashing: a file changed while it was hashed is hashed next time.
        if (_listing_digest(record), _signature(folder, record)) == stamp:
            with self._lock:
                self._seen[key] = (stamp, problems)
        return list(problems)


def _listing_digest(record: Mapping[str, Any]) -> str:
    outputs = record.get("outputs")
    text = json.dumps(outputs, sort_keys=True, default=str)
    return hashlib.sha256(f"{record.get('evaluation_id')}\0{text}".encode()).hexdigest()


def _stat(path: Path) -> tuple[int, ...] | None:
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _signature(folder: Path, record: Mapping[str, Any]) -> tuple[Any, ...]:
    outputs = record.get("outputs")
    names = sorted(n for n in outputs if isinstance(n, str)) if isinstance(outputs, dict) else []
    folders = {""}
    for name in names:
        parts = name.split("/")[:-1]
        folders.update("/".join(parts[: i + 1]) for i in range(len(parts)))
    return (
        tuple((f, _stat(folder / f if f else folder)) for f in sorted(folders)),
        tuple((n, _stat(folder / n)) for n in names),
    )


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with shared_read(path) as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def output_listing(folder: Path) -> dict[str, dict[str, Any]]:
    """Every regular file below `folder` (except the record) with its size and SHA-256."""
    listing = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name != RECORD_FILE:
            name = path.relative_to(folder).as_posix()
            listing[name] = {"bytes": path.stat().st_size, "sha256": file_digest(path)}
    return listing


def scan_results(
    outcome: Path, root: Path | None = None
) -> list[tuple[Path, dict[str, Any] | None, list[str]]]:
    """Every result folder of an outcome as (folder, record, problems): sound records first,
    newest first, then the folders whose record is missing, unreadable or malformed (record None,
    with the problems), so one damaged result is reported without hiding the others."""
    base = evaluations_root(outcome, root)
    if base.is_symlink() or not base.is_dir():
        return []
    try:
        folders = sorted(base.iterdir())
    except OSError:
        return []
    found: list[tuple[Path, dict[str, Any] | None, list[str]]] = []
    damaged: list[tuple[Path, dict[str, Any] | None, list[str]]] = []
    for folder in folders:
        if folder.name.startswith("."):
            continue
        if folder.is_symlink() or not folder.is_dir():
            damaged.append((folder, None, ["the result is not a folder (or is a link)"]))
            continue
        record, problems = inspect_record(folder)
        (found if record is not None else damaged).append((folder, record, problems))

    def completed_order(item: tuple[Path, dict[str, Any] | None, list[str]]) -> tuple[str, int]:
        # Legacy records only kept whole seconds. Two evaluations can finish in
        # that interval; folder hashes have no chronological meaning. Use the
        # record's write time to resolve a timestamp tie, without reading outputs.
        try:
            modified = (item[0] / RECORD_FILE).lstat().st_mtime_ns
        except OSError:
            modified = -1
        return str((item[1] or {}).get("finished_at") or ""), modified

    found.sort(key=completed_order, reverse=True)
    return found + damaged


def list_results(outcome: Path, root: Path | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """Every structurally sound evaluation record of an outcome, newest first."""
    return [
        (folder, record) for folder, record, _ in scan_results(outcome, root) if record is not None
    ]


def identity_lock(base: Path, identity: str, timeout_s: float = LOCK_TIMEOUT_S) -> Any:
    """The lock of one evaluation identity (see the module docstring). Waiting longer than
    `timeout_s` raises `locks.LockTimeout` (an InteractionBenchError)."""
    return file_lock(
        base / f".{identity[:32]}.lock", timeout_s, "Another evaluation of this identity"
    )


# ---- publishing ------------------------------------------------------------------------------


def staging_folder(base: Path, identity: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".staging-{identity[:12]}-", dir=base))


def quarantine(target: Path, reason: str) -> Path:
    """Move a result folder out of the way into `.quarantine/` (kept for inspection) with a note
    of why; returns its new location."""
    place = target.parent / QUARANTINE
    place.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%f")
    moved = place / f"{target.name}-{stamp}"
    os.replace(target, moved)
    (moved.parent / f"{moved.name}.reason.txt").write_text(reason + "\n", encoding="utf-8")
    return moved


def publish(staging: Path, target: Path, record: Mapping[str, Any]) -> None:
    """Write the record into `staging` and move it to `target`. Only a missing or non-completed
    result is replaced: a completed one must have been quarantined first (the caller decides
    that, under the identity lock)."""
    (staging / RECORD_FILE).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if target.exists() or target.is_symlink():
        previous = read_record(target)
        if previous is not None and previous.get("status") == "completed":
            raise EvaluationError(f"Refusing to replace the completed result {target.name}")
        if target.is_symlink() or not target.is_dir():
            target.unlink()
        else:
            trash = Path(tempfile.mkdtemp(prefix=".replaced-", dir=target.parent))
            os.replace(target, trash / target.name)
            shutil.rmtree(trash, ignore_errors=True)
    os.replace(staging, target)
