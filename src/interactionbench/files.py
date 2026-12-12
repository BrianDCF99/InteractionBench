"""Deterministic JSON, safe relative paths, atomic publication, and model input identities."""

import ctypes
import errno
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, BinaryIO, cast

from .api import InteractionBenchError


def shared_read(path: Path) -> BinaryIO:
    """Open a file for reading without blocking atomic replacement/removal on Windows.

    Python's CRT reader shares reads/writes but omits FILE_SHARE_DELETE. Result owners
    must still be able to remove an immutable run while the catalogue reads it.
    The descriptor owns its handle; normal context-manager close releases it.
    """
    if sys.platform == "win32":
        import msvcrt

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        create.restype = ctypes.c_void_p
        close = kernel.CloseHandle
        close.argtypes, close.restype = [ctypes.c_void_p], ctypes.c_int
        handle = create(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            close(handle)
            raise
        try:
            return os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise
    return path.open("rb")


def read_bytes(path: Path) -> bytes:
    with shared_read(path) as stream:
        return stream.read()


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


def _strict_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def read_json(path: Path) -> Any:
    try:
        return _strict_loads(read_bytes(path).decode("utf-8"))
    except (OSError, ValueError) as error:
        raise InteractionBenchError(f"Cannot read {path}: {error}") from error


def parse_json(text: str, label: str) -> Any:
    """Parse JSON text with the same rules as `read_json`: unique keys, finite numbers."""
    try:
        return _strict_loads(text)
    except ValueError as error:
        raise InteractionBenchError(f"{label} is not valid JSON: {error}") from error


def json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def json_object(value: Any, label: str) -> dict[str, Any]:
    """A detached copy of a mapping that is finite JSON and is written exactly as given.

    Rejects non-finite numbers, non-string keys, tuples and other values that JSON would
    silently convert, so that the file on disk matches what the caller passed.
    """
    if not isinstance(value, Mapping):
        raise InteractionBenchError(f"{label} must be a JSON object")
    document = dict(value)
    try:
        text = json_text(document)
    except (TypeError, ValueError) as error:
        raise InteractionBenchError(f"{label} must be finite JSON data: {error}") from error
    copy = json.loads(text)
    if copy != document:
        raise InteractionBenchError(
            f"{label} must contain only objects with string keys, lists, strings, "
            "finite numbers, booleans and null"
        )
    return cast(dict[str, Any], copy)


def write_json(path: Path, value: Any) -> None:
    """Publish a complete new file. Concurrent writers cannot replace it."""
    data = json_text(value) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / "payload"
        pending.write_text(data, encoding="utf-8", newline="\n")
        os.link(pending, path)


def replace_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON file that this process owns.

    Readers see either the previous file or the complete new one. If writing or replacing
    fails, the temporary file is removed and the original error propagates.
    """
    data = json_text(value) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    pending: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f".{path.name}.", delete=False, encoding="utf-8"
        ) as stream:
            pending = Path(stream.name)
            stream.write(data)
        os.replace(pending, path)
    except BaseException as error:
        if pending is not None:
            try:
                pending.unlink(missing_ok=True)
            except OSError as cleanup:
                error.add_note(f"Removing the temporary file {pending} also failed: {cleanup}")
        raise


# Flags of the native no-replace renames.
_RENAME_NOREPLACE = 1  # Linux renameat2
_RENAME_EXCL = 0x00000004  # macOS renamex_np
_AT_FDCWD = -100  # Linux


def _native_rename_noreplace() -> Callable[[bytes, bytes], int]:
    """The C call that renames without replacing, for this platform."""
    if not sys.platform.startswith("linux") and sys.platform != "darwin":
        raise OSError(
            errno.ENOSYS,
            f"atomic no-replace rename is not supported on {sys.platform}; refusing to publish a "
            "directory that could overwrite an existing one",
        )
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux"):
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(
                errno.ENOSYS,
                "this C library has no renameat2, so a directory cannot be published "
                "without risking an overwrite",
            )
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        return lambda old, new: renameat2(_AT_FDCWD, old, _AT_FDCWD, new, _RENAME_NOREPLACE)
    renamex_np = libc.renamex_np
    renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    renamex_np.restype = ctypes.c_int
    return lambda old, new: renamex_np(old, new, _RENAME_EXCL)


def publish_directory(staging: Path, destination: Path) -> None:
    """Atomically rename the directory `staging` to `destination`, which must not exist.

    The rename never replaces anything: if any entry, even an empty directory created
    concurrently, appears at `destination` before the rename, `FileExistsError` is raised
    and both paths are left as they were. Linux uses `renameat2(RENAME_NOREPLACE)`, macOS
    `renamex_np(RENAME_EXCL)`, and Windows `os.rename`, which never overwrites. Any other
    platform, or a file system without native support, raises `OSError` instead of
    falling back to a rename that could overwrite.
    """
    if sys.platform == "win32":
        os.rename(staging, destination)
        return
    rename = _native_rename_noreplace()
    if rename(os.fsencode(staging), os.fsencode(destination)) != 0:
        code = ctypes.get_errno()
        # OSError picks the matching subclass, FileExistsError for EEXIST.
        raise OSError(code, os.strerror(code), str(staging), None, str(destination))


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_revision(root: Path) -> str | None:
    """HEAD commit of the Git checkout rooted exactly at ``root``, or None.

    Only a directory with its own ``.git`` entry (a directory, or the file a linked
    worktree or submodule uses) qualifies, so an unpacked source tree inside some other
    repository never reports that repository's revision. Returns None when Git is not
    installed, cannot be started, exceeds 30 seconds, or exits with an error.
    """
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def tree_hash(root: Path, suffixes: tuple[str, ...]) -> str:
    """Identity of the files with the given suffixes below root, keyed by relative path."""
    members = {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in suffixes and not path.is_symlink()
    }
    return hashlib.sha256(json_text(members).encode()).hexdigest()


def directory_hash(entrypoint: Path) -> str:
    root = entrypoint.parent
    members = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise InteractionBenchError(f"Model bundle contains a symlink: {path}")
        if path.is_file():
            members[path.relative_to(root).as_posix()] = file_hash(path)
    payload = {"entrypoint": entrypoint.name, "files": members}
    return hashlib.sha256(json_text(payload).encode()).hexdigest()


def asset_path(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise InteractionBenchError(f"{label} must be a relative path")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise InteractionBenchError(f"{label} must stay within the directory {root}")
    return path


def fields(
    value: Any, label: str, *, required: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InteractionBenchError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise InteractionBenchError(
            f"{label}: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    return value


def integer(value: Any, label: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise InteractionBenchError(
            f"{label} must be an integer greater than or equal to {minimum}"
        )
    return value
