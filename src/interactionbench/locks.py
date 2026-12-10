"""Operating-system file locks that release themselves when their holder exits.

`file_lock(path)` holds an exclusive lock on `path` (`fcntl.flock`, or `msvcrt.locking` on
Windows). The lock belongs to the open file, so a process that crashes releases it and no
stale-lock cleanup is needed (or can race). The lock file is created when missing and never
deleted: deleting a lock file while others wait on it would let two holders in at once.
"""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .api import InteractionBenchError


class LockTimeout(InteractionBenchError, TimeoutError):
    """The lock stayed held by another caller for longer than the timeout."""


def _try_lock(descriptor: int) -> bool:
    """Take the exclusive lock of an open file without waiting; False when another holds it."""
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined,unused-ignore]
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined,unused-ignore]
        return
    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def file_lock(lock: Path, timeout_s: float, what: str = "") -> Iterator[bool]:
    """Hold the lock of `lock`. Yields True when it was free and False when this caller waited
    for another holder (which may already have done the work). Raises LockTimeout."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        waited = False
        deadline = time.monotonic() + timeout_s
        while not _try_lock(descriptor):
            if time.monotonic() > deadline:
                raise LockTimeout(f"{what or 'Another caller'} is still running ({lock.name})")
            waited = True
            time.sleep(0.05)
        try:
            yield not waited
        finally:
            _unlock(descriptor)
    finally:
        os.close(descriptor)
