"""Atomic JSON persistence with a cross-process lock.

Used by the journal and decision services so readers never observe a
partially written file and concurrent writers do not corrupt each other.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional


class FileLockTimeout(RuntimeError):
    """Raised when the lock file could not be acquired in time."""


class FileLock:
    """Advisory cross-process lock via an exclusive lock file.

    Uses ``os.open(O_CREAT | O_EXCL)`` so stale-lock recovery is implicit:
    if the owning process died, the lock file is simply replaced after a
    timeout.  Serialization between processes on the same host is sufficient
    for the journal use case.
    """

    def __init__(
        self,
        lock_path: str | os.PathLike[str],
        timeout: float = 15.0,
        stale_after: float = 60.0,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.stale_after = stale_after
        self._acquired = False
        self._fd: Optional[int] = None

    def acquire(self) -> "FileLock":
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(
                    self.lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
                os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
                self._fd = fd
                self._acquired = True
                return self
            except FileExistsError:
                self._break_stale_lock()
                if time.monotonic() >= deadline:
                    raise FileLockTimeout(
                        f"could not acquire lock {self.lock_path} "
                        f"within {self.timeout}s"
                    )
                time.sleep(0.05)

    def _break_stale_lock(self) -> None:
        try:
            age = time.time() - self.lock_path.stat().st_mtime
        except OSError:
            return
        if age > self.stale_after:
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._acquired:
            try:
                self.lock_path.unlink()
            except OSError:
                pass
        self._acquired = False

    def __enter__(self) -> "FileLock":
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _temporary_path(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"


def atomic_write_json(
    path: str | os.PathLike[str],
    payload: Any,
    *,
    ensure_ascii: bool = False,
    lock: bool = True,
    timeout: float = 15.0,
) -> Path:
    """Atomically replace ``path`` with ``payload`` (temp file + ``os.replace``).

    When ``lock`` is enabled the write is serialized with a sibling ``.lock``
    file so concurrent writers cannot interleave.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def _write() -> None:
        temporary = _temporary_path(destination)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=ensure_ascii, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    if not lock:
        _write()
        return destination
    with FileLock(destination.with_suffix(destination.suffix + ".lock"), timeout=timeout):
        _write()
    return destination


def read_json(
    path: str | os.PathLike[str],
    default: Any = None,
) -> Any:
    """Read a JSON file, returning ``default`` when missing or corrupt."""
    source = Path(path)
    if not source.exists():
        return default
    try:
        with source.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return default
