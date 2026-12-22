"""One lock per written file: pid-based, with a stale lock taken over on the same host. A run locks run.json,
prompts.jsonl and responses.jsonl, and ``judge`` locks its verdict file.

Taking the lock is an exclusive create (``O_EXCL``), which is atomic. Taking over a stale one is three steps (read
the holder, remove the file, create it again), so those run under ``flock`` on a guard file beside the lock: without
it, a second process that read the dead holder could remove the lock the first had just created in its place, and
both would hold it. Only a takeover takes the guard, and the kernel drops it when its process dies.
"""

import contextlib
import fcntl
import json
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Self

from webench.errors import LockHeld
from webench.ports import Clock

RUN_OWNER = "webench run"  # holds run.json, prompts.jsonl and responses.jsonl
JUDGE_OWNER = "webench judge"  # holds its verdict file


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # alive, owned by another user
        return True
    return True


def lock_path(target: Path) -> Path:
    """``<run>/locks/<target name>.lock``: where the lock on ``target`` is."""
    return target.parent / "locks" / f"{target.name}.lock"


def lock_held(target: Path) -> bool:
    """Whether someone holds the lock on ``target``, without taking it: the lock is there and wasn't left by a dead
    process on this host. A lock that can't be read counts as held."""
    try:
        holder = json.loads(lock_path(target).read_text())
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if not isinstance(holder, dict):
        return True
    pid, host = holder.get("pid"), holder.get("host")
    return not (host == socket.gethostname() and isinstance(pid, int) and not _pid_alive(pid))


@contextlib.contextmanager
def directory_lock(folder: Path) -> Iterator[None]:
    """Serialize writers that publish several files in the same directory."""
    directory = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory)


class FileLock:
    """``<run>/locks/<target name>.lock`` holding {"pid", "host", "owner", "started_at"}.

    Raises LockHeld when a live process on this host, or any process on another host, holds it. A lock left
    by a dead process on this host is taken over.
    """

    def __init__(self, target: Path, *, owner: str, clock: Clock, host: str | None = None) -> None:
        self._target = target
        self._path = lock_path(target)
        self._owner = owner
        self._clock = clock
        self._host = host or socket.gethostname()

    @property
    def path(self) -> Path:
        return self._path

    def _try_create(self) -> bool:
        try:
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        body = {
            "pid": os.getpid(),
            "host": self._host,
            "owner": self._owner,
            "started_at": self._clock.now().isoformat(),
        }
        with os.fdopen(fd, "w") as handle:
            json.dump(body, handle)
        return True

    def _holder(self) -> dict[str, object] | None:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def __enter__(self) -> Self:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._try_create() or self._took_over_stale():
            return self
        raise LockHeld(str(self._target), "another process that took it at the same time")

    @contextlib.contextmanager
    def _takeover_guard(self) -> Iterator[None]:
        """One process at a time between reading a holder and replacing its lock. The guard file is never removed:
        removing a file others may be waiting on would hand each of them a different one."""
        with self._path.with_name(f"{self._path.name}.takeover").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)  # released when the file closes, or its process dies
            yield

    def _took_over_stale(self) -> bool:
        """Replace the lock when its holder is a dead process on this host, and say whether this process now holds
        it. LockHeld when the holder is alive, or on another host (where its pid can't be checked).

        The holder is read under the guard, so it is the lock as it stands: whoever took a stale lock over before
        us is seen here as a live holder. Nothing but a takeover removes a dead holder's lock, so the file removed
        is the one read. The create can still lose to a first-time taker, which doesn't use the guard: then that
        process holds the lock, and this one doesn't."""
        with self._takeover_guard():
            if (holder := self._holder()) is None:  # released between our try and our read
                return self._try_create()
            pid, host = holder.get("pid"), holder.get("host")
            if not (host == self._host and isinstance(pid, int) and not _pid_alive(pid)):
                described = f"pid {pid} on {host} ({holder.get('owner')}, since {holder.get('started_at')})"
                raise LockHeld(str(self._target), described)
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()
            return self._try_create()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        holder = self._holder()
        if holder and holder.get("pid") == os.getpid() and holder.get("host") == self._host:
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()
