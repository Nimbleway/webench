"""One lock per written file."""

import json
import multiprocessing
import os
import subprocess
import sys
import threading
from multiprocessing.queues import Queue
from pathlib import Path
from threading import BrokenBarrierError

import pytest

from tests.fixtures import T0, FakeClock
from tests.runner_fakes import run_paths
from webench.errors import LockHeld
from webench.store.locks import FileLock

HOST = "test-host"


def write_lock(path: Path, pid: int, host: str = HOST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid, "host": host, "owner": "webench run", "started_at": T0.isoformat()}))


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_lock_refuses_live_holder(tmp_path: Path) -> None:
    target = run_paths(tmp_path).responses
    lock = FileLock(target, owner="webench run", clock=FakeClock(), host=HOST)
    assert lock.path == target.parent / "locks" / "responses.jsonl.lock"
    write_lock(lock.path, os.getpid())
    with pytest.raises(LockHeld) as exc:
        lock.__enter__()
    assert str(os.getpid()) in exc.value.holder
    assert json.loads(lock.path.read_text())["pid"] == os.getpid()  # left alone


def test_lock_takes_over_stale_holder(tmp_path: Path) -> None:
    target = run_paths(tmp_path).responses
    lock = FileLock(target, owner="webench run", clock=FakeClock(), host=HOST)
    write_lock(lock.path, dead_pid())
    with lock:
        held = json.loads(lock.path.read_text())
        assert (held["pid"], held["host"], held["owner"]) == (os.getpid(), HOST, "webench run")
    assert not lock.path.exists()


def test_lock_from_another_host_is_never_taken_over(tmp_path: Path) -> None:
    target = run_paths(tmp_path).responses
    lock = FileLock(target, owner="webench run", clock=FakeClock(), host=HOST)
    write_lock(lock.path, dead_pid(), host="other-host")
    with pytest.raises(LockHeld) as exc:
        lock.__enter__()
    assert "other-host" in exc.value.holder
    assert json.loads(lock.path.read_text())["host"] == "other-host"


ROUNDS = 1500


def _contend(target: str, start: threading.Barrier, results: "Queue[bool]", let_go: threading.Barrier) -> None:
    """One contender, in its own process: each round, try for the lock the moment ``start`` opens, say whether it
    won, and keep the lock until both have tried (``let_go``), so the loser can't win it fairly afterwards."""
    lock = FileLock(Path(target), owner="webench run", clock=FakeClock(), host=HOST)
    while True:
        try:
            start.wait()
        except BrokenBarrierError:  # the test is over
            return
        try:
            lock.__enter__()
            won = True
        except LockHeld:
            won = False
        results.put(won)
        let_go.wait()
        if won:
            lock.__exit__(None, None, None)
        let_go.wait()  # both let go: the next round's stale lock can be written


def test_two_processes_never_both_take_over_one_stale_lock(tmp_path: Path) -> None:
    """Two real processes go for the same dead holder's lock at once, ``ROUNDS`` times: exactly one gets it, every
    time. Taking over by "read the holder, then remove the file" let the second remove the first's new lock."""
    target = run_paths(tmp_path).responses
    lock_path = FileLock(target, owner="webench run", clock=FakeClock(), host=HOST).path
    stale = dead_pid()
    spawn = multiprocessing.get_context("spawn")
    start, let_go, results = spawn.Barrier(3), spawn.Barrier(3), spawn.Queue()
    contenders = [spawn.Process(target=_contend, args=(str(target), start, results, let_go)) for _ in range(2)]
    for contender in contenders:
        contender.start()
    try:
        winners = []
        for _ in range(ROUNDS):
            write_lock(lock_path, stale)
            start.wait(timeout=30)
            winners.append(results.get(timeout=30) + results.get(timeout=30))
            let_go.wait(timeout=30)
            let_go.wait(timeout=30)
    finally:
        start.abort()
        for contender in contenders:
            contender.join(timeout=30)
    assert winners == [1] * ROUNDS, f"rounds with no winner or two: {[n for n in winners if n != 1]}"
