"""A replay ``Planner`` over a process: ``replay_worker`` in one side's WebRouter environment, a line per plan.

The worker gets no key: every key is taken out of its environment, and it sets placeholders itself
(``replay_worker.assume_configured``).

Every wait on the worker has a deadline. A thread moves its stdout into a queue, since a pipe can't be read with a
timeout; a worker that is silent past its deadline is killed with whatever it started.
"""

import contextlib
import json
import os
import queue
import selectors
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

from webench.errors import ReplayPlannerFailed, ReplayPlannerTimedOut
from webench.validation.config import SideBuild
from webench.validation.environments import CandidateInstall, build_args
from webench.validation.process import kill_group
from webench.validation.replay import Build, Pick, Price, price_table, terminal_text
from webench.validation.replay_worker import WORKER_MODULE
from webench.vendors.keys import is_secret

LOG_TAIL_CHARS = 600
STORAGE_PREFIXES = ("AWS_", "AGENTCORE_")  # an access key id, a profile, a credentials file: planning reads no storage
START_TIMEOUT_S = 600.0  # for the first line: uv installs the build before it, as long as the smoke check may take
PLAN_TIMEOUT_S = 60.0  # for one plan: it is arithmetic over tables in memory, so a minute of silence is a hang
CLOSE_TIMEOUT_S = 10.0  # for the worker to end once its input is closed, before it is killed


def planner_env(env: Mapping[str, str], *, src: Path) -> dict[str, str]:
    """The caller's environment with every key and every storage setting (``STORAGE_PREFIXES``) taken out, and this
    repo's ``src`` on the Python path for the worker module."""
    kept = {name: value for name, value in env.items() if not is_secret(name) and not name.startswith(STORAGE_PREFIXES)}
    return {**kept, "PYTHONPATH": str(src)}


def planner_command(side: SideBuild, install: CandidateInstall | None) -> list[str]:
    """The worker under ``uv run`` with the side's WebRouter build and nothing else."""
    install = install or CandidateInstall()
    build = build_args(side.webrouter, side.webrouter, checkout=install.checkout, wheel=install.wheel)
    return ["uv", "run", "--no-project", "--isolated", *build, "python", "-m", WORKER_MODULE]


def _pump(stdout: IO[str], lines: "queue.Queue[str | None]") -> None:
    """Every line of ``stdout`` into ``lines``, then None: run in a thread, so a reader can wait with a timeout."""
    for line in stdout:
        lines.put(line)
    lines.put(None)


def _json_object(line: str) -> dict[str, Any] | None:
    with contextlib.suppress(ValueError):
        if isinstance(parsed := json.loads(line), dict):
            return parsed
    return None


class ProcessPlanner:
    """Starts the worker on ``start`` (or entering); ``build`` and ``prices`` come from its first line.
    ReplayPlannerFailed, with the end of its log, when it ends before answering; ReplayPlannerTimedOut when it is
    silent past a deadline, and it is killed."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str],
        webrouter: str,
        log: Path,
        start_timeout_s: float = START_TIMEOUT_S,
        plan_timeout_s: float = PLAN_TIMEOUT_S,
    ) -> None:
        self.command, self.env, self.webrouter, self.log = list(command), dict(env), webrouter, log
        self.start_timeout_s, self.plan_timeout_s = start_timeout_s, plan_timeout_s
        self.process: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()  # the worker's stdout; None once it has ended
        self.build = Build(webrouter=webrouter, version="", sha256="")
        self.prices: dict[str, Price] = {}

    def __enter__(self) -> Self:
        return self.start()

    def start(self) -> Self:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("w") as log:
            self.process = subprocess.Popen(  # noqa: S603 -- our own command, no shell
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=self.env,
                text=True,
                start_new_session=True,  # its own process group, so stopping it stops what it started too
            )
        assert self.process.stdout is not None
        threading.Thread(target=_pump, args=(self.process.stdout, self.lines), daemon=True).start()
        try:
            hello = self._line(time.monotonic() + self.start_timeout_s, self.start_timeout_s)
            prices_from, self.prices = price_table(hello.get("method_table"), hello.get("provider_table"))
            self.build = Build(
                webrouter=self.webrouter,
                version=str(hello["version"]),
                sha256=str(hello["sha256"]),
                prices_from=prices_from,
                assumed_configured=list(hello.get("providers") or []),
            )
        except BaseException:  # nobody holds a planner that failed to start, so nobody else would stop its worker
            self._kill()
            raise
        return self

    def _remaining(self, deadline: float, timeout_s: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            self._kill()
            raise ReplayPlannerTimedOut(self.webrouter, self.log, timeout_s)
        return remaining

    def _line(self, deadline: float, timeout_s: float) -> dict[str, Any]:
        """The next JSON object the worker writes; any other line is skipped."""
        while True:
            try:
                line = self.lines.get(timeout=self._remaining(deadline, timeout_s))
            except queue.Empty:
                self._kill()
                raise ReplayPlannerTimedOut(self.webrouter, self.log, timeout_s) from None
            if line is None:
                raise self._ended()
            if (reply := _json_object(line)) is not None:
                return reply

    def _ended(self) -> ReplayPlannerFailed:
        tail = ""
        if self.log.is_file():
            with self.log.open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 4 * LOG_TAIL_CHARS))
                tail = log.read().decode(errors="replace")[-LOG_TAIL_CHARS:]
        return ReplayPlannerFailed(terminal_text(self.webrouter), terminal_text(str(self.log)), terminal_text(tail))

    def plan(self, request: str, budget_usd: float) -> Pick:
        assert self.process is not None and self.process.stdin is not None
        deadline = time.monotonic() + self.plan_timeout_s
        payload = memoryview((json.dumps({"request": request, "budget_usd": budget_usd}) + "\n").encode())
        fd = self.process.stdin.fileno()
        os.set_blocking(fd, False)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(fd, selectors.EVENT_WRITE)
                while payload:
                    if selector.select(self._remaining(deadline, self.plan_timeout_s)):
                        with contextlib.suppress(BlockingIOError):
                            payload = payload[os.write(fd, payload) :]
        except OSError:  # a broken pipe: the worker has ended, and its log says why
            self._kill()
            raise self._ended() from None
        return Pick.model_validate(self._line(deadline, self.plan_timeout_s))

    def close(self) -> None:
        """Close the worker's input and wait for it to end; when it doesn't, kill it."""
        if self.process is None:
            return
        with contextlib.suppress(OSError):  # a worker that has ended has already closed its end
            if self.process.stdin is not None:
                self.process.stdin.close()
        try:
            self.process.wait(timeout=CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._kill()

    def _kill(self) -> None:
        """Kill the worker and every process it started. The command is ``uv run``, which runs Python as its child:
        killing ``uv`` alone would leave the worker running."""
        assert self.process is not None
        kill_group(self.process.pid)
        self.process.wait()

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None) -> None:
        self.close()
