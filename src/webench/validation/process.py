"""A worker as a process: job lines go to its stdin, and its answer lines come back on its stdout.

The worker keeps its stdout for answer lines alone (``worker.answer_stream``). Its stderr is kept in a file when one
is given, since that is where a crash explains itself.
"""

import asyncio
import contextlib
import os
import signal
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Self

from webench.agent.wire import AnswerLine, Hello, Job, parse_reply
from webench.models import AgentConfig
from webench.validation.environments import CandidateInstall, worker_command, worker_env
from webench.validation.run import WINDOW, StartWorker, WorkerSession

CLOSE_TIMEOUT_S = 10.0  # how long a worker gets to end once its input is closed, before it is killed
LINE_LIMIT = 64 * 1024 * 1024  # an answer line holds every turn and call of every attempt
GROUP_POLL_S = 0.05  # how often ``stop_group`` checks whether a group has ended


def kill_group(pid: int, sig: signal.Signals = signal.SIGKILL) -> None:
    """Sends ``sig`` to the process group ``pid`` leads: the process and every process it started in its group.
    Nothing when the group has ended."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


async def stop_group(pid: int, grace_s: float) -> None:
    """SIGTERM to the process group ``pid`` leads, then SIGKILL to what is left of it after ``grace_s``, so each
    process gets to stop what it started outside the group."""
    kill_group(pid, signal.SIGTERM)
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(grace_s):
            while _group_alive(pid):
                await asyncio.sleep(GROUP_POLL_S)
    kill_group(pid)


def _group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


class ProcessSession:
    """A ``validation.run.WorkerSession`` over a child process."""

    def __init__(self, process: asyncio.subprocess.Process, close_timeout_s: float) -> None:
        self.process = process
        self.close_timeout_s = close_timeout_s

    @classmethod
    async def start(
        cls,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        stderr: Path | None = None,
        close_timeout_s: float = CLOSE_TIMEOUT_S,
    ) -> Self:
        if stderr is not None:
            stderr.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as files:
            log = files.enter_context(stderr.open("ab")) if stderr is not None else asyncio.subprocess.DEVNULL
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
                env=None if env is None else dict(env),
                start_new_session=True,  # its own process group, so stopping it stops what it started too
                limit=LINE_LIMIT,
            )
        return cls(process, close_timeout_s)

    async def send(self, job: Job) -> None:
        """Write one job line. A worker that has already ended takes nothing, silently: ``receive`` says it ended."""
        assert self.process.stdin is not None
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.process.stdin.write(job.to_line().encode("utf-8") + b"\n")
            await self.process.stdin.drain()

    async def receive(self) -> Hello | AnswerLine | None:
        """The next hello or answer; None once the worker has ended. A line that isn't a JSON object is skipped;
        ``wire.BadReply`` for one that is neither."""
        assert self.process.stdout is not None
        while line := await self.process.stdout.readline():
            if (reply := parse_reply(line)) is not None:
                return reply
        return None

    async def close(self) -> None:
        """Close the worker's input and wait for it to end; when it doesn't, kill it and every process it started.
        The command is ``uv run``, which runs Python as its child: killing ``uv`` alone would leave the worker
        calling models with nobody listening."""
        assert self.process.stdin is not None
        with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
            self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), self.close_timeout_s)
        except TimeoutError:
            kill_group(self.process.pid)
            await self.process.wait()


def one_arm_workers(root: Path, env: Mapping[str, str], requirements: Sequence[str], logs: Path) -> StartWorker:
    """Starts the one worker for a single-arm run. A released webrouter build is installed by its requirement."""

    async def start(config: AgentConfig) -> WorkerSession:
        return await ProcessSession.start(
            worker_command(config, requirements=requirements, concurrency=WINDOW),
            env=worker_env(env, src=root / "src"),
            stderr=logs / f"{config.name}.log",
        )

    return start


def process_workers(
    root: Path, env: Mapping[str, str], requirements: Sequence[str], candidate: CandidateInstall, logs: Path
) -> StartWorker:
    """Starts each agent config's worker as a process in its own environment, its stderr in ``logs``."""

    async def start(config: AgentConfig) -> WorkerSession:
        return await ProcessSession.start(
            worker_command(
                config,
                requirements=requirements,
                concurrency=WINDOW,
                checkout=candidate.checkout,
                wheel=candidate.wheel,
            ),
            env=worker_env(env, src=root / "src"),
            stderr=logs / f"{config.name}.log",
        )

    return start
