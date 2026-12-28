"""A ``validation.run.WorkerSession`` that answers each question with one run of a coding-agent CLI, in a clean
config home made for that question and removed after it. Nothing of the run is kept but its answer line."""

import asyncio
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from webench.agent.wire import AnswerLine, Hello, Job
from webench.harness.answer import ProcessResult, answer_line
from webench.harness.arms import HarnessArm, QuestionBudget, harness_prompt, time_limit_s
from webench.harness.calls import CallRecord, failure_file
from webench.harness.kinds import HARNESSES
from webench.harness.launch import Programs, server_launch
from webench.harness.settings import HarnessSettings, ModelPrices
from webench.models import Record
from webench.store.files import read_jsonl
from webench.validation.process import stop_group

TERM_GRACE_S = 10.0
"""How long a stopped run's process group gets between SIGTERM and SIGKILL: the proxy stops its upstream in it (the
MCP library's stdio client takes up to about 6 seconds), as the upstream is outside the group."""
KILL_GRACE_S = 5.0  # how long a killed process group gets to close its output


class RunProcess(Protocol):
    """Runs one command to its end or its time limit."""

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult: ...


async def run_process(
    argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
) -> ProcessResult:
    """Runs ``argv`` in its own process group with exactly ``env``, feeding ``stdin``; at ``timeout_s`` it stops
    the group (``stop_group``) and returns what it printed with ``timed_out`` set."""
    began = time.monotonic()
    process = await asyncio.create_subprocess_exec(
        *argv,
        env=dict(env),
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    printed = bytearray()
    timed_out = False
    try:
        await asyncio.wait_for(_feed_and_collect(process, stdin, printed), timeout_s)
    except TimeoutError:
        timed_out = True
    finally:
        if process.returncode is None:  # timed out, or the caller was cancelled
            await stop_group(process.pid, TERM_GRACE_S)
    if timed_out:
        with suppress(TimeoutError):
            async with asyncio.timeout(KILL_GRACE_S):
                await _collect(process, printed)
    return ProcessResult(
        lines=tuple(printed.decode(errors="replace").splitlines()),
        timed_out=timed_out,
        exit_code=None if timed_out else process.returncode,
        seconds=time.monotonic() - began,
    )


async def _feed_and_collect(process: asyncio.subprocess.Process, stdin: str, printed: bytearray) -> None:
    assert process.stdin is not None  # piped by run_process
    with suppress(BrokenPipeError, ConnectionResetError):  # the program needn't read its stdin
        process.stdin.write(stdin.encode())
        await process.stdin.drain()
        process.stdin.close()
    await _collect(process, printed)


async def _collect(process: asyncio.subprocess.Process, printed: bytearray) -> None:
    """Reads stdout into ``printed`` chunk by chunk, so a cancelled read loses nothing, then waits for the exit."""
    assert process.stdout is not None  # piped by run_process
    while chunk := await process.stdout.read(65536):
        printed.extend(chunk)
    await process.wait()


class HarnessPlan(Record):
    """Everything one agent config's runs need."""

    model: str
    arm: HarnessArm
    settings: HarnessSettings
    programs: Programs
    budgets: dict[str, QuestionBudget]  # by prompt id; a question missing here has no budget
    keys: dict[str, str]  # the provider and model keys the CLI gets, by variable name
    server_key_names: list[str]  # those of ``keys`` its MCP server reads: never the model's
    codex_auth: Path | None = None  # a Codex login file, copied into each home and removed with it
    prices: ModelPrices | None = None  # None (a Codex login): a run's model cost is known only if the CLI reports it
    hello: Hello  # what the session says first: the build behind its server
    inherited: dict[str, str]  # PATH and uv's folders the CLI gets (``inherited_env``); its HOME is its clean home


class HarnessSession:
    """Answers each job sent to it with one run, several at once; ``receive`` gives the hello, then each answer
    line as its run ends."""

    def __init__(self, plan: HarnessPlan, run: RunProcess, scratch: Path) -> None:
        """``scratch``: where each question's config home is made."""
        self._plan = plan
        self._run = run
        self._scratch = scratch
        self._out: asyncio.Queue[Hello | AnswerLine | BaseException | None] = asyncio.Queue()
        self._out.put_nowait(plan.hello)
        self._runs: set[asyncio.Task[None]] = set()
        self._ended = False

    async def send(self, job: Job) -> None:
        task = asyncio.create_task(self._answer(job))
        self._runs.add(task)
        task.add_done_callback(self._ran)

    def _ran(self, task: asyncio.Task[None]) -> None:
        """A run that raised is a bug, not an answer: ``receive`` raises it."""
        self._runs.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            self._out.put_nowait(error)

    async def receive(self) -> Hello | AnswerLine | None:
        if self._ended and self._out.empty():
            return None
        line = await self._out.get()
        if isinstance(line, BaseException):
            raise line
        if line is None:
            self._ended = True
        return line

    async def close(self) -> None:
        """Stops the runs still under way (each kills its process and removes its home); their answers are lost."""
        for task in self._runs:
            task.cancel()
        await asyncio.gather(*self._runs, return_exceptions=True)
        self._out.put_nowait(None)

    async def _answer(self, job: Job) -> None:
        line = await self._line(job)
        await self._out.put(line)

    async def _line(self, job: Job) -> AnswerLine:
        plan = self._plan
        budget = plan.budgets.get(job.prompt_id, QuestionBudget())
        prompt = harness_prompt(plan.arm, job.text, budget, plan.settings)
        made = await asyncio.to_thread(tempfile.mkdtemp, dir=self._scratch)
        home = Path(made)
        try:
            log = home / "calls.jsonl"
            server = server_launch(plan.arm, budget, plan.settings, plan.programs, log, plan.server_key_names)
            launch = HARNESSES[plan.arm.harness].launch(plan.model, prompt, server, home, plan.settings)
            await asyncio.to_thread(_furnish, home, launch.files, plan.codex_auth)
            try:
                result = await self._run(
                    launch.argv,
                    # The CLIs read skills and config from HOME, so it is the clean home.
                    env={**plan.keys, **launch.env, **plan.inherited, "HOME": str(home)},
                    stdin=launch.stdin,
                    cwd=home,
                    timeout_s=time_limit_s(budget, plan.settings),
                )
            except OSError as error:  # the CLI didn't start
                return AnswerLine.failed(job.prompt_id, f"{type(error).__name__}: {error}")
            # The proxy creates its log once its server listed its tools: no log, the server never started.
            started = await asyncio.to_thread(log.exists)
            why = await asyncio.to_thread(_text_of, failure_file(log))
            # A proxy killed mid-write leaves a partial last line, which read_jsonl skips.
            records = await asyncio.to_thread(read_jsonl, log, CallRecord)
            return answer_line(
                job.prompt_id,
                plan.arm.harness,
                server.name,
                result,
                records,
                plan.prices,
                server_started=started,
                server_failure=why,
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, home, ignore_errors=True)


def _text_of(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.exists() else None


def _furnish(home: Path, files: Mapping[str, str], codex_auth: Path | None) -> None:
    """Writes the launch's config files and the Codex login into the run's home."""
    for name, content in files.items():
        (home / name).write_text(content)
    if codex_auth is not None:
        shutil.copyfile(codex_auth, home / "auth.json")
