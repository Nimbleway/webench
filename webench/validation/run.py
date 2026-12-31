"""Running a validation: every agent config answers the questions it hasn't answered yet, through its own worker.

Each agent config has one worker (``WorkerSession``), fed at most ``window`` questions at a time, so the run can
stop between questions: at the spend cap nothing new is sent and the answers under way are kept. An answer that
never comes (the worker ended, or took too long) is ours to fix: it is stored as an ``our_error``, asked again on
the next run, and the rest of that agent config's questions wait for it. One agent config's trouble never stops
another's.

With ``failures_stand`` (``webench validate``) an answer that failed because of what was answered, or that didn't come
in time, is final, and one that ended on the connection to the model counts as lost: a run can't be repeated until its
failures are gone.
"""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from webench.agent.arms import check_arm
from webench.agent.wire import AnswerLine, Hello, Job
from webench.models import AgentConfig, Prompt, Response, asked
from webench.ports import Clock
from webench.rules import final_responses, unanswered
from webench.spend import SpendMeter
from webench.store import RUN_OWNER, FileLock, RunFolder, append_jsonl, read_jsonl
from webench.validation.records import late_response, lost_response, responses_of

WINDOW = 6  # questions out to one worker at once; the worker is started to answer that many at a time
ANSWER_TIMEOUT_S = 1800.0  # a research or browse call can take many minutes; past this the answer is stuck
START_TIMEOUT_S = 900.0  # building a worker's environment may download its packages


class WorkerSession(Protocol):
    """One agent config's worker. Its first line is its hello (what it runs); then one answer line per job, in any
    order. ``receive`` gives None once the worker has ended, and raises ``wire.BadReply`` for a line it can't read."""

    async def send(self, job: Job) -> None: ...

    async def receive(self) -> Hello | AnswerLine | None: ...

    async def close(self) -> None: ...


StartWorker = Callable[[AgentConfig], Awaitable[WorkerSession]]


@dataclass
class ValidationTally:
    """What one ``run_validation`` did. ``lost`` answers never came, or failed on our side; ``not_asked`` questions
    were never sent."""

    answered: int = 0
    failed: int = 0
    lost: int = 0
    not_asked: int = 0
    stopped: str | None = None  # why questions were left unasked: the spend cap, or a worker that can't be used
    spent_usd: float = 0.0


def _job(prompt: Prompt, config: AgentConfig) -> Job:
    return Job(
        prompt_id=prompt.id,
        text=prompt.asked_text(),
        model=config.model,
        budget_usd=config.budget_usd,
        price_in_per_m=config.price_in_per_m,
        price_out_per_m=config.price_out_per_m,
        max_calls=config.max_calls,
        max_turns=config.max_turns,
        arm=config.arm,
        search_fee_usd=config.search_fee_usd,
    )


@dataclass
class _Run:
    """What every agent config's loop shares."""

    folder: RunFolder
    meter: SpendMeter
    clock: Clock
    redact: Callable[[str], str]
    window: int
    answer_timeout_s: float
    start_timeout_s: float
    reserve_usd: float = 0.0  # counted on the meter for each ok answer: what judging it will cost
    failures_stand: bool = False
    tally: ValidationTally = field(default_factory=ValidationTally)

    def cap_reached(self) -> bool:
        """True once the spend cap is reached, and the tally says so."""
        if (reason := self.meter.reached()) is None:
            return False
        self.tally.stopped = self.tally.stopped or reason
        return True

    def store(self, line: AnswerLine, config: AgentConfig, config_hash: str, started_at: datetime) -> None:
        responses = responses_of(
            line, config, config_hash, started_at=started_at, redact=self.redact, failures_stand=self.failures_stand
        )
        for response in responses:  # discarded attempts are responses too: their spend counts
            self._append(response)
        status = responses[-1].status
        if status == "ok":
            self.meter.add(self.reserve_usd)
            self.tally.answered += 1
        elif status == "our_error":
            self.tally.lost += 1
        else:
            self.tally.failed += 1

    def _append(self, response: Response) -> None:
        append_jsonl(self.folder.responses, response)
        for step in response.steps:
            self.meter.add(step.cost_usd)

    def fail_late(
        self, prompt_id: str, config: AgentConfig, config_hash: str, reason: str, started_at: datetime
    ) -> None:
        """Store a question past its time limit as failed for good."""
        limit_s = self.answer_timeout_s
        self._append(late_response(prompt_id, config, config_hash, reason, started_at=started_at, limit_s=limit_s))
        self.tally.failed += 1

    def lose(self, prompt_ids: Sequence[str], config: AgentConfig, config_hash: str, reason: str) -> None:
        for prompt_id in prompt_ids:
            lost = lost_response(prompt_id, config, config_hash, reason, started_at=self.clock.now())
            append_jsonl(self.folder.responses, lost)
        self.tally.lost += len(prompt_ids)


class WorkerUnusable(Exception):
    """A worker that never said it was ready: its environment couldn't be built, or it crashed on start. It is asked
    nothing."""


async def _greet(session: WorkerSession, config: AgentConfig, timeout_s: float) -> None:
    """Wait for the worker's hello. No need to compare its agent loop and prompt with the config's: the worker runs
    this checkout's ``src``, the same files the config's hash was made from."""
    try:
        hello = await asyncio.wait_for(session.receive(), timeout_s)
    except TimeoutError:
        hello = None
    if not isinstance(hello, Hello):
        raise WorkerUnusable(f"the worker of {config.name} never said it was ready: its log says why")


@dataclass
class _Window:
    """The questions out to one worker: when each was sent (its response's ``started_at``) and by when its answer
    must come."""

    size: int
    timeout_s: float
    clock: Clock  # the dates responses are stored with; deadlines are on ``time.monotonic``, as the event loop's waits
    out: dict[str, tuple[datetime, float]] = field(default_factory=dict)  # prompt id -> (sent at, deadline)

    def has_room(self) -> bool:
        return len(self.out) < self.size

    def send(self, prompt_id: str) -> datetime:
        """Count the question out, before it is written, so a failed write loses it rather than forgetting it; when
        it was sent, which dates its ``{today}`` and its response."""
        sent_at = self.clock.now()
        self.out[prompt_id] = (sent_at, time.monotonic() + self.timeout_s)
        return sent_at

    def next_wait(self) -> float:
        """Seconds until the first deadline."""
        return max(0.0, self._first_deadline() - time.monotonic())

    def overdue(self) -> dict[str, datetime]:
        """Once ``next_wait`` ran out: the questions past their own deadline, and when each was sent. The first is
        always one, though a wait may end a hair before its deadline."""
        now = max(time.monotonic(), self._first_deadline())
        return {prompt_id: sent_at for prompt_id, (sent_at, deadline) in self.out.items() if deadline <= now}

    def _first_deadline(self) -> float:
        return min(deadline for _, deadline in self.out.values())

    def sent_at(self, prompt_id: str) -> datetime | None:
        """When the question was sent; None when it isn't out."""
        return self.out[prompt_id][0] if prompt_id in self.out else None

    def settle(self, prompt_id: str) -> None:
        del self.out[prompt_id]


async def _exchange(
    run: _Run, session: WorkerSession, config_hash: str, config: AgentConfig, waiting: deque[Prompt], window: _Window
) -> None:
    """Keep the window full and store each answer as it comes, until nothing is out: every question was answered,
    or the cap left the rest unasked. A worker that ends or goes quiet loses the questions out to it."""
    while True:
        while waiting and window.has_room() and not run.cap_reached():
            prompt = waiting.popleft()
            sent_at = window.send(prompt.id)
            # Asked as the judge will read it: a job's {today} is the day it was sent, as webench run asks it.
            await session.send(_job(asked(prompt, sent_at), config))
        if not window.out:
            return
        try:
            line = await asyncio.wait_for(session.receive(), window.next_wait())
        except TimeoutError:
            reason = f"no answer within {run.answer_timeout_s:g} s; the worker was stopped"
            if run.failures_stand:
                for prompt_id, sent_at in window.overdue().items():
                    run.fail_late(prompt_id, config, config_hash, reason, sent_at)
                    window.settle(prompt_id)
            run.lose(list(window.out), config, config_hash, reason)
            return
        if line is None:
            run.lose(list(window.out), config, config_hash, "the worker ended before answering")
            return
        # A second hello, or an answer for no question out, is skipped.
        if isinstance(line, AnswerLine) and (started_at := window.sent_at(line.prompt_id)) is not None:
            run.store(line, config, config_hash, started_at)  # still out if this raises: it is then lost
            window.settle(line.prompt_id)


async def _answer_all(
    run: _Run, config_hash: str, config: AgentConfig, todo: Sequence[Prompt], start: StartWorker
) -> None:
    """One agent config's questions through its own worker. Its trouble is its own: the tally says why it stopped,
    and the other configs go on."""
    waiting = deque(todo)
    window = _Window(run.window, run.answer_timeout_s, run.clock)
    session: WorkerSession | None = None
    try:
        session = await start(config)
        await _greet(session, config, run.start_timeout_s)
        await _exchange(run, session, config_hash, config, waiting, window)
    except WorkerUnusable as unusable:
        run.tally.stopped = run.tally.stopped or str(unusable)
    except Exception as error:
        reason = f"{config.name}: {type(error).__name__}: {error}"
        run.tally.stopped = run.tally.stopped or run.redact(reason)
        run.lose(list(window.out), config, config_hash, "the run stopped before its answer came")
    finally:
        run.tally.not_asked += len(waiting)
        if session is not None:
            await session.close()


async def run_validation(
    folder: RunFolder,
    prompts: Sequence[Prompt],
    configs: Mapping[str, AgentConfig],
    *,
    start: StartWorker,
    meter: SpendMeter,
    clock: Clock,
    redact: Callable[[str], str],
    window: int = WINDOW,
    answer_timeout_s: float = ANSWER_TIMEOUT_S,
    start_timeout_s: float = START_TIMEOUT_S,
    redo: Callable[[Response], bool] | None = None,
    reserve_usd: float = 0.0,
    failures_stand: bool = False,
) -> ValidationTally:
    """Ask each agent config (by hash) every one of ``prompts`` it has no ok answer to, all configs at once, and
    store the answers in the folder. A failed or lost answer from an earlier run is asked again, or, with ``redo``,
    a question whose final response ``redo`` accepts. Each ok answer also puts ``reserve_usd`` on the meter, so a
    cap that holds judging too stops asking while there is still room to judge what it paid for. ``failures_stand``
    tells a failure of the answer from one of ours as it is stored; its ``redo`` is ``rules.not_settled``. Only one
    process writes a folder at a time (LockHeld otherwise)."""
    run = _Run(folder, meter, clock, redact, window, answer_timeout_s, start_timeout_s, reserve_usd, failures_stand)
    with FileLock(folder.responses, owner=RUN_OWNER, clock=clock):
        finals = final_responses(read_jsonl(folder.responses, Response))
        pending = []
        for config_hash, config in configs.items():
            if todo := unanswered(prompts, finals, config_hash, redo):
                check_arm(config.model, config.arm)
                pending.append((config_hash, config, todo))
        await asyncio.gather(
            *(_answer_all(run, config_hash, config, todo, start) for config_hash, config, todo in pending)
        )
    run.tally.spent_usd = meter.spent_usd
    return run.tally
