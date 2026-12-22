"""Running the plan: concurrency, pausing and crash-safe writes.

Retries are ``attempts``'; the records each vendor call leaves are ``responses``'.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from webench.models import Response, ResponseStatus, Vertical, asked
from webench.ports import Clock, Sleeper
from webench.runner.attempts import Failed, Ok, attempt, failed_status
from webench.runner.limits import ANSWER_WRITER, DEFAULT_PER_VENDOR, Limits
from webench.runner.plan import PlannedCalls, VendorCall
from webench.runner.ports import RecordSink
from webench.runner.responses import StartedCall, answered_response, failed_response, response_record
from webench.spend import SpendMeter
from webench.tools.base import ToolAdapter, vendor_step
from webench.vendors.errors import VendorFailure, VendorOutputFailure
from webench.vendors.models import VendorOutput


@dataclass
class RunTally:
    """What one ``run_calls`` did: final statuses, calls and attempts made, paused vendors (and the answer writer,
    which pauses every search), re-paid jobs."""

    by_status: dict[ResponseStatus, int] = field(default_factory=dict)
    calls_made: int = 0
    attempts: int = 0
    paused_vendors: dict[str, str] = field(default_factory=dict)  # vendor (or ANSWER_WRITER) -> reason
    repaid_research: int = 0
    cancelled: bool = False
    stopped: str | None = None  # why no new vendor call started: the spend cap was reached
    spent_usd: float = 0  # the known cost of this call's final records


class _Runner:
    def __init__(
        self,
        tools: Mapping[Vertical, ToolAdapter],
        limits: Limits,
        sink: RecordSink,
        clock: Clock,
        sleeper: Sleeper,
        redact: Callable[[str], str],
        meter: SpendMeter,
    ) -> None:
        self.tools, self.limits, self.sink = tools, limits, sink
        self.clock, self.sleeper, self.redact = clock, sleeper, redact
        self.meter = meter
        self.tally = RunTally()
        self.global_semaphore = asyncio.Semaphore(limits.global_concurrency)
        self.vendor_semaphores: dict[str, asyncio.Semaphore] = {}
        self.answer_writer_semaphore = self._semaphore(ANSWER_WRITER)
        self.our_errors_in_a_row: dict[str, int] = {}  # per vendor at its vendor step, and ANSWER_WRITER at its own
        self.stopping = False  # set by the first crash or bug: no new vendor call starts after it

    def _semaphore(self, vendor: str) -> asyncio.Semaphore:
        if vendor not in self.vendor_semaphores:
            limit = self.limits.per_vendor.get(vendor, DEFAULT_PER_VENDOR)
            self.vendor_semaphores[vendor] = asyncio.Semaphore(limit)
        return self.vendor_semaphores[vendor]

    def _count_call(self) -> None:
        self.tally.calls_made += 1

    async def _attempt[T](self, step: Callable[[], Awaitable[T]], *, count_calls: bool) -> Ok[T] | Failed:
        on_try = self._count_call if count_calls else lambda: None
        return await attempt(step, self.limits, self.sleeper, on_try)

    # ---- pausing -------------------------------------------------------------------------------------------------

    def _paused(self, vendor: str) -> bool:
        return vendor in self.tally.paused_vendors

    def _vendor_step_done(self, vendor: str, error: VendorFailure | None) -> None:
        """Count the vendor's consecutive our_errors at its vendor step; any success resets the count."""
        self._step_done(vendor, error, failed_status(error) if error else None)

    def _answer_writer_done(self, error: VendorFailure | None) -> None:
        """Count the answer writer's consecutive our_errors (out of credit, a refused key): once it's paused, no new
        search calls its vendor, which would be paid for an answer that can't be written."""
        self._step_done(ANSWER_WRITER, error, failed_status(error, at_answer_writer=True) if error else None)

    def _step_done(self, payer: str, error: VendorFailure | None, status: str | None) -> None:
        if error is None:
            self.our_errors_in_a_row[payer] = 0
            return
        if status != "our_error":
            return
        self.our_errors_in_a_row[payer] = self.our_errors_in_a_row.get(payer, 0) + 1
        pause_after = self.limits.our_error_pause_after
        if self.our_errors_in_a_row[payer] >= pause_after and not self._paused(payer):
            reason = f"{pause_after} our_errors in a row: {error.message or error}"
            self.tally.paused_vendors[payer] = self.redact(reason)

    # ---- records -------------------------------------------------------------------------------------------------

    def _write(self, response: Response) -> None:
        self.sink.append_response(response)
        if response.status != "pending":
            self.tally.by_status[response.status] = self.tally.by_status.get(response.status, 0) + 1
            for step in response.steps:  # a pending job's step is counted once, with its final record
                self.meter.add(step.cost_usd)

    def _write_failure(self, started: StartedCall, error: VendorFailure, output: VendorOutput | None = None) -> None:
        """A failure at the vendor step, with that step when the vendor answered (``output``)."""
        steps = [vendor_step(output)] if output is not None else []
        self._write(failed_response(started, error, steps, self.redact))

    # ---- one vendor call ------------------------------------------------------------------------------

    async def run_call(self, call: VendorCall) -> None:
        try:
            await self._run_call(call)
        except BaseException:
            self.stopping = True  # before any other task runs, so none starts a vendor call it can't record
            raise

    def _skipped(self, call: VendorCall) -> bool:
        writer_paused = call.config.uses_answer_writer and self._paused(ANSWER_WRITER)
        return self.stopping or self._paused(call.config.vendor) or writer_paused or self._capped()

    def _capped(self) -> bool:
        if (reason := self.meter.reached()) is not None:
            self.tally.stopped = reason
        return reason is not None

    async def _run_call(self, call: VendorCall) -> None:
        if self._skipped(call):
            return
        tool = self.tools[call.config.tool]
        if call.saved_results is not None:
            await self._reuse_saved(call, tool, call.saved_results)
            return
        async with self._semaphore(call.config.vendor), self.global_semaphore:
            if self._skipped(call):  # paused or stopped while this call waited for its turn
                return
            started = await self._vendor_step(call, tool)
            if started is not None and tool.submits_job:
                # A job runs (and is paid) at the vendor until its result is in: it keeps its slot until then.
                started = await self._job_result(started[0], tool, started[1])
        if started is None:
            return
        started_call, output = started
        if not tool.submits_job:  # a job's success counts once it is polled (``_job_result``)
            self._vendor_step_done(call.config.vendor, None)
        self.sink.append_raw(call.config_hash, started_call.response_id, output.model_dump(mode="json"))
        await self._respond(started_call, tool, output)

    async def _vendor_step(self, call: VendorCall, tool: ToolAdapter) -> tuple[StartedCall, VendorOutput] | None:
        """The vendor call with its tries; on failure, writes its final record and returns None."""
        response_id, started_at = str(uuid.uuid4()), self.clock.now()
        prompt = asked(call.prompt, started_at)
        if call.config.vendor == "firecrawl":
            # Its balance covers the whole run. Keep a possible charge visible even if the process dies in call().
            self._write(response_record(StartedCall(call, response_id, started_at, 1), "pending", []))
        submitted = await self._attempt(lambda: tool.call(call.config, prompt), count_calls=True)
        self.tally.attempts += submitted.tries
        started = StartedCall(call, response_id, started_at, submitted.tries)
        if isinstance(submitted, Failed):
            self._vendor_step_done(call.config.vendor, submitted.error)
            self._write_failure(started, submitted.error)
            return None
        return started, submitted.value  # its success counts once the vendor step is whole (a job: once polled)

    async def _reuse_saved(self, call: VendorCall, tool: ToolAdapter, output: VendorOutput) -> None:
        """A search whose answer writer failed last time: the saved results, written to raw/ again under the new
        response_id so every response joins its raw line, then the answer writer. The vendor isn't called. The record
        starts now, but asks as of the call that searched (``asked_at``), so a job's ``{today}`` is the day those
        results were asked for."""
        async with self.answer_writer_semaphore:
            if self._skipped(call):  # the answer writer was paused while this call waited for its turn
                return
            started = StartedCall(call, str(uuid.uuid4()), self.clock.now(), 0, asked_at=call.saved_at)
            self.sink.append_raw(call.config_hash, started.response_id, output.model_dump(mode="json"))
            await self._write_answer(started, tool, output)

    async def _respond(self, started: StartedCall, tool: ToolAdapter, output: VendorOutput) -> None:
        """The tool's response; for a config that uses the answer writer, that's the answer writer, outside the
        vendor's semaphore."""
        if not started.call.config.uses_answer_writer:
            await self._respond_once(started, tool, output)
            return
        async with self.answer_writer_semaphore:
            await self._write_answer(started, tool, output)

    async def _write_answer(self, started: StartedCall, tool: ToolAdapter, output: VendorOutput) -> None:
        """A final record written by the answer writer (a search's, or research by search's), with its tries. The
        caller holds the answer writer's semaphore, so a pause this failure sets is seen by every call still waiting
        for it."""
        written = await self._attempt(lambda: tool.response(output, started.asked), count_calls=False)
        if isinstance(written, Failed):
            at_answer_writer = not isinstance(written.error, VendorOutputFailure)  # no results: the vendor's failure
            steps = [vendor_step(output)]
            self._write(failed_response(started, written.error, steps, self.redact, at_answer_writer=at_answer_writer))
            if at_answer_writer:
                self._answer_writer_done(written.error)
            return
        self._answer_writer_done(None)
        self._write(answered_response(started, written.value, self.redact))

    async def _respond_once(self, started: StartedCall, tool: ToolAdapter, output: VendorOutput) -> None:
        try:
            draft = await tool.response(output, started.asked)
        except VendorFailure as failure:
            self._write_failure(started, failure, output)
            return
        self._write(answered_response(started, draft, self.redact))

    async def _job_result(
        self, started: StartedCall, tool: ToolAdapter, submitted: VendorOutput
    ) -> tuple[StartedCall, VendorOutput] | None:
        """The job's whole output, once polled; on failure, writes its final record and returns None. Writes the
        pending record before polling, so a crash leaves the job visible to the next plan."""
        if started.call.reason == "pending":
            self.tally.repaid_research += 1
        self._write(response_record(started, "pending", [vendor_step(submitted)]))
        polled = await self._attempt(lambda: tool.poll(started.call.config, submitted), count_calls=False)
        # The vendor step is the job, submit to result: its poll's failure counts toward pausing the vendor too.
        self._vendor_step_done(started.call.config.vendor, polled.error if isinstance(polled, Failed) else None)
        if isinstance(polled, Failed):
            self._write_failure(started, polled.error, submitted)
            return None
        return started, _whole_job(submitted, polled.value)


def _whole_job(submitted: VendorOutput, polled: VendorOutput) -> VendorOutput:
    """A job's result as its vendor step: latency from submit to result, and the job's id (the one its pending
    record holds), since the poll's output times only the wait and carries the vendor's own id, if any."""
    return polled.model_copy(
        update={"latency_s": submitted.latency_s + polled.latency_s, "request_id": submitted.request_id}
    )


async def run_calls(
    plan: PlannedCalls,
    tools: Mapping[Vertical, ToolAdapter],
    limits: Limits,
    sink: RecordSink,
    *,
    clock: Clock,
    sleeper: Sleeper,
    redact: Callable[[str], str],
    max_usd: float | None = None,
) -> RunTally:
    """Run every planned vendor call. With ``max_usd``, no vendor call starts once the known spend of this call's final
    records (vendor and answer writer) reaches it: ``RunTally.stopped`` says so, and what wasn't asked is left to a
    resume. Writes raw (search) before the answer writer, a pending record (research)
    before polling, then one final record per vendor call. Cancellation leaves in-flight calls with no final record
    and returns ``RunTally(cancelled=True)``. Any other exception (a crash, a bug) cancels the rest and propagates.

    Re-paid research jobs are the planned calls with reason ``pending`` that were submitted again.
    """
    runner = _Runner(tools, limits, sink, clock, sleeper, redact, SpendMeter(max_usd))
    tasks = [asyncio.create_task(runner.run_call(call)) for call in plan.calls]
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        await _cancel_all(tasks)
        runner.tally.cancelled = True
    except BaseException:
        await _cancel_all(tasks)
        raise
    runner.tally.spent_usd = runner.meter.spent_usd
    return runner.tally


async def _cancel_all(tasks: list[asyncio.Task[None]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
