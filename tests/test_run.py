"""Running the plan: attempts, pausing, limits, cancellation."""

import asyncio
from pathlib import Path

from tests.fixtures import FakeSleeper, FakeWriter, config, prompts
from tests.runner_fakes import (
    FakeTool,
    FakeVendor,
    MemorySink,
    out_of_credit,
    plan_for,
    rate_limit,
    run_paths,
    run_plan,
    timeout,
    vendor_failure,
)
from webench.answer_writer import WrittenAnswer
from webench.config import VendorConfig
from webench.models import Prompt, Response
from webench.runner.attempts import failed_status, final_status_after_cap
from webench.runner.limits import ANSWER_WRITER, Limits
from webench.runner.plan import Selection
from webench.vendors import VendorOutput

EXA, TAVILY = config("exa.search@high"), config("tavily.search@high")


async def one_call(tmp_path: Path, vendor: FakeVendor) -> tuple[Response, FakeSleeper]:
    """One prompt through exa.search@high; returns its only final record and the sleeps asked for."""
    sink, sleeper = MemorySink(), FakeSleeper()
    p = plan_for(run_paths(tmp_path), prompts(1), [EXA], sink)
    await run_plan(p, {"search": FakeTool("search", {EXA.name: vendor})}, sink, sleeper=sleeper)
    [final] = sink.finals().values()
    return final, sleeper


async def test_retryable_backs_off_then_succeeds(tmp_path: Path) -> None:
    vendor = FakeVendor([timeout(), timeout()])
    final, sleeper = await one_call(tmp_path, vendor)
    assert (final.status, final.attempts) == ("ok", 3)
    assert final.text == "answer to q1"
    assert sleeper.sleeps == [2, 8]
    assert vendor.calls == 3


async def test_retry_cap_gives_vendor_error(tmp_path: Path) -> None:
    vendor = FakeVendor(then=timeout())
    final, sleeper = await one_call(tmp_path, vendor)
    assert (final.status, final.error_kind, final.attempts) == ("vendor_error", "timeout", 3)
    assert vendor.calls == 3
    assert sleeper.sleeps == [2, 8]
    assert final_status_after_cap("timeout") == "vendor_error"


async def test_rate_limit_cap_gives_our_error(tmp_path: Path) -> None:
    vendor = FakeVendor(then=rate_limit())
    final, _ = await one_call(tmp_path, vendor)
    assert (final.status, final.error_kind, final.attempts) == ("our_error", "rate_limit", 3)
    assert vendor.calls == 3
    assert final_status_after_cap("rate_limit") == "our_error"
    assert rate_limit().error_class == "retryable"


async def test_retry_after_wins_when_longer(tmp_path: Path) -> None:
    _, sleeper = await one_call(tmp_path / "a", FakeVendor([rate_limit(retry_after=60)]))
    assert sleeper.sleeps == [60]
    _, sleeper = await one_call(tmp_path / "b", FakeVendor([rate_limit(retry_after=1)]))
    assert sleeper.sleeps == [2]


async def test_a_retry_after_too_long_to_wait_fails_the_call_now(tmp_path: Path) -> None:
    """A vendor out of quota asks for an hour: waiting would hold its slot for the hour, three times over."""
    vendor = FakeVendor(then=rate_limit(retry_after=3600))
    final, sleeper = await one_call(tmp_path, vendor)
    assert (final.status, final.error_kind, final.attempts) == ("our_error", "rate_limit", 1)
    assert (vendor.calls, sleeper.sleeps) == (1, [])


async def test_ours_and_vendor_errors_dont_retry(tmp_path: Path) -> None:
    sink, sleeper = MemorySink(), FakeSleeper()
    exa, tavily = FakeVendor(then=out_of_credit()), FakeVendor(then=vendor_failure())
    tool = FakeTool("search", {EXA.name: exa, TAVILY.name: tavily})
    await run_plan(
        plan_for(run_paths(tmp_path), prompts(1), [EXA, TAVILY], sink), {"search": tool}, sink, sleeper=sleeper
    )
    by_config = {r.vendor_config: r for r in sink.finals().values()}
    assert (by_config[EXA.name].status, by_config[EXA.name].attempts) == ("our_error", 1)
    assert (by_config[TAVILY.name].status, by_config[TAVILY.name].attempts) == ("vendor_error", 1)
    assert (exa.calls, tavily.calls, sleeper.sleeps) == (1, 1, [])
    assert (failed_status(out_of_credit()), failed_status(vendor_failure())) == ("our_error", "vendor_error")
    assert tool.answer_writer.calls == []


async def test_our_error_pauses_a_vendor(tmp_path: Path) -> None:
    sink = MemorySink()
    exa, tavily = FakeVendor(then=out_of_credit()), FakeVendor()
    tool = FakeTool("search", {EXA.name: exa, TAVILY.name: tavily})
    p = plan_for(run_paths(tmp_path), prompts(6), [EXA, TAVILY], sink)
    outcome = await run_plan(p, {"search": tool}, sink, Limits(global_concurrency=1))  # one at a time, in plan order

    assert exa.prompt_ids == ["q1", "q2", "q3"]
    assert tavily.calls == 6
    assert list(outcome.paused_vendors) == ["exa"]
    statuses = sorted((r.vendor_config, r.status) for r in sink.finals().values())
    assert statuses == [(EXA.name, "our_error")] * 3 + [(TAVILY.name, "ok")] * 6  # q4-q6 on exa: no record
    assert outcome.by_status == {"our_error": 3, "ok": 6}


class LostJobs(FakeTool):
    """Research whose every submit succeeds and every poll fails as ours (the account out of credit)."""

    async def poll(self, config_: VendorConfig, submitted: VendorOutput) -> VendorOutput:
        self.polls += 1
        raise out_of_credit()


async def test_failed_polls_pause_a_research_vendor(tmp_path: Path) -> None:
    """A job is one vendor step, submit to result: K jobs in a row whose poll fails as ours pause the vendor, even
    though each submit succeeded."""
    exa_research = config("exa.research@high")
    sink, exa = MemorySink(), FakeVendor()
    tool = LostJobs("research", {exa_research.name: exa})
    p = plan_for(run_paths(tmp_path), prompts(5, "research"), [exa_research], sink, Selection(tool="research"))
    outcome = await run_plan(p, {"research": tool}, sink, Limits(per_vendor={"exa": 1}))
    assert (exa.calls, tool.polls) == (3, 3)
    assert list(outcome.paused_vendors) == ["exa"]
    assert outcome.by_status == {"our_error": 3}


async def test_answer_writer_out_of_credit_pauses_every_search(tmp_path: Path) -> None:
    """K searches in a row that the answer writer fails as ours stop new searches: each would pay its vendor for
    results no answer can be written from."""
    sink, exa, tavily = MemorySink(), FakeVendor(), FakeVendor()
    writer = FakeWriter([out_of_credit()] * 10)
    tool = FakeTool("search", {EXA.name: exa, TAVILY.name: tavily}, writer)
    p = plan_for(run_paths(tmp_path), prompts(4), [EXA, TAVILY], sink)
    outcome = await run_plan(p, {"search": tool}, sink, Limits(global_concurrency=1))  # one at a time, in plan order
    assert exa.calls + tavily.calls == 3
    assert list(outcome.paused_vendors) == [ANSWER_WRITER]
    assert outcome.by_status == {"our_error": 3}


class SlowWriter(FakeWriter):
    """An answer writer that yields before it answers, as a real model call does, so other calls start meanwhile."""

    async def write(self, prompt: Prompt, results_text: str) -> WrittenAnswer:
        await asyncio.sleep(0)
        return await super().write(prompt, results_text)


async def test_answer_writer_pause_stops_searches_reusing_saved_results(tmp_path: Path) -> None:
    """A resumed search with saved results skips its vendor, so only the answer writer's pause can stop it: also
    for the calls already waiting for the answer writer when it's paused."""
    paths, ps, sink, vendor = run_paths(tmp_path), prompts(6), MemorySink(), FakeVendor()
    limits = Limits(per_vendor={ANSWER_WRITER: 1})
    first = FakeTool("search", {EXA.name: vendor}, FakeWriter([out_of_credit()] * 6))
    await run_plan(plan_for(paths, ps, [EXA], sink), {"search": first}, sink, Limits(our_error_pause_after=7))
    saved_raw = sum(len(lines) for lines in sink.raw.values())

    writer = SlowWriter([out_of_credit()] * 6)
    resumed = plan_for(paths, ps, [EXA], sink)
    assert all(call.saved_results is not None for call in resumed.calls)
    outcome = await run_plan(resumed, {"search": FakeTool("search", {EXA.name: vendor}, writer)}, sink, limits)

    assert list(outcome.paused_vendors) == [ANSWER_WRITER]
    assert len(writer.calls) == 3  # the pause count; the other three never reach the answer writer
    assert sum(len(lines) for lines in sink.raw.values()) == saved_raw + 3  # and save no second copy of their results


async def test_ok_resets_the_pause_count(tmp_path: Path) -> None:
    sink = MemorySink()
    exa = FakeVendor([out_of_credit(), FakeVendor().then, out_of_credit(), out_of_credit()])
    p = plan_for(run_paths(tmp_path), prompts(5), [EXA], sink)
    outcome = await run_plan(p, {"search": FakeTool("search", {EXA.name: exa})}, sink, Limits(global_concurrency=1))
    assert exa.calls == 5
    assert outcome.paused_vendors == {}
    assert outcome.by_status == {"our_error": 3, "ok": 2}


async def test_per_vendor_and_global_limits(tmp_path: Path) -> None:
    sink = MemorySink()
    exa, tavily = FakeVendor(), FakeVendor()
    tool = FakeTool("search", {EXA.name: exa, TAVILY.name: tavily})
    p = plan_for(run_paths(tmp_path), prompts(10), [EXA, TAVILY], sink)
    limits = Limits(global_concurrency=3, per_vendor={"exa": 2, "tavily": 2})
    outcome = await run_plan(p, {"search": tool}, sink, limits)

    assert exa.max_in_flight <= 2
    assert tavily.max_in_flight <= 2
    assert 1 < tool.max_in_flight <= 3
    assert outcome.by_status == {"ok": 20}


async def test_cancel_writes_nothing_for_in_flight_queries(tmp_path: Path) -> None:
    sink, gate, paths = MemorySink(), asyncio.Event(), run_paths(tmp_path)
    exa = FakeVendor(gate=gate)
    p = plan_for(paths, prompts(3), [EXA], sink)
    task = asyncio.create_task(run_plan(p, {"search": FakeTool("search", {EXA.name: exa})}, sink))
    for _ in range(100):
        if exa.in_flight == 3 or task.done():
            break
        await asyncio.sleep(0)
    task.cancel()
    outcome = await task

    assert outcome.cancelled
    assert sink.responses == []
    assert sink.raw == {}
    resumed = plan_for(paths, prompts(3), [EXA], sink)
    assert [(c.prompt.id, c.reason) for c in resumed.calls] == [("q1", "new"), ("q2", "new"), ("q3", "new")]


async def test_answer_writer_is_retried_by_the_runner_only(tmp_path: Path) -> None:
    """One retry loop: the answer writer's retryable failures take the runner's tries and backoff."""
    sink, sleeper = MemorySink(), FakeSleeper()
    vendor, writer = FakeVendor(), FakeWriter([timeout(), timeout()])
    p = plan_for(run_paths(tmp_path), prompts(1), [EXA], sink)
    await run_plan(p, {"search": FakeTool("search", {EXA.name: vendor}, writer)}, sink, sleeper=sleeper)
    [final] = sink.finals().values()
    assert (final.status, vendor.calls, len(writer.calls), sleeper.sleeps) == ("ok", 1, 3, [2, 8])
    assert [s.kind for s in final.steps] == ["vendor", "answer_writer"]


async def test_answer_writer_out_of_tries_is_our_error(tmp_path: Path) -> None:
    """The answer writer is our model: still failing after the last try is ours, never the vendor's."""
    sink = MemorySink()
    vendor, writer = FakeVendor(), FakeWriter([timeout()] * 3)
    p = plan_for(run_paths(tmp_path), prompts(1), [EXA], sink)
    await run_plan(p, {"search": FakeTool("search", {EXA.name: vendor}, writer)}, sink)
    [final] = sink.finals().values()
    assert (final.status, final.failed_step, final.error_kind) == ("our_error", "answer_writer", "timeout")
    assert len(writer.calls) == 3
    assert failed_status(timeout(), at_answer_writer=True) == "our_error"


async def test_an_unclassified_answer_writer_failure_is_ours_not_the_vendors(tmp_path: Path) -> None:
    """A failure nobody classified (a bug, a broken prompt template) reads as the vendor's ``transport``; at the
    answer writer it's still ours, or the vendor would score 0 for an answer we failed to write."""
    sink = MemorySink()
    writer = FakeWriter([vendor_failure()])
    p = plan_for(run_paths(tmp_path), prompts(1), [EXA], sink)
    await run_plan(p, {"search": FakeTool("search", {EXA.name: FakeVendor()}, writer)}, sink)
    [final] = sink.finals().values()
    assert (final.status, final.failed_step) == ("our_error", "answer_writer")
    assert failed_status(vendor_failure(), at_answer_writer=True) == "our_error"


class SlowResearch(FakeTool):
    """Research whose jobs finish only when ``done`` is set; counts jobs submitted and not yet finished."""

    def __init__(self, vendors: dict[str, FakeVendor]) -> None:
        super().__init__("research", vendors)
        self.done = asyncio.Event()
        self.jobs_open = 0
        self.max_jobs_open = 0

    async def call(self, config_: VendorConfig, prompt: Prompt) -> VendorOutput:
        out = await super().call(config_, prompt)
        self.jobs_open += 1
        self.max_jobs_open = max(self.max_jobs_open, self.jobs_open)
        return out

    async def poll(self, config_: VendorConfig, submitted: VendorOutput) -> VendorOutput:
        await self.done.wait()
        self.jobs_open -= 1
        return await super().poll(config_, submitted)


async def test_research_jobs_in_flight_are_bounded_by_the_vendor_concurrency(tmp_path: Path) -> None:
    """With exa's concurrency at 1, a research job holds exa's slot from submit until its result is in, so jobs
    aren't all submitted (and paid) before the first one finishes."""
    exa_research = config("exa.research@high")
    sink = MemorySink()
    tool = SlowResearch({exa_research.name: FakeVendor()})
    p = plan_for(run_paths(tmp_path), prompts(5, "research"), [exa_research], sink, Selection(tool="research"))
    task = asyncio.create_task(run_plan(p, {"research": tool}, sink, Limits(per_vendor={"exa": 1})))
    for _ in range(200):
        await asyncio.sleep(0)
    tool.done.set()
    await task
    assert tool.max_jobs_open == 1, f"{tool.max_jobs_open} exa research jobs were open at once with concurrency 1"
    assert sum(r.status == "ok" for r in sink.finals().values()) == 5
