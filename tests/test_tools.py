"""The search and research tools."""

import asyncio
import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from web_router import ResearchTimeoutError

from tests.fixtures import FakeWriter, config, prompt
from tests.runner_fakes import MemorySink, plan_for, run_paths, run_plan
from tests.vendor_fakes import (
    ASKED_ON,
    EXA_HIGH,
    PARALLEL_RESEARCH_LOW,
    RESEARCH_PROMPT,
    SEARCH_PROMPT,
    FakeProviderError,
    FakeRouter,
    ctx,
    research_response,
    search_response,
)
from webench.config import VendorConfig
from webench.models import Prompt
from webench.runner.plan import Selection
from webench.tools import build_tools
from webench.tools.base import classified
from webench.tools.research import ResearchTool
from webench.tools.search import SearchTool
from webench.vendors import SearchResult, VendorOutput, webrouter
from webench.vendors.errors import VendorFailure
from webench.vendors.prices import price_for


async def test_search_call_sends_prompt_text() -> None:
    router = FakeRouter(search_returns=search_response())
    out = await SearchTool(ctx(router=router)).call(EXA_HIGH, SEARCH_PROMPT)
    assert out.vendor == "exa"
    assert router.calls[0][1] == "Who won?"


async def test_search_answer_has_two_steps() -> None:
    writer = FakeWriter()
    c = ctx(writer=writer)
    out = VendorOutput(
        vendor="exa",
        tool="search",
        results=[
            SearchResult(title="T1", url="https://e.com/1", content="x" * 3000),
            SearchResult(title="T2", url="https://e.com/2", content="c2"),
        ],
        cost_usd=0.005,
        cost_source="reported",
        latency_s=0.42,
        request_id="req-1",
    )
    draft = await SearchTool(c).response(out, SEARCH_PROMPT)
    assert writer.calls == ["[1] T1\nhttps://e.com/1\n" + "x" * 2500 + "\n\n[2] T2\nhttps://e.com/2\nc2"]
    assert draft.text == "answer to q1"
    assert [s.kind for s in draft.steps] == ["vendor", "answer_writer"]
    vendor_step = draft.steps[0]
    assert (vendor_step.latency_s, vendor_step.cost_usd, vendor_step.cost_source, vendor_step.request_id) == (
        0.42,
        0.005,
        "reported",
        "req-1",
    )
    assert draft.citations == ["https://e.com/1", "https://e.com/2"]


async def test_search_zero_results_is_vendor_failure() -> None:
    writer = FakeWriter()
    out = VendorOutput(vendor="exa", tool="search", results=[], latency_s=0.3)
    with pytest.raises(VendorFailure) as e:
        await SearchTool(ctx(writer=writer)).response(out, SEARCH_PROMPT)
    assert (e.value.error_class, e.value.kind) == ("vendor", "empty")
    assert writer.calls == []


def test_research_question_text() -> None:
    p = prompt("q1", "research", text="Compare A and B.", reference_date=ASKED_ON)
    assert p.asked_text() == "Compare A and B.\n\n(Asked as of 2026-11-20.)"


async def test_vendor_errors_come_back_classified_and_redacted() -> None:
    router = FakeRouter(raises=FakeProviderError("429 for key sk-exa-SECRET", kind="rate_limit", status_code=429))
    with pytest.raises(VendorFailure) as e:
        await SearchTool(ctx(router=router)).call(EXA_HIGH, SEARCH_PROMPT)
    assert (e.value.error_class, e.value.kind, e.value.message) == ("retryable", "rate_limit", "429 for key ***")


async def test_research_call_asks_dated_text() -> None:
    router = FakeRouter(research_returns=research_response())
    await ResearchTool(ctx(router=router)).call(
        PARALLEL_RESEARCH_LOW, prompt("q1", "research", text="Compare A and B.", reference_date=ASKED_ON)
    )
    assert router.calls[0][1] == "Compare A and B.\n\n(Asked as of 2026-11-20.)"


async def test_research_submits_then_waits_in_poll() -> None:
    router = FakeRouter(research_returns=research_response())
    tool = ResearchTool(ctx(router=router))
    submitted = await tool.call(PARALLEL_RESEARCH_LOW, RESEARCH_PROMPT)
    assert [c[0] for c in router.calls] == ["submit_research"]  # nothing awaited yet: the runner records pending
    assert submitted.request_id and submitted.response is None
    polled = await tool.poll(PARALLEL_RESEARCH_LOW, submitted)
    assert [c[0] for c in router.calls] == ["submit_research", "aresult"]
    assert polled.response and polled.vendor == "parallel"


async def _unpriced_cost(vendor_config: VendorConfig, asked: Prompt) -> tuple[float | None, str | None]:
    """The cost the tool records for a job WebRouter returns without one, submitted and polled as the runner does."""
    unpriced = SimpleNamespace(**{**vars(research_response()), "cost_usd": None, "cost_source": None})
    tool = ResearchTool(ctx(router=FakeRouter(research_returns=unpriced)))
    polled = await tool.poll(vendor_config, await tool.call(vendor_config, asked))
    return polled.cost_usd, polled.cost_source


async def test_an_unpriced_research_call_gets_a_list_price_only_for_the_options_it_was_sent_with() -> None:
    """The list-price stopgap goes by what the call sent, kept from submit to poll: a job's question adds
    provider_options for Nimble, which WebRouter won't estimate. A plain question to the same config, and any
    question to a vendor sent no such options (Linkup), keeps WebRouter's missing cost: a list price there would
    put a made-up spend on every board."""
    job = prompt("uc:j:1", "research", text="Q", instructions="I", task="T", output_schema={"type": "object"})
    nimble, linkup = config("nimble.research@high", effort="high"), config("linkup.research@high", effort="high")
    assert price_for(nimble) and price_for(linkup)  # both have a list price to fall back on
    assert await _unpriced_cost(nimble, job) == (price_for(nimble), "estimated")
    assert await _unpriced_cost(nimble, RESEARCH_PROMPT) == (None, None)
    assert await _unpriced_cost(linkup, job) == (None, None)
    assert await _unpriced_cost(linkup, RESEARCH_PROMPT) == (None, None)


async def test_research_poll_of_an_unknown_job_is_ours() -> None:
    lost = VendorOutput(vendor="parallel", tool="research", latency_s=0.1, request_id="job-from-a-dead-process")
    with pytest.raises(VendorFailure) as e:
        await ResearchTool(ctx()).poll(PARALLEL_RESEARCH_LOW, lost)
    assert (e.value.error_class, e.value.kind) == ("ours", "job_lost")


async def test_research_response_one_vendor_step() -> None:
    out = VendorOutput(
        vendor="parallel", tool="research", response="It was X.", citations=["https://a.com"], latency_s=12.5
    )
    draft = await ResearchTool(ctx()).response(out, RESEARCH_PROMPT)
    assert (draft.text, draft.citations) == ("It was X.", ["https://a.com"])
    assert [(s.kind, s.latency_s) for s in draft.steps] == [("vendor", 12.5)]


async def test_research_structured_response_is_json() -> None:
    out = VendorOutput(vendor="nimble", tool="research", raw={"structured": {"a": 1}}, latency_s=1.0)
    out = out.model_copy(update={"response": json.dumps({"a": 1})})
    draft = await ResearchTool(ctx()).response(out, RESEARCH_PROMPT)
    assert json.loads(draft.text) == {"a": 1}


@pytest.mark.parametrize("blank", [None, "", "  \n"])
async def test_research_blank_response_is_vendor_failure(blank: str | None) -> None:
    out = VendorOutput(vendor="parallel", tool="research", response=blank, latency_s=1.0)
    with pytest.raises(VendorFailure) as e:
        await ResearchTool(ctx()).response(out, RESEARCH_PROMPT)
    assert (e.value.error_class, e.value.kind) == ("vendor", "empty")


async def test_classified_failure_doesnt_print_the_original_error() -> None:
    """The original exception's text can quote a key: the classified failure is redacted and doesn't chain it, so a
    traceback shows no key."""
    key = "-".join(("sk", "exa", "123456789"))  # built, not literal: the history scan flags key-like literals

    async def failing() -> None:
        raise RuntimeError(f"401 for https://api.example/search?key={key}")

    with pytest.raises(VendorFailure) as e:
        await classified(failing(), [key])
    printed = "".join(traceback.format_exception(e.value))
    assert key not in printed and "key=***" in printed
    assert e.value.__cause__ is None


class _HungJob:
    """A submitted job whose wait never ends, as when WebRouter's own timeout doesn't fire."""

    job_id = "job-hung"

    async def aresult(self, *, timeout: float | None = None) -> object:
        await asyncio.Event().wait()
        raise AssertionError("never set")


async def test_a_research_wait_that_never_ends_fails_as_a_retryable_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webrouter, "_RESULT_GRACE_S", 0.0, raising=False)
    quick = PARALLEL_RESEARCH_LOW.model_copy(update={"timeout_s": 0.05})
    with pytest.raises(VendorFailure) as e:
        await asyncio.wait_for(webrouter.research_result(quick, _HungJob(), quick.params), timeout=5)
    assert (e.value.error_class, e.value.kind) == ("retryable", "timeout")


class _SlowJob:
    """A submitted job WebRouter gives up waiting on ``timeouts`` times, with its real error, before it answers."""

    job_id = "job-slow"

    def __init__(self, timeouts: int) -> None:
        self.timeouts = timeouts
        self.waits = 0

    async def aresult(self, *, timeout: float | None = None) -> object:
        self.waits += 1
        if self.waits <= self.timeouts:
            raise ResearchTimeoutError("parallel", self.job_id, timeout or 0.0)
        return research_response()


class _SlowRouter(FakeRouter):
    """Every job it submits is the one ``_SlowJob``."""

    def __init__(self, job: _SlowJob) -> None:
        super().__init__()
        self.job = job

    async def submit_research(self, query: str, *, provider: str, **params: object) -> _SlowJob:  # type: ignore[override]
        return self.job


def _limited(timeout_s: float) -> VendorConfig:
    return PARALLEL_RESEARCH_LOW.model_copy(update={"timeout_s": timeout_s})


@pytest.mark.parametrize(
    ("timeout_s", "error_class"),
    [(60.0, "retryable"), (600.0, "retryable"), (601.0, "vendor"), (1800.0, "vendor")],
    ids=["a minute", "ten minutes", "just over ten", "half an hour"],
)
async def test_a_research_timeout_is_retryable_only_up_to_a_ten_minute_limit(
    timeout_s: float, error_class: str
) -> None:
    with pytest.raises(VendorFailure) as e:
        limited = _limited(timeout_s)
        await webrouter.research_result(limited, _SlowJob(timeouts=1), limited.params)
    assert (e.value.error_class, e.value.kind) == (error_class, "timeout")
    assert f"took over {timeout_s:g}s" in e.value.message


async def test_a_long_research_job_that_times_out_isnt_waited_on_again(tmp_path: Path) -> None:
    """Over ten minutes: one wait, a vendor_error with kind timeout, and --retry-failed plans it again."""
    sink, job = MemorySink(), _SlowJob(timeouts=1)
    paths, ps, slow = run_paths(tmp_path), [RESEARCH_PROMPT], _limited(1800.0)
    tools = build_tools(ctx(router=_SlowRouter(job)))
    await run_plan(plan_for(paths, ps, [slow], sink), tools, sink)
    [final] = sink.finals().values()
    assert (final.status, final.error_kind, final.failed_step, job.waits) == ("vendor_error", "timeout", "vendor", 1)
    assert plan_for(paths, ps, [slow], sink).calls == []
    [again] = plan_for(paths, ps, [slow], sink, Selection(tool="research", retry_failed=True)).calls
    assert again.reason == "retry_failed"


async def test_a_short_research_job_that_times_out_is_waited_on_again(tmp_path: Path) -> None:
    """Ten minutes or less: the same job is waited on again, and its answer counts."""
    sink, job = MemorySink(), _SlowJob(timeouts=1)
    tools = build_tools(ctx(router=_SlowRouter(job)))
    await run_plan(plan_for(run_paths(tmp_path), [RESEARCH_PROMPT], [_limited(600.0)], sink), tools, sink)
    [final] = sink.finals().values()
    assert (final.status, job.waits) == ("ok", 2)
