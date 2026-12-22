"""Resuming: crash safety and reuse across runs."""

import asyncio
from pathlib import Path

import pytest

from tests.fixtures import WRITER, FakeClock, FakeSleeper, FakeWriter, config, prompts
from tests.runner_fakes import (
    OK,
    SUITE,
    FakeTool,
    FakeVendor,
    MemorySink,
    SimulatedCrash,
    err,
    plan_for,
    run_paths,
    run_plan,
    tool_map,
)
from webench.api.costs import reconcile_costs
from webench.config import VendorConfig
from webench.models import Prompt, Response
from webench.rules import final_responses
from webench.runner.limits import Limits
from webench.runner.plan import Selection, planned_calls
from webench.runner.run import RunTally, run_calls
from webench.store import FolderRawIndex, FolderSink, open_run, read_jsonl
from webench.vendors import VendorOutput

EXA, TAVILY = config("exa.search@high"), config("tavily.search@high")
ONE_AT_A_TIME = Limits(global_concurrency=1)


async def test_kill_and_resume_makes_no_repeated_calls(tmp_path: Path) -> None:
    paths, ps, sink = run_paths(tmp_path), prompts(4), MemorySink()
    exa, tavily = FakeVendor(), FakeVendor()
    tools = tool_map(FakeTool("search", {EXA.name: exa, TAVILY.name: tavily}))

    sink.crash_after(5)  # raw, final, raw, final, raw ... then dies writing the third final
    with pytest.raises(SimulatedCrash):
        await run_plan(plan_for(paths, ps, [EXA, TAVILY], sink), tools, sink, ONE_AT_A_TIME)
    done = sink.done()
    assert len(done) == 2
    first_run = {(pid, EXA.name) for pid in exa.prompt_ids} | {(pid, TAVILY.name) for pid in tavily.prompt_ids}
    exa.prompt_ids.clear()
    tavily.prompt_ids.clear()

    resumed = plan_for(paths, ps, [EXA, TAVILY], sink)
    assert (len(resumed.calls), resumed.already_final) == (6, 2)
    await run_plan(resumed, tools, sink, ONE_AT_A_TIME)
    second_run = {(pid, EXA.name) for pid in exa.prompt_ids} | {(pid, TAVILY.name) for pid in tavily.prompt_ids}

    assert not (done & second_run)  # nothing with a final record is called again
    assert exa.calls + tavily.calls == 6
    assert len(first_run) == 3  # the call that died before its final record is the only one redone
    assert len(sink.done()) == 8
    assert sum(r.status != "pending" for r in sink.responses) == 8  # one final record per vendor call


async def test_adding_a_vendor_config_reuses_answers(tmp_path: Path) -> None:
    paths, ps, sink = run_paths(tmp_path), prompts(4), MemorySink()
    exa, tavily = FakeVendor(), FakeVendor()
    tools = tool_map(FakeTool("search", {EXA.name: exa, TAVILY.name: tavily}))
    await run_plan(plan_for(paths, ps, [EXA], sink), tools, sink)

    second = plan_for(paths, ps, [EXA, TAVILY], sink)
    assert {c.config.name for c in second.calls} == {TAVILY.name}
    assert (len(second.calls), second.already_final) == (4, 4)
    await run_plan(second, tools, sink)
    assert (exa.calls, tavily.calls) == (4, 4)


async def test_limit_growth_reuses(tmp_path: Path) -> None:
    paths, ps, sink = run_paths(tmp_path), prompts(20), MemorySink()
    exa = FakeVendor()
    tools = tool_map(FakeTool("search", {EXA.name: exa}))
    await run_plan(plan_for(paths, ps, [EXA], sink, Selection(tool="search", limit=5)), tools, sink)
    assert sorted(exa.prompt_ids) == sorted(f"q{i}" for i in range(1, 6))

    grown = plan_for(paths, ps, [EXA], sink, Selection(tool="search", limit=20))
    assert [c.prompt.id for c in grown.calls] == [f"q{i}" for i in range(6, 21)]
    await run_plan(grown, tools, sink)
    assert exa.calls == 20


async def test_pending_research_is_redone_and_counted(tmp_path: Path) -> None:
    paths, ps, sink = run_paths(tmp_path), prompts(1, "research"), MemorySink()
    cfg = config("exa.research@high")
    vendor = FakeVendor()
    tools = tool_map(FakeTool("research", {cfg.name: vendor}))

    sink.crash_after(1)  # the pending record is written, then the process dies
    with pytest.raises(SimulatedCrash):
        await run_plan(plan_for(paths, ps, [cfg], sink), tools, sink)
    [pending] = sink.responses
    assert pending.status == "pending"
    assert pending.steps[0].request_id == "job-r1-1"

    resumed = plan_for(paths, ps, [cfg], sink)
    assert [(c.prompt.id, c.reason) for c in resumed.calls] == [("r1", "pending")]
    outcome = await run_plan(resumed, tools, sink)
    assert outcome.repaid_research == 1
    assert vendor.calls == 2  # submitted again: WebRouter can't re-attach by id
    [final] = sink.finals().values()
    assert (final.status, final.text) == ("ok", "researched")
    assert (final.steps[0].request_id, final.steps[0].latency_s) == ("job-r1-2", 30.5)  # the job's id; submit + wait


async def test_search_reuses_raw_when_only_answer_writer_failed(tmp_path: Path) -> None:
    paths, ps, sink = run_paths(tmp_path), prompts(1), MemorySink()
    vendor, writer = FakeVendor(), FakeWriter([err("auth", "ours", 401)])
    tools = tool_map(FakeTool("search", {EXA.name: vendor}, writer))

    await run_plan(plan_for(paths, ps, [EXA], sink), tools, sink)
    [failed] = sink.responses
    assert (failed.status, failed.failed_step, failed.error_kind) == ("our_error", "answer_writer", "auth")

    resumed = plan_for(paths, ps, [EXA], sink)
    [call] = resumed.calls
    assert call.reason == "our_error"
    assert call.saved_results is not None
    await run_plan(resumed, tools, sink)

    assert (vendor.calls, len(writer.calls)) == (1, 2)  # the resume calls the answer writer only
    [final] = sink.finals().values()
    assert final.status == "ok"
    [raw_lines] = sink.raw.values()
    ids = [response_id for response_id, _ in raw_lines]
    assert len(ids) == len(set(ids))
    assert ids.count(failed.response_id) == 1


async def test_zero_results_is_the_vendors_failure_and_retry_failed_asks_again(tmp_path: Path) -> None:
    """A search with no results fails at the vendor step (no answer writer call), so --retry-failed asks the vendor
    again instead of reusing the empty results."""
    paths, ps, sink = run_paths(tmp_path), prompts(1), MemorySink()
    vendor, writer = FakeVendor([OK.model_copy(update={"results": []})]), FakeWriter()
    tools = tool_map(FakeTool("search", {EXA.name: vendor}, writer))

    await run_plan(plan_for(paths, ps, [EXA], sink), tools, sink)
    [failed] = sink.responses
    assert (failed.status, failed.failed_step, failed.error_kind) == ("vendor_error", "vendor", "empty")
    assert writer.calls == []

    retry = plan_for(paths, ps, [EXA], sink, Selection(tool="search", retry_failed=True))
    [call] = retry.calls
    assert (call.reason, call.saved_results) == ("retry_failed", None)
    await run_plan(retry, tools, sink)
    assert vendor.calls == 2
    [final] = sink.finals().values()
    assert final.status == "ok"


def test_firecrawl_resume_accounts_for_a_charge_lost_before_the_first_result(tmp_path: Path) -> None:
    cfg, questions, clock = config("firecrawl.research@high"), prompts(1, "research"), FakeClock()
    folder = open_run(tmp_path, SUITE, prompts=questions, configs=[cfg], answer_writer=WRITER, versions={}, clock=clock)
    vendor = FakeVendor()

    class Interrupted(FakeTool):
        async def call(self, config: VendorConfig, prompt: Prompt) -> VendorOutput:
            submitted = await super().call(config, prompt)
            if vendor.calls == 1:
                raise SimulatedCrash("vendor accepted the submission")
            return submitted

    tools = tool_map(Interrupted("research", {cfg.name: vendor}))

    def execute() -> RunTally:
        finals = final_responses(read_jsonl(folder.responses, Response))
        plan = planned_calls(
            folder,
            questions,
            configs=[cfg],
            finals=finals,
            raw_index=FolderRawIndex(folder, finals),
            answer_writer=WRITER,
            selection=Selection(tool="research"),
        )
        return asyncio.run(
            run_calls(plan, tools, ONE_AT_A_TIME, FolderSink(folder), clock=clock, sleeper=FakeSleeper(), redact=str)
        )

    with pytest.raises(SimulatedCrash, match="vendor accepted"):
        execute()
    [intent] = read_jsonl(folder.responses, Response)
    assert intent.status == "pending" and not intent.steps
    resumed = execute()
    assert vendor.calls == 2 and resumed.by_status == {"ok": 1} and resumed.repaid_research == 0
    outcome = reconcile_costs(folder.root, {}, firecrawl_credits_used=40)
    assert outcome.exit_code == 0 and "20 credits unaccounted for" in " ".join(outcome.notices)
