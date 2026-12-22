"""Exa deep search as research: WebRouter's Exa search at a deeper type, its results written up by the answer
writer."""

from pathlib import Path

import pytest
from web_router import prices

from tests.fixtures import WRITER, FakeWriter, prompts
from tests.runner_fakes import MemoryRawIndex, MemorySink, out_of_credit, plan_for, run_paths, run_plan, timeout
from tests.vendor_fakes import RESEARCH_PROMPT, FakeRouter, ctx, search_response
from webench.config import VendorConfig, load_vendor_configs
from webench.errors import InvalidVendorConfigs
from webench.hashing import vendor_config_hash
from webench.models import Response
from webench.runner.plan import Selection
from webench.tools.research import ResearchTool
from webench.vendors.errors import VendorOutputFailure
from webench.vendors.prices import price_for

REPO_CONFIGS = Path(__file__).parent.parent / "vendor_configs.toml"

PARALLEL_HIGH = VendorConfig(vendor="parallel", tool="research", tier="high", params={"effort": "high"})
EXA_READER_HIGH = VendorConfig(
    vendor="exa", tool="research", tier="high", variant="reader", params={"max_results": 10, "effort": "max"}
)


async def test_exa_deep_search_research_searches_through_webrouter_then_the_answer_writer_writes() -> None:
    router, writer = FakeRouter(search_returns=search_response()), FakeWriter()
    tool = ResearchTool(ctx(router=router, writer=writer))
    output = await tool.poll(EXA_READER_HIGH, await tool.call(EXA_READER_HIGH, RESEARCH_PROMPT))
    assert router.calls == [
        ("search", RESEARCH_PROMPT.asked_text(), {"provider": "exa", "max_results": 10, "effort": "max"})
    ]
    draft = await tool.response(output, RESEARCH_PROMPT)
    assert draft.text == "answer to q1"
    assert [step.kind for step in draft.steps] == ["vendor", "answer_writer"]
    assert writer.calls and writer.calls[0].startswith("[1] T1\nhttps://e.com/1\nc1")
    assert draft.citations == ["https://e.com/1", "https://e.com/2"]


async def test_exa_deep_search_with_no_results_fails_before_the_answer_writer() -> None:
    router, writer = FakeRouter(search_returns=search_response(0)), FakeWriter()
    tool = ResearchTool(ctx(router=router, writer=writer))
    output = await tool.poll(EXA_READER_HIGH, await tool.call(EXA_READER_HIGH, RESEARCH_PROMPT))
    with pytest.raises(VendorOutputFailure):
        await tool.response(output, RESEARCH_PROMPT)
    assert writer.calls == []


def test_which_configs_use_the_answer_writer_and_hash_it() -> None:
    assert EXA_READER_HIGH.uses_answer_writer
    assert not PARALLEL_HIGH.uses_answer_writer
    assert VendorConfig(vendor="exa", tool="search", tier="high").uses_answer_writer
    other_writer = WRITER.model_copy(update={"model": "another-model"})
    assert vendor_config_hash(EXA_READER_HIGH, WRITER) != vendor_config_hash(EXA_READER_HIGH, other_writer)
    assert vendor_config_hash(PARALLEL_HIGH, WRITER) == vendor_config_hash(PARALLEL_HIGH, other_writer)


@pytest.mark.parametrize("limit", ["-1", "0", "nan", "inf"])
def test_exa_deep_search_timeout_is_checked_on_load(tmp_path: Path, limit: str) -> None:
    head = REPO_CONFIGS.read_text().split("[[vendor_config]]")[0]
    entry = (
        'vendor = "exa"\ntool = "research"\ntier = "high"\nvariant = "reader"\n'
        f'timeout_s = {limit}\nparams = {{ effort = "max", max_results = 10 }}'
    )
    path = tmp_path / "vendor_configs.toml"
    path.write_text(f"{head}[[vendor_config]]\n{entry}\n")
    with pytest.raises(InvalidVendorConfigs, match="timeout_s"):
        load_vendor_configs(path)


async def research_final(tmp_path: Path, chosen: VendorConfig, tool: ResearchTool) -> tuple[Response, MemorySink]:
    """One research prompt through ``chosen`` with the real tool; its final record and the sink."""
    sink = MemorySink()
    selection = Selection(tool="research", vendor_configs=[chosen.name])
    plan = plan_for(run_paths(tmp_path), prompts(1, "research"), [chosen], sink, selection)
    await run_plan(plan, {"research": tool}, sink)
    [final] = sink.finals().values()
    return final, sink


async def test_exa_deep_search_answer_writer_is_retried_like_a_searchs(tmp_path: Path) -> None:
    writer = FakeWriter([timeout()])
    tool = ResearchTool(ctx(router=FakeRouter(search_returns=search_response()), writer=writer))
    final, _ = await research_final(tmp_path, EXA_READER_HIGH, tool)
    assert (final.status, final.text) == ("ok", "answer to r1")
    assert len(writer.calls) == 2
    assert [step.kind for step in final.steps] == ["vendor", "answer_writer"]


async def test_exa_deep_search_answer_writer_failure_is_the_answer_writers_step(tmp_path: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    tool = ResearchTool(ctx(router=router, writer=FakeWriter([out_of_credit()])))
    final, sink = await research_final(tmp_path, EXA_READER_HIGH, tool)
    assert (final.status, final.failed_step, final.error_kind) == ("our_error", "answer_writer", "credit")
    assert MemoryRawIndex(sink).saved("r1", final.vendor_config_hash) is not None
    assert len(router.calls) == 1


def test_exa_deep_search_is_priced_as_the_search_webrouter_runs() -> None:
    configs = load_vendor_configs(REPO_CONFIGS).configs.values()
    readers = {chosen.tier: chosen for chosen in configs if (chosen.vendor, chosen.tool) == ("exa", "research")}
    asked: list[tuple[str, str, str | None]] = []

    def row_of(vendor: str, method: str, mode: str | None) -> None:
        asked.append((vendor, method, mode))

    assert price_for(readers["high"], row_of) is None
    assert asked == [("exa", "search", "exa-deep"), ("exa", "search", "max"), ("exa", "search", None)]
    listed = [prices.price("exa", "search", mode) for mode in (None, "exa-deep-lite", "exa-deep")]
    assert [price_for(readers[tier]) for tier in ("low", "medium", "high")] == [
        row and row.estimate_usd for row in listed
    ]
    assert all(listed)
