"""Exa's own research agent (``/agent/runs``), asked over HTTP as a research job, offline."""

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from web_router import constants

from tests.fixtures import WRITER, FakeWriter
from tests.vendor_fakes import RESEARCH_PROMPT, FakeRouter, ctx
from webench.config import VendorConfig, load_vendor_configs
from webench.errors import InvalidVendorConfigs
from webench.hashing import vendor_config_hash
from webench.tools.research import ResearchTool
from webench.vendors.direct import exa_agent
from webench.vendors.errors import VendorFailure, VendorOutputFailure

REPO_CONFIGS = Path(__file__).parent.parent / "vendor_configs.toml"
AGENT_LOW = VendorConfig(
    vendor="exa",
    tool="research",
    tier="low",
    variant="agent",
    params={"api": "agent", "effort": "low"},
    timeout_s=3600,
    price_usd=0.025,
)
QUEUED = {"id": "agent_run_1", "object": "agent_run", "status": "queued", "stopReason": None}
RUNNING = {**QUEUED, "status": "running"}
COMPLETED = {
    **QUEUED,
    "status": "completed",
    "stopReason": "schema_satisfied",
    "output": {
        "text": "It was X.",
        "structured": None,
        "grounding": [
            {"field": "text", "citations": [{"url": "https://a.com", "title": "A"}, {"url": "https://b.com"}]},
            {"field": "text", "citations": [{"url": "https://a.com", "title": "A"}, {"title": "no address"}]},
        ],
    },
    "costDollars": {"total": 0.03, "agentCompute": 0.03},
}


@dataclass
class ExaService:
    """Exa's agent API: a POST starts the run, each GET returns the next of ``reads`` (the last one again after it)."""

    reads: list[tuple[int, Any]]
    created: tuple[int, Any] = (200, QUEUED)
    posts: list[tuple[str, Any, Mapping[str, str] | None]] = field(default_factory=list)
    gets: list[tuple[str, Mapping[str, str] | None]] = field(default_factory=list)
    on_post: Callable[[], None] = lambda: None

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> httpx.Response:
        self.posts.append((url, json, headers))
        self.on_post()
        return httpx.Response(self.created[0], json=self.created[1], request=httpx.Request("POST", url))

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> httpx.Response:
        self.gets.append((url, headers))
        status, body = self.reads[min(len(self.gets), len(self.reads)) - 1]
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))


@pytest.fixture(autouse=True)
def _exa_key_and_no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "exa-test-key")
    monkeypatch.setattr(exa_agent, "POLL_INTERVAL_S", 0)


async def test_the_question_and_the_effort_start_a_run_that_is_read_until_it_ends() -> None:
    exa, router = ExaService([(200, RUNNING), (200, RUNNING), (200, COMPLETED)]), FakeRouter()
    tool = ResearchTool(ctx(router=router, http=exa))
    submitted = await tool.call(AGENT_LOW, RESEARCH_PROMPT)
    assert submitted.request_id == "agent_run_1"
    assert exa.gets == []
    output = await tool.poll(AGENT_LOW, submitted)
    headers = {"x-api-key": "exa-test-key"}
    question = {"query": RESEARCH_PROMPT.asked_text(), "effort": "low"}
    assert exa.posts == [("https://api.exa.ai/agent/runs", question, headers)]
    assert exa.gets == [("https://api.exa.ai/agent/runs/agent_run_1", headers)] * 3
    assert router.calls == []
    assert output.raw == COMPLETED


async def test_the_answer_is_exas_own_with_each_source_once_and_the_cost_exa_states() -> None:
    writer = FakeWriter()
    tool = ResearchTool(ctx(http=ExaService([(200, COMPLETED)]), writer=writer))
    output = await tool.poll(AGENT_LOW, await tool.call(AGENT_LOW, RESEARCH_PROMPT))
    draft = await tool.response(output, RESEARCH_PROMPT)
    assert draft.text == "It was X."
    assert draft.citations == ["https://a.com", "https://b.com"]
    assert [(step.kind, step.cost_usd, step.cost_source) for step in draft.steps] == [("vendor", 0.03, "reported")]
    assert writer.calls == []


async def test_a_run_without_a_stated_cost_gets_the_list_price() -> None:
    unpriced = {**COMPLETED, "costDollars": None}
    tool = ResearchTool(ctx(http=ExaService([(200, unpriced)])))
    output = await tool.poll(AGENT_LOW, await tool.call(AGENT_LOW, RESEARCH_PROMPT))
    assert (output.cost_usd, output.cost_source) == (0.025, "estimated")


@pytest.mark.parametrize("output", [None, {"text": None}, {"text": "  "}])
async def test_a_blank_answer_is_exas_failure_and_never_written_by_us(output: Any) -> None:
    writer = FakeWriter()
    tool = ResearchTool(ctx(http=ExaService([(200, {**COMPLETED, "output": output})]), writer=writer))
    found = await tool.poll(AGENT_LOW, await tool.call(AGENT_LOW, RESEARCH_PROMPT))
    with pytest.raises(VendorOutputFailure):
        await tool.response(found, RESEARCH_PROMPT)
    assert writer.calls == []


@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_a_run_that_ends_without_an_answer_is_exas_failure(status: str) -> None:
    ended = {**QUEUED, "status": status, "error": {"code": "SERVER_ERROR", "message": "it broke"}}
    tool = ResearchTool(ctx(http=ExaService([(200, ended)])))
    submitted = await tool.call(AGENT_LOW, RESEARCH_PROMPT)
    with pytest.raises(VendorFailure, match=f"{status}.*it broke") as failure:
        await tool.poll(AGENT_LOW, submitted)
    assert failure.value.error_class == "vendor"


async def test_a_read_that_fails_can_be_repeated_and_the_whole_wait_counts() -> None:
    exa = ExaService([(503, {"error": "overloaded"}), (200, COMPLETED)])
    tool = ResearchTool(ctx(http=exa))
    submitted = await tool.call(AGENT_LOW, RESEARCH_PROMPT)
    with pytest.raises(VendorFailure) as failure:
        await tool.poll(AGENT_LOW, submitted)
    assert failure.value.error_class == "retryable"
    assert (await tool.poll(AGENT_LOW, submitted)).response == "It was X."
    assert len(exa.posts) == 1
    begun_long_ago = exa_agent.AgentRun("agent_run_1", time.monotonic() - 100, exa, {})
    assert (await begun_long_ago.aresult()).elapsed_s >= 100


async def test_the_time_counts_from_before_the_run_is_started() -> None:
    exa = ExaService([(200, COMPLETED)])
    before = time.monotonic()
    exa.on_post = lambda: time.sleep(0.05)
    run = await exa_agent.ExaAgent(exa).submit_research("Who won?", provider="exa", api="agent", effort="low")
    assert run.started - before < 0.05
    assert (await run.aresult()).elapsed_s >= 0.05


async def test_a_run_is_read_in_webrouters_rhythm(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []

    async def waited(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(exa_agent, "POLL_INTERVAL_S", constants.RESEARCH_POLL_INTERVAL)
    monkeypatch.setattr(asyncio, "sleep", waited)
    exa = ExaService([*[(200, RUNNING)] * 7, (200, COMPLETED)])
    await exa_agent.AgentRun("agent_run_1", 0.0, exa, {}).aresult()
    assert waits == [2.0, 3.0, 4.5, 6.75, 10.125, 15.0, 15.0]
    assert exa_agent.POLL_BACKOFF == constants.RESEARCH_POLL_BACKOFF
    assert exa_agent.POLL_MAX_INTERVAL_S == constants.RESEARCH_POLL_MAX_INTERVAL


async def test_a_refused_start_is_classified_by_its_status() -> None:
    for status, expected in ((429, "retryable"), (402, "ours"), (401, "ours")):
        exa = ExaService([], created=(status, {"error": {"code": "X", "message": "no"}}))
        with pytest.raises(VendorFailure) as failure:
            await ResearchTool(ctx(http=exa)).call(AGENT_LOW, RESEARCH_PROMPT)
        assert failure.value.error_class == expected


async def test_a_run_past_its_configs_limit_is_a_timeout() -> None:
    tool = ResearchTool(ctx(http=ExaService([(200, RUNNING)])))
    hasty = AGENT_LOW.model_copy(update={"timeout_s": 0.05})
    submitted = await tool.call(hasty, RESEARCH_PROMPT)
    with pytest.raises(VendorFailure) as failure:
        await tool.poll(hasty, submitted)
    assert failure.value.kind == "timeout"


async def test_a_missing_key_stops_before_any_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXA_API_KEY")
    exa = ExaService([])
    with pytest.raises(VendorFailure, match="EXA_API_KEY"):
        await ResearchTool(ctx(http=exa)).call(AGENT_LOW, RESEARCH_PROMPT)
    assert exa.posts == []


def test_exas_agent_writes_its_own_answer_so_the_writer_isnt_in_its_hash() -> None:
    assert not AGENT_LOW.uses_answer_writer
    other_writer = WRITER.model_copy(update={"model": "another-model"})
    assert vendor_config_hash(AGENT_LOW, WRITER) == vendor_config_hash(AGENT_LOW, other_writer)


@pytest.mark.parametrize(
    "params",
    [
        '{ api = "agent" }',
        '{ api = "agent", effort = "auto" }',
        '{ api = "agent", effort = "low", max_results = 10 }',
        '{ api = "answer", effort = "low" }',
    ],
)
def test_a_setting_exas_agent_cant_take_is_refused_on_load(tmp_path: Path, params: str) -> None:
    head = REPO_CONFIGS.read_text().split("[[vendor_config]]")[0]
    entry = f'vendor = "exa"\ntool = "research"\ntier = "low"\nvariant = "agent"\nparams = {params}'
    path = tmp_path / "vendor_configs.toml"
    path.write_text(f"{head}[[vendor_config]]\n{entry}\n")
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(path)


def test_the_repos_two_agent_settings() -> None:
    configs = load_vendor_configs(REPO_CONFIGS)
    settings = {name: configs.by_name(name) for name in ("exa.research@low.agent", "exa.research@medium.agent")}
    assert [config.params for config in settings.values()] == [
        {"api": "agent", "effort": "low"},
        {"api": "agent", "effort": "medium"},
    ]
    assert [config.price_usd for config in settings.values()] == [0.025, 0.10]
    assert [config.site.label for config in settings.values() if config.site] == [
        "Exa Agent · effort=low",
        "Exa Agent · effort=medium",
    ]
