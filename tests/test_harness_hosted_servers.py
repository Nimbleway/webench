"""The arms that reach the web through another company's hosted MCP server (Exa's, Parallel's): what their calls cost,
how their proxy is started, and which key they need."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from mcp.client.client import Client
from mcp.types import CallToolResult, TextContent, Tool

from tests.harness_fakes import (
    CallLog,
    FakeAgent,
    FakeEnvironment,
    FakeUpstream,
    HarnessApi,
    Reply,
    StepClock,
    claude_stream,
    estimate_from,
    harness_command,
    harness_settings,
    process_result,
    text_result,
    unredacted,
)
from tests.v2_root import V2_ROOT
from webench.cli.commands import Commands
from webench.harness.answer import answer_line
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.build_check import server_keys
from webench.harness.calls import CallRecord
from webench.harness.launch import Programs, claude_code_launch, codex_launch, server_launch
from webench.harness.parity import check_harness_parity
from webench.harness.plan import answer_settings_sha256, harness_config
from webench.harness.proxy.__main__ import upstream_headers
from webench.harness.proxy.server import SAID_MAX_CHARS, ProxyRules, proxy_server
from webench.harness.settings import HostedPrices, HostedServer
from webench.models import Server
from webench.validation.config import SideBuild

SETTINGS = harness_settings()
PROGRAMS = Programs(proxy=("proxy",), webrouter_mcp=("wr",), nimble_only=("no",))
HOSTED: Mapping[Server, tuple[str, HostedServer]] = {
    "exa-mcp": ("exa", SETTINGS.exa),
    "parallel-mcp": ("parallel", SETTINGS.parallel),
}


def reply(body: dict[str, Any], *, meta: dict[str, Any] | None = None, is_error: bool = False) -> CallToolResult:
    text = TextContent(type="text", text=json.dumps(body))
    return CallToolResult(content=[text], is_error=is_error, _meta=meta)


async def logged(
    server: Server, calls: list[tuple[str, dict[str, Any], Reply]], *, budget_usd: float | None = None
) -> list[CallRecord]:
    """The records of ``calls``, sent one after the other through the proxy of ``server`` as shipped."""
    provider, hosted = HOSTED[server]
    names = sorted({tool for tool, _, _ in calls})
    replies: dict[str, list[Reply]] = {name: [r for tool, _, r in calls if tool == name] for name in names}
    upstream = FakeUpstream([Tool(name=name, input_schema={"type": "object"}) for name in names], replies)
    prices = HostedPrices(provider=provider, tools=hosted.prices)
    rules = ProxyRules(price="hosted", hosted_prices=prices, budget_usd=budget_usd)
    log = CallLog()
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name=provider, redact=unredacted
    )
    async with Client(proxy) as client:
        for tool, args, _ in calls:
            await client.call_tool(tool, args)
    return log.results


RESULTS_12 = {"results": [{"url": f"https://example.com/{n}"} for n in range(12)]}


@pytest.mark.parametrize(
    ("server", "tool", "args", "body", "usd"),
    [
        ("exa-mcp", "web_search_exa", {"query": "q"}, {}, 0.007),
        ("exa-mcp", "web_search_exa", {"query": "q", "numResults": 25}, {}, 0.022),
        ("exa-mcp", "web_fetch_exa", {"urls": ["https://a.example", "https://b.example"]}, {}, 0.002),
        ("parallel-mcp", "web_search", {"objective": "o"}, {"results": []}, 0.001),
        ("parallel-mcp", "web_search", {"objective": "o"}, RESULTS_12, 0.003),
        ("parallel-mcp", "web_fetch", {"urls": ["https://a.example", "https://b.example"]}, {}, 0.002),
        ("parallel-mcp", "web_fetch", {"urls": ["https://a.example"] * 3}, {"results": [{}]}, 0.001),
        ("parallel-mcp", "web_research", {"input": "i", "reasoning_effort": "low"}, {}, 0.01),
        ("parallel-mcp", "web_research", {"input": "i", "reasoning_effort": "high"}, {}, 0.25),
        ("parallel-mcp", "web_decisions", {"state": {}}, {}, 0.001),
        ("parallel-mcp", "image_search", {"objective": "o"}, {}, 0.005),
        ("parallel-mcp", "image_search", {"objective": "o", "mode": "fast"}, {}, 0.001),
        ("parallel-mcp", "find_verticals", {"objective": "o"}, {}, 0.0),
    ],
)
async def test_a_hosted_call_costs_its_published_list_price(
    server: Server, tool: str, args: dict[str, Any], body: dict[str, Any], usd: float
) -> None:
    (record,) = await logged(server, [(tool, args, reply(body))])

    assert record.price_usd == pytest.approx(usd)
    assert record.provider == HOSTED[server][0]
    assert record.flagged is False


EXA_STATES = {"ai.exa/usage": {"costDollars": 0.0123}}
PARALLEL_STATES = {"parallel/usage": [{"name": "a", "count": 1, "cost_usd": 0.05}, {"name": "b", "cost_usd": 0.002}]}


@pytest.mark.parametrize(
    ("server", "tool", "meta", "usd"),
    [
        ("exa-mcp", "web_search_exa", EXA_STATES, 0.0123),
        ("parallel-mcp", "web_research", PARALLEL_STATES, 0.052),
        ("parallel-mcp", "a_tool_added_since", PARALLEL_STATES, 0.052),
    ],
)
async def test_the_cost_a_server_states_replaces_the_list_price(
    server: Server, tool: str, meta: dict[str, Any], usd: float
) -> None:
    (record,) = await logged(server, [(tool, {}, reply({}, meta=meta))])

    assert record.price_usd == pytest.approx(usd)
    assert record.spent_usd == pytest.approx(usd)
    assert record.flagged is False


async def test_a_call_covered_by_a_free_allowance_still_costs_its_list_price() -> None:
    free = {"parallel/usage": [{"name": "sku_search", "count": 1, "cost_usd": 0.0}]}

    (record,) = await logged("parallel-mcp", [("web_search", {"objective": "o"}, reply({}, meta=free))])

    assert record.price_usd == pytest.approx(0.001)


@pytest.mark.parametrize(
    ("server", "tool", "args"),
    [
        ("exa-mcp", "a_tool_added_since", {}),
        ("parallel-mcp", "web_research", {"input": "i"}),
        ("parallel-mcp", "web_research", {"input": "i", "reasoning_effort": "auto"}),
    ],
)
async def test_a_call_with_no_published_price_is_of_unknown_cost_never_free(
    server: Server, tool: str, args: dict[str, Any]
) -> None:
    (record,) = await logged(server, [(tool, args, reply({}))])

    assert record.price_usd is None
    assert record.flagged is True


async def test_an_error_result_is_free_and_a_lost_call_keeps_its_price_flagged() -> None:
    refused, lost, unsent = await logged(
        "parallel-mcp",
        [
            ("web_search", {"objective": "o"}, reply({}, is_error=True)),
            ("web_search", {"objective": "o"}, TimeoutError("no answer")),
            ("web_search", {"objective": "o"}, ConnectionRefusedError("down")),
        ],
    )

    assert (refused.price_usd, refused.flagged) == (0.0, False)
    assert (lost.price_usd, lost.flagged) == (0.001, True)
    assert (unsent.price_usd, unsent.flagged) == (0.0, False)


RUN = {"id": "agent_run_1", "status": "running"}
DONE = {"id": "agent_run_1", "status": "completed", "costDollars": {"total": 0.08}}


async def test_an_agent_run_is_charged_once_at_the_cost_it_states_when_it_ends() -> None:
    started, waiting, ended, again = await logged(
        "exa-mcp",
        [
            ("agent_run", {"query": "q", "effort": "medium"}, reply(RUN)),
            ("agent_run_status", {"runId": "agent_run_1"}, reply(RUN)),
            ("agent_run", {"runId": "agent_run_1"}, reply(DONE)),
            ("agent_run_status", {"runId": "agent_run_1"}, reply(DONE)),
        ],
    )

    assert started.price_usd == pytest.approx(0.10)
    assert waiting.price_usd == 0.0
    assert ended.price_usd == pytest.approx(-0.02)
    assert again.price_usd == pytest.approx(0.0)
    assert again.spent_usd == pytest.approx(0.08)
    assert {record.handle for record in (started, waiting, ended, again)} == {"agent_run_1"}


async def test_an_agent_run_that_ends_at_once_costs_what_it_states() -> None:
    (record,) = await logged("exa-mcp", [("agent_run", {"query": "q"}, reply(DONE))])

    assert record.price_usd == pytest.approx(0.08)


async def test_a_metered_agent_run_counts_at_its_cap_flagged_until_it_states_its_cost() -> None:
    started, ended = await logged(
        "exa-mcp",
        [
            ("agent_run", {"query": "q", "effort": "auto"}, reply(RUN)),
            ("agent_run_status", {"runId": "agent_run_1"}, reply(DONE)),
        ],
    )

    assert (started.price_usd, started.flagged) == (5.0, True)
    assert ended.price_usd == pytest.approx(-4.92)
    assert ended.flagged is False


async def test_a_call_over_the_budget_is_refused_before_it_is_sent() -> None:
    search = ("web_search_exa", {"query": "q"}, reply({}))

    first, second = await logged("exa-mcp", [search, search], budget_usd=0.01)

    assert (first.refused, second.refused) == (False, True)
    assert second.would_cost_usd == pytest.approx(0.007)
    assert second.price_usd == 0.0


@pytest.mark.parametrize("server", ["exa-mcp", "parallel-mcp"])
def test_the_proxy_of_a_hosted_server_gets_its_address_key_name_prices_and_hidden_tools(server: Server) -> None:
    provider, hosted = HOSTED[server]
    arm = HarnessArm(harness="claude-code", server=server, cost_budget="enforced")

    launch = server_launch(arm, QuestionBudget(cost_usd=0.5), SETTINGS, PROGRAMS, Path("/l"), [hosted.key_env])
    flags = dict(zip(launch.command, launch.command[1:], strict=False))

    assert launch.name == provider
    assert launch.env == {}
    assert flags["--upstream-url"] == hosted.url
    assert flags["--price"] == "hosted"
    assert HostedPrices.model_validate_json(flags["--hosted-prices"]) == HostedPrices(
        provider=provider, tools=hosted.prices
    )
    assert flags["--hide-tools"] == ",".join(hosted.blocked_tools)
    assert flags["--budget"] == "0.500000"


def test_each_key_goes_where_its_server_reads_it() -> None:
    env = {"EXA_API_KEY": "exa-1", "PARALLEL_API_KEY": "par-1"}

    assert upstream_headers(SETTINGS.exa.key_env, SETTINGS.exa.key_header, env) == {"x-api-key": "exa-1"}
    assert upstream_headers(SETTINGS.parallel.key_env, SETTINGS.parallel.key_header, env) == {
        "Authorization": "Bearer par-1"
    }
    assert upstream_headers(None, None, env) is None


@pytest.mark.parametrize("server", ["exa-mcp", "parallel-mcp"])
def test_no_launch_of_a_hosted_server_holds_the_key(
    server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_env, secret = HOSTED[server][1].key_env, "hosted-secret-value-123"
    monkeypatch.setenv(key_env, secret)
    given = server_launch(
        HarnessArm(harness="codex", server=server), QuestionBudget(), SETTINGS, PROGRAMS, Path("/l"), [key_env]
    )

    for launch in (
        claude_code_launch("claude-opus-5-5", "Who won?", given, tmp_path, SETTINGS),
        codex_launch("gpt-6.2-sol", "Who won?", given, tmp_path, SETTINGS),
    ):
        assert secret not in json.dumps([launch.argv, launch.env, launch.files, launch.stdin])


def test_a_hosted_server_needs_its_own_key_and_no_parity_check(tmp_path: Path) -> None:
    environment = FakeEnvironment()
    for server, (_, hosted) in HOSTED.items():
        arm = HarnessArm(harness="claude-code", server=server)
        build = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")
        config = harness_config(SETTINGS, "claude-sonnet-5-5", arm, build, "2.1.341 (Claude Code)")

        assert server_keys(arm, SETTINGS, ("TAVILY_API_KEY",)) == (hosted.key_env,)
        report = check_harness_parity(
            V2_ROOT, config, arm, SETTINGS, "default", environment=environment, installed=tmp_path, key_names=[]
        )
        assert report.judged == type(report)().judged
    assert environment.probed == []


def test_a_price_change_of_one_server_changes_only_its_own_answers_hash() -> None:
    dearer = SETTINGS.model_copy(update={"exa": SETTINGS.exa.model_copy(update={"blocked_tools": ["agent_run"]})})

    changed = {
        server
        for server in ("exa-mcp", "parallel-mcp", "nimble-mcp", "webrouter-mcp")
        for arm in [HarnessArm(harness="claude-code", server=server)]
        if answer_settings_sha256(SETTINGS, arm, "claude-sonnet-5-5")
        != answer_settings_sha256(dearer, arm, "claude-sonnet-5-5")
    }

    assert changed == {"exa-mcp"}


@pytest.mark.parametrize("server", ["exa-mcp", "parallel-mcp"])
def test_the_dry_run_names_the_key_a_hosted_server_misses(server: Server, capsys: pytest.CaptureFixture[str]) -> None:
    key_env = HOSTED[server][1].key_env
    commands = Commands(HarnessApi(FakeAgent(["never asked"])), V2_ROOT, {"ANTHROPIC_API_KEY": "sk-ant-123456789"})

    commands.agent(harness_command("--arm", server, "--dry-run"))

    printed = capsys.readouterr().out
    assert f"server key: NO set {key_env}" in printed
    assert f"provider check: not needed ({server})" in printed


THROTTLED = "web_search_exa error (429): Too Many Requests"


async def test_the_log_keeps_what_an_error_result_said_and_the_agent_gets_it_unchanged() -> None:
    key, tail = "sk-secret", "x" * 5000
    refused = text_result(f"{THROTTLED} for {key} {tail}", is_error=True)
    replies: dict[str, list[Reply]] = {"web_search_exa": [refused, text_result("a page about rate limits")]}
    upstream = FakeUpstream([Tool(name="web_search_exa", input_schema={"type": "object"})], replies)
    rules = ProxyRules(price="hosted", hosted_prices=HostedPrices(provider="exa", tools=SETTINGS.exa.prices))
    log = CallLog()
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="exa", redact=lambda s: re.sub(key, "[key]", s)
    )
    async with Client(proxy) as client:
        got = await client.call_tool("web_search_exa", {"query": "one"})
        await client.call_tool("web_search_exa", {"query": "two"})
    assert got.content == refused.content
    failed, worked = log.results
    assert failed.said is not None
    assert failed.said.startswith(f"{THROTTLED} for [key] x")
    assert len(failed.said) == SAID_MAX_CHARS
    assert (failed.error, worked.said) == (None, None)


@pytest.mark.parametrize(("said", "error"), [(THROTTLED, f"tool error: {THROTTLED}"), (None, "tool error")])
def test_a_stored_answer_names_what_the_error_result_said(said: str | None, error: str) -> None:
    record = CallRecord(tool="web_search_exa", args={}, is_error=True, said=said)
    line = answer_line("p-1", "claude-code", "exa", process_result(claude_stream("exa", "Paris.")), [record], None)
    assert [call.error for call in line.calls] == [error]
