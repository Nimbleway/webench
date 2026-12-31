"""The proxy MCP server between a coding agent and one upstream MCP server: what it lists, what it sends, what it
refuses, how it prices and logs each call, and the ``python -m webench.harness.proxy`` command over stdio."""

import json
import socket
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anyio
import pytest
import uvicorn
from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, Tool

from tests.harness_fakes import (
    NIMBLE_PRICES,
    CallLog,
    FakeUpstream,
    Hang,
    Reply,
    StepClock,
    estimate_from,
    process_result,
    text_result,
    unredacted,
)
from webench.harness.answer import answer_line
from webench.harness.calls import CallRecord
from webench.harness.proxy.server import BUDGET_MESSAGE, ERROR_MAX_CHARS, ProxyRules, proxy_server
from webench.secrets import MASK, redactor

ROOT = Path(__file__).resolve().parents[1]
FAKE_UPSTREAM = Path(__file__).resolve().parent / "harness_fake_upstream.py"


def tool(name: str, properties: Mapping[str, Any] | None = None, required: list[str] | None = None) -> Tool:
    schema: dict[str, Any] = {"type": "object", "properties": dict(properties or {"query": {"type": "string"}})}
    if required is not None:
        schema["required"] = required
    return Tool(name=name, description=f"The {name} tool.", input_schema=schema)


def text_of(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


NIMBLE_SEARCH = tool("nimble_search", {"query": {"type": "string"}, "search_depth": {"type": "string"}})


async def test_lists_upstream_tools_less_hidden_ones_with_stripped_args_out_of_schemas() -> None:
    search = Tool(
        name="nimble_search",
        title="Search",
        description="Searches the web.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for"},
                "zone": {"type": "string"},
                "search_depth": {"type": "string", "enum": ["lite", "standard", "deep"]},
                "country": {"type": "string"},
            },
            "required": ["zone", "query", "country"],
            "additionalProperties": False,
        },
    )
    extract = Tool(
        name="nimble_extract",
        description="Fetches one page.",
        input_schema={
            "type": "object",
            "properties": {"url": {"type": "string"}, "country": {"type": "string"}},
            "required": ["url", "country"],
        },
    )
    delete = tool("nimble_agents_delete", {"name": {"type": "string"}}, ["name"])
    upstream = FakeUpstream([search, delete, extract])
    rules = ProxyRules(
        hide=frozenset({"nimble_agents_delete"}),
        strip={"nimble_search": frozenset({"zone", "country"})},
        price="nimble",
        budget_usd=1.0,
        nimble_prices=NIMBLE_PRICES,
    )

    proxy = await proxy_server(
        upstream, rules, estimate_from({}), CallLog(), StepClock(1.0), name="nimble", redact=unredacted
    )
    assert upstream.list_calls == 1
    async with Client(proxy) as client:
        listed = {served.name: served for served in (await client.list_tools()).tools}
        listed_again = (await client.list_tools(cache_mode="refresh")).tools

    assert set(listed) == {"nimble_search", "nimble_extract"}
    assert {served.name for served in listed_again} == {"nimble_search", "nimble_extract"}
    assert upstream.list_calls == 1
    assert listed["nimble_search"].description == "Searches the web."
    assert listed["nimble_search"].input_schema == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "search_depth": {"type": "string", "enum": ["lite", "standard", "deep"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    assert listed["nimble_extract"].description == "Fetches one page."
    assert listed["nimble_extract"].input_schema == {
        "type": "object",
        "properties": {"url": {"type": "string"}, "country": {"type": "string"}},
        "required": ["url", "country"],
    }


async def test_passes_on_the_upstream_name_version_and_instructions() -> None:
    upstream = FakeUpstream([NIMBLE_SEARCH])
    rules = ProxyRules(price="webrouter")

    proxy = await proxy_server(
        upstream,
        rules,
        estimate_from({}),
        CallLog(),
        StepClock(1.0),
        name="nimble-mcp-server",
        version="3.7.1",
        instructions="Prefer nimble_search for quick lookups.",
        redact=unredacted,
    )
    async with Client(proxy) as client:
        info = client.server_info
        instructions = client.instructions

    assert info is not None
    assert info.name == "nimble-mcp-server"
    assert info.version == "3.7.1"
    assert instructions == "Prefer nimble_search for quick lookups."


async def test_refuses_a_tool_it_does_not_list_without_sending_it() -> None:
    upstream = FakeUpstream([NIMBLE_SEARCH, tool("nimble_agents_delete", {"name": {"type": "string"}})])
    rules = ProxyRules(
        hide=frozenset({"nimble_agents_delete"}), price="nimble", budget_usd=1.0, nimble_prices=NIMBLE_PRICES
    )
    log = CallLog()
    records = log.results

    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(2.0), name="nimble", redact=unredacted
    )
    async with Client(proxy) as client:
        hidden = await client.call_tool("nimble_agents_delete", {"name": "a1"})
        unknown = await client.call_tool("nimble_teleport", {"to": "mars"})

    assert upstream.calls == []
    assert hidden.is_error is True
    assert "Unknown tool: nimble_agents_delete" in text_of(hidden)
    assert unknown.is_error is True
    assert "Unknown tool: nimble_teleport" in text_of(unknown)
    assert [record.tool for record in records] == ["nimble_agents_delete", "nimble_teleport"]
    for record in records:
        assert record.error == "not offered"
        assert record.price_usd == 0.0
        assert record.seconds == 0.0
        assert record.spent_usd == 0.0


async def test_strips_arguments_from_each_call_and_records_them() -> None:
    search = tool("nimble_search", {"query": {}, "zone": {}, "country": {}, "search_depth": {}})
    extract = tool("nimble_extract", {"url": {}, "zone": {}})
    upstream = FakeUpstream([search, extract])
    rules = ProxyRules(strip={"nimble_search": frozenset({"zone", "country"})}, price="webrouter")
    log = CallLog()
    records = log.results

    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="nimble", redact=unredacted
    )
    async with Client(proxy) as client:
        await client.call_tool(
            "nimble_search", {"zone": "us-east", "query": "rust 2.0", "country": "IL", "search_depth": "lite"}
        )
        await client.call_tool("nimble_search", {"query": "zig", "search_depth": "deep"})
        await client.call_tool("nimble_extract", {"url": "https://example.org/a", "zone": "eu"})

    assert upstream.calls == [
        ("nimble_search", {"query": "rust 2.0", "search_depth": "lite"}),
        ("nimble_search", {"query": "zig", "search_depth": "deep"}),
        ("nimble_extract", {"url": "https://example.org/a", "zone": "eu"}),
    ]
    assert [record.dropped_args for record in records] == [["country", "zone"], [], []]


async def test_refuses_a_nimble_call_over_budget_before_sending_it() -> None:
    upstream = FakeUpstream([NIMBLE_SEARCH])
    rules = ProxyRules(price="nimble", budget_usd=0.01, nimble_prices=NIMBLE_PRICES)
    estimate = estimate_from({("nimble", "search", "fast"): 0.0035, ("nimble", "search", "lite"): 0.003})
    log = CallLog()
    records = log.results

    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(0.5), name="nimble", redact=unredacted)
    async with Client(proxy) as client:
        first = await client.call_tool("nimble_search", {"query": "one"})
        second = await client.call_tool("nimble_search", {"query": "two"})
        refused = await client.call_tool("nimble_search", {"query": "three"})
        exact_fit = await client.call_tool("nimble_search", {"query": "four", "search_depth": "lite"})

    assert first.is_error is not True
    assert second.is_error is not True
    assert refused.is_error is True
    assert text_of(refused) == BUDGET_MESSAGE.format(budget=0.01, spent=0.007, price=0.0035)
    assert "$0.0100" in text_of(refused)
    assert exact_fit.is_error is not True
    assert upstream.calls == [
        ("nimble_search", {"query": "one"}),
        ("nimble_search", {"query": "two"}),
        ("nimble_search", {"query": "four", "search_depth": "lite"}),
    ]
    assert len(records) == 4
    assert [record.price_usd for record in records] == pytest.approx([0.0035, 0.0035, 0.0, 0.003])
    assert [record.spent_usd for record in records] == pytest.approx([0.0035, 0.007, 0.007, 0.01])
    assert [record.refused for record in records] == [False, False, True, False]
    assert records[2].would_cost_usd == pytest.approx(0.0035)
    assert records[2].seconds == 0.0
    assert records[0].would_cost_usd is None


async def test_refunds_a_nimble_call_that_errors_or_never_reached_it() -> None:
    upstream = FakeUpstream(
        [NIMBLE_SEARCH],
        replies={
            "nimble_search": [
                text_result("rate limited", is_error=True),
                text_result("results"),
                ConnectionRefusedError("connection refused"),
                text_result("more results"),
            ]
        },
    )
    rules = ProxyRules(price="nimble", budget_usd=0.01, nimble_prices=NIMBLE_PRICES)
    estimate = estimate_from({("nimble", "search", "fast"): 0.006, ("nimble", "search", "lite"): 0.004})
    log = CallLog()
    records = log.results

    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(0.5), name="nimble", redact=unredacted)
    async with Client(proxy) as client:
        upstream_error = await client.call_tool("nimble_search", {"query": "one"})
        refilled = await client.call_tool("nimble_search", {"query": "two"})
        unreached = await client.call_tool("nimble_search", {"query": "three", "search_depth": "lite"})
        freed = await client.call_tool("nimble_search", {"query": "four", "search_depth": "lite"})

    assert len(upstream.calls) == 4
    assert upstream_error.is_error is True
    assert text_of(upstream_error) == "rate limited"
    assert refilled.is_error is not True
    assert unreached.is_error is True
    assert freed.is_error is not True
    assert len(records) == 4
    assert [record.is_error for record in records] == [True, False, False, False]
    assert [record.price_usd for record in records] == pytest.approx([0.0, 0.006, 0.0, 0.004])
    assert [record.spent_usd for record in records] == pytest.approx([0.0, 0.006, 0.006, 0.01])
    assert [record.refused for record in records] == [False, False, False, False]
    assert records[0].error is None
    assert records[2].error
    assert "ConnectionRefusedError" in records[2].error


async def test_keeps_the_price_of_a_nimble_call_that_raised_after_it_was_sent() -> None:
    upstream = FakeUpstream([NIMBLE_SEARCH], replies={"nimble_search": [RuntimeError("connection reset")]})
    rules = ProxyRules(price="nimble", budget_usd=0.01, nimble_prices=NIMBLE_PRICES)
    estimate = estimate_from({("nimble", "search", "fast"): 0.006, ("nimble", "search", "lite"): 0.004})
    log = CallLog()
    records = log.results

    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(0.5), name="nimble", redact=unredacted)
    async with Client(proxy) as client:
        raised = await client.call_tool("nimble_search", {"query": "one"})
        refused = await client.call_tool("nimble_search", {"query": "two"})

    assert raised.is_error is True
    assert refused.is_error is True  # the first call's price still counts against the budget
    assert len(upstream.calls) == 1
    assert [record.price_usd for record in records] == pytest.approx([0.006, 0.0])
    assert [record.spent_usd for record in records] == pytest.approx([0.006, 0.006])
    assert records[0].error and "RuntimeError" in records[0].error
    assert records[0].how == "search fast; upstream raised, may be billed"
    assert records[0].flagged is True
    assert records[1].refused is True


@pytest.mark.parametrize(
    ("raised", "how", "flagged", "price_usd"),
    [
        (RuntimeError("connection reset"), "upstream raised, may be billed", True, None),
        (ConnectionRefusedError("connection refused"), "upstream raised", False, 0.0),
    ],
)
async def test_a_webrouter_call_that_raised_after_it_was_sent_is_flagged_as_may_be_billed(
    raised: Exception, how: str, flagged: bool, price_usd: float | None
) -> None:
    upstream = FakeUpstream([tool("web_run", {"prompt": {}})], replies={"web_run": [raised]})
    log = CallLog()
    records = log.results
    rules = ProxyRules(price="webrouter")
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="webrouter", redact=unredacted
    )

    async with Client(proxy) as client:
        result = await client.call_tool("web_run", {"prompt": "q"})

    assert result.is_error is True
    assert records[0].price_usd == price_usd
    assert records[0].how == how
    assert records[0].flagged is flagged


async def test_prices_webrouter_calls_from_their_result() -> None:
    web_run = tool("web_run", {"prompt": {"type": "string"}})
    replies: list[Reply] = [
        text_result('{"cost_usd": 9.9}', structured={"cost_usd": 0.012, "provider": "exa", "tool": "search"}),
        text_result("not json", '["a list"]', '{"cost_usd": 0.5, "provider": "parallel", "tool": "research"}'),
        text_result(
            "started",
            structured={
                "job_id": "parallel:abc",
                "state": "running",
                "tool": "research",
                "decision": {"params": {"effort": "pro"}},
            },
        ),
        text_result(structured={"job_id": "browserbase:j1", "state": "queued", "tool": "browse"}),
        text_result("no body here"),
    ]
    upstream = FakeUpstream([web_run], replies={"web_run": replies})
    rules = ProxyRules(price="webrouter", budget_usd=0.1)
    estimate = estimate_from({("parallel", "research", "pro"): 0.3})
    log = CallLog()
    records = log.results

    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(1.0), name="webrouter", redact=unredacted)
    async with Client(proxy) as client:
        results = [await client.call_tool("web_run", {"prompt": f"q{n}"}) for n in range(5)]

    assert len(upstream.calls) == 5
    assert [result.is_error for result in results] == [False, False, False, False, False]
    assert len(records) == 5
    assert [record.price_usd for record in records] == pytest.approx([0.012, 0.5, 0.3, None, 0.0])
    assert [record.spent_usd for record in records] == pytest.approx([0.012, 0.512, 0.812, 0.812, 0.812])
    assert [record.refused for record in records] == [False] * 5
    assert [record.provider for record in records] == ["exa", "parallel", "parallel", "browserbase", None]
    assert [record.method for record in records] == ["search", "research", "research", "browse", None]
    assert [record.how for record in records] == [
        "cost_usd",
        "cost_usd",
        "job research pro list price",
        "job browse unpriced",
        "no cost stated",
    ]
    assert [record.mode for record in records] == [None, None, "pro", None, None]
    assert [record.job_id for record in records] == [None, None, "parallel:abc", "browserbase:j1", None]
    assert [record.flagged for record in records] == [False, False, False, True, False]


async def test_logs_each_call_before_sending_it_and_again_with_its_result_unchanged() -> None:
    answer = CallToolResult(
        content=[TextContent(type="text", text="first block"), TextContent(type="text", text='{"cost_usd": 0.02}')],
        structured_content={"cost_usd": 0.02, "provider": "tavily", "rows": [1, 2, 3]},
    )
    failure = text_result("upstream says no", is_error=True)
    upstream = FakeUpstream([tool("web_run", {"prompt": {}})], replies={"web_run": [answer, failure]})
    rules = ProxyRules(price="webrouter")
    seen_at_log: list[int] = []
    log = CallLog()

    async def counting_log(record: CallRecord) -> None:
        seen_at_log.append(len(upstream.calls))
        await log(record)

    proxy = await proxy_server(
        upstream, rules, estimate_from({}), counting_log, StepClock(2.75), name="webrouter", redact=unredacted
    )
    async with Client(proxy) as client:
        assert log.logged == []
        got = await client.call_tool("web_run", {"prompt": "a"})
        assert len(log.results) == 1
        failed = await client.call_tool("web_run", {"prompt": "b"})
        assert len(log.results) == 2
        await client.call_tool("web_crawl", {"url": "x"})

    assert got.content == answer.content
    assert got.structured_content == {"cost_usd": 0.02, "provider": "tavily", "rows": [1, 2, 3]}
    assert got.is_error is not True
    assert failed.content == failure.content
    assert failed.is_error is True
    assert seen_at_log == [0, 1, 1, 2, 2]
    assert [record.in_flight for record in log.logged] == [True, False, True, False, False]
    ids = [record.call_id for record in log.logged]
    assert ids[0] == ids[1] != ids[2] == ids[3]
    assert ids[0] is not None and ids[2] is not None
    assert ids[4] is None
    records = log.results
    assert [record.tool for record in records] == ["web_run", "web_run", "web_crawl"]
    assert [record.seconds for record in records] == pytest.approx([2.75, 2.75, 0.0])
    assert [record.is_error for record in records] == [False, True, False]


async def test_counts_the_text_each_call_gave_the_agent_and_its_images_and_link_addresses() -> None:
    page = "See ![logo](https://a.example/l.png) and [the report](https://a.example/r)."
    upstream = FakeUpstream([NIMBLE_SEARCH], replies={"nimble_search": [text_result(page), text_result("no")]})
    rules = ProxyRules(price="nimble", budget_usd=0.007, nimble_prices=NIMBLE_PRICES)
    estimate = estimate_from({("nimble", "search", "fast"): 0.0035})
    log = CallLog()
    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(1.0), name="nimble", redact=unredacted)
    async with Client(proxy) as client:
        given = [text_of(await client.call_tool("nimble_search", {"query": q})) for q in ("one", "two", "three")]
        given.append(text_of(await client.call_tool("nimble_teleport", {})))

    assert [record.result_chars for record in log.results] == [len(text) for text in given]
    assert [record.started for record in log.results] == [1001.0, 1003.0, None, 1005.0]
    markup = len("![logo](https://a.example/l.png)") + len("](https://a.example/r)")
    assert [record.markup_chars for record in log.results] == [markup, 0, 0, 0]


@pytest.mark.parametrize(
    ("rules", "tool_name", "fee_usd"),
    [
        (ProxyRules(price="nimble", budget_usd=1.0, nimble_prices=NIMBLE_PRICES), "nimble_search", 0.006),
        (ProxyRules(price="webrouter"), "web_run", None),
    ],
)
async def test_a_call_in_flight_when_the_proxy_stops_counts_once_as_flagged_may_be_billed(
    rules: ProxyRules, tool_name: str, fee_usd: float | None
) -> None:
    done = text_result("results", structured={"cost_usd": 0.004, "provider": "exa", "tool": "search"})
    upstream = FakeUpstream([tool(tool_name)], replies={tool_name: [done, Hang()]})
    estimate = estimate_from({("nimble", "search", "fast"): 0.006})
    log = CallLog()
    proxy = await proxy_server(upstream, rules, estimate, log, StepClock(1.0), name="proxy", redact=unredacted)

    async with Client(proxy) as client:
        await client.call_tool(tool_name, {"query": "one"})
        async with anyio.create_task_group() as group:
            group.start_soon(client.call_tool, tool_name, {"query": "two"})
            await upstream.hanging.wait()
            group.cancel_scope.cancel()

    assert [record.in_flight for record in log.logged] == [True, False, True]
    assert log.logged[2].spent_usd == pytest.approx(0.012 if fee_usd else 0.004)  # reserved before it was sent
    line = answer_line("q1", "claude-code", "proxy", process_result(()), log.logged, None)
    assert len(line.calls) == 2
    first, cut = line.calls
    assert first.flagged is False
    assert first.fee_usd == pytest.approx(0.006 if fee_usd else 0.004)
    assert '"two"' in cut.request
    assert cut.flagged is True
    assert cut.fee_usd == fee_usd
    assert cut.error is not None
    assert "in flight" in cut.error


@pytest.mark.parametrize(
    "rules", [ProxyRules(price="webrouter"), ProxyRules(price="nimble", nimble_prices=NIMBLE_PRICES)]
)
async def test_an_upstream_error_reaches_the_agent_and_the_log_with_keys_redacted_before_it_is_cut(
    rules: ProxyRules,
) -> None:
    key = "-".join(("exa", "secret", "9c41d7e2b5"))
    body = "x" * (ERROR_MAX_CHARS - len("RuntimeError: ") - 6)
    upstream = FakeUpstream([tool("nimble_search")], replies={"nimble_search": [RuntimeError(f"{body}{key}")]})
    log = CallLog()
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="proxy", redact=redactor([key])
    )

    async with Client(proxy) as client:
        result = await client.call_tool("nimble_search", {"query": "q"})

    error = log.results[0].error
    assert error is not None
    assert len(error) <= ERROR_MAX_CHARS
    assert error.endswith(MASK)
    assert key[:6] not in error
    assert text_of(result) == error


async def test_serves_over_stdio_and_logs_json_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "calls.jsonl"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "webench.harness.proxy",
            "--upstream-cmd",
            json.dumps([sys.executable, str(FAKE_UPSTREAM)]),
            "--price",
            "webrouter",
            "--hide-tools",
            "search,env_names",
            "--strip-args",
            "web_run:max_cost_usd",
            "--log",
            str(log_path),
        ],
        cwd=str(ROOT),
    )

    with anyio.fail_after(60):
        async with Client(params) as client:
            tools = {served.name: served for served in (await client.list_tools()).tools}
            result = await client.call_tool("web_run", {"prompt": "who won", "max_cost_usd": 0.05})

    assert set(tools) == {"web_run"}
    assert set(tools["web_run"].input_schema["properties"]) == {"prompt"}
    assert result.is_error is not True
    body = result.structured_content
    if not isinstance(body, dict):
        body = json.loads(text_of(result))
    assert body["seen"] == {"prompt": "who won"}
    sent, record = (json.loads(line) for line in log_path.read_text().splitlines())
    assert sent["in_flight"] is True
    assert record["in_flight"] is False
    assert sent["call_id"] == record["call_id"]
    assert record["tool"] == "web_run"
    assert record["price_usd"] == pytest.approx(0.004)
    assert record["provider"] == "exa"
    assert record["dropped_args"] == ["max_cost_usd"]


async def test_the_proxy_prices_a_nimble_call_at_the_prices_its_rules_carry() -> None:
    prices = NIMBLE_PRICES.model_copy(update={"search_fast_usd": 0.02})
    upstream = FakeUpstream([NIMBLE_SEARCH])
    log = CallLog()
    records = log.results
    rules = ProxyRules(price="nimble", nimble_prices=prices)
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="nimble", redact=unredacted
    )

    async with Client(proxy) as client:
        await client.call_tool("nimble_search", {"query": "q"})

    assert records[0].price_usd == pytest.approx(0.02)


async def test_webrouter_pricing_prices_from_the_result_even_when_nimble_prices_are_passed() -> None:
    web_run = tool("web_run", {"prompt": {"type": "string"}})
    reply = text_result(structured={"cost_usd": 0.012, "provider": "exa", "tool": "search"})
    upstream = FakeUpstream([web_run], replies={"web_run": [reply]})
    log = CallLog()
    records = log.results
    rules = ProxyRules(price="webrouter", nimble_prices=NIMBLE_PRICES)
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="webrouter", redact=unredacted
    )

    async with Client(proxy) as client:
        await client.call_tool("web_run", {"prompt": "q"})

    assert records[0].price_usd == pytest.approx(0.012)
    assert records[0].how == "cost_usd"


async def test_proxy_creates_its_empty_log_once_connected_before_any_call(tmp_path: Path) -> None:
    log_path = tmp_path / "calls.jsonl"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "webench.harness.proxy",
            "--upstream-cmd",
            json.dumps([sys.executable, str(FAKE_UPSTREAM)]),
            "--price",
            "webrouter",
            "--log",
            str(log_path),
        ],
        cwd=str(ROOT),
    )

    with anyio.fail_after(60):
        async with Client(params):
            exists = log_path.exists()
            content = log_path.read_text() if exists else None

    assert exists is True
    assert content == ""


async def test_the_stdio_upstream_gets_only_the_variables_passed_to_it(tmp_path: Path) -> None:
    keys = {"ANTHROPIC_API_KEY": "sk-ant-aaa111", "OPENAI_API_KEY": "sk-openai-ccc333", "EXA_API_KEY": "exa-ddd444"}
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "webench.harness.proxy",
            "--upstream-cmd",
            json.dumps([sys.executable, str(FAKE_UPSTREAM)]),
            "--price",
            "webrouter",
            "--pass-env",
            "EXA_API_KEY,WEB_ROUTER_MCP_ROUTER",
            "--log",
            str(tmp_path / "calls.jsonl"),
        ],
        env={**keys, "WEB_ROUTER_MCP_ROUTER": "data-driven", "WEBENCH_UNRELATED": "not for it"},
        cwd=str(ROOT),
    )

    with anyio.fail_after(60):
        async with Client(params) as client:
            result = await client.call_tool("env_names", {})

    body = result.structured_content
    names = set(body["result"] if isinstance(body, dict) else json.loads(text_of(result)))
    assert {"EXA_API_KEY", "WEB_ROUTER_MCP_ROUTER", "PATH"} <= names
    assert not {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "WEBENCH_UNRELATED"} & names


async def test_passes_on_a_reply_over_the_librarys_1_mb_limit_from_a_url_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mcp.server._streamable_http_modern._SSE_PING_INTERVAL", 0.01)
    upstream = MCPServer("pages")
    page = "x" * 3_000_000

    @upstream.tool()
    async def read_page() -> str:
        await anyio.sleep(0.2)  # longer than the ping interval, so the reply comes as an event stream
        return page

    listening = socket.create_server(("127.0.0.1", 0))
    web = uvicorn.Server(uvicorn.Config(upstream.streamable_http_app(), log_level="error"))
    log_path = tmp_path / "calls.jsonl"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "webench.harness.proxy",
            "--upstream-url",
            f"http://127.0.0.1:{listening.getsockname()[1]}/mcp",
            "--max-reply-bytes",
            "8000000",
            "--price",
            "webrouter",
            "--log",
            str(log_path),
        ],
        cwd=str(ROOT),
    )

    with anyio.fail_after(60):
        async with anyio.create_task_group() as group:
            group.start_soon(web.serve, [listening])
            async with Client(params) as client:
                result = await client.call_tool("read_page", {})
            web.should_exit = True

    assert result.is_error is not True
    assert text_of(result) == page
    assert json.loads(log_path.read_text().splitlines()[-1])["error"] is None
