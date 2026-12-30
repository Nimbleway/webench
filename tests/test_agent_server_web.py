"""The webrouter arm on the build's own MCP server: what the model is given, and what each call records."""

import asyncio
import json
from typing import Any

import pytest
from mcp.types import CallToolResult, Tool, ToolAnnotations

from tests.agent_fakes import LIMITS, FakeSession, says
from tests.harness_fakes import FakeUpstream, Hang, Reply, StepClock, text_result
from webench.agent.loop import Call, ModelReply, ToolRequest, answer
from webench.agent.server_web import NOT_JSON, ServerWeb, server_env
from webench.agent.web import BUDGET_USED, CALL_LIMIT

SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
REASON = "data-driven 0.2.0: search for verb=other"


def listed(name: str, *, read_only: bool = True) -> Tool:
    return Tool(
        name=name,
        description=f"What {name} does.",
        input_schema=SCHEMA,
        annotations=ToolAnnotations(read_only_hint=read_only),
    )


TOOLS = [listed("research_status"), listed("fetch_raw"), listed("web_run")]


def served(replies: dict[str, list[Reply]] | None = None, *, tools: list[Tool] = TOOLS, max_calls: int = 10) -> Any:
    upstream = FakeUpstream(tools, replies)
    return upstream, ServerWeb(upstream, tools, instructions="Use web_run.", max_calls=max_calls, clock=StepClock(0.5))


def body(**fields: Any) -> CallToolResult:
    return text_result(json.dumps(fields))


def run(prompt: str) -> ToolRequest:
    return ToolRequest("call-0", "", "web_run", {"prompt": prompt})


def test_the_model_is_given_the_servers_own_tools_and_instructions() -> None:
    _, web = served()
    assert [(tool.name, tool.description) for tool in web.served.tools] == [
        ("research_status", "What research_status does."),
        ("fetch_raw", "What fetch_raw does."),
        ("web_run", "What web_run does."),
    ]
    assert web.served.tools[2].schema == SCHEMA and web.served.instructions == "Use web_run."


async def test_a_reply_reaches_the_model_unchanged_and_says_what_the_server_did() -> None:
    reply = body(
        tool="search",
        provider="exa",
        cost_usd=0.007,
        decision={"router": "data-driven", "reason": REASON},
        x="é" * 9000,
    )
    upstream, web = served({"web_run": [reply]})
    calls: list[Call] = []
    arguments = {"prompt": "who won?", "max_cost_usd": 0.5}
    text = await web.call(ToolRequest("call-0", "", "web_run", arguments), 0.2, calls)
    assert text == reply.content[0].text  # type: ignore[union-attr]
    assert upstream.calls == [("web_run", arguments)]
    (made,) = calls
    assert (made.request, made.method, made.served_by, made.router) == (
        "who won?",
        "search",
        "exa",
        "data-driven 0.2.0",
    )
    assert (made.fee_usd, made.fee_source, made.error, made.latency_s) == (0.007, "reported", None, 0.5)


async def test_reading_on_is_under_neither_the_call_limit_nor_the_budget() -> None:
    upstream, web = served(max_calls=1)
    calls: list[Call] = []
    more = ToolRequest("call-1", "", "fetch_raw", {"handle": "h1"})
    assert await web.call(run("a"), 0.2, calls) == "ok"
    assert await web.call(more, 0.0, calls) == "ok"
    assert await web.call(run("b"), 0.2, calls) == CALL_LIMIT
    assert [name for name, _ in upstream.calls] == ["web_run", "fetch_raw"]
    assert [call.method for call in calls] == ["web_run", "fetch_raw"]


async def test_with_no_budget_left_nothing_more_is_bought() -> None:
    upstream, web = served()
    assert await web.call(run("a"), 0.0, []) == BUDGET_USED and upstream.calls == []


@pytest.mark.parametrize(("stated", "fees"), [(0.3, [0.1, 0.2]), (0.04, [0.04, 0.0])])
async def test_a_jobs_calls_add_up_to_what_it_cost(stated: float, fees: list[float]) -> None:
    started = body(
        tool="research",
        job_id="j1",
        handle="h1",
        state="running",
        provider="nobody",
        decision={"estimated_cost_usd": 0.1},
    )
    finished = body(handle="h1", state="done", provider="nobody", cost_usd=stated)
    _, web = served({"web_run": [started], "research_status": [finished]})
    calls: list[Call] = []
    await web.call(run("a report"), 0.5, calls)
    await web.call(ToolRequest("call-1", "", "research_status", {"handle": "h1"}), 0.4, calls)
    assert [call.fee_usd for call in calls] == pytest.approx(fees)
    assert [call.method for call in calls] == ["research", "research_status"]


async def test_a_failed_call_is_recorded_with_what_the_model_was_told() -> None:
    _, web = served({"web_run": [text_result("no provider left", is_error=True), RuntimeError("pipe closed")]})
    calls: list[Call] = []
    assert await web.call(run("a"), 0.2, calls) == "no provider left"
    assert "pipe closed" in await web.call(run("a"), 0.2, calls)
    assert [call.error for call in calls] == ["no provider left", "RuntimeError: pipe closed"]


async def test_arguments_that_arent_json_are_sent_back_without_a_call() -> None:
    upstream, web = served()
    calls: list[Call] = []
    assert await web.call(ToolRequest("call-0", "{oops", "web_run"), 0.2, calls) == NOT_JSON
    assert calls == [] and upstream.calls == []


def two_calls() -> ModelReply:
    return ModelReply("", [run("a"), ToolRequest("call-1", "", "web_run", {"prompt": "b"})], 1000, 100)


async def test_calls_of_one_turn_run_at_once_when_the_tools_only_read() -> None:
    upstream, web = served({"web_run": [Hang(), body(cost_usd=0.01)]})
    assert web.side_by_side
    answering = asyncio.create_task(answer(lambda: FakeSession(two_calls(), says("x")), web, LIMITS))
    await asyncio.wait_for(upstream.hanging.wait(), 1)
    await asyncio.sleep(0)
    assert [arguments["prompt"] for _, arguments in upstream.calls] == ["a", "b"]
    answering.cancel()


async def test_calls_side_by_side_each_keep_their_own_price_and_the_limit_holds() -> None:
    _, web = served({"web_run": [body(cost_usd=0.01), body(cost_usd=0.02)]}, max_calls=2)
    third = ToolRequest("call-2", "", "web_run", {"prompt": "c"})
    turn = ModelReply("", [*two_calls().requests, third], 1000, 100)
    session = FakeSession(turn, says("x"))
    made = await answer(lambda: session, web, LIMITS)
    assert [(call.request, call.fee_usd) for call in made.calls] == [("a", 0.01), ("b", 0.02)]
    assert session.given[1] is not None and session.given[1][2].text == CALL_LIMIT


def test_one_tool_that_may_change_something_keeps_the_calls_one_after_another() -> None:
    assert not served(tools=[listed("web_run"), listed("browse", read_only=False)])[1].side_by_side


def test_the_server_gets_its_keys_its_settings_and_a_home_of_its_own(tmp_path: Any) -> None:
    env = {"EXA_API_KEY": "exa-test", "ANTHROPIC_API_KEY": "model", "WEB_ROUTER_MCP_PROFILE": "full", "HOME": "/me"}
    assert server_env(env, {"WEB_ROUTER_MCP_MAX_CHARS": "4000"}, tmp_path) == {
        "EXA_API_KEY": "exa-test",
        "WEB_ROUTER_MCP_MAX_CHARS": "4000",
        "HOME": str(tmp_path),
    }
