"""Claude Code's and Codex's event streams read into one record, and whether a run kept to its one MCP server."""

import json
from typing import Any

import pytest

from webench.harness.events import AgentCall, AgentRun, isolation_breaks, parse_claude_code, parse_codex


def stream(*events: dict[str, Any]) -> list[str]:
    """The events as JSON lines, with a line that isn't JSON and a blank line among them."""
    lines = [json.dumps(event) for event in events]
    return [*lines[:1], "not json {", "", *lines[1:]]


def init(**overrides: Any) -> dict[str, Any]:
    event = {
        "type": "system",
        "subtype": "init",
        "session_id": "s-1",
        "tools": ["mcp__nimble__nimble_search", "mcp__nimble__nimble_extract"],
        "mcp_servers": [{"name": "nimble", "status": "connected"}],
        "claude_code_version": "2.1.341",
        "model": "claude-opus-5-5",
    }
    return {**event, **overrides}


def assistant(*content: Any) -> dict[str, Any]:
    return {"type": "assistant", "message": {"role": "assistant", "content": list(content)}}


def tool_use(use_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": use_id, "name": name, "input": arguments}


def tool_result(use_id: str, content: Any, is_error: bool | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": use_id, "content": content}
    if is_error is not None:
        block["is_error"] = is_error
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def result(**overrides: Any) -> dict[str, Any]:
    event = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "Paris is the capital of France [1].",
        "total_cost_usd": 0.1234,
        "num_turns": 4,
        "usage": {
            "input_tokens": 120,
            "cache_creation_input_tokens": 300,
            "cache_read_input_tokens": 5000,
            "output_tokens": 900,
        },
    }
    return {**event, **overrides}


def completed(item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "item.completed", "item": item}


def mcp_item(item_id: str, tool: str, status: str = "completed", error: Any = None) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "mcp_tool_call",
        "server": "webrouter",
        "tool": tool,
        "arguments": {"query": f"q-{item_id}"},
        "result": {"content": [{"type": "text", "text": "ok"}]},
        "error": error,
        "status": status,
    }


def test_claude_code_stream_gives_answer_cost_tokens_and_version() -> None:
    run = parse_claude_code(
        stream(
            init(
                tools=["mcp__nimble__nimble_search", "WebSearch"],
                mcp_servers=[{"name": "nimble", "status": "connected"}, {"name": "exa", "status": "failed"}],
            ),
            assistant({"type": "text", "text": "Searching."}),
            result(),
        )
    )
    assert run.answer == "Paris is the capital of France [1]."
    assert run.error is None
    assert run.model_cost_usd == 0.1234
    assert run.tokens_in == 5420
    assert run.tokens_cached == 5000
    assert run.tokens_out == 900
    assert run.cli_version == "2.1.341"
    assert run.tools_seen == ["mcp__nimble__nimble_search", "WebSearch"]
    assert run.mcp_servers == ["nimble", "exa"]
    assert run.calls == []
    assert run.native == []

    partial_usage = parse_claude_code(
        stream(init(), result(result=None, usage={"input_tokens": 7, "output_tokens": 3}, total_cost_usd=0.002))
    )
    assert partial_usage.tokens_in == 7
    assert partial_usage.tokens_cached == 0
    assert partial_usage.tokens_out == 3
    assert partial_usage.model_cost_usd == 0.002

    no_answer_field = parse_claude_code(stream(init(), {k: v for k, v in result().items() if k != "result"}))
    assert no_answer_field.answer == ""
    assert no_answer_field.error is None

    no_result = parse_claude_code(stream(init(), assistant({"type": "text", "text": "Thinking about it."})))
    assert no_result.answer == ""
    assert no_result.error == "no result"
    assert no_result.model_cost_usd is None
    assert no_result.cli_version == "2.1.341"


def test_claude_code_pairs_each_tool_use_with_its_result() -> None:
    run = parse_claude_code(
        stream(
            init(),
            assistant(
                {"type": "text", "text": "Let me search."},
                tool_use("toolu_1", "mcp__nimble__nimble_search", {"query": "capital of France"}),
            ),
            assistant(
                {"type": "thinking", "thinking": "two more"},
                "not a block",
                tool_use("toolu_2", "mcp__web_router__web_run", {"request": "population of Paris"}),
                tool_use("toolu_3", "Read", {"file_path": "/tmp/a.txt"}),
            ),
            assistant(
                tool_use("toolu_4", "mcp__nimble__deep__search", {"q": "x"}),
                tool_use("toolu_5", "mcp__nimble__nimble_map", {"url": "https://example.com"}),
            ),
            tool_result("toolu_4", "found x", is_error=False),
            tool_result("toolu_2", [{"type": "text", "text": "rate limited"}], is_error=True),
            tool_result("toolu_1", "Paris"),
            result(),
        )
    )
    assert run.calls == [
        AgentCall(server="nimble", tool="deep__search", arguments={"q": "x"}, is_error=False),
        AgentCall(server="web_router", tool="web_run", arguments={"request": "population of Paris"}, is_error=True),
        AgentCall(server="nimble", tool="nimble_search", arguments={"query": "capital of France"}, is_error=False),
        AgentCall(server=None, tool="Read", arguments={"file_path": "/tmp/a.txt"}, is_error=True),
        AgentCall(server="nimble", tool="nimble_map", arguments={"url": "https://example.com"}, is_error=True),
    ]
    assert run.native == []


def test_claude_code_reports_a_failed_run() -> None:
    expected = {
        "max turns": (result(subtype="error_max_turns", is_error=True, result=None), "error_max_turns"),
        "execution error, not flagged": (
            result(subtype="error_during_execution", is_error=False),
            "error_during_execution",
        ),
        "success flagged as error": (result(subtype="success", is_error=True), "is_error"),
        "no subtype, flagged": (result(subtype=None, is_error=True), "is_error"),
        "clean success": (result(subtype="success", is_error=False), None),
    }
    assert expected
    for case, (event, error) in expected.items():
        run = parse_claude_code(stream(init(), event))
        assert run.error == error, case
    assert parse_claude_code(stream(init(), result(subtype="error_max_turns", is_error=True))).tokens_out == 900


def test_claude_code_lists_native_web_and_shell_calls() -> None:
    run = parse_claude_code(
        stream(
            init(tools=["Bash", "WebSearch", "WebFetch", "Read", "mcp__nimble__nimble_search"]),
            assistant(
                tool_use("toolu_1", "Bash", {"command": "curl https://example.com"}),
                tool_use("toolu_2", "Read", {"file_path": "/tmp/a.txt"}),
            ),
            assistant(tool_use("toolu_3", "WebSearch", {"query": "capital of France"})),
            assistant(
                tool_use("toolu_4", "mcp__nimble__nimble_search", {"query": "Paris"}),
                tool_use("toolu_5", "WebFetch", {"url": "https://example.com", "prompt": "read"}),
            ),
            tool_result("toolu_5", "page"),
            tool_result("toolu_3", "results"),
            tool_result("toolu_1", "html", is_error=True),
            tool_result("toolu_2", "text"),
            tool_result("toolu_4", "Paris"),
            result(),
        )
    )
    assert run.native == ["Bash", "WebSearch", "WebFetch"]
    assert [(call.server, call.tool) for call in run.calls] == [
        (None, "WebFetch"),
        (None, "WebSearch"),
        (None, "Bash"),
        (None, "Read"),
        ("nimble", "nimble_search"),
    ]
    assert [call.is_error for call in run.calls] == [False, False, True, False, False]


def test_codex_stream_gives_answer_tokens_and_mcp_calls() -> None:
    run = parse_codex(
        stream(
            {"type": "thread.started", "thread_id": "t-1"},
            {"type": "turn.started"},
            {"type": "item.started", "item": mcp_item("i0", "never_done", status="in_progress")},
            {"type": "item.started", "item": mcp_item("i1", "web_run", status="in_progress")},
            completed(mcp_item("i1", "web_run")),
            completed({"id": "i2", "type": "reasoning", "text": "Need population too."}),
            completed(mcp_item("i3", "web_extract", status="failed")),
            completed(mcp_item("i4", "web_search", status="completed", error={"message": "timeout"})),
            completed({"id": "i5", "type": "agent_message", "text": "Draft answer."}),
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 2000, "cached_input_tokens": 1500, "output_tokens": 300},
            },
            {"type": "turn.started"},
            completed({"id": "i6", "type": "agent_message", "text": "Paris, population 2.1 million [1]."}),
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 1300, "cached_input_tokens": 1000, "output_tokens": 250},
            },
        )
    )
    assert run.answer == "Paris, population 2.1 million [1]."
    assert run.error is None
    assert run.calls == [
        AgentCall(server="webrouter", tool="web_run", arguments={"query": "q-i1"}, is_error=False),
        AgentCall(server="webrouter", tool="web_extract", arguments={"query": "q-i3"}, is_error=True),
        AgentCall(server="webrouter", tool="web_search", arguments={"query": "q-i4"}, is_error=True),
    ]
    assert run.tokens_in == 3300
    assert run.tokens_cached == 2500
    assert run.tokens_out == 550
    assert run.native == []
    assert run.model_cost_usd is None
    assert run.tools_seen is None
    assert run.mcp_servers is None
    assert run.cli_version is None


def test_codex_reports_errors_and_native_actions() -> None:
    run = parse_codex(
        stream(
            {"type": "thread.started", "thread_id": "t-2"},
            {"type": "turn.started"},
            {"type": "item.started", "item": {"id": "i0", "type": "web_search", "query": "started only"}},
            completed({"id": "i1", "type": "command_execution", "command": "curl https://example.com"}),
            completed({"id": "i2", "type": "reasoning", "text": "hmm"}),
            completed({"id": "i3", "type": "web_search", "query": "capital of France"}),
            completed({"id": "i4", "type": "todo_list", "items": []}),
            completed({"id": "i5", "type": "file_change", "changes": []}),
            completed({"id": "i6", "type": "web_search", "query": "population of Paris"}),
            {"type": "error", "message": "stream disconnected"},
            {"type": "turn.failed", "error": {"message": "usage limit reached"}},
        )
    )
    assert run.native == ["command_execution", "web_search", "file_change", "web_search"]
    assert run.calls == []
    assert run.error == "usage limit reached"
    assert run.answer == ""

    error_last = parse_codex(
        stream(
            {"type": "turn.started"},
            {"type": "turn.failed", "error": {"message": "usage limit reached"}},
            {"type": "error", "message": "stream disconnected"},
        )
    )
    assert error_last.error == "stream disconnected"

    answered_then_failed = parse_codex(
        stream(
            {"type": "turn.started"},
            completed({"id": "i1", "type": "agent_message", "text": "Paris."}),
            {"type": "turn.failed", "error": {"message": "context window exceeded"}},
        )
    )
    assert answered_then_failed.answer == "Paris."
    assert answered_then_failed.error == "context window exceeded"

    silent = parse_codex(
        stream(
            {"type": "thread.started", "thread_id": "t-3"},
            {"type": "turn.started"},
            completed({"id": "i1", "type": "reasoning", "text": "hmm"}),
            {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 2}},
        )
    )
    assert silent.answer == ""
    assert silent.error == "no answer"
    assert silent.tokens_in == 10


@pytest.mark.parametrize(
    "events",
    [
        [{"type": "turn.started"}, completed({"id": "i1", "type": "agent_message", "text": "Still looking."})],
        [
            {"type": "turn.started"},
            completed({"id": "i1", "type": "agent_message", "text": "Draft."}),
            {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 2}},
            {"type": "turn.started"},
            completed({"id": "i2", "type": "agent_message", "text": "Still looking."}),
        ],
    ],
)
def test_a_codex_stream_with_no_turn_completed_after_its_last_item_failed(events: list[dict[str, Any]]) -> None:
    run = parse_codex(stream(*events))
    assert run.error == "no turn completed"
    assert run.answer == "Still looking."


def test_isolation_breaks_on_native_actions_and_other_servers() -> None:
    run = AgentRun(
        answer="Paris.",
        native=["web_search"],
        calls=[
            AgentCall(server="nimble", tool="nimble_search"),
            AgentCall(server="exa", tool="exa_search"),
            AgentCall(server=None, tool="Bash"),
            AgentCall(server="nimble", tool="nimble_extract", is_error=True),
        ],
    )
    breaks = isolation_breaks(run, "nimble")
    assert len(breaks) == 3
    assert any("web_search" in reason for reason in breaks)
    assert any("exa" in reason for reason in breaks)
    assert any("Bash" in reason for reason in breaks)
    assert not any("nimble_search" in reason or "nimble_extract" in reason for reason in breaks)

    native_only = isolation_breaks(AgentRun(native=["WebFetch", "Bash"]), "nimble")
    assert len(native_only) == 2
    assert any("WebFetch" in reason for reason in native_only)
    assert any("Bash" in reason for reason in native_only)


def test_isolation_breaks_on_offered_tools_and_connected_servers() -> None:
    extra_tools = isolation_breaks(
        AgentRun(
            tools_seen=["mcp__nimble__nimble_search", "WebSearch", "mcp__nimble_extra__fetch"],
            mcp_servers=["nimble", "nimble_extra"],
        ),
        "nimble",
    )
    assert len(extra_tools) == 3
    assert any("WebSearch" in reason for reason in extra_tools)
    assert any("mcp__nimble_extra__fetch" in reason for reason in extra_tools)
    assert not any("mcp__nimble__nimble_search" in reason for reason in extra_tools)

    no_tools_wrong_server = isolation_breaks(AgentRun(tools_seen=[], mcp_servers=["exa"]), "nimble")
    assert len(no_tools_wrong_server) == 3
    assert any("exa" in reason for reason in no_tools_wrong_server)
    assert any("nimble" in reason and "exa" not in reason for reason in no_tools_wrong_server)

    no_server = isolation_breaks(AgentRun(tools_seen=["mcp__nimble__nimble_search"], mcp_servers=[]), "nimble")
    assert len(no_server) == 1
    assert "nimble" in no_server[0]

    tools_only = isolation_breaks(AgentRun(tools_seen=["mcp__nimble__a", "Read"]), "nimble")
    assert len(tools_only) == 1
    assert "Read" in tools_only[0]


def test_isolation_accepts_a_run_that_kept_to_its_server() -> None:
    claude_code = AgentRun(
        answer="Paris.",
        tools_seen=["mcp__nimble__nimble_search", "mcp__nimble__nimble_extract"],
        mcp_servers=["nimble"],
        calls=[
            AgentCall(server="nimble", tool="nimble_search", arguments={"query": "Paris"}),
            AgentCall(server="nimble", tool="nimble_extract", is_error=True),
        ],
    )
    assert isolation_breaks(claude_code, "nimble") == []

    codex = AgentRun(answer="Paris.", calls=[AgentCall(server="webrouter", tool="web_run")])
    assert isolation_breaks(codex, "webrouter") == []
    assert isolation_breaks(AgentRun(), "webrouter") == []
