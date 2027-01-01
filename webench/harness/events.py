"""What an agent CLI reported in its event stream (Claude Code's ``stream-json``, Codex's ``--json``), and whether
the run kept to its one MCP server. Pure: lines in, a record out."""

import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from pydantic import Field

from webench.models import Record

CLAUDE_NATIVE_TOOLS = frozenset({"WebSearch", "WebFetch", "Bash"})
CODEX_NATIVE_ITEMS = frozenset({"web_search", "command_execution", "file_change"})


class AgentCall(Record):
    """One MCP tool call the agent made, as the agent saw it."""

    server: str | None  # the MCP server it went to; None when the stream doesn't say
    tool: str  # the tool's own name, without any server prefix
    arguments: dict[str, Any] | None = None
    is_error: bool = False  # the call failed or got no result


class AgentRun(Record):
    """One run of an agent CLI as its stream reported it."""

    answer: str = ""
    error: str | None = None  # the CLI reported the run failed
    model_cost_usd: float | None = None  # as the CLI reported it; None when it reports none (Codex)
    tokens_in: int = 0  # every input token, cached ones included
    tokens_cached: int = 0
    tokens_out: int = 0
    turns: int | None = None  # the model turns the CLI says it made; None when it doesn't (Codex)
    cli_version: str | None = None
    tools_seen: list[str] | None = None  # the tools the CLI offered the model; None when it doesn't report them
    mcp_servers: list[str] | None = None  # the MCP servers it connected; None when it doesn't report them
    calls: list[AgentCall] = Field(default_factory=list)
    native: list[str] = Field(default_factory=list)  # the CLI's own web or shell actions, in order
    failed_servers: list[str] = Field(default_factory=list)  # MCP servers the CLI reported as not connected


def _events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


class _Tokens(Record):
    tokens_in: int = 0  # every input token, cached ones included
    tokens_cached: int = 0
    tokens_out: int = 0


@dataclass
class _Stream:
    """What a stream has reported so far."""

    error: str | None
    answer: str | None = None  # None: no answer reported yet
    model_cost_usd: float | None = None
    tokens: _Tokens | None = None  # None: no total reported yet
    turns: int | None = None
    cli_version: str | None = None
    tools_seen: list[str] | None = None
    mcp_servers: list[str] | None = None
    failed_servers: list[str] = field(default_factory=list)
    open_calls: dict[str, AgentCall] = field(default_factory=dict)
    calls: list[AgentCall] = field(default_factory=list)
    native: list[str] = field(default_factory=list)
    usage_by_message: dict[str, dict[str, int]] = field(default_factory=dict)  # Claude Code's, by message id
    turn_open: bool = False  # Codex: an item completed with no turn.completed after it yet

    def run(self) -> AgentRun:
        tokens = self.tokens or _Tokens()
        unanswered = [call.model_copy(update={"is_error": True}) for call in self.open_calls.values()]
        return AgentRun(
            answer=self.answer or "",
            error=self.error,
            model_cost_usd=self.model_cost_usd,
            tokens_in=tokens.tokens_in,
            tokens_cached=tokens.tokens_cached,
            tokens_out=tokens.tokens_out,
            turns=self.turns,
            cli_version=self.cli_version,
            tools_seen=self.tools_seen,
            mcp_servers=self.mcp_servers,
            calls=[*self.calls, *unanswered],
            native=self.native,
            failed_servers=self.failed_servers,
        )


def _content_blocks(event: dict[str, Any], block_type: str) -> list[dict[str, Any]]:
    content = (event.get("message") or {}).get("content") or []
    return [block for block in content if isinstance(block, dict) and block.get("type") == block_type]


def _claude_init(event: dict[str, Any], stream: _Stream) -> None:
    if event.get("subtype") != "init":
        return
    stream.tools_seen = event.get("tools")
    servers = event.get("mcp_servers") or []
    stream.mcp_servers = [entry["name"] for entry in servers]
    stream.failed_servers = [entry["name"] for entry in servers if entry.get("status") != "connected"]
    stream.cli_version = event.get("claude_code_version")


def _claude_assistant(event: dict[str, Any], stream: _Stream) -> None:
    """An assistant event: its tool uses, and its message's usage (repeated on each event of one message)."""
    message = event.get("message") or {}
    if message.get("id") and message.get("usage"):
        stream.usage_by_message[message["id"]] = message["usage"]
    for block in _content_blocks(event, "tool_use"):
        name = block["name"]
        server: str | None = None
        tool = name
        if name.startswith("mcp__"):
            _, server, tool = name.split("__", 2)
        stream.open_calls[block["id"]] = AgentCall(server=server, tool=tool, arguments=block.get("input"))
        if name in CLAUDE_NATIVE_TOOLS:
            stream.native.append(name)


def _claude_tool_results(event: dict[str, Any], stream: _Stream) -> None:
    for block in _content_blocks(event, "tool_result"):
        call = stream.open_calls.pop(block["tool_use_id"], None)
        if call is not None:
            stream.calls.append(call.model_copy(update={"is_error": bool(block.get("is_error", False))}))


def _claude_tokens(usage: dict[str, int]) -> _Tokens:
    cached = usage.get("cache_read_input_tokens", 0)
    return _Tokens(
        tokens_in=usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0) + cached,
        tokens_cached=cached,
        tokens_out=usage.get("output_tokens", 0),
    )


def _claude_result(event: dict[str, Any], stream: _Stream) -> None:
    subtype = event.get("subtype")
    if subtype == "success" and not event.get("is_error"):
        stream.error = None
    else:
        stream.error = subtype if subtype and subtype != "success" else "is_error"
    stream.answer = event.get("result") or ""
    stream.model_cost_usd = event.get("total_cost_usd")
    stream.turns = event.get("num_turns")
    stream.tokens = _claude_tokens(event.get("usage") or {})


_CLAUDE_HANDLERS: Mapping[str, Callable[[dict[str, Any], _Stream], None]] = MappingProxyType(
    {"system": _claude_init, "assistant": _claude_assistant, "user": _claude_tool_results, "result": _claude_result}
)


def parse_claude_code(lines: Iterable[str]) -> AgentRun:
    """Claude Code's ``--output-format stream-json`` lines. A line that isn't JSON is skipped. With no result event
    (the run was cut off), the tokens are its messages' own."""
    stream = _Stream(error="no result")
    for event in _events(lines):
        handler = _CLAUDE_HANDLERS.get(event.get("type", ""))
        if handler is not None:
            handler(event, stream)
    if stream.tokens is None:
        totals = [_claude_tokens(usage) for usage in stream.usage_by_message.values()]
        stream.tokens = _Tokens(
            tokens_in=sum(total.tokens_in for total in totals),
            tokens_cached=sum(total.tokens_cached for total in totals),
            tokens_out=sum(total.tokens_out for total in totals),
        )
    return stream.run()


def _codex_item(event: dict[str, Any], stream: _Stream) -> None:
    item = event.get("item") or {}
    item_type = item.get("type")
    stream.turn_open = True
    if item_type == "agent_message":
        stream.answer = item.get("text") or ""
    elif item_type == "mcp_tool_call":
        is_error = item.get("status") != "completed" or bool(item.get("error"))
        stream.calls.append(
            AgentCall(server=item.get("server"), tool=item["tool"], arguments=item.get("arguments"), is_error=is_error)
        )
    elif item_type in CODEX_NATIVE_ITEMS:
        stream.native.append(item_type)


def _codex_turn_completed(event: dict[str, Any], stream: _Stream) -> None:
    """A finished turn: its usage counts, and it clears any error before it (a transient one, retried)."""
    stream.error = None
    stream.turn_open = False
    usage = event.get("usage") or {}
    tokens = stream.tokens or _Tokens()
    stream.tokens = _Tokens(
        tokens_in=tokens.tokens_in + usage.get("input_tokens", 0),
        tokens_cached=tokens.tokens_cached + usage.get("cached_input_tokens", 0),
        tokens_out=tokens.tokens_out + usage.get("output_tokens", 0),
    )


def _codex_turn_failed(event: dict[str, Any], stream: _Stream) -> None:
    stream.error = (event.get("error") or {}).get("message")


def _codex_error(event: dict[str, Any], stream: _Stream) -> None:
    stream.error = event.get("message")


_CODEX_HANDLERS: Mapping[str, Callable[[dict[str, Any], _Stream], None]] = MappingProxyType(
    {
        "item.completed": _codex_item,
        "turn.completed": _codex_turn_completed,
        "turn.failed": _codex_turn_failed,
        "error": _codex_error,
    }
)


def parse_codex(lines: Iterable[str]) -> AgentRun:
    """Codex's ``exec --json`` lines. A line that isn't JSON is skipped. A stream whose last item has no
    ``turn.completed`` after it was cut off: its last message may be an interim one, not the answer."""
    stream = _Stream(error=None)
    for event in _events(lines):
        handler = _CODEX_HANDLERS.get(event.get("type", ""))
        if handler is not None:
            handler(event, stream)
    if stream.error is None and stream.turn_open:
        stream.error = "no turn completed"
    elif stream.answer is None and stream.error is None:
        stream.error = "no answer"
    return stream.run()


def isolation_breaks(run: AgentRun, server: str) -> list[str]:
    """Each way the run reached past its one MCP server ``server``, in words; empty when it kept to it."""
    breaks = [f"used the CLI's own {name}" for name in run.native]
    breaks += [f"called {call.tool} on {call.server or 'no MCP server'}" for call in run.calls if call.server != server]
    if run.tools_seen is not None:
        breaks += [f"was offered {tool}" for tool in run.tools_seen if not tool.startswith(f"mcp__{server}__")]
        if not run.tools_seen:
            breaks.append("no tools offered")
    if run.mcp_servers is not None:
        breaks += [f"connected MCP server {name}" for name in run.mcp_servers if name != server]
        if server not in run.mcp_servers:
            breaks.append(f"did not connect MCP server {server}")
    return breaks
