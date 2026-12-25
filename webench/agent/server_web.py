"""The web as a WebRouter user's agent gets it: the tools of the build's own ``web-router-mcp``, over stdio.

The server's tools, instructions and replies reach the model unchanged. The harness proxy's ``PricedUpstream`` stands
between them only to price each call. The server gets the provider keys and the settings the agent config names, and
nothing else: a home and a working folder of its own, so no ``.env`` or setting of this machine reaches it.

Imported only by a worker whose build has the MCP library, unlike the rest of this package.
"""

import json
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path

from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.types import CallToolResult, TextContent, Tool
from web_router.prices import estimate

from webench.agent.loop import Call, ToolRequest, as_is
from webench.agent.served import Served, ServedTool
from webench.agent.web import BUDGET_USED, CALL_LIMIT, ERROR_CHARS, REASON_CHARS, REQUEST_CHARS, router_release
from webench.harness.calls import CallRecord
from webench.harness.providers import key_names_of_installed_build
from webench.harness.proxy.pricing import REPORTED_HOWS
from webench.harness.proxy.server import UPSTREAM_READ_TIMEOUT_S, PricedUpstream, ProxyRules, Upstream, result_body

START_SERVER = "from web_router.mcp_cli import main; main()"  # what the web-router-mcp command runs
NOT_JSON = "The arguments of this call aren't a JSON object. Call the tool again with valid arguments."


def is_follow_up(tool: str) -> bool:
    """Whether a tool only reads what an earlier call already bought: such a call is free, so it is under neither the
    call limit nor the budget."""
    return tool == "fetch_raw" or tool.endswith("_status")


def server_env(env: Mapping[str, str], settings: Mapping[str, str], home: Path) -> dict[str, str]:
    """What the server gets of ``env``: the installed build's provider keys. Then ``settings``, and ``home``."""
    keys = {name: env[name] for name in key_names_of_installed_build() if env.get(name)}
    return {**keys, **settings, "HOME": str(home)}


@asynccontextmanager
async def open_client(settings: Mapping[str, str], env: Mapping[str, str] = os.environ) -> AsyncIterator[Client]:
    """The installed build's MCP server with ``settings``, started for this block alone."""
    with tempfile.TemporaryDirectory(prefix="webench-server-") as folder:
        target = StdioServerParameters(
            command=sys.executable, args=["-c", START_SERVER], env=server_env(env, settings, Path(folder)), cwd=folder
        )
        async with Client(target, read_timeout_seconds=UPSTREAM_READ_TIMEOUT_S) as client:
            yield client


def _reads_only(tool: Tool) -> bool:
    return bool(tool.annotations and tool.annotations.read_only_hint)


class ServerWeb:
    """The web over one server's tools (``loop.Web``). Past the call limit, or with no budget left, a call that buys
    something is answered with the same words as our own tool's; a follow-up still goes through."""

    def __init__(
        self,
        upstream: Upstream,
        tools: list[Tool],
        *,
        instructions: str,
        max_calls: int,
        clock: Callable[[], float] = time.monotonic,
        redact: Callable[[str], str] = as_is,
    ) -> None:
        self.served = Served(
            tuple(ServedTool(tool.name, tool.description or "", tool.input_schema) for tool in tools), instructions
        )
        # A client runs a turn's calls at once when their tools say they change nothing.
        self.side_by_side = all(_reads_only(tool) for tool in tools)
        self.max_calls = max_calls
        self.redact = redact
        self._logged: ContextVar[list[CallRecord]] = ContextVar("logged")
        self._job_starts: dict[str, Call] = {}
        self._priced = PricedUpstream(
            upstream,
            ProxyRules(price="webrouter"),
            estimate,
            self._log,
            clock,
            redact,
            offered=frozenset(tool.name for tool in tools),
        )

    async def _log(self, record: CallRecord) -> None:
        self._logged.get().append(record)

    async def call(self, request: ToolRequest, left_usd: float, calls: list[Call]) -> str:
        if request.arguments is None:
            return NOT_JSON
        if not is_follow_up(request.tool):
            if sum(not is_follow_up(made.method or "") for made in calls) >= self.max_calls:
                return CALL_LIMIT
            if left_usd <= 0:
                return BUDGET_USED
        asked = request.arguments.get("prompt")
        made = Call(
            request=(asked if isinstance(asked, str) else json.dumps(request.arguments))[:REQUEST_CHARS],
            method=request.tool,
        )
        calls.append(made)  # before it is sent: the calls of one turn run at once, and each must see the others
        self._logged.set([])
        result = await self._priced.call(request.tool, dict(request.arguments))
        self._describe(made, self._logged.get()[-1], result)
        return _text(result)

    def _describe(self, made: Call, record: CallRecord, result: CallToolResult) -> None:
        """Fill ``made`` with the call's price and what the server says it did."""
        body = result_body(result)
        decision = body.get("decision")
        reason = decision.get("reason") if isinstance(decision, dict) else None
        made.latency_s = record.seconds
        if not is_follow_up(record.tool):
            made.method = record.method or record.tool
        made.served_by = record.provider
        made.reason = str(reason)[:REASON_CHARS] if reason else None
        made.router = router_release(made.reason)
        made.flagged = record.flagged
        made.error = record.error or (self.redact(_text(result))[:ERROR_CHARS] if result.is_error else None)
        self._charge(made, record)

    def _charge(self, made: Call, record: CallRecord) -> None:
        """The call's fee. A finished job that cost less than its start was priced at settles below zero: the
        difference is taken off the call that started it, so no recorded fee is negative."""
        fee = record.price_usd
        if record.handle is not None and fee is not None and fee < 0:
            start = self._job_starts[record.handle]
            start.fee_usd = max((start.fee_usd or 0.0) + fee, 0.0)
            fee = 0.0
        elif record.handle is not None:
            self._job_starts.setdefault(record.handle, made)
        made.fee_usd = fee
        made.fee_source = None if fee is None else "reported" if record.how in REPORTED_HOWS else "estimated"


def _text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


@asynccontextmanager
async def open_web(
    settings: Mapping[str, str], *, max_calls: int, redact: Callable[[str], str] = as_is
) -> AsyncIterator[ServerWeb]:
    """The web of one question: a server of its own, as each user's session has."""
    async with open_client(settings) as client:
        listed = await client.list_tools()
        yield ServerWeb(
            client, listed.tools, instructions=client.instructions or "", max_calls=max_calls, redact=redact
        )
