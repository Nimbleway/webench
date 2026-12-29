"""Records the first request of each call ``sent_requests`` compares, with the installed WebRouter and made-up keys.

The connection is fake: it takes a call's first request and ends the call there, so no vendor's reply has to be made up.
Every call asks the same question, so its text is never a difference.

``RequestCheck`` comes in on stdin and ``SENT_REQUESTS`` goes out on stdout, as one line.

    python -m webench.router.sent_requests_worker
"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Mapping
from contextlib import aclosing
from dataclasses import replace
from types import MappingProxyType
from typing import Any, NoReturn, cast
from unittest.mock import patch

import httpx
import webrouter_data_driven.router
from web_router import AsyncWebRouter, constants
from web_router.constants_data_driven import DATA_DRIVEN_ROUTER_NAME
from web_router.constants_mcp import ENV_MCP_ROUTER, MCP_ROUTER_OFF, MCP_TOOL_WEB_RUN
from web_router.mcp.routing_config import McpRouting
from web_router.mcp.server import call_tool
from web_router.mcp.tools import WebRouterTools
from web_router.routing import _forms
from webrouter_data_driven.methods import MethodTable, checked_rows

from webench.config import VendorConfig
from webench.models import Record, Vertical
from webench.router.method_table import previous_table
from webench.router.sent_requests import SENT_REQUESTS, RequestCheck, SentRequest
from webench.validation.replay_worker import ENV_TABLES, assume_configured, block_network, reply_stream
from webench.vendors.dispatch import search_vendor
from webench.vendors.ports import HttpClient, Router
from webench.vendors.prices import price_for
from webench.vendors.webrouter import submit_research

QUESTIONS: Mapping[Vertical, str] = MappingProxyType(
    {
        "search": "When did the harbour bridge open?",
        "research": "Write a detailed comparison of the causes, costs and long-term effects of five major harbour "
        "bridge projects, with sources for every claim, and analyse how each was financed.",
    }
)
"""A made-up question that the data-driven router gives each tool."""

ROUTER_TIMEOUT_S = 30.0
"""How long the router may take to plan. At WebRouter's own limit, a fraction of a second, a busy machine makes a call
fall back to a provider that the table didn't pick."""


class _Sent(BaseException):
    """The request a call sent. Not an Exception, so that nothing on the way retries it or asks another provider."""

    def __init__(self, request: httpx.Request) -> None:
        self.request = request


async def _take(_: httpx.AsyncHTTPTransport, request: httpx.Request) -> NoReturn:
    await request.aread()
    raise _Sent(request)


class _Request(Record):
    address: str  # the method and the URL without its query
    fields: dict[str, Any]  # the query's and the JSON body's, by dotted path


def _by_path(body: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for name, value in body.items():
        if isinstance(value, dict) and value:
            fields |= _by_path(value, f"{prefix}{name}.")
        else:
            fields[f"{prefix}{name}"] = value
    return fields


async def _first_request(call: Awaitable[object]) -> _Request | None:
    """The first request ``call`` sends; None when it ends without one."""
    try:
        await call
    except _Sent as sent:
        url, content = sent.request.url, sent.request.content
        query = {name: url.params.get_list(name) for name in url.params}
        return _Request(
            address=f"{sent.request.method} {url.copy_with(query=None)}",
            fields=query | _by_path(json.loads(content) if content else {}),
        )
    return None


async def _servers_request(tool: str, arguments: Mapping[str, str], router: str) -> _Request | None:
    """The first request of the MCP server's ``tool``, started with ``router`` as its router."""
    routing = McpRouting.from_environ({ENV_MCP_ROUTER: router})
    async with aclosing(WebRouterTools(routing=routing)) as tools:
        return await _first_request(call_tool(tools, tool, arguments))


def _differs(run: _Request | None, users: _Request | None) -> tuple[str, ...]:
    if run is None or users is None or users.address != run.address:
        return ("url",)
    shared = run.fields.keys() & users.fields.keys()
    changed = {name for name in shared if run.fields[name] != users.fields[name]}
    return tuple(sorted(changed | (run.fields.keys() ^ users.fields.keys())))


async def _compared(
    config: VendorConfig, tool: Vertical, previous: MethodTable, router: Router, http: HttpClient
) -> SentRequest:
    question = QUESTIONS[tool]
    if config.uses_answer_writer:
        run = await _first_request(search_vendor(config, question, router=router, http=http, price_for=price_for))
    else:
        run = await _first_request(submit_research(config, question, router, config.params))
    table = replace(previous, first={**previous.first, tool: config.name})
    with patch.object(webrouter_data_driven.router, "shipped_methods", lambda: table):
        routed = await _servers_request(MCP_TOOL_WEB_RUN, {"prompt": question}, DATA_DRIVEN_ROUTER_NAME)
        direct = await _servers_request(tool, {"query": question}, MCP_ROUTER_OFF)
    return SentRequest(vendor_config=config.name, differs=_differs(run, routed), direct_differs=_differs(run, direct))


async def _sent(check: RequestCheck) -> tuple[SentRequest, ...]:
    previous = previous_table(check.table)
    table = MethodTable(rows=checked_rows(previous.rows), first=previous.first)
    async with httpx.AsyncClient() as http, AsyncWebRouter() as router:
        # structurally the protocols; their stubs are wider
        router_, http_ = cast(Router, router), cast(HttpClient, http)
        return tuple([await _compared(config, check.tool, table, router_, http_) for config in check.configs])


def main() -> None:
    replies = reply_stream()
    block_network()
    assume_configured({name for table in ENV_TABLES for name in getattr(constants, table, {})}, constants)
    check = RequestCheck.model_validate_json(sys.stdin.read())
    with (
        patch.object(httpx.AsyncHTTPTransport, "handle_async_request", _take),
        patch.object(_forms, "ROUTER_TIMEOUT_S", ROUTER_TIMEOUT_S),
    ):
        sent = asyncio.run(_sent(check))
    print(SENT_REQUESTS.dump_json(sent).decode(), file=replies, flush=True)


if __name__ == "__main__":
    main()
