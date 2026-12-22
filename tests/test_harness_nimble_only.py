"""``webench.harness.nimble_only``: WebRouter's MCP server with Nimble as the only provider of every delegating
``auto``, through WebRouter's own ``provider_config`` chain, and the ``python -m webench.harness.nimble_only`` command
over stdio."""

import os
import sys
from pathlib import Path

import anyio
import pytest
from mcp import StdioServerParameters
from mcp.client.client import Client
from web_router.client import AsyncWebRouter
from web_router.constants import MCP_SERVER_NAME
from web_router.mcp.chains import CHAIN_OF
from web_router.mcp.routing_config import McpRouting

from webench.harness.nimble_only import nimble_only_router

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

ONLY_NIMBLE = ("nimble",)
DELEGATING_TOOLS = ("search", "extract", "answer", "browser_open")
"""The tools whose delegating ``auto`` WebRouter's MCP reads members from (``web_router.mcp.chains.CHAIN_OF``)."""
CREDENTIAL_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_CREDENTIALS")


def members_by_tool(router: AsyncWebRouter) -> dict[str, tuple[str, ...]]:
    """What each delegating tool's ``auto`` would try, read as WebRouter's MCP reads it."""
    return {tool: CHAIN_OF[tool](router, "auto") for tool in DELEGATING_TOOLS}


def research_and_browse_members(router: AsyncWebRouter) -> dict[str, tuple[str, ...]]:
    """Research and browse ``auto`` delegate too but expose no ``members``: their resolved chain is the only record of
    what they would try."""
    return {
        "research": tuple(name for name, _ in router.get_research_provider("auto")._chain),  # type: ignore[attr-defined]
        "browse": tuple(name for name, _ in router.get_browse_provider("auto")._chain),  # type: ignore[attr-defined]
    }


def drop_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.endswith(CREDENTIAL_SUFFIXES):
            monkeypatch.delenv(name)


def test_nimble_only_router_puts_only_nimble_in_every_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    drop_credentials(monkeypatch)
    monkeypatch.setenv("WEB_ROUTER_MCP_ROUTER", "data-driven")
    monkeypatch.setenv("NIMBLE_API_KEY", "test-not-a-key")
    routing = McpRouting.from_environ()

    router = nimble_only_router(routing)
    control = routing.build()

    assert len(members_by_tool(control)["search"]) > 1
    assert members_by_tool(router) == {
        "search": ONLY_NIMBLE,
        "extract": ONLY_NIMBLE,
        "answer": ONLY_NIMBLE,
        "browser_open": ONLY_NIMBLE,
    }
    assert research_and_browse_members(router) == {"research": ONLY_NIMBLE, "browse": ONLY_NIMBLE}
    assert router._router is not None
    assert router._router.name == "data-driven"


def test_nimble_only_router_keeps_keyless_providers_out(monkeypatch: pytest.MonkeyPatch) -> None:
    drop_credentials(monkeypatch)
    monkeypatch.delenv("NIMBLE_API_KEY", raising=False)
    monkeypatch.delenv("WEB_ROUTER_MCP_ROUTER", raising=False)
    monkeypatch.delenv("WEB_ROUTER_MCP_ROUTER_CONFIG", raising=False)
    routing = McpRouting.from_environ()

    router = nimble_only_router(routing)
    control = routing.build()

    assert "exa-mcp" in members_by_tool(control)["search"]
    assert members_by_tool(router) == {
        "search": ONLY_NIMBLE,
        "extract": ONLY_NIMBLE,
        "answer": ONLY_NIMBLE,
        "browser_open": ONLY_NIMBLE,
    }
    assert research_and_browse_members(router) == {"research": ONLY_NIMBLE, "browse": ONLY_NIMBLE}


async def test_nimble_only_server_serves_web_run_over_stdio() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "webench.harness.nimble_only"],
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "PYTHONPATH": str(SRC),
            "NIMBLE_API_KEY": "test-not-a-key",
            "WEB_ROUTER_MCP_TOOLS": "web_run,search,extract",
            "WEB_ROUTER_MCP_ROUTER": "data-driven",
            "WEB_ROUTER_MCP_ROUTER_CONFIG": '{"browse": false}',
        },
        cwd=str(ROOT),
    )

    with anyio.fail_after(60):
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            server_info = client.server_info

    assert {tool.name for tool in tools} == {"web_run", "search", "extract"}
    assert server_info is not None
    assert server_info.name == MCP_SERVER_NAME
