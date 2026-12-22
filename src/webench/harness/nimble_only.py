"""``python -m webench.harness.nimble_only``: WebRouter's MCP server with Nimble as its only provider, for the arm
that asks whether routing itself adds value with the vendors held to Nimble MCP's. It uses WebRouter's own
``provider_config`` chain, which the router's candidates and the tool schemas honour; WebRouter itself is unchanged.
Runs in the WebRouter build's environment, with the same settings variables as ``web-router-mcp``."""

from functools import partial

import anyio
from web_router.client import AsyncWebRouter
from web_router.constants import AUTO_CHAIN_METHODS
from web_router.mcp.browser_profiles import configured_profiles
from web_router.mcp.env import EnvSources
from web_router.mcp.routing_config import McpRouting
from web_router.mcp.server import serve
from web_router.mcp.tools import WebRouterTools

from webench.harness.arms import NIMBLE


def nimble_only_router(routing: McpRouting) -> AsyncWebRouter:
    """``routing``'s router with every delegating method's chain set to Nimble alone, and no local document parser:
    extract's would parse a document itself rather than through Nimble."""
    chain = {method: [NIMBLE] for method in AUTO_CHAIN_METHODS}
    return routing.build(provider_config={"auto": {"chain": chain, "document_parser": None}})


def main() -> None:
    """Serves one stdio session, as ``web-router-mcp`` does, with ``nimble_only_router`` behind every tool."""
    routing = McpRouting.from_environ()
    tools = WebRouterTools(
        env=EnvSources.at_startup(),
        routing=routing,
        router_factory=lambda: nimble_only_router(routing),
        browser_profiles=configured_profiles(),
    )
    anyio.run(partial(serve, tools))


if __name__ == "__main__":
    main()
