"""A search's results as an assistant reads them: the reply of WebRouter's MCP server, made by the installed build's own
``search`` tool from a response already in hand. Nothing here cuts or formats a result, and no provider is called."""

import hashlib
from typing import Any

from mcp_types import TextContent
from web_router import AsyncWebRouter
from web_router.constants import MCP_TOOL_SEARCH
from web_router.mcp.server import call_tool
from web_router.mcp.tools import WebRouterTools
from web_router.types import SearchResponse, SearchResult

from webench.vendors.errors import VendorFailure
from webench.vendors.models import VendorOutput


class _Answered(AsyncWebRouter):
    """A router whose search was already answered: it returns ``response`` and calls no provider."""

    def __init__(self, response: SearchResponse) -> None:
        super().__init__()
        self._response = response

    async def search(self, query: str, **params: Any) -> SearchResponse:
        return self._response


async def server_reply(response: SearchResponse) -> str:
    """The text the server's ``search`` tool replies with when ``response`` is what the search returned.
    Ours when the tool answers with an error, say because this machine's settings leave it out."""
    result = await call_tool(WebRouterTools(router=_Answered(response)), MCP_TOOL_SEARCH, {"query": response.query})
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    if result.is_error:
        raise VendorFailure("ours", "config", message=f"WebRouter's search tool gave no reply: {text}")
    return text


def as_response(output: VendorOutput, query: str) -> SearchResponse:
    """A search made without WebRouter, as the response WebRouter would have returned."""
    return SearchResponse(
        provider=output.vendor,
        query=query,
        results=[SearchResult(url=page.url, title=page.title, content=page.content) for page in output.results],
        elapsed_s=output.latency_s,
        cost_usd=output.cost_usd,
        cost_source=output.cost_source,
    )


async def server_reply_sha256() -> str:
    """The digest of the server's replies to fixed responses: two builds, or two settings, that show results
    differently get different ones, and a release that leaves the reply as it was keeps it."""
    digest = hashlib.sha256()
    for response in _samples():
        digest.update((await server_reply(response)).encode())
    return digest.hexdigest()


def _samples() -> list[SearchResponse]:
    """Pages far longer than a reply, each with the words asked for at another depth; the same with a written answer;
    and pages short enough to show whole."""
    long = [_page(number, paragraphs=60, match_at=number * 5 + 3) for number in range(10)]
    short = [_page(number, paragraphs=1, match_at=0) for number in range(3)]
    return [_sample(long), _sample(long, answer="The harbour bridge opened in 1932. " * 200), _sample(short)]


def _page(number: int, *, paragraphs: int, match_at: int) -> SearchResult:
    body = [
        f"Paragraph {part} of page {number} describes the town, its market and its roads." for part in range(paragraphs)
    ]
    body[match_at] = f"The harbour bridge on page {number} opened in 1932 after nine years of building."
    return SearchResult(
        url=f"https://example.com/{number}",
        title=f"Page {number}",
        content="\n\n".join(body),
        score=round(1 - number / 100, 2),
        published_date="2026-01-01",
    )


def _sample(results: list[SearchResult], answer: str | None = None) -> SearchResponse:
    return SearchResponse(
        provider="exa",
        query="When did the harbour bridge open?",
        results=results,
        answer=answer,
        elapsed_s=0.5,
        cost_usd=0.001,
        cost_source="reported",
    )
