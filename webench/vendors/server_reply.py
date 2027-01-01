"""A search's results as an assistant reads them: the reply of WebRouter's MCP server, made by the installed build's own
``search`` tool from a response already in hand. Nothing here cuts or formats a result, and no provider is called."""

import asyncio
import hashlib
from typing import Any

from mcp_types import TextContent
from web_router import AsyncWebRouter
from web_router.constants import MCP_TOOL_SEARCH
from web_router.exceptions import ConfigurationError
from web_router.mcp.routing_config import McpRouting
from web_router.mcp.server import call_tool
from web_router.mcp.shaping import result_budget
from web_router.mcp.tools import WebRouterTools
from web_router.types import SearchResponse, SearchResult

from webench.models import AnswerWriterConfig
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
    """The text the server's ``search`` tool replies with when ``response`` is what the search returned, less the data
    APIs WebRouter lists beside its own searches only: they say which keys this machine holds, and take room from the
    pages. Ours when the server refuses this shell's settings or the tool answers with an error."""
    pages_only = response.model_copy(update={"data_apis": []})
    try:
        # The default routing: the shell's router and spend ceiling change no reply, so a bad one stops nothing.
        tools = WebRouterTools(router=_Answered(pages_only), routing=McpRouting())
    except ConfigurationError as error:
        raise VendorFailure("ours", "config", message=f"WebRouter's MCP server doesn't start: {error}") from error
    result = await call_tool(tools, MCP_TOOL_SEARCH, {"query": response.query})
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    if result.is_error:
        raise VendorFailure("ours", "config", message=f"WebRouter's search tool gave no reply: {text}")
    return text


def as_response(output: VendorOutput, query: str) -> SearchResponse:
    """A search made without WebRouter, as the response WebRouter would have returned."""
    return SearchResponse(
        provider=output.vendor,
        query=query,
        results=[
            SearchResult(url=page.url, title=page.title, content=page.content, published_date=page.published_date)
            for page in output.results
        ],
        elapsed_s=output.latency_s,
        cost_usd=output.cost_usd,
        cost_source=output.cost_source,
    )


async def server_reply_sha256() -> str:
    """The digest of the server's replies to ``_samples``: two builds, or two settings, that reply differently to any
    of them get different ones. A difference none of them shows keeps the digest."""
    digest = hashlib.sha256()
    for response in _samples():
        digest.update((await server_reply(response)).encode())
    return digest.hexdigest()


def with_reply_sha256(writer: AnswerWriterConfig) -> AnswerWriterConfig:
    """``writer`` with the digest of the installed server's reply, which it reads. ValueError when the server may
    reply with more than ``results_chars``: cut, it would have the writer cite pages it never saw."""
    if (longest := result_budget(MCP_TOOL_SEARCH)) > writer.results_chars:
        raise ValueError(
            f"[answer_writer] results_chars is {writer.results_chars}, but WebRouter's server replies with up to "
            f"{longest} characters: raise results_chars, or lower WEB_ROUTER_MCP_MAX_CHARS"
        )
    return writer.model_copy(update={"server_reply_sha256": asyncio.run(server_reply_sha256())})


def _samples() -> list[SearchResponse]:
    """Pages far longer than a reply, each with the words asked for at another depth; the same with a written answer;
    more pages than a reply has room for, so the server drops some; pages short enough to show whole; and those with
    no score or date, as from a vendor that gives none."""
    long = [_page(number, paragraphs=60, match_at=number * 5 + 3) for number in range(10)]
    many = [_page(number, paragraphs=60, match_at=number) for number in range(40)]
    short = [_page(number, paragraphs=1, match_at=0) for number in range(3)]
    undated = [page.model_copy(update={"score": None, "published_date": None}) for page in short]
    answer = "The harbour bridge opened in 1932. " * 200
    return [_sample(long), _sample(long, answer=answer), _sample(many), _sample(short), _sample(undated)]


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
