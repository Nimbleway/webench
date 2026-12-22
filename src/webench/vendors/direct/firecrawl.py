"""Firecrawl's search API, v2 (``POST /v2/search``), sent and read as WebRouter's Firecrawl backend does at its
default mode, so a measured answer is the one a routed search returns.

v1 search answers HTTP 410 from 2026-12-10 15:00 UTC (docs.firecrawl.dev/migrate-to-v2). v2 takes the same
``query`` and ``limit`` and moves the web results from ``data`` to ``data.web``. Measurements made before the move
called v1: see AGENTS.md, "Provider tiers".
"""

from typing import Any

from webench.vendors.direct.parsing import Found, rows_at, search_results
from webench.vendors.models import SearchResult
from webench.vendors.ports import HttpClient

KEYS = ("FIRECRAWL_API_KEY",)

SEARCH_URL = "https://api.firecrawl.dev/v2/search"
MAX_LIMIT = 100
"""The most results one search returns; a larger ``max_results`` is sent as this, as WebRouter sends it."""


class FirecrawlRefused(Exception):
    """A 200 body Firecrawl marks ``success: false``, or one with no ``data`` object: not a search with no results."""


def body(query: str, max_results: int) -> dict[str, Any]:
    """The request body: nothing but the query and the limit, so every other v2 option stays at Firecrawl's default."""
    return {"query": query, "limit": min(max_results, MAX_LIMIT)}


def results(payload: Any) -> list[SearchResult]:
    """The web results of a v2 reply that have a URL; FirecrawlRefused for a refused search or an unreadable reply.

    A v1-shaped reply (``data`` a list) is refused too: read as "no results" it would score the vendor on nothing.
    A result's content is its description: the page's markdown comes back only when a search asks Firecrawl to
    scrape, which this one doesn't.
    """
    if not isinstance(payload, dict):
        raise FirecrawlRefused("Firecrawl answered without a JSON object")
    if payload.get("success") is False:
        reason = payload.get("error") or payload.get("warning") or "no reason given"
        raise FirecrawlRefused(f"Firecrawl search did not succeed: {reason}")
    if not isinstance(payload.get("data"), dict):
        raise FirecrawlRefused(f"Firecrawl answered without a data object (fields: {sorted(payload)})")
    rows = [row for row in rows_at(payload, "data", "web") if row.get("url")]
    return search_results(rows, "url", "markdown", "description")


async def search(query: str, max_results: int, env: dict[str, str], http: HttpClient) -> Found:
    response = await http.post(
        SEARCH_URL, json=body(query, max_results), headers={"Authorization": f"Bearer {env['FIRECRAWL_API_KEY']}"}
    )
    response.raise_for_status()
    return response, results(response.json())
