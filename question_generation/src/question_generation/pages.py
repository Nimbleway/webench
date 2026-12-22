"""Step 2: fetch each source page as plain text, falling back to the feed's own text."""

import asyncio

import httpx
import trafilatura

from question_generation.feeds import TIMEOUT_S, UA
from question_generation.records import Event

PAGE_CHARS = 6000
"""How much of a page the writer and checker see."""
MIN_PAGE_CHARS = 200
"""A page shorter than this can't support a question; the candidate is dropped."""
MIN_SUMMARY_CHARS = 200
"""A feed summary at least this long stands in for a page that won't fetch."""
FETCH_CONCURRENCY = 12


def page_text(response: httpx.Response) -> str:
    """The readable text of a response: extracted from HTML, raw otherwise, cut to PAGE_CHARS."""
    html = "html" in response.headers.get("content-type", "")
    text = trafilatura.extract(response.text, include_tables=True) if html else response.text
    return (text or "")[:PAGE_CHARS]


async def fetch_pages(urls: list[str], concurrency: int = FETCH_CONCURRENCY) -> dict[str, str]:
    """Each URL's page text; an empty string when the fetch fails."""
    sem = asyncio.Semaphore(concurrency)
    out: dict[str, str] = {}

    async def one(c: httpx.AsyncClient, u: str) -> None:
        async with sem:
            try:
                out[u] = page_text(await c.get(u))
            except Exception:  # an unreachable or unparsable page just yields no text; the candidate drops later
                out[u] = ""

    async with httpx.AsyncClient(headers={"User-Agent": UA}, timeout=TIMEOUT_S, follow_redirects=True) as c:
        await asyncio.gather(*(one(c, u) for u in urls))
    return out


def with_feed_text(pages: dict[str, str], events: list[Event]) -> dict[str, str]:
    """Pages completed from the feeds: a record that is its own page, or a long summary when the page didn't fetch."""
    pages = dict(pages)
    for e in events:
        if "page_text" in e:
            pages[e["url"]] = e["page_text"][:PAGE_CHARS]
        elif len(pages.get(e["url"], "")) < MIN_PAGE_CHARS and len(e["summary"]) >= MIN_SUMMARY_CHARS:
            pages[e["url"]] = f"{e['title']}\n{e['event_date']}\n{e['summary']}"
    return pages
