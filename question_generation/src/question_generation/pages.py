"""Step 2: fetch each source page its site lets programs read, as plain text, falling back to the feed's own text."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
import trafilatura

from question_generation.feeds import TIMEOUT_S, UA
from question_generation.records import Event, Json
from question_generation.robots import CLOSED, Robots, read

PAGE_CHARS = 6000
"""How much of a page the writer and checker see."""
DEEP_PAGE_CHARS = 60_000
"""How much of it they see for an event with its own recipe: the answer stands far below the opening."""
MIN_PAGE_CHARS = 200
"""A page shorter than this can't support a question; the candidate is dropped."""
MIN_SUMMARY_CHARS = 200
"""A feed summary at least this long stands in for a page that won't fetch."""
FETCH_CONCURRENCY = 12
MAX_HOPS = 10
"""How often a page may send us on to another address."""
PATIENCE_S = 600
"""The longest a run waits, in all, for one site that asks for a pause between pages. Pages beyond it are left out."""


def page_text(response: httpx.Response) -> str:
    """The readable text of a response: extracted from HTML, raw otherwise, cut to DEEP_PAGE_CHARS."""
    html = "html" in response.headers.get("content-type", "")
    text = trafilatura.extract(response.text, include_tables=True) if html else response.text
    return (text or "")[:DEEP_PAGE_CHARS]


@dataclass(frozen=True)
class Fetched:
    text: dict[str, str]
    """Each URL's page text; an empty string when there is none."""
    refused: frozenset[str]
    """The URLs left out because of a site's robots.txt."""


class NotForPrograms(Exception):
    """The site's robots.txt closes the page to us, or asks for longer pauses than a run has time for."""


@dataclass
class _Site:
    turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    robots: Robots | None = None
    visited: bool = False
    waited_s: float = 0.0


class _Reader:
    """Reads pages as each site's robots.txt allows, following a page that sends us on from site to site."""

    def __init__(self, client: httpx.AsyncClient, concurrency: int, sleep: Callable[[float], Awaitable[None]]) -> None:
        self._client = client
        self._slots = asyncio.Semaphore(concurrency)
        self._sleep = sleep
        self._sites: dict[httpx.URL, _Site] = {}

    async def page(self, url: str) -> httpx.Response:
        """The page's own answer. Raises NotForPrograms, or httpx.HTTPError when it can't be reached."""
        for _ in range(MAX_HOPS):
            response = await self._visit(httpx.URL(url))
            if response.next_request is None:
                return response
            url = str(response.next_request.url)
        raise httpx.TooManyRedirects(f"more than {MAX_HOPS} redirects")

    async def _get(self, url: httpx.URL, *, follow: bool = False) -> httpx.Response:
        async with self._slots:
            return await self._client.get(url, follow_redirects=follow)

    async def _visit(self, url: httpx.URL) -> httpx.Response:
        site = self._sites.setdefault(url.join("/"), _Site())
        async with site.turn:
            if site.robots is None:
                site.robots = await self._robots(url)
            if not site.robots.allows(str(url)):
                raise NotForPrograms
            if site.robots.delay_s:
                return await self._visit_after_pause(site, site.robots.delay_s, url)
        return await self._get(url)

    async def _visit_after_pause(self, site: _Site, delay_s: float, url: httpx.URL) -> httpx.Response:
        if site.visited:
            if site.waited_s + delay_s > PATIENCE_S:
                raise NotForPrograms
            site.waited_s += delay_s
            await self._sleep(delay_s)
        site.visited = True
        return await self._get(url)

    async def _robots(self, url: httpx.URL) -> Robots:
        try:
            return read(await self._get(url.join("/robots.txt"), follow=True))
        except httpx.HTTPError:
            return CLOSED


async def fetch_pages(
    urls: list[str],
    concurrency: int = FETCH_CONCURRENCY,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Fetched:
    """Each URL's page text, read as its site's robots.txt allows. A page that answers with an error has none."""
    text = dict.fromkeys(urls, "")
    refused: set[str] = set()
    async with httpx.AsyncClient(headers={"User-Agent": UA}, timeout=TIMEOUT_S, transport=transport) as client:
        reader = _Reader(client, concurrency, sleep)

        async def one(url: str) -> None:
            try:
                response = await reader.page(url)
                text[url] = page_text(response) if response.is_success else ""
            except NotForPrograms:
                refused.add(url)
            except Exception:  # an unreachable or unparsable page just yields no text; the candidate drops later
                text[url] = ""

        await asyncio.gather(*(one(url) for url in urls))
    return Fetched(text=text, refused=frozenset(refused))


def urls_of(e: Event) -> list[str]:
    """Every page the event's question needs, the event's own first."""
    return [e["url"], *e.get("linked_urls", [])]


def urls_of_row(row: Json) -> list[str]:
    """Every page a kept question was written from, its source page first."""
    return [row["source_url"], *row.get("linked_urls", [])]


def whole_text(e: Event, pages: dict[str, str]) -> str:
    """All of the event's pages, each under its address; nothing when one is missing, as the rest settle only a part."""
    texts = {url: pages.get(url, "") for url in urls_of(e)}
    if min(map(len, texts.values())) < MIN_PAGE_CHARS:
        return ""
    return "\n\n".join(f"=== {url} ===\n{text}" for url, text in texts.items())


def stands_for_its_page(e: Event, page: str) -> bool:
    """Whether the feed's own text is used for `page`: it is the page, or it is long and the page didn't fetch."""
    if "recipe" in e:
        return False
    return "page_text" in e or (len(page) < MIN_PAGE_CHARS and len(e["summary"]) >= MIN_SUMMARY_CHARS)


def with_feed_text(pages: dict[str, str], events: list[Event]) -> dict[str, str]:
    """The text each question is written and marked from: the page's opening, all pages of an event with a recipe, or
    the feed's own text where that stands for the page."""
    text = {url: page[:PAGE_CHARS] for url, page in pages.items()}
    for e in events:
        if "recipe" in e:
            text[e["url"]] = whole_text(e, pages)
        elif stands_for_its_page(e, text.get(e["url"], "")):
            text[e["url"]] = e.get("page_text", f"{e['title']}\n{e['event_date']}\n{e['summary']}")[:PAGE_CHARS]
    return text
