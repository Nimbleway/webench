"""Page text from responses, and the feed's own text standing in for a page."""

import asyncio

import httpx
from conftest import make_event

from question_generation.pages import (
    DEEP_PAGE_CHARS,
    PAGE_CHARS,
    PATIENCE_S,
    Fetched,
    fetch_pages,
    page_text,
    with_feed_text,
)
from question_generation.records import Event


def test_page_text_extracts_html() -> None:
    body = (
        "<html><body><article><p>"
        + "Example Corp named a new chief executive today. " * 5
        + "</p></article></body></html>"
    )
    r = httpx.Response(200, headers={"content-type": "text/html"}, text=body)
    assert page_text(r).startswith("Example Corp named a new chief executive today.")


def test_page_text_keeps_plain_text_and_cuts() -> None:
    r = httpx.Response(200, headers={"content-type": "application/json"}, text="x" * (DEEP_PAGE_CHARS + 10))
    assert page_text(r) == "x" * DEEP_PAGE_CHARS


def test_with_feed_text() -> None:
    own = make_event(url="https://u/own", page_text="the record itself")
    long_summary = make_event(url="https://u/sum", summary="s" * 200)
    short_summary = make_event(url="https://u/short", summary="tiny")
    fetched = make_event(url="https://u/ok", summary="s" * 200)
    pages = {"https://u/sum": "", "https://u/ok": "p" * 200}
    got = with_feed_text(pages, [own, long_summary, short_summary, fetched])
    assert got["https://u/own"] == "the record itself"
    assert got["https://u/sum"] == f"Example Corp appoints new CEO\n2026-11-20\n{'s' * 200}"
    assert "https://u/short" not in got
    assert got["https://u/ok"] == "p" * 200


def deep_event(*linked: str) -> Event:
    e = make_event(url="https://u/a")
    e["recipe"], e["linked_urls"] = "joined", list(linked)
    return e


def test_only_an_event_with_a_recipe_is_read_past_the_opening() -> None:
    pages = {"https://u/a": "a" * (PAGE_CHARS + 10), "https://u/b": "b" * (PAGE_CHARS + 10)}
    got = with_feed_text(pages, [deep_event(), make_event(url="https://u/b")])
    assert got["https://u/a"] == f"=== https://u/a ===\n{pages['https://u/a']}"
    assert got["https://u/b"] == "b" * PAGE_CHARS


def test_joined_pages_stand_under_their_addresses() -> None:
    pages = {"https://u/a": "a" * 200, "https://u/b": "b" * 200}
    got = with_feed_text(pages, [deep_event("https://u/b")])
    assert got["https://u/a"] == f"=== https://u/a ===\n{'a' * 200}\n\n=== https://u/b ===\n{'b' * 200}"


def test_a_joined_page_that_is_missing_leaves_no_text() -> None:
    assert with_feed_text({"https://u/a": "a" * 200}, [deep_event("https://u/b")])["https://u/a"] == ""


ROBOTS = "User-agent: *\nDisallow: /private\n"


class Web:
    """A made-up web: each address answers with a status and a text, or sends the reader on. Notes each request."""

    def __init__(self, pages: dict[str, tuple[int, str]]) -> None:
        self.pages = pages
        self.asked: list[str] = []
        self.slept: list[float] = []

    def _answer(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.asked.append(url)
        status, text = self.pages.get(url, (404, ""))
        if status == 0:
            raise httpx.ConnectError("made up", request=request)
        return httpx.Response(status, headers={"location": text} if 300 <= status < 400 else {}, text=text)

    async def _sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def fetch(self, *urls: str) -> Fetched:
        return asyncio.run(fetch_pages(list(urls), transport=httpx.MockTransport(self._answer), sleep=self._sleep))


def test_a_page_its_site_keeps_programs_out_of_is_never_asked_for() -> None:
    web = Web(
        {
            "https://a.example/robots.txt": (200, ROBOTS),
            "https://a.example/news": (200, "the news"),
            "https://a.example/private/1": (200, "not for programs"),
        }
    )
    got = web.fetch("https://a.example/news", "https://a.example/private/1")
    assert got.text == {"https://a.example/news": "the news", "https://a.example/private/1": ""}
    assert got.refused == {"https://a.example/private/1"}
    assert "https://a.example/private/1" not in web.asked


def test_a_site_is_asked_for_its_rules_once() -> None:
    pages = {f"https://a.example/{n}": (200, f"page {n}") for n in range(5)}
    web = Web(pages)
    assert web.fetch(*pages).text == {url: text for url, (_, text) in pages.items()}
    assert web.asked.count("https://a.example/robots.txt") == 1


def test_rules_that_moved_to_another_address_are_read_there() -> None:
    web = Web(
        {
            "https://a.example/robots.txt": (301, "https://www.a.example/robots.txt"),
            "https://www.a.example/robots.txt": (200, ROBOTS),
            "https://a.example/private/1": (200, "not for programs"),
        }
    )
    assert web.fetch("https://a.example/private/1").refused == {"https://a.example/private/1"}


def test_a_site_that_does_not_answer_for_its_rules_is_left_alone() -> None:
    web = Web({"https://a.example/robots.txt": (0, ""), "https://a.example/news": (200, "the news")})
    got = web.fetch("https://a.example/news")
    assert got.text == {"https://a.example/news": ""}
    assert got.refused == {"https://a.example/news"}


def test_a_page_that_sends_the_reader_on_follows_the_next_sites_rules() -> None:
    web = Web(
        {
            "https://doi.example/1": (302, "https://b.example/private/1"),
            "https://doi.example/2": (302, "https://b.example/open"),
            "https://b.example/robots.txt": (200, ROBOTS),
            "https://b.example/open": (200, "an open page"),
            "https://b.example/private/1": (200, "not for programs"),
        }
    )
    got = web.fetch("https://doi.example/1", "https://doi.example/2")
    assert got.text == {"https://doi.example/1": "", "https://doi.example/2": "an open page"}
    assert got.refused == {"https://doi.example/1"}
    assert "https://b.example/private/1" not in web.asked


def test_a_page_that_sends_the_reader_round_in_circles_gives_no_text() -> None:
    got = Web({"https://a.example/1": (302, "https://a.example/1")}).fetch("https://a.example/1")
    assert (got.text, got.refused) == ({"https://a.example/1": ""}, frozenset())


def test_a_site_gets_the_whole_wait_it_asks_for() -> None:
    pages = {f"https://a.example/{n}": (200, f"page {n}") for n in range(3)}
    web = Web({**pages, "https://a.example/robots.txt": (200, "User-agent: *\nCrawl-delay: 90")})
    assert web.fetch(*pages).refused == frozenset()
    assert web.slept == [90, 90]


def test_pages_that_would_take_too_long_to_wait_for_are_left_out_and_never_hurried() -> None:
    pages = {f"https://a.example/{n}": (200, f"page {n}") for n in range(4)}
    web = Web({**pages, "https://a.example/robots.txt": (200, f"User-agent: *\nCrawl-delay: {PATIENCE_S * 0.6}")})
    got = web.fetch(*pages)
    assert (len(got.refused), web.slept) == (2, [PATIENCE_S * 0.6])


def test_an_error_page_is_no_source() -> None:
    web = Web({"https://a.example/1": (403, "Access denied. " * 40), "https://a.example/2": (0, "")})
    got = web.fetch("https://a.example/1", "https://a.example/2")
    assert (got.text, got.refused) == ({"https://a.example/1": "", "https://a.example/2": ""}, frozenset())
