"""Page text from responses, and the feed's own text standing in for a page."""

import httpx
from conftest import make_event

from question_generation.pages import PAGE_CHARS, page_text, with_feed_text


def test_page_text_extracts_html() -> None:
    body = (
        "<html><body><article><p>"
        + "Example Corp named a new chief executive today. " * 5
        + "</p></article></body></html>"
    )
    r = httpx.Response(200, headers={"content-type": "text/html"}, text=body)
    assert page_text(r).startswith("Example Corp named a new chief executive today.")


def test_page_text_keeps_plain_text_and_cuts() -> None:
    r = httpx.Response(200, headers={"content-type": "application/json"}, text="x" * (PAGE_CHARS + 10))
    assert page_text(r) == "x" * PAGE_CHARS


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
