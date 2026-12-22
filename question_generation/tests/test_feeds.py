"""Feed parsing on small fixtures, through a mock HTTP transport: no network."""

import datetime as dt
from collections.abc import Callable
from functools import partial

import httpx
import pytest
from conftest import fixture_bytes

from question_generation import feeds

type Handler = Callable[[httpx.Request], httpx.Response]


def client(routes: dict[str, bytes | int]) -> httpx.Client:
    """A client that serves each URL prefix's fixture body, or an error status."""

    def handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = next(v for k, v in routes.items() if url.startswith(k))
        return httpx.Response(body, request=request) if isinstance(body, int) else httpx.Response(200, content=body)

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    ("raw", "iso"),
    [
        ("2026-11-20T14:00:00Z", "2026-11-20"),
        ("Fri, 20 Nov 2026 14:00:00 GMT", "2026-11-20"),
        ("2026-11-20 garbage", "2026-11-20"),
        ("20261120", "2026-11-20"),
        ("not a date", None),
        (None, None),
        ("", None),
    ],
)
def test_parse_date(raw: str | None, iso: str | None) -> None:
    assert feeds.parse_date(raw) == iso


def test_clean_strips_tags_entities_and_space() -> None:
    assert feeds.clean("<p>A &amp;  B</p>\n<b>c</b>") == "A & B c"
    assert feeds.clean("abcdef", 3) == "abc"


def test_rss_keeps_window_and_undated() -> None:
    with client({"https://wire": fixture_bytes("rss.xml")}) as c:
        got = feeds.rss(c, "people", "wire", "https://wire/rss")
    assert [e["url"] for e in got] == [
        "https://example.com/news/ceo",
        "https://example.com/news/warehouse",
        "https://example.com/news/undated",
    ]
    assert got[0]["event_date"] == "2026-11-20"
    assert got[0]["summary"] == "Example Corp named a new chief executive."
    assert got[2]["event_date"] is None


def test_rss_keep_filter() -> None:
    with client({"https://wire": fixture_bytes("rss.xml")}) as c:
        got = feeds.rss(c, "people", "wire", "https://wire/rss", keep=feeds.words("appoint", "CEO"), days=90)
    assert [e["title"] for e in got] == [
        "Example Corp appoints new CEO",
        "Old Example Corp appointment",
        "Undated board appointment",
    ]


def test_atom_window() -> None:
    with client({"https://github.com": fixture_bytes("atom.xml")}) as c:
        got = feeds.rss(c, "coding/developer", "github_releases", "https://github.com/x/releases.atom", days=30)
    assert [e["title"] for e in got] == ["v2.0.0"]
    assert got[0]["url"] == "https://github.com/example/tool/releases/tag/v2.0.0"


def test_crossref_skips_untitled_and_unlinked() -> None:
    with client({"https://api.crossref.org": fixture_bytes("crossref.json")}) as c:
        got = feeds.crossref(c, "publications", "crossref")
    assert len(got) == 1
    assert got[0]["event_date"] == "2026-11-21"
    assert got[0]["summary"] == "Journal of Examples; publisher Example Press"


def test_nws_alerts_keeps_severe_with_page_text() -> None:
    with client({"https://api.weather.gov": fixture_bytes("nws_alerts.json")}) as c:
        got = feeds.nws_alerts(c, "weather", "nws_alerts")
    assert len(got) == 1
    assert got[0]["title"] == "Blizzard Warning: Example County"
    assert got[0]["page_text"] == "Blizzard Warning issued November 23\nExample County\nHeavy snow.\nStay home."


def test_wiki_items_need_length_and_a_link() -> None:
    html = fixture_bytes("wiki_current_events.html").decode()
    got = feeds.wiki_items(html, "news", "wikipedia_current_events", dt.date(2026, 11, 23))
    assert len(got) == 1
    assert got[0]["url"] == "https://news.example.org/budget"
    assert got[0]["event_date"] == "2026-11-23"


def test_climate_event_needs_a_station() -> None:
    product = {"issuingOffice": "KXYZ", "issuanceTime": "2026-11-23T08:00:00+00:00"}
    text = "CDUS41 KXYZ 230800\nCLIABC\nCLIMATE REPORT\nNATIONAL WEATHER SERVICE EXAMPLE CITY"
    ev = feeds.climate_event(text, product, "weather", "nws_daily_climate_report")
    assert ev is not None
    assert ev["title"] == "CLIMATE REPORT (ABC)"
    assert ev["url"] == "https://forecast.weather.gov/product.php?site=XYZ&product=CLI&issuedby=ABC"
    assert feeds.climate_event("no station here", product, "weather", "x") is None


def test_unique_by_url_keeps_first() -> None:
    a = feeds.event("news", "f", "first", "https://u/1", None)
    b = feeds.event("news", "f", "second", "https://u/1", None)
    c = feeds.event("news", "f", "third", "https://u/2", None)
    assert [e["title"] for e in feeds.unique_by_url([a, b, c])] == ["first", "third"]


def test_discover_takes_per_feed_records_errors_and_skips_sec() -> None:
    test_feeds = [
        feeds.Feed("people", "wire", partial(feeds.rss, url="https://wire/rss", days=90)),
        feeds.Feed("news", "broken", partial(feeds.rss, url="https://broken/rss")),
        feeds.Feed("people", "sec", partial(feeds.rss, url="https://wire/rss"), sec=True),
    ]
    c = client({"https://wire": fixture_bytes("rss.xml"), "https://broken": 503})
    events, stats = feeds.discover(per_feed=2, seed=7, feeds=test_feeds, client=c)
    assert len(events) == 2
    assert stats["people:wire"] == {"available": 4, "taken": 2, "error": None}
    assert stats["news:broken"]["available"] == 0
    assert (stats["news:broken"]["error"] or "").startswith("HTTPStatusError")
    assert "people:sec" not in stats


def test_feed_table_names_are_unique() -> None:
    keys = [f"{f.category}:{f.name}" for f in feeds.FEEDS]
    assert len(keys) == len(set(keys))


def test_federal_register_documents_are_read_from_govinfo() -> None:
    with client({"https://www.federalregister.gov/api": fixture_bytes("federal_register.json")}) as c:
        got = feeds.federal_register(c, "gov/legal", "federal_register_rule", doc_type="RULE")
    assert [e["url"] for e in got] == [
        "https://www.govinfo.gov/content/pkg/FR-2026-11-20/html/2026-12345.htm",
        "https://www.govinfo.gov/content/pkg/FR-2026-11-21/html/2026-12346.htm",
    ]
    assert [e["summary"] for e in got] == ["The agency adopts an invented rule.", ""]
    assert got[0]["event_date"] == "2026-11-20"
