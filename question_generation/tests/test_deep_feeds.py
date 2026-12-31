"""The deep modes' feeds: which documents they take, which they join, and at which address each is read."""

from collections.abc import Callable

import httpx
import pytest
from conftest import fixture_bytes

from question_generation import deep_feeds
from question_generation.pages import urls_of
from question_generation.records import Event
from question_generation.selection import TARGETS

GOVINFO = "https://www.govinfo.gov/content/pkg"
WIDGETS = [f"{GOVINFO}/FR-2026-11-20/html/2026-20001.htm", f"{GOVINFO}/FR-2026-11-20/html/2026-20002.htm"]
PIPE = [
    f"{GOVINFO}/FR-2026-11-12/html/2026-20003.htm",
    f"{GOVINFO}/FR-2026-10-12/html/2026-20005.htm",
    f"{GOVINFO}/FR-2026-10-02/html/2026-20006.htm",
]
ARXIV_FEED = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>An Invented Method</title>
<link href="https://arxiv.org/abs/2611.00001v1"/><published>2026-11-20T00:00:00Z</published></entry></feed>"""


def serve(body: bytes) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)))


def trade(wanted: Callable[[int], bool]) -> list[Event]:
    with serve(fixture_bytes("federal_register_trade.json")) as c:
        return deep_feeds.trade_rates(c, "gov/legal", "trade", wanted)


def test_a_paper_is_read_at_its_full_text_not_its_abstract() -> None:
    with serve(ARXIV_FEED) as c:
        papers = deep_feeds.arxiv_full_text(c, "academic/research", "arxiv_full_text")
    assert {(p["url"], p["recipe"]) for p in papers} == {("https://arxiv.org/html/2611.00001v1", "full_text")}


def test_a_rule_is_taken_when_it_is_long_enough_for_a_table_and_short_enough_to_read_whole() -> None:
    with serve(fixture_bytes("federal_register_rules.json")) as c:
        got = deep_feeds.rule_details(c, "gov/legal", "rules")
    assert [(e["title"], e["recipe"], urls_of(e)) for e in got] == [
        ("Schedule of Invented Application Fees", "full_text", [f"{GOVINFO}/FR-2026-11-20/html/2026-30001.htm"])
    ]


def test_notices_that_set_rates_on_one_product_are_joined() -> None:
    assert [(e["recipe"], urls_of(e)) for e in trade(lambda n: n > 1)] == [("joined", WIDGETS), ("joined", PIPE)]


def test_pairs_and_larger_groups_go_to_different_modes() -> None:
    assert [urls_of(e) for e in trade(lambda n: n == 2)] == [WIDGETS]
    assert [urls_of(e) for e in trade(lambda n: n > 2)] == [PIPE]


def test_only_the_newest_notices_are_joined(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deep_feeds, "MAX_JOINED", 2)
    assert [urls_of(e) for e in trade(lambda n: n > 2)] == [PIPE[:2]]


@pytest.mark.parametrize("mode", deep_feeds.FEEDS_BY_MODE)
def test_every_category_a_deep_mode_asks_for_has_a_feed(mode: str) -> None:
    assert {f.category for f in deep_feeds.FEEDS_BY_MODE[mode]} == {category for _, category in TARGETS[mode]()}
