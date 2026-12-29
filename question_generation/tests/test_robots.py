"""What a robots.txt lets the generator read: the rules of RFC 9309, on made-up sites."""

import time

import httpx
import pytest

from question_generation.robots import Robots, parse, read

SITE = "https://example.com"


@pytest.mark.parametrize(
    ("text", "path", "allowed"),
    [
        ("", "/news", True),
        ("User-agent: *\nDisallow:", "/news", True),
        ("User-agent: *\nDisallow: /", "/", False),
        ("User-agent: *\nDisallow: /private", "/news", True),
        ("User-agent: *\nDisallow: /private", "/private/page", False),
        ("User-agent: *\nDisallow: /p\nAllow: /p/open", "/p/open/1", True),
        ("User-agent: *\nAllow: /p/open\nDisallow: /p", "/p/other", False),
        ("User-agent: *\nDisallow: /page\nAllow: /page", "/page", True),
        ("User-agent: *\nDisallow: /*.pdf$", "/files/report.pdf", False),
        ("User-agent: *\nDisallow: /*.pdf$", "/files/report.pdf.html", True),
        ("User-agent: *\nDisallow: /*?print=", "/news?print=1", False),
        ("User-agent: *\nDisallow: /a.c", "/abc", True),
        ("User-agent: *\nDisallow: /caf%C3%A9", "/café/menu", False),
        ("User-agent: *\nDisallow: /café", "/caf%C3%A9/menu", False),
        ("User-agent: *\nDisallow: /price%24", "/price$/list", False),
        ("User-agent: *\nDisallow: /a%2A", "/abc", True),
        ("User-agent: *\nDisallow: /*/print/*.pdf$", "/a/print/b.pdf/c.pdf", False),
        ("User-agent: *\nDisallow: /page$", "/page/page", True),
        ("User-agent: *\nDisallow: /page*", "/page", False),
        ("User-agent: other\nDisallow: /", "/news", True),
        ("User-agent: WebBenchResearch\nDisallow: /\n\nUser-agent: *\nAllow: /", "/news", False),
        ("User-agent: webbenchresearch\nAllow: /\n\nUser-agent: *\nDisallow: /", "/news", True),
        ("User-agent: WebBenchResearch/0.1\nDisallow: /\n\nUser-agent: *\nAllow: /", "/news", False),
        ("User-agent: other\nUser-agent: *\nDisallow: /", "/news", False),
        ("User-agent: *\nUser-agent: other\nDisallow: /", "/news", False),
        ("User-agent: *\nDisallow: /a\n\nUser-agent: *\nDisallow: /b", "/a", False),
        ("\ufeffUSER-AGENT: * # everybody\ndisallow: /news # all of it", "/news", False),
        ("Disallow: /\nUser-agent: *\nAllow: /", "/news", True),
        ("User-agent: *\nCrawl-delay: 5\nSitemap: https://example.com/map\nDisallow: /news", "/news", False),
    ],
)
def test_the_longest_rule_of_our_group_decides(text: str, path: str, allowed: bool) -> None:
    assert parse(text).allows(SITE + path) is allowed


def test_a_pattern_full_of_stars_is_read_at_once() -> None:
    robots = parse("User-agent: *\nDisallow: /" + "*a" * 200 + "b")
    started = time.perf_counter()
    assert robots.allows(SITE + "/" + "a" * 2000)
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("User-agent: *\nDisallow: /a", 0),
        ("User-agent: *\nCrawl-delay: 2.5", 2.5),
        ("User-agent: *\nCrawl-delay: 120", 120),
        ("User-agent: other\nCrawl-delay: 9\n\nUser-agent: *\nCrawl-delay: 3", 3),
        ("User-agent: *\nCrawl-delay: 2\n\nUser-agent: *\nCrawl-delay: 7", 7),
        ("User-agent: *\nCrawl-delay: soon", 0),
        ("User-agent: *\nCrawl-delay: -4", 0),
        ("User-agent: *\nCrawl-delay: nan", 0),
    ],
)
def test_a_site_says_how_long_to_wait_between_pages(text: str, seconds: float) -> None:
    assert parse(text).delay_s == seconds


@pytest.mark.parametrize(
    ("status", "allowed"),
    [(200, True), (404, True), (410, True), (401, False), (403, False), (429, False), (500, False), (503, False)],
)
def test_a_site_whose_rules_cannot_be_read_is_left_alone_unless_it_has_none(status: int, allowed: bool) -> None:
    assert read(httpx.Response(status, text="")).allows(SITE + "/news") is allowed


def test_a_site_without_rules_is_open() -> None:
    assert Robots().allows(SITE) and Robots().delay_s == 0
