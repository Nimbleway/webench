"""The URL rules the verifier's report is checked with."""

import pytest

from web_evals.scoring.evidence.verdicts import url_key, urls_in


@pytest.mark.parametrize(
    ("text", "urls"),
    [
        (
            "See https://en.wikipedia.org/wiki/Python_(programming_language) for more.",
            {"en.wikipedia.org/wiki/Python_(programming_language)"},
        ),
        ("(see https://a.example/x).", {"a.example/x"}),
        ("[the page](https://a.example/x)", {"a.example/x"}),
        ("https://en.wikipedia.org/wiki/Mercury_(planet)), and", {"en.wikipedia.org/wiki/Mercury_(planet)"}),
        ('{"url": "https:\\/\\/www.a.example\\/x\\/"}', {"a.example/x"}),
        ("Two: https://a.example/1, https://b.example/2!", {"a.example/1", "b.example/2"}),
    ],
)
def test_urls_in_text(text: str, urls: set[str]) -> None:
    assert urls_in(text) == urls


def test_a_url_with_parentheses_matches_its_own_key() -> None:
    url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert urls_in(f"cited: {url}") == {url_key(url)}


def test_url_key_lowercases_the_host_only() -> None:
    assert url_key("HTTPS://WWW.X.com/A?id=AbC#frag") == "x.com/A?id=AbC"
    assert url_key("https://x.com/A?id=AbC") != url_key("https://x.com/a?id=abc")
    assert url_key("https://X.com?q=Z") == "x.com?q=Z"
