"""Each evidence provider: what its search sends and how its rows read, and its page reads."""

import threading
from typing import Any

import httpx
import pytest

from fakes import QUOTA, FakeHTTP, FakeResponse, RouterEvidence, recording
from web_evals.clients.evidence import providers
from web_evals.errors import EvidenceAuthError, EvidenceCallFailed, EvidenceRefused


def test_exa_search_sends_the_judges_request_and_renders_its_rows(router_evidence: RouterEvidence) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reply = {"results": [{"title": "T", "url": "https://a.example", "text": "x" * 900}]}
    tools = router_evidence("exa", recording(reply, sent))
    text = tools.search("q", max_results=8, snippet_chars=600)
    assert sent == [("/search", {"query": "q", "numResults": 8, "contents": {"text": {"maxCharacters": 600}}})]
    assert text == "- T | https://a.example\n  " + "x" * 600


def test_parallel_search_sends_the_judges_request_and_renders_its_rows(router_evidence: RouterEvidence) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reply = {"results": [{"title": f"T{i}", "url": f"https://{i}.example", "excerpts": ["a", "b"]} for i in range(12)]}
    tools = router_evidence("parallel", recording(reply, sent))
    text = tools.search("q", max_results=2, snippet_chars=600)
    asked = {"max_results": 2, "excerpt_settings": {"max_chars_per_result": 600}}
    assert sent == [
        ("/v1/search", {"objective": "q", "search_queries": ["q"], "mode": "fast", "advanced_settings": asked})
    ]
    assert text == "- T0 | https://0.example\n  a\nb\n- T1 | https://1.example\n  a\nb"


def test_nimble_search_sends_the_judges_request_and_renders_its_rows(router_evidence: RouterEvidence) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reply = {"results": [{"title": "T", "url": "https://a.example", "description": "snippet"}]}
    tools = router_evidence("nimble", recording(reply, sent))
    text = tools.search("q", max_results=20, snippet_chars=600)
    assert sent == [("/v2/search", {"query": "q", "max_results": 10})]
    assert text == "- T | https://a.example\n  snippet"


@pytest.mark.parametrize(
    ("provider", "reply", "url", "body", "header"),
    [
        (
            "nimble",
            {"data": {"markdown": "  page text  "}},
            "https://sdk.nimbleway.com/v2/extract",
            {"url": "https://a.example", "formats": ["markdown"], "markdown_backend": "main_content"},
            ("Authorization", "Bearer k"),
        ),
        (
            "exa",
            {"results": [{"text": "page"}, {"text": "text"}]},
            "https://api.exa.ai/contents",
            {"urls": ["https://a.example"], "text": {"maxCharacters": 8}},
            ("x-api-key", "k"),
        ),
        (
            "parallel",
            {"results": [{"full_content": None, "excerpts": ["page", "text"]}]},
            "https://api.parallel.ai/v1/extract",
            {"urls": ["https://a.example"]},
            ("x-api-key", "k"),
        ),
    ],
)
def test_page_reads_post_the_providers_own_request_and_render_its_text(
    provider: str, reply: dict[str, Any], url: str, body: dict[str, Any], header: tuple[str, str],
    http: FakeHTTP, router_evidence: RouterEvidence,
) -> None:  # fmt: skip
    tools = router_evidence(provider, lambda r: httpx.Response(200, json={"results": []}))
    http.replies.append(FakeResponse(200, reply))
    page = tools.fetch("https://a.example", page_chars=8)
    [post] = http.posts
    sent_url, sent_body, headers = post["url"], post["json"], post["headers"]
    assert (sent_url, sent_body) == (url, body)
    assert headers[header[0]] == header[1]
    assert page == {"nimble": "page tex", "exa": "page\n\nte", "parallel": "page\ntex"}[provider]


def test_a_page_with_no_text_says_so(http: FakeHTTP, router_evidence: RouterEvidence) -> None:
    tools = router_evidence("exa", lambda r: httpx.Response(200, json={"results": []}))
    http.replies.append(FakeResponse(200, {"results": []}))
    assert tools.fetch("https://a.example") == "Fetched https://a.example but it had no readable text."


def test_each_provider_declares_its_own_search() -> None:
    for provider in providers.PROVIDERS.values():
        assert "search_options" in vars(provider) and "snippet" in vars(provider), provider.__name__


@pytest.mark.parametrize("status", [401, 402])
def test_the_nimble_page_reader_treats_auth_and_quota_as_fatal(status: int, http: FakeHTTP) -> None:
    http.replies.append(FakeResponse(status, QUOTA))
    with pytest.raises(EvidenceAuthError):
        providers.NimbleProvider(api_key="k").fetch("https://example.com", page_chars=8_000)


@pytest.mark.parametrize("body", [None, QUOTA], ids=["empty", "quota"])
def test_the_nimble_page_reader_treats_a_403_as_one_refused_call(body: dict[str, Any] | None, http: FakeHTTP) -> None:
    http.replies.append(FakeResponse(403, body))
    with pytest.raises(EvidenceRefused) as err:
        providers.NimbleProvider(api_key="k").fetch("https://example.com/blocked", page_chars=8_000)
    assert not isinstance(err.value, EvidenceAuthError)


def test_page_readers_post_on_a_session_per_thread(http: FakeHTTP) -> None:
    http.reply = lambda url, body: FakeResponse(200, {"data": {"markdown": "page"}})
    client = providers.NimbleProvider(api_key="k")
    client.fetch("https://a.example", page_chars=8_000)
    client.fetch("https://b.example", page_chars=8_000)
    thread = threading.Thread(target=lambda: client.fetch("https://c.example", page_chars=8_000))
    thread.start()
    thread.join()
    here, again, there = (post["session"] for post in http.posts)
    assert here == again and there != here


class _Body(FakeResponse):
    """A 2xx whose body is ``text`` as it is: an HTML page, nothing, or JSON that isn't an object."""

    def __init__(self, text: str) -> None:
        super().__init__(200)
        self.text = text

    def json(self) -> Any:
        import json

        return json.loads(self.text)


@pytest.mark.usefixtures("no_backoff")
@pytest.mark.parametrize("text", ["<html>gateway</html>", "", "[1, 2]"])
def test_a_2xx_that_is_not_a_json_object_is_retried_then_fails(text: str, http: FakeHTTP) -> None:
    http.replies.extend([_Body(text), _Body(text), FakeResponse(200, {"data": {"markdown": "page"}})])
    assert providers.NimbleProvider(api_key="k").fetch("https://example.com", page_chars=8_000) == "page"
    http.replies.extend([_Body(text)] * 3)
    with pytest.raises(EvidenceCallFailed, match="not JSON|not a JSON object"):
        providers.NimbleProvider(api_key="k").fetch("https://example.com", page_chars=8_000)
