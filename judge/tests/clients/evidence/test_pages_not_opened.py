"""Page reads whose provider answered 200 and yet could not open the page, and the length each read asks for."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from fakes import COMP, REQ, V1, FakeHTTP, FakeResponse, RouterEvidence, gather, tool_reply
from web_evals.errors import PageNotOpened

URL = "https://a.example"
NO_TEXT = "Fetched https://a.example but it had no readable text."


def _no_search(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"results": []})


def _exa(text: str | None, status: dict[str, Any]) -> dict[str, Any]:
    results = [] if text is None else [{"url": URL, "text": text}]
    return {"results": results, "statuses": [{"id": URL, **status}]}


def _exa_error(**error: Any) -> dict[str, Any]:
    return {"status": "error", "error": error}


@pytest.mark.parametrize(
    ("provider", "reply", "says"),
    [
        (
            "exa",
            _exa(None, _exa_error(tag="CRAWL_TIMEOUT", httpStatusCode=408)),
            "could not open https://a.example: CRAWL_TIMEOUT (HTTP 408)",
        ),
        (
            "exa",
            _exa("", _exa_error(tag="CRAWL_NOT_FOUND", httpStatusCode=404)),
            "could not open https://a.example: CRAWL_NOT_FOUND (HTTP 404)",
        ),
        (
            "exa",
            _exa(None, _exa_error(httpStatusCode=403)),
            "could not open https://a.example: no reason given (HTTP 403)",
        ),
        (
            "parallel",
            {"results": [], "errors": [{"url": URL, "error_type": "fetch_error", "http_status_code": 500}]},
            "could not open https://a.example: fetch_error (HTTP 500)",
        ),
        (
            "parallel",
            {"results": [], "errors": [{"url": URL, "http_status_code": 502}]},
            "could not open https://a.example: no reason given (HTTP 502)",
        ),
        (
            "nimble",
            {"status": "blocked", "status_code": 403, "data": {"markdown": ""}},
            "could not open https://a.example: blocked (HTTP 403)",
        ),
        (
            "exa",
            _exa("\n\n", _exa_error(tag="CRAWL_TIMEOUT", httpStatusCode=408)),
            "could not open https://a.example: CRAWL_TIMEOUT (HTTP 408)",
        ),
        (
            "parallel",
            {
                "results": [{"url": URL, "full_content": None, "excerpts": [" ", "\u00a0\n"]}],
                "errors": [{"url": URL, "error_type": "fetch_error", "http_status_code": 500}],
            },
            "could not open https://a.example: fetch_error (HTTP 500)",
        ),
        (
            "nimble",
            {"status": "blocked", "status_code": 403, "data": {"markdown": " \t\r\n "}},
            "could not open https://a.example: blocked (HTTP 403)",
        ),
    ],
    ids=[
        "exa",
        "exa-empty-text",
        "exa-no-reason",
        "parallel",
        "parallel-no-reason",
        "nimble",
        "exa-whitespace",
        "parallel-whitespace",
        "nimble-whitespace",
    ],
)
def test_a_page_the_provider_could_not_open_is_an_error_with_its_reason(
    provider: str, reply: dict[str, Any], says: str, http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    with pytest.raises(PageNotOpened) as err:
        router_evidence(provider, _no_search).fetch(URL)
    assert says in str(err.value)
    assert len(http.posts) == 1


def test_a_nimble_page_that_is_not_a_success_was_not_opened_whatever_its_http_status(
    http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, {"status": "blocked", "data": {}}))
    with pytest.raises(PageNotOpened) as err:
        router_evidence("nimble", _no_search).fetch(URL)
    assert "could not open https://a.example: blocked" in str(err.value) and "None" not in str(err.value)


@pytest.mark.parametrize("text", ["", " \n"], ids=["no-text", "whitespace"])
@pytest.mark.parametrize("status_code", [400, 503])
def test_success_is_not_the_reason_a_nimble_page_could_not_be_opened(
    status_code: int, text: str, http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(
        FakeResponse(200, {"status": "success", "status_code": status_code, "data": {"markdown": text}})
    )
    with pytest.raises(PageNotOpened) as err:
        router_evidence("nimble", _no_search).fetch(URL)
    assert f"could not open https://a.example: no reason given (HTTP {status_code})" in str(err.value)
    assert "success" not in str(err.value)


@pytest.mark.parametrize(
    ("provider", "reply"),
    [
        ("exa", _exa("", {"status": "success"})),
        ("parallel", {"results": [{"url": URL, "full_content": None, "excerpts": []}], "errors": []}),
        ("nimble", {"status": "success", "status_code": 200, "data": {"markdown": ""}}),
        ("nimble", {"status": "success", "status_code": 399, "data": {"markdown": ""}}),
        ("nimble", {"data": {"markdown": ""}}),
        ("exa", _exa(" \n", {"status": "success"})),
        ("parallel", {"results": [{"url": URL, "full_content": " \n", "excerpts": []}], "errors": []}),
        ("nimble", {"status": "success", "status_code": 200, "data": {"markdown": " \n"}}),
    ],
    ids=[
        "exa",
        "parallel",
        "nimble",
        "nimble-399",
        "nimble-no-status",
        "exa-whitespace",
        "parallel-whitespace",
        "nimble-whitespace",
    ],
)
def test_a_page_that_opened_without_text_says_it_had_none(
    provider: str, reply: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    assert router_evidence(provider, _no_search).fetch(URL) == NO_TEXT


@pytest.mark.parametrize(
    ("provider", "reply"),
    [
        ("exa", _exa("the page", _exa_error(tag="CRAWL_TIMEOUT", httpStatusCode=408))),
        (
            "parallel",
            {
                "results": [{"url": URL, "full_content": None, "excerpts": ["the page"]}],
                "errors": [{"url": URL, "error_type": "fetch_error", "http_status_code": 500}],
            },
        ),
        ("nimble", {"status": "blocked", "status_code": 403, "data": {"markdown": "the page"}}),
    ],
    ids=["exa", "parallel", "nimble"],
)
def test_a_page_with_text_reads_as_its_text_whatever_the_provider_says_of_it(
    provider: str, reply: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    assert router_evidence(provider, _no_search).fetch(URL) == "the page"


@pytest.mark.parametrize(
    ("provider", "page_chars", "body"),
    [
        ("exa", 8_000, {"urls": [URL], "text": {"maxCharacters": 8000}}),
        ("exa", 1_000_000, {"urls": [URL], "text": {"maxCharacters": 1000000}}),
        ("parallel", 8_000, {"urls": [URL]}),
        (
            "parallel",
            8_001,
            {"urls": [URL], "advanced_settings": {"full_content": {"max_chars_per_result": 8001}}},
        ),
        (
            "parallel",
            1_000_000,
            {"urls": [URL], "advanced_settings": {"full_content": {"max_chars_per_result": 1000000}}},
        ),
        ("nimble", 1_000_000, {"url": URL, "formats": ["markdown"], "markdown_backend": "main_content"}),
    ],
)
def test_a_page_read_asks_the_provider_for_the_length_it_needs(
    provider: str, page_chars: int, body: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, {"results": [{"text": "p", "excerpts": ["p"]}], "data": {"markdown": "p"}}))
    router_evidence(provider, _no_search).fetch(URL, page_chars=page_chars)
    assert [post["json"] for post in http.posts] == [body]


@pytest.mark.parametrize(
    ("provider", "reply"),
    [
        ("exa", _exa(None, _exa_error(tag="CRAWL_TIMEOUT", httpStatusCode=408))),
        ("parallel", {"results": [], "errors": [{"error_type": "fetch_error", "http_status_code": 500}]}),
        ("nimble", {"status": "blocked", "status_code": 403, "data": {"markdown": ""}}),
    ],
    ids=["exa", "parallel", "nimble"],
)
def test_v1_reads_a_page_that_would_not_open_as_one_without_text(
    provider: str, reply: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    verified = {
        "claims": [{"claim": "c", "verdict": "supported", "evidence_url": URL}],
        "citation_checks": [{"url": URL, "claim": "c", "supports": True}],
        "summary": "ok",
    }
    replies = [REQ, COMP, tool_reply("fetch_page", {"url": URL}), verified]
    tools = router_evidence(provider, _no_search)
    report, sent = gather(replies, answer=f"A, see {URL}.", tools=tools, version=V1)
    [block] = sent[-1]["messages"][-1]["content"]
    assert block["toolResult"]["content"] == [{"text": f"<tool_result>\n{NO_TEXT}\n</tool_result>"}]
    [claim], [citation] = report.verification.claims, report.verification.citation_checks
    assert (report.tool_errors, claim.verdict, citation.supports) == (0, "supported", True)
