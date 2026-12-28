"""Page reads that brought no words: a page the provider could not open is an error with the provider's reason, also
when only whitespace came as its text."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from fakes import FakeHTTP, FakeResponse, RouterEvidence
from web_evals.errors import PageNotOpened

URL = "https://a.example"
NO_TEXT = "Fetched https://a.example but it had no readable text."


def _no_search(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"results": []})


def _exa(text: str, status: dict[str, Any]) -> dict[str, Any]:
    return {"results": [{"url": URL, "text": text}], "statuses": [{"id": URL, **status}]}


def _parallel(text: str | None, excerpts: list[str], errors: list[dict[str, Any]]) -> dict[str, Any]:
    return {"results": [{"url": URL, "full_content": text, "excerpts": excerpts}], "errors": errors}


def _nimble(text: str, **status: Any) -> dict[str, Any]:
    return {**status, "data": {"markdown": text}}


EXA_ERROR = {"status": "error", "error": {"tag": "CRAWL_TIMEOUT", "httpStatusCode": 408}}
PARALLEL_ERROR = {"url": URL, "error_type": "fetch_error", "http_status_code": 500}


@pytest.mark.parametrize("blank", [" ", "\n\n", " \t\r\n ", "\u00a0\n"], ids=["space", "lines", "mixed", "no-break"])
@pytest.mark.parametrize("provider", ["exa", "parallel", "parallel-excerpts", "nimble"])
def test_a_page_that_could_not_be_opened_and_came_as_whitespace_is_an_error_with_its_reason(
    provider: str, blank: str, http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    reply, says = {
        "exa": (_exa(blank, EXA_ERROR), "CRAWL_TIMEOUT (HTTP 408)"),
        "parallel": (_parallel(blank, [], [PARALLEL_ERROR]), "fetch_error (HTTP 500)"),
        "parallel-excerpts": (_parallel(None, [blank, blank], [PARALLEL_ERROR]), "fetch_error (HTTP 500)"),
        "nimble": (_nimble(blank, status="blocked", status_code=403), "blocked (HTTP 403)"),
    }[provider]
    http.replies.append(FakeResponse(200, reply))
    with pytest.raises(PageNotOpened) as err:
        router_evidence(provider.removesuffix("-excerpts"), _no_search).fetch(URL)
    assert f"could not open https://a.example: {says}" in str(err.value)
    assert len(http.posts) == 1


@pytest.mark.parametrize(
    ("provider", "reply"),
    [
        ("exa", _exa(" \n", {"status": "success"})),
        ("parallel", _parallel(" \n", [], [])),
        ("nimble", _nimble(" \n", status="success", status_code=200)),
    ],
    ids=["exa", "parallel", "nimble"],
)
def test_a_page_that_opened_and_came_as_whitespace_is_one_without_text(
    provider: str, reply: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    assert router_evidence(provider, _no_search).fetch(URL) == NO_TEXT


@pytest.mark.parametrize("text", ["", " \n"], ids=["no-text", "whitespace"])
@pytest.mark.parametrize("status_code", [400, 404, 503])
def test_success_is_not_the_reason_a_nimble_page_could_not_be_opened(
    status_code: int, text: str, http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, _nimble(text, status="success", status_code=status_code)))
    with pytest.raises(PageNotOpened) as err:
        router_evidence("nimble", _no_search).fetch(URL)
    assert f"could not open https://a.example: no reason given (HTTP {status_code})" in str(err.value)
    assert "success" not in str(err.value)


def test_a_nimble_page_with_an_http_status_below_400_opened(http: FakeHTTP, router_evidence: RouterEvidence) -> None:
    http.replies.append(FakeResponse(200, _nimble("", status="success", status_code=399)))
    assert router_evidence("nimble", _no_search).fetch(URL) == NO_TEXT
