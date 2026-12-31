"""One vendor call, one ``VendorOutput`` shape, and every failure classified."""

import json

import httpx
import pytest
from pydantic import ValidationError

from tests.vendor_fakes import (
    EXA_HIGH,
    JINA,
    JINA_BODY,
    PARALLEL_RESEARCH_LOW,
    FakeHttp,
    FakeHttpResponse,
    FakeProviderError,
    FakeRouter,
    price_for,
    research_response,
    search_response,
)
from webench.config import VendorConfig
from webench.vendors import SearchResult, VendorOutput, search_vendor, webrouter
from webench.vendors.errors import classify_failure, fails_one_request_only, is_out_of_credit


def _http() -> FakeHttp:
    return FakeHttp(FakeHttpResponse(200, JINA_BODY))


async def test_webrouter_search_maps_output() -> None:
    router = FakeRouter(search_returns=search_response())
    out = await search_vendor(
        EXA_HIGH, "Who won?", router=router, http=_http(), price_for=price_for, results_as="page_starts"
    )
    assert out == VendorOutput(
        vendor="exa",
        tool="search",
        results=[
            SearchResult(title="T1", url="https://e.com/1", content="c1"),
            SearchResult(title="T2", url="https://e.com/2", content="c2"),
        ],
        response=None,
        citations=[],
        raw={"ok": True},
        cost_usd=0.005,
        cost_source="reported",
        latency_s=0.42,
        request_id="req-1",
    )
    assert router.calls == [
        ("search", "Who won?", {"provider": "exa", "max_results": 10, "search_depth": "fast", "effort": "high"})
    ]


async def test_webrouter_search_no_results_is_not_an_error() -> None:
    router = FakeRouter(search_returns=search_response(n=0))
    out = await search_vendor(
        EXA_HIGH, "Who won?", router=router, http=_http(), price_for=price_for, results_as="page_starts"
    )
    assert out.results == []


async def test_webrouter_research_maps_output() -> None:
    router = FakeRouter(research_returns=research_response())
    _, job = await webrouter.submit_research(PARALLEL_RESEARCH_LOW, "q", router, PARALLEL_RESEARCH_LOW.params)
    out = await webrouter.research_result(PARALLEL_RESEARCH_LOW, job, PARALLEL_RESEARCH_LOW.params)
    assert out == VendorOutput(
        vendor="parallel",
        tool="research",
        results=[],
        response="It was X.",
        citations=["https://a.com"],
        raw={"run": 1},
        cost_usd=0.1,
        cost_source="reported",
        latency_s=12.5,
        request_id="r-9",
    )
    assert router.calls == [
        ("submit_research", "q", {"provider": "parallel", "effort": "low"}),
        ("aresult", job.job_id, {"timeout": 1800}),
    ]


async def test_direct_search_estimated_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JINA_API_KEY", "jina-test-key")
    router, http = FakeRouter(), _http()
    out = await search_vendor(JINA, "Who won?", router=router, http=http, price_for=price_for, results_as="page_starts")
    assert out.results == [SearchResult(title="J1", url="https://j.com/1", content="jd1")]
    assert (out.cost_usd, out.cost_source, out.raw) == (0.002, "estimated", JINA_BODY)
    assert router.calls == []
    assert http.requests == [("GET", "https://s.jina.ai/?q=Who+won%3F")]
    assert "jina-test-key" not in out.model_dump_json()


async def test_direct_search_costs_the_configs_own_price_when_it_has_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JINA_API_KEY", "jina-test-key")
    priced = JINA.model_copy(update={"price_usd": 0.0005})
    out = await search_vendor(
        priced, "Who won?", router=FakeRouter(), http=_http(), price_for=price_for, results_as="page_starts"
    )
    assert (out.cost_usd, out.cost_source) == (0.0005, "estimated")


def test_classify_402_is_ours_credit() -> None:
    f = classify_failure(FakeProviderError("Payment Required", kind="rate_limit", status_code=402))
    assert (f.error_class, f.kind, f.status_code) == ("ours", "credit", 402)


def _validation_error() -> ValidationError:
    try:
        VendorConfig.model_validate({"vendor": "exa"})
    except ValidationError as e:
        return e
    raise AssertionError("expected a ValidationError")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (FakeProviderError("x", kind="rate_limit", status_code=402), ("ours", "credit")),
        (FakeProviderError("insufficient credit on account", kind="upstream"), ("ours", "credit")),
        (FakeProviderError("INSUFFICIENT_FUNDS", kind="bad_request"), ("ours", "credit")),
        (FakeProviderError("monthly credits limit reached", kind="rate_limit", status_code=429), ("ours", "credit")),
        (FakeProviderError("bad key", kind="auth", status_code=401), ("ours", "auth")),
        (FakeProviderError("unknown param", kind="bad_request", status_code=400), ("ours", "config")),
        (FakeProviderError("no key in env", kind="local"), ("ours", "config")),
        (FakeProviderError("slow down", kind="rate_limit", status_code=429), ("retryable", "rate_limit")),
        (FakeProviderError("took too long", kind="timeout"), ("retryable", "timeout")),
        (FakeProviderError("bad gateway", kind="upstream", status_code=502), ("retryable", "upstream")),
        (FakeProviderError("gone", kind="not_found", status_code=404), ("vendor", "not_found")),
        (FakeProviderError("site blocked", kind="target"), ("vendor", "target")),
        (_validation_error(), ("ours", "config")),
        (RuntimeError("connection reset"), ("vendor", "transport")),
        (FakeProviderError("odd", kind=None), ("vendor", "transport")),
        (httpx.ReadTimeout("read timed out"), ("retryable", "timeout")),
        (httpx.ConnectTimeout("connect timed out"), ("retryable", "timeout")),
        (httpx.ConnectError("connection refused"), ("retryable", "upstream")),
        (httpx.RemoteProtocolError("server disconnected"), ("retryable", "upstream")),
        (json.JSONDecodeError("Expecting value", "", 0), ("retryable", "upstream")),
        (TimeoutError(), ("retryable", "timeout")),
    ],
    ids=[
        "402",
        "insufficient-credit",
        "insufficient-funds",
        "credits-limit",
        "auth",
        "bad_request",
        "local",
        "rate_limit",
        "timeout",
        "upstream",
        "not_found",
        "target",
        "validation",
        "unknown",
        "no-kind",
        "httpx-read-timeout",
        "httpx-connect-timeout",
        "httpx-connect-error",
        "httpx-disconnected",
        "not-json",
        "timeout-error",
    ],
)
def test_classify_table(exc: BaseException, expected: tuple[str, str]) -> None:
    f = classify_failure(exc)
    assert (f.error_class, f.kind) == expected


def test_classify_keeps_retry_after() -> None:
    f = classify_failure(FakeProviderError("slow down", kind="rate_limit", status_code=429, retry_after=3.0))
    assert (f.status_code, f.retry_after) == (429, 3.0)


@pytest.mark.parametrize(
    "text",
    ["HTTP 402 Payment Required", "billing_error: credit balance too low", "insufficient funds", "credits limit hit"],
)
def test_out_of_credit_text(text: str) -> None:
    assert is_out_of_credit(text)
    assert not is_out_of_credit("rate limited, retry in 3s")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Valar HTTP 400: invalid_request_error: prompt is too long: 6191596 tokens", True),
        ("litellm.BadRequestError: ContextWindowExceededError", True),
        ("Valar HTTP 413: request too large", True),
        ("Valar HTTP 400: invalid_request_error: Your credit balance is too low", False),
        ("Valar HTTP 401: authentication_error", False),
        ("Valar HTTP 400: invalid_request_error: model: nope-1 not found", False),
        ("A valar: model needs VALAR_API_KEY", False),
        ("Valar HTTP 500: overloaded", False),
        ("Valar HTTP 400: invalid_request_error: this model requires a ValarCode coding key", False),
        ("Valar HTTP 400: invalid_request_error: max_tokens must be less than 8192", False),
        ("litellm.BadRequestError: AnthropicException - bad request", False),
    ],
)
def test_fails_one_request_only(text: str, expected: bool) -> None:
    assert fails_one_request_only(text) is expected


def test_no_secret_in_failure() -> None:
    f = classify_failure(FakeProviderError("401 for key sk-exa-SECRET", kind="auth"), secrets=["sk-exa-SECRET"])
    assert "sk-exa-SECRET" not in f.message
    assert f.message == "401 for key ***"
