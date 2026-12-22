"""A host's ``Retry-After`` is waited out before the retry (capped), on model calls and web calls alike."""

from __future__ import annotations

from email.utils import formatdate
from time import time
from types import SimpleNamespace

import pytest

from fakes import FakeHTTP, FakeResponse, valar_reply
from web_evals.clients.common import RETRY_AFTER_CAP_S, backoff_s, retry_after_of, retry_after_s
from web_evals.clients.evidence.providers import PROVIDERS
from web_evals.clients.models.calls import converse
from web_evals.clients.models.valar_client import ValarClient


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Retry-After": "7"}, 7.0),
        ({"retry-after": "0.5"}, 0.5),
        ({}, None),
        (None, None),
        ({"Retry-After": "soon"}, None),
    ],
)
def test_retry_after_reads_seconds_in_any_header_case(headers: dict[str, str] | None, expected: float | None) -> None:
    assert retry_after_s(headers) == expected


def test_retry_after_reads_an_http_date() -> None:
    wait = retry_after_s({"Retry-After": formatdate(time() + 30, usegmt=True)})
    assert wait is not None
    assert 25 <= wait <= 31


def test_a_retry_after_in_the_past_waits_nothing() -> None:
    assert retry_after_s({"Retry-After": formatdate(time() - 30, usegmt=True)}) == 0.0


def test_the_wait_is_at_least_the_hosts_and_at_most_the_cap() -> None:
    assert backoff_s(1, 30.0, 20.0) == 20.0  # the backoff of a first retry is at most 1.5 s
    assert backoff_s(1, 30.0, 10_000.0) == RETRY_AFTER_CAP_S
    assert backoff_s(1, 30.0, None) <= 1.5


@pytest.mark.parametrize(
    "exc",
    [
        SimpleNamespace(response=SimpleNamespace(headers={"Retry-After": "9"})),  # httpx, requests, the OpenAI SDK
        SimpleNamespace(response=None, litellm_response_headers={"retry-after": "9"}),  # LiteLLM
        SimpleNamespace(response={"ResponseMetadata": {"HTTPHeaders": {"retry-after": "9"}}}),  # botocore
    ],
)
def test_retry_after_is_read_from_each_sdks_exception(exc: SimpleNamespace) -> None:
    error = RuntimeError()
    error.__dict__.update(vars(exc))
    assert retry_after_of(error) == 9.0


def test_retry_after_is_read_from_a_wrapped_exception() -> None:
    inner = RuntimeError()
    inner.response = SimpleNamespace(headers={"Retry-After": "4"})  # type: ignore[attr-defined]
    outer = RuntimeError()
    outer.original = inner  # type: ignore[attr-defined]  # WebRouter's ProviderError
    assert retry_after_of(outer) == 4.0
    assert retry_after_of(RuntimeError()) is None


def test_a_model_call_waits_the_hosts_retry_after(http: FakeHTTP, backoff_waits: list[float]) -> None:
    http.replies = [
        FakeResponse(429, {"error": "slow down"}, headers={"Retry-After": "12"}),
        valar_reply({"type": "text", "text": "ok"}),
    ]
    client = ValarClient(api_key="test-key", base_url="https://valar.test")
    converse([{"role": "user", "content": [{"text": "hi"}]}], client=client, model_id="valar:m", retries=2)
    assert backoff_waits == [12.0]


def test_a_page_read_waits_the_providers_retry_after(http: FakeHTTP, backoff_waits: list[float]) -> None:
    http.replies = [
        FakeResponse(503, {"error": "busy"}, headers={"Retry-After": "6"}),
        FakeResponse(200, {"results": [{"url": "https://a.test", "text": "page"}]}),
    ]
    PROVIDERS["exa"](api_key="k").fetch("https://a.test", page_chars=100)
    assert backoff_waits == [6.0]


def test_the_jittered_backoff_never_passes_its_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web_evals.clients.common.random.random", lambda: 0.999)
    assert backoff_s(10, 10.0) <= 10.0


def test_retry_tries_a_retryable_error_again_and_gives_up_on_the_others(backoff_waits: list[float]) -> None:
    from web_evals.clients.common import GaveUp, retry

    seen: list[int] = []

    def call(attempt: int) -> str:
        seen.append(attempt)
        if attempt < 3:
            raise ValueError("blip")
        return "ok"

    assert retry(call, catch=ValueError, attempts=3, retryable=lambda e: True, cap_s=1.0) == "ok"
    assert seen == [1, 2, 3] and len(backoff_waits) == 2

    with pytest.raises(GaveUp) as gave_up:
        retry(call, catch=ValueError, attempts=5, retryable=lambda e: False, cap_s=1.0)
    assert (gave_up.value.attempts, gave_up.value.exhausted) == (1, False)

    with pytest.raises(GaveUp) as gave_up:
        retry(lambda n: call(0), catch=ValueError, attempts=2, retryable=lambda e: True, cap_s=1.0)
    assert (gave_up.value.attempts, gave_up.value.exhausted) == (2, True)
    assert isinstance(gave_up.value.__cause__, ValueError)
