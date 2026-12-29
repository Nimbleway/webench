"""Fakes for piece 2: WebRouter, an HTTP client, litellm's completion. No network, no web_router or httpx import.

The record builders and the answer writer fake are ``fixtures``'."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tests.fixtures import FakeWriter, prompt
from webench.config import VendorConfig
from webench.models import ResultsAs
from webench.tools import CallContext

CONFIG_DATA = Path(__file__).parent / "data" / "configs"
VENDOR_CONFIGS = CONFIG_DATA / "vendor_configs.toml"
V2_RESEARCH = CONFIG_DATA / "suites" / "v2-research.toml"
PROMPT_SHA256 = "596a5ac88942ed30f51a250f1ebb06e4d46fccda22f436ef2534eab6a317e961"  # statics/answer_writer.v1.txt

EXA_HIGH = VendorConfig(
    vendor="exa", tool="search", tier="high", params={"max_results": 10, "search_depth": "fast", "effort": "high"}
)
PARALLEL_RESEARCH_LOW = VendorConfig(
    vendor="parallel", tool="research", tier="low", params={"effort": "low"}, timeout_s=1800
)
JINA = VendorConfig(vendor="jina", tool="search", tier="base", params={"max_results": 10})


ASKED_ON = date(2026, 11, 20)
SEARCH_PROMPT = prompt("q1", "search", text="Who won?", reference_date=ASKED_ON)
RESEARCH_PROMPT = prompt("q1", "research", text="Who won?", reference_date=ASKED_ON)


def search_response(n: int = 2) -> SimpleNamespace:
    """WebRouter's ``SearchResponse``, as far as piece 2 reads it."""
    results = [
        SimpleNamespace(title=f"T{i}", url=f"https://e.com/{i}", description=f"d{i}", content=f"c{i}")
        for i in range(1, n + 1)
    ]
    return SimpleNamespace(
        provider="exa",
        query="Who won?",
        results=results,
        answer=None,
        request_id="req-1",
        raw={"ok": True},
        elapsed_s=0.42,
        cost_usd=0.005,
        cost_source="reported",
    )


def research_response(answer: str | None = "It was X.") -> SimpleNamespace:
    """WebRouter's ``ResearchResponse``, as far as piece 2 reads it."""
    return SimpleNamespace(
        provider="parallel",
        query="q",
        answer=answer,
        structured=None,
        citations=[SimpleNamespace(url="https://a.com", title="A", snippet="")],
        request_id="r-9",
        raw={"run": 1},
        elapsed_s=12.5,
        cost_usd=0.1,
        cost_source="reported",
    )


@dataclass
class FakeRouter:
    search_returns: Any = None
    research_returns: Any = None
    raises: BaseException | None = None
    calls: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)

    async def search(self, query: str, *, provider: str, **params: Any) -> Any:
        self.calls.append(("search", query, {"provider": provider, **params}))
        if self.raises:
            raise self.raises
        return self.search_returns

    async def submit_research(self, query: str, *, provider: str, **params: Any) -> "FakeResearchJob":
        self.calls.append(("submit_research", query, {"provider": provider, **params}))
        if self.raises:
            raise self.raises
        return FakeResearchJob(job_id=f"job-{len(self.calls)}", returns=self.research_returns, waits=self.calls)


@dataclass
class FakeResearchJob:
    """A submitted research job: ``aresult`` returns the router's ``research_returns``."""

    job_id: str
    returns: Any
    waits: list[tuple[str, str, dict[str, Any]]]

    async def aresult(self, *, timeout: float | None = None) -> Any:
        self.waits.append(("aresult", self.job_id, {"timeout": timeout}))
        return self.returns


@dataclass
class FakeHttpResponse:
    status_code: int
    body: Any

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> Any:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")
        return self


@dataclass
class FakeHttp:
    """Answers every request with one canned response and records the requests."""

    response: FakeHttpResponse
    requests: list[tuple[str, str]] = field(default_factory=list)

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> FakeHttpResponse:
        self.requests.append(("GET", url))
        return self.response

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> FakeHttpResponse:
        self.requests.append(("POST", url))
        return self.response


@dataclass
class RoutedHttp:
    """Answers each GET by its URL (404 for any other) and records the URL and headers of every request."""

    routes: Mapping[str, FakeHttpResponse]
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> FakeHttpResponse:
        self.requests.append((url, dict(headers or {})))
        return self.routes.get(url, FakeHttpResponse(404, {"detail": "not found"}))

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> FakeHttpResponse:
        raise AssertionError(f"POST {url}: cost reconciling only reads")


JINA_BODY = {"data": [{"title": "J1", "url": "https://j.com/1", "content": "jc1", "description": "jd1"}]}


class FakeProviderError(Exception):
    """WebRouter's ``ProviderError`` shape: ``kind``, ``status_code``, ``retry_after``."""

    def __init__(
        self, message: str, *, kind: str | None = None, status_code: int | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after


class Retryable(Exception):
    pass


def completion_response(text: str = "The answer [https://e.com/1]", finish_reason: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=80),
    )


@dataclass
class FakeCompletion:
    """``litellm.acompletion``: raises the queued errors first, then returns ``response``."""

    errors: list[BaseException] = field(default_factory=list)
    response: Any = field(default_factory=completion_response)
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(
        self, *, model: str, temperature: float | None, max_tokens: int, messages: list[dict[str, str]], **route: Any
    ) -> Any:
        call = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages}
        self.calls.append({**call, **route})
        if self.errors:
            raise self.errors.pop(0)
        return self.response


def price_for(config: VendorConfig) -> float | None:
    return {("jina", "search"): 0.002}.get((config.vendor, config.tool))


def ctx(
    router: FakeRouter | None = None,
    http: FakeHttp | None = None,
    writer: FakeWriter | None = None,
    results_as: ResultsAs = "page_starts",
) -> CallContext:
    return CallContext(
        router=router or FakeRouter(),
        http=http or FakeHttp(FakeHttpResponse(200, JINA_BODY)),
        answer_writer=writer or FakeWriter(),
        price_for=price_for,
        secrets=("sk-exa-SECRET",),
        results_as=results_as,
    )
