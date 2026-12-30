"""The direct Firecrawl search sends and reads what the pinned WebRouter's Firecrawl backend does, offline."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
from web_router.registry import get_provider_class
from web_router.types import SearchRequest

from tests.vendor_fakes import FakeHttpResponse, FakeRouter, price_for
from webench.config import VendorConfig
from webench.vendors import SearchResult, search_vendor
from webench.vendors.direct import firecrawl
from webench.vendors.errors import classify_failure

FIRECRAWL = VendorConfig(vendor="firecrawl", tool="search", tier="base", params={"max_results": 10})
LONG_DESCRIPTION = "word " * 300
V2_BODY = {
    "success": True,
    "data": {
        "web": [
            {"url": "https://f.com/1", "title": "F1", "description": "fd1", "position": 1},
            {"url": "https://f.com/2", "title": "F2", "description": LONG_DESCRIPTION, "position": 2},
            {"title": "no url", "description": "dropped", "position": 3},
        ]
    },
    "id": "search-1",
    "creditsUsed": 2,
}
V1_BODY = {"success": True, "data": [{"url": "https://f.com/1", "title": "F1", "description": "fd1"}]}


@dataclass
class RecordingHttp:
    response: FakeHttpResponse
    posts: list[tuple[str, Any, Mapping[str, str] | None]] = field(default_factory=list)

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> FakeHttpResponse:
        raise AssertionError("Firecrawl search is a POST")

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> FakeHttpResponse:
        self.posts.append((url, json, headers))
        return self.response


async def searched(body: Any, status: int = 200) -> tuple[Any, RecordingHttp]:
    http = RecordingHttp(FakeHttpResponse(status, body))
    out = await search_vendor(
        FIRECRAWL, "Who won?", router=FakeRouter(), http=http, price_for=price_for, results_as="page_starts"
    )
    return out, http


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")


async def test_search_posts_the_query_and_limit_to_v2_with_the_key() -> None:
    out, http = await searched(V2_BODY)
    assert http.posts == [
        (
            "https://api.firecrawl.dev/v2/search",
            {"query": "Who won?", "limit": 10},
            {"Authorization": "Bearer fc-test-key"},
        )
    ]
    assert "fc-test-key" not in out.model_dump_json()


async def test_search_reads_web_results_with_a_url_and_keeps_the_reply_as_raw() -> None:
    out, _ = await searched(V2_BODY)
    assert out.results == [
        SearchResult(title="F1", url="https://f.com/1", content="fd1"),
        SearchResult(title="F2", url="https://f.com/2", content=LONG_DESCRIPTION),
    ]
    assert out.raw == V2_BODY


def test_request_is_the_pinned_webrouter_backends_default_request() -> None:
    provider: Any = get_provider_class("firecrawl")(api_key="unused")
    assert provider.base_url + provider.search_path == firecrawl.SEARCH_URL
    for max_results in (10, 250):
        request = SearchRequest(query="Who won?", max_results=max_results)
        assert provider._build_payload(request) == firecrawl.body("Who won?", max_results)


def test_results_are_the_pinned_webrouter_backends_default_results() -> None:
    provider: Any = get_provider_class("firecrawl")(api_key="unused")
    routed = provider._to_response(SearchRequest(query="Who won?", max_results=10), V2_BODY).results
    read = firecrawl.results(V2_BODY)
    assert [(r.title, r.url, r.content) for r in routed] == [(r.title, r.url, r.content) for r in read]


@pytest.mark.parametrize(
    ("body", "said"),
    [
        (V1_BODY, "without a data object"),
        ({"success": True}, "without a data object"),
        ({"success": False, "error": "Invalid query"}, "Invalid query"),
        (["not", "an", "object"], "without a JSON object"),
    ],
    ids=["v1-shaped", "no-data", "refused", "not-an-object"],
)
async def test_a_reply_that_isnt_a_v2_result_fails_as_the_vendors_instead_of_reading_as_no_results(
    body: Any, said: str
) -> None:
    with pytest.raises(firecrawl.FirecrawlRefused, match=said) as err:
        await searched(body)
    failure = classify_failure(err.value)
    assert (failure.error_class, failure.kind) == ("vendor", "transport")


async def test_a_refusal_for_credit_is_ours() -> None:
    with pytest.raises(firecrawl.FirecrawlRefused) as err:
        await searched({"success": False, "error": "Insufficient credits to perform this request"})
    assert classify_failure(err.value).kind == "credit"


async def test_a_search_that_found_no_pages_has_no_results() -> None:
    out, _ = await searched({"success": True, "data": {}})
    assert out.results == []


async def test_a_gone_endpoint_raises() -> None:
    with pytest.raises(RuntimeError, match="HTTP 410"):
        await searched({"error": "v1 is shut down"}, status=410)
