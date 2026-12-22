"""WebRouterEvidence: which provider errors end the run and which are one failed call, its retries, its keys and
where its searches go."""

from typing import Any

import httpx
import pytest

from fakes import RouterEvidence
from web_evals.clients.evidence import web_tools
from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.errors import EvidenceAuthError, EvidenceCallFailed, EvidenceRefused


@pytest.mark.parametrize("provider", ["nimble", "exa", "parallel"])
@pytest.mark.parametrize("status", [401, 402])
def test_auth_and_quota_are_fatal(provider: str, status: int, router_evidence: RouterEvidence) -> None:
    tools = router_evidence(provider, lambda r: httpx.Response(status, json={"error": "no"}))
    with pytest.raises(EvidenceAuthError, match=provider):
        tools.search("q")


def test_a_403_is_one_refused_call(router_evidence: RouterEvidence) -> None:
    tools = router_evidence("exa", lambda r: httpx.Response(403, json={"error": "no"}))
    with pytest.raises(EvidenceRefused, match="403"):
        tools.search("q")


@pytest.mark.usefixtures("no_backoff")
def test_transient_errors_are_retried_then_fail(router_evidence: RouterEvidence) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, json={"error": "busy"})

    tools = router_evidence("parallel", handler)
    with pytest.raises(EvidenceCallFailed, match="search failed") as failed:
        tools.search("q")
    assert len(calls) == web_tools._ATTEMPTS
    assert failed.value.__cause__ is not None  # the last attempt's failure


def test_an_unknown_provider_is_fatal() -> None:
    with pytest.raises(EvidenceAuthError, match="no evidence client for provider 'no-such-provider'"):
        WebRouterEvidence("no-such-provider")


def test_a_missing_key_is_fatal() -> None:
    with pytest.raises(EvidenceAuthError, match="Exa API key missing: set EXA_API_KEY"):
        WebRouterEvidence("exa")


def test_a_base_url_variable_moves_searches_with_page_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setattr("web_router.WebRouter", lambda provider, provider_config: built.append(provider_config))
    web_tools._new_router("exa")
    monkeypatch.setenv("EXA_BASE_URL", "http://127.0.0.1:9/")
    web_tools._new_router("exa")
    web_tools._new_router("nimble")
    assert built[0].get("exa", {}).get("base_url") is None
    assert built[1]["exa"]["base_url"] == "http://127.0.0.1:9"
    assert built[2]["nimble"] == web_tools._PROVIDER_CONFIG["nimble"]  # another provider's variable is not read


@pytest.mark.usefixtures("no_backoff")
@pytest.mark.parametrize("status", [401, 402])
def test_the_status_webrouter_read_decides(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """An SDK error with no response of its own: the status is WebRouter's reading of it."""
    from web_router.exceptions import ProviderError

    monkeypatch.setenv("EXA_API_KEY", "k")

    error = ProviderError("exa", "key refused", original=RuntimeError("key refused"))
    error.status_code = status

    class Router:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            raise error

    tools = WebRouterEvidence("exa", router=Router())  # type: ignore[arg-type]
    with pytest.raises(EvidenceAuthError, match=str(status)):
        tools.search("q")
