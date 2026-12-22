"""The verifier's web tools for one evidence provider: search through WebRouter, page reads direct.

Search goes through ``web_router`` with the same requests the judge's own clients send, and its raw
response is rendered into the same text, so the verifier reads what it read before. What a search sends and how its
results read are the provider's (``providers``); page reads use the provider's own API until WebRouter's extract
covers every provider.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

from web_evals.clients.evidence.blocklist import SEARCH_WITHHELD, is_blocked
from web_evals.clients.evidence.providers import PROVIDERS
from web_evals.clients.evidence.retries import CallFailed, with_retries
from web_evals.errors import EvidenceAuthError

if TYPE_CHECKING:
    from web_router import WebRouter

_ATTEMPTS = 3
# Retries are ours (as the judge's own clients do them), so the Nimble SDK's are turned off.
_PROVIDER_CONFIG: dict[str, dict[str, Any]] = {"nimble": {"max_retries": 0, "timeout": 60.0}}


class WebRouterEvidence:
    """``EvidenceTools`` for ``provider``: one of the judge version's ``evidence.search_providers``.

    Safe to call from several threads: each thread searches through its own ``WebRouter`` (a ``router`` passed in
    is shared, so it must be thread-safe), and the page reader posts on a session per thread.
    """

    # Every evidence provider it can serve, by name.
    KNOWN_PROVIDERS: ClassVar[tuple[str, ...]] = tuple(sorted(PROVIDERS))

    def __init__(self, provider: str, *, router: WebRouter | None = None) -> None:
        if provider not in PROVIDERS:
            raise EvidenceAuthError(f"no evidence client for provider {provider!r}; known: {sorted(PROVIDERS)}")
        self.provider = provider
        self._shared_router = router
        self._local = threading.local()
        self._provider = PROVIDERS[provider]()

    @staticmethod
    def key_env(provider: str) -> str:
        """The environment variable ``provider``'s key is read from (a name, never a value)."""
        return PROVIDERS[provider].key_env

    @property
    def _router(self) -> WebRouter:
        router: WebRouter | None = getattr(self._local, "router", None)
        if router is None:
            router = self._local.router = self._shared_router or _new_router(self.provider)
        return router

    def search(self, query: str, *, max_results: int = 8, snippet_chars: int = 600) -> str:
        options = self._provider.search_options(snippet_chars=snippet_chars)
        # The verifier's ask, within what the evidence loop allows.
        raw = self._search(query, max_results=max(1, min(max_results, 10)), **options)
        return _rows(raw, max_results, lambda r: self._provider.snippet(r, snippet_chars=snippet_chars))

    def fetch(self, url: str, *, page_chars: int = 8_000) -> str:
        return self._provider.fetch(url, page_chars=page_chars)

    def _search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        from web_router.exceptions import ConfigurationError, ProviderError

        def attempt() -> dict[str, Any]:
            try:
                response = self._router.search(query, provider=self.provider, **kwargs)
            except ConfigurationError as exc:
                raise EvidenceAuthError(str(exc)) from exc
            except ProviderError as exc:
                # WebRouter has read the status and Retry-After from the SDK's error, whatever shape it has.
                raise CallFailed(
                    exc.status_code, detail=str(exc), last=str(exc)[:200], retry_after=exc.retry_after
                ) from exc
            raw = response.raw
            return raw if isinstance(raw, dict) else {}

        failure = f"{self.provider} search failed"
        return with_retries(attempt, name=self.provider, failure=failure, attempts=_ATTEMPTS)


def _new_router(provider: str) -> WebRouter:
    # Imported here: web_router's import costs every ``import web_evals`` about 0.1 s.
    from web_router import WebRouter

    # The provider's base-URL variable (``EXA_BASE_URL`` ...) moves its searches with its page reads; unset, WebRouter
    # keeps its own host.
    config = {**_PROVIDER_CONFIG, provider: {**_PROVIDER_CONFIG.get(provider, {})}}
    if os.environ.get(PROVIDERS[provider].base_url_env):
        config[provider]["base_url"] = PROVIDERS[provider].base_url()
    return WebRouter(provider, provider_config=config)


def _rows(raw: dict[str, Any], max_results: int, text: Callable[[dict[str, Any]], str]) -> str:
    """Search results as the verifier reads them: one line of title and URL, then the snippet. Results on the blocklist
    are dropped, and a last line says how many."""
    results = (raw.get("results") or [])[:max_results]
    kept = [r for r in results if not is_blocked(str(r.get("url") or ""))]
    rows = [f"- {r.get('title')} | {r.get('url')}\n  {text(r)}" for r in kept]
    if len(kept) < len(results):
        rows.append(SEARCH_WITHHELD.format(count=len(results) - len(kept)))
    return "\n".join(rows) or "No results."
