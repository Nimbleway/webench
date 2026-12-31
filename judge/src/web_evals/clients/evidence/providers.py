"""The evidence providers, one class each: how a search is asked and read, and the verifier's page reads.

Search goes through WebRouter (``web_tools.WebRouterEvidence``), which sends each provider's ``search_options`` and
reads each result's ``snippet``. Page reads go straight to the provider's REST API, so the verifier's two tools work
the same whichever provider serves them. A judge version lists its providers in ``evidence.search_providers``;
``evidence_keys.evidence_provider`` picks one per judged answer, so no single provider's index decides what counts as
verified.

Page reads use ``requests`` only, so they run unchanged on any host (no nimble_python / httpx dependency). API key
resolution: the one passed in, else the provider's ``key_env`` env var.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import requests

from web_evals.clients.common import PerThreadSession, env_host, env_key, retry_after_s
from web_evals.clients.evidence.retries import CallFailed, with_retries
from web_evals.errors import EvidenceAuthError, PageNotOpened

PAGE_WITHOUT_TEXT = "Fetched {url} but it had no readable text."
# The longest page Parallel is asked for by its excerpts; a longer one is asked for as full content.
_EXCERPTS_CHARS = 8_000


class EvidenceProvider(ABC):
    """One evidence provider. Safe to share across threads: each thread posts its page reads on its own ``requests``
    session. Sends its key as ``x-api-key`` unless a provider says otherwise (``_headers``)."""

    name: str
    key_env: str
    base_url_env: str
    default_base_url: str
    _session = PerThreadSession()

    def __init__(self, api_key: str | None = None, *, base_url: str | None = None, timeout_s: float = 60.0) -> None:
        self._key = api_key or env_key(self.key_env) or ""
        if not self._key:
            raise EvidenceAuthError(f"{self.name} API key missing: set {self.key_env}")
        self._base = base_url.rstrip("/") if base_url else self.base_url()
        self._timeout = timeout_s

    @classmethod
    def base_url(cls) -> str:
        """The host page reads go to: the ``base_url_env`` env var, else the provider's own."""
        return env_host(cls.base_url_env, cls.default_base_url)

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._key}

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        def attempt() -> dict[str, Any]:
            try:
                resp = self._session.post(
                    f"{self._base}{path}", json=payload, headers=self._headers(), timeout=self._timeout
                )
            except requests.RequestException as exc:
                raise CallFailed(None, last=f"{type(exc).__name__}: {exc}") from exc
            if resp.status_code >= 400:
                raise CallFailed(
                    resp.status_code,
                    detail=resp.text,
                    last=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    retry_after=retry_after_s(resp.headers),
                )
            # A 2xx that isn't a JSON object (a gateway's HTML page, an empty body) is a failed attempt, retried.
            try:
                data = resp.json()
            except ValueError as exc:
                raise CallFailed(None, last=f"HTTP {resp.status_code}: not JSON: {resp.text[:160]}") from exc
            if not isinstance(data, dict):
                raise CallFailed(None, last=f"HTTP {resp.status_code}: not a JSON object: {resp.text[:160]}")
            return data

        return with_retries(attempt, name=self.name, failure=f"{self.name} {path} failed")

    @abstractmethod
    def search_options(self, *, snippet_chars: int) -> dict[str, Any]:
        """What a WebRouter search sends beyond the query and result count."""

    @abstractmethod
    def snippet(self, result: dict[str, Any], *, snippet_chars: int) -> str:
        """A search result's text as the verifier reads it, at most ``snippet_chars`` long."""

    @abstractmethod
    def fetch(self, url: str, *, page_chars: int) -> str:
        """The page at ``url`` as the verifier reads it, cut to ``page_chars``.

        Raises:
            PageNotOpened: the page has no text, and the provider says that it could not open it.
        """


class NimbleProvider(EvidenceProvider):
    """Nimble: a search's description (or content) as the snippet; ``POST /v2/extract`` for a page, its main content
    as markdown."""

    name = "Nimble"
    key_env = "NIMBLE_API_KEY"
    base_url_env = "NIMBLE_BASE_URL"
    default_base_url = "https://sdk.nimbleway.com"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    def search_options(self, *, snippet_chars: int) -> dict[str, Any]:
        return {}

    def snippet(self, result: dict[str, Any], *, snippet_chars: int) -> str:
        return (result.get("description") or result.get("content") or "")[:snippet_chars]

    def fetch(self, url: str, *, page_chars: int) -> str:
        data = self._post("/v2/extract", {"url": url, "formats": ["markdown"], "markdown_backend": "main_content"})
        text = (data.get("data") or {}).get("markdown") or ""
        status, http_status = data.get("status") or "success", data.get("status_code")
        if not text.strip() and (status != "success" or (http_status or 0) >= 400):
            raise _not_opened(url, None if status == "success" else status, http_status)
        return _format_page(url, text, page_chars=page_chars)


class ExaProvider(EvidenceProvider):
    """Exa: a search asks for each result's text, no longer than the snippet; ``POST /contents`` for a page."""

    name = "Exa"
    key_env = "EXA_API_KEY"
    base_url_env = "EXA_BASE_URL"
    default_base_url = "https://api.exa.ai"

    def search_options(self, *, snippet_chars: int) -> dict[str, Any]:
        return {"provider_options": {"contents": {"text": {"maxCharacters": snippet_chars}}}}

    def snippet(self, result: dict[str, Any], *, snippet_chars: int) -> str:
        return (result.get("text") or "")[:snippet_chars]

    def fetch(self, url: str, *, page_chars: int) -> str:
        data = self._post("/contents", {"urls": [url], "text": {"maxCharacters": page_chars}})
        text = "\n\n".join((r.get("text") or "") for r in data.get("results") or [])
        errors = [s.get("error") or {} for s in data.get("statuses") or [] if s.get("status") == "error"]
        if errors and not text.strip():
            raise _not_opened(url, errors[0].get("tag"), errors[0].get("httpStatusCode"))
        return _format_page(url, text, page_chars=page_chars)


class ParallelProvider(EvidenceProvider):
    """Parallel: a search asks for no more excerpt text per result than the snippet shows; ``POST /v1/extract`` for a
    page."""

    name = "Parallel"
    key_env = "PARALLEL_API_KEY"
    base_url_env = "PARALLEL_BASE_URL"
    default_base_url = "https://api.parallel.ai"

    def search_options(self, *, snippet_chars: int) -> dict[str, Any]:
        return {
            "provider_options": {"advanced_settings": {"excerpt_settings": {"max_chars_per_result": snippet_chars}}}
        }

    def snippet(self, result: dict[str, Any], *, snippet_chars: int) -> str:
        return "\n".join(result.get("excerpts") or [])[:snippet_chars]

    def fetch(self, url: str, *, page_chars: int) -> str:
        # With no objective, the excerpts are the whole page (full_content stays empty unless asked for).
        request: dict[str, Any] = {"urls": [url]}
        if page_chars > _EXCERPTS_CHARS:
            request["advanced_settings"] = {"full_content": {"max_chars_per_result": page_chars}}
        data = self._post("/v1/extract", request)
        parts: list[Any] = [
            r.get("full_content") or "\n".join(r.get("excerpts") or []) for r in data.get("results") or []
        ]
        text = "\n\n".join(p for p in parts if p)
        errors = data.get("errors") or []
        if errors and not text.strip():
            raise _not_opened(url, errors[0].get("error_type"), errors[0].get("http_status_code"))
        return _format_page(url, text, page_chars=page_chars)


PROVIDERS: dict[str, type[EvidenceProvider]] = {
    "nimble": NimbleProvider,
    "exa": ExaProvider,
    "parallel": ParallelProvider,
}


def _format_page(url: str, markdown: str, *, page_chars: int) -> str:
    """A fetched page as the verifier reads it: its markdown, cut to the budget."""
    return markdown.strip()[:page_chars] or PAGE_WITHOUT_TEXT.format(url=url)


def _not_opened(url: str, reason: str | None, http_status: int | None) -> PageNotOpened:
    status = f" (HTTP {http_status})" if http_status else ""
    return PageNotOpened(f"could not open {url}: {reason or 'no reason given'}{status}")
