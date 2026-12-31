"""The parts of WebRouter and of an HTTP client the vendor calls use. Both are injected, so tests pass fakes and
these modules import neither WebRouter nor an HTTP library."""

from collections.abc import Mapping
from typing import Any, Protocol


class SubmitsResearch(Protocol):
    """Starts research jobs: WebRouter, or a vendor's own agent (``direct.exa_agent``)."""

    async def submit_research(self, query: str, *, provider: str, **params: Any) -> "ResearchJob": ...


class Router(SubmitsResearch, Protocol):
    """The part of ``web_router.AsyncWebRouter`` this package calls."""

    async def search(self, query: str, *, provider: str, **params: Any) -> Any: ...


class ResearchJob(Protocol):
    """``web_router.ResearchJob``: a submitted research run, awaited separately."""

    @property
    def job_id(self) -> str: ...

    async def aresult(self, *, timeout: float | None = None) -> Any: ...


class HttpResponse(Protocol):
    status_code: int

    def json(self) -> Any: ...

    def raise_for_status(self) -> Any: ...


class HttpClient(Protocol):
    """The part of ``httpx.AsyncClient`` the direct vendors use."""

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> HttpResponse: ...

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> HttpResponse: ...
