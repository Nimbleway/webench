"""Exa's own research agent (``POST /agent/runs``, exa.ai/docs/reference/agent-api), which WebRouter doesn't serve.

It stands in for WebRouter's ``submit_research``, so the run is recorded, timed, bounded and priced as every other
research job is. It moves to WebRouter once WebRouter serves it.
"""

import asyncio
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from webench.models import CostSource
from webench.vendors.errors import VendorFailure
from webench.vendors.ports import HttpClient

KEY = "EXA_API_KEY"
RUNS_URL = "https://api.exa.ai/agent/runs"
ENDED = frozenset({"completed", "failed", "cancelled"})

# WebRouter's own rhythm for research jobs, so that a time measured here compares with one measured through it.
POLL_INTERVAL_S = 2.0
POLL_BACKOFF = 1.5
POLL_MAX_INTERVAL_S = 15.0


class ExaRunEnded(Exception):
    """A run Exa ended without an answer (``failed`` or ``cancelled``): reading it again changes nothing."""


@dataclass(frozen=True)
class Source:
    url: str


@dataclass(frozen=True)
class AgentAnswer:
    """A completed run, with the fields ``webrouter.research_output`` reads."""

    answer: str
    structured: Any
    citations: list[Source]
    raw: dict[str, Any]
    request_id: str
    cost_usd: float | None
    elapsed_s: float
    cost_source: CostSource = "reported"


@dataclass(frozen=True)
class AgentRun:
    """A started run, as a ``ResearchJob``. A failed read leaves it running at Exa, so ``aresult`` can be called
    again; ``started`` keeps the whole wait in its time."""

    job_id: str
    started: float
    http: HttpClient
    headers: Mapping[str, str]

    async def aresult(self, *, timeout: float | None = None) -> AgentAnswer:
        """Wait for the run to end; ExaRunEnded when it ends without an answer. Each source is named once."""
        async with asyncio.timeout(timeout):
            run = await self._ended()
        if run["status"] != "completed":
            raise ExaRunEnded(f"Exa's run {self.job_id} ended {run['status']}: {run.get('error')}")
        output = run.get("output") or {}
        cited = [source for found in output.get("grounding") or [] for source in found.get("citations") or []]
        return AgentAnswer(
            answer=output.get("text") or "",
            structured=output.get("structured"),
            citations=[Source(url) for url in dict.fromkeys(source["url"] for source in cited if source.get("url"))],
            raw=run,
            request_id=self.job_id,
            cost_usd=(run.get("costDollars") or {}).get("total"),
            elapsed_s=time.monotonic() - self.started,
        )

    async def _ended(self) -> dict[str, Any]:
        wait_s = POLL_INTERVAL_S
        while (run := await self._read())["status"] not in ENDED:
            await asyncio.sleep(wait_s)
            wait_s = min(wait_s * POLL_BACKOFF, POLL_MAX_INTERVAL_S)
        return run

    async def _read(self) -> dict[str, Any]:
        response = await self.http.get(f"{RUNS_URL}/{self.job_id}", headers=self.headers)
        response.raise_for_status()
        run: dict[str, Any] = response.json()
        return run


@dataclass(frozen=True)
class ExaAgent:
    http: HttpClient

    async def submit_research(self, query: str, *, provider: str, **params: Any) -> AgentRun:
        """Start one run with the config's ``effort``; every other option stays at Exa's default."""
        if not (key := os.environ.get(KEY)):
            raise VendorFailure("ours", "config", message=f"{provider}: {KEY} isn't set")
        headers = MappingProxyType({"x-api-key": key})
        started = time.monotonic()
        response = await self.http.post(RUNS_URL, json={"query": query, "effort": params["effort"]}, headers=headers)
        response.raise_for_status()
        return AgentRun(job_id=response.json()["id"], started=started, http=self.http, headers=headers)
