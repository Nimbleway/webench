"""Search and research through WebRouter OSS (``web_router.AsyncWebRouter``), mapped to ``VendorOutput``."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from webench.config import VendorConfig
from webench.models import CostSource, ResultsAs
from webench.vendors.errors import ErrorClass, VendorFailure
from webench.vendors.models import SearchResult, VendorOutput
from webench.vendors.ports import ResearchJob, Router
from webench.vendors.prices import price_for

# A search answers in seconds; past a minute the vendor is stuck, and the runner's retry is the better bet. It also
# keeps a hung connection from holding its vendor's slot for the rest of the run.
SEARCH_TIMEOUT_S = 60
# Submitting a research job only queues it: the vendor answers at once, or it's down.
_SUBMIT_TIMEOUT_S = 60
# A research config with no timeout_s of its own still ends: a deep research run takes up to ~20 minutes, so half an
# hour lets every vendor finish while a lost job can't hold its slot (and its pending record) forever.
_RESEARCH_TIMEOUT_S = 1800.0
# WebRouter's own wait (``aresult(timeout=...)``) should end a job first; this bounds one whose wait doesn't, the only
# limit on a research job, so a config's longer ``timeout_s`` is never cut short elsewhere.
_RESULT_GRACE_S = 60.0
# A research job that timed out is waited on again only when its time limit is ten minutes or less. A retry waits the
# whole limit again while the job keeps its vendor's slot: fair for a quick job that was slow once, but a job that
# didn't finish in a long limit (half an hour, for a deep run) has had its time, and the runner's three tries would
# hold the slot for three times that. Over the threshold a timeout is the vendor's failure at once; --retry-failed
# asks again.
_RETRY_TIMEOUT_UP_TO_S = 600.0
# WebRouter's own error when ``aresult(timeout=...)`` runs out, matched by name: this module doesn't import WebRouter.
_WEBROUTER_RESEARCH_TIMEOUT = "ResearchTimeoutError"


@asynccontextmanager
async def _bounded(seconds: float, what: str) -> AsyncIterator[None]:
    """Fail a call still running after ``seconds`` as a retryable timeout, as WebRouter's own timeouts are."""
    try:
        async with asyncio.timeout(seconds):
            yield
    except TimeoutError:
        raise VendorFailure("retryable", "timeout", message=f"{what} took over {seconds:g}s") from None


def _research_timeout_s(config: VendorConfig) -> float:
    return config.timeout_s if config.timeout_s is not None else _RESEARCH_TIMEOUT_S


def _latency(response: Any, started: float) -> float:
    elapsed = getattr(response, "elapsed_s", None)
    return float(elapsed) if elapsed is not None else time.monotonic() - started


def _cost_source(response: Any) -> CostSource | None:
    """WebRouter's cost source, when it reported a cost."""
    return getattr(response, "cost_source", None) if getattr(response, "cost_usd", None) is not None else None


def _cost(config: VendorConfig, response: Any, sent: Mapping[str, Any]) -> tuple[float | None, CostSource | None]:
    """WebRouter's cost and its source, unless it only estimated one or none: then a config's own ``price_usd`` (it
    prices a tier WebRouter's table lacks, so WebRouter's estimate is the wrong tier's), else, when the call ``sent``
    ``provider_options`` the config doesn't set itself, the config's list price (``price_for``).

    WebRouter estimates no call with ``provider_options``, and ``research_request``'s (Nimble's skill, use case and
    agent) don't change what's billed. A stopgap until WebRouter prices those options itself. Any other call keeps
    what WebRouter returned."""
    source = _cost_source(response)
    if source == "reported":
        return response.cost_usd, source
    if config.price_usd is not None:
        return config.price_usd, "estimated"
    added_options = "provider_options" in sent and "provider_options" not in config.params
    if source is None and added_options and (listed := price_for(config)) is not None:
        return listed, "estimated"
    return response.cost_usd, source


async def search(
    config: VendorConfig, query: str, router: Router, results_as: ResultsAs = "page_starts"
) -> VendorOutput:
    """``router.search(query, provider=vendor, **params)``; latency is WebRouter's ``elapsed_s`` when set. A search
    config gets ``SEARCH_TIMEOUT_S``; a research config searching (a deep search) its own ``timeout_s``, if set. With
    ``results_as`` ``server_reply``, the output also holds the server's reply, made from WebRouter's whole response."""
    started = time.monotonic()
    limit = config.timeout_s if config.tool == "research" and config.timeout_s is not None else SEARCH_TIMEOUT_S
    async with _bounded(limit, f"{config.name} search"):
        response = await router.search(query, provider=config.vendor, **config.params)
    results = [
        SearchResult(title=result.title or "", url=result.url or "", content=result.content or "")
        for result in (response.results or [])
    ]
    found = VendorOutput(
        vendor=config.vendor,
        tool="search",
        results=results,
        raw=response.raw,
        cost_usd=response.cost_usd,
        cost_source=_cost_source(response),
        latency_s=_latency(response, started),
        request_id=response.request_id,
    )
    return await with_server_reply(found, query, results_as, response)


async def with_server_reply(
    found: VendorOutput, query: str, results_as: ResultsAs, response: Any = None
) -> VendorOutput:
    """``found``, holding the server's reply when ``results_as`` is ``server_reply``: to WebRouter's ``response``, or,
    from a vendor searched without WebRouter, to ``found`` as one."""
    if results_as != "server_reply":
        return found
    from webench.vendors.server_reply import as_response, server_reply  # loads WebRouter's server: only when needed

    reply = await server_reply(as_response(found, query) if response is None else response)
    return found.model_copy(update={"server_reply": reply})


async def submit_research(
    config: VendorConfig, query: str, router: Router, params: Mapping[str, Any]
) -> tuple[VendorOutput, ResearchJob]:
    """Start the job with ``params`` (``research_request``'s) and return at once: an output holding only the job's id
    (as ``request_id``) and how long submitting took, plus the job to await in :func:`research_result`."""
    started = time.monotonic()
    async with _bounded(_SUBMIT_TIMEOUT_S, f"submitting {config.name}"):
        job = await router.submit_research(query, provider=config.vendor, **params)
    submitted = VendorOutput(
        vendor=config.vendor, tool="research", latency_s=time.monotonic() - started, request_id=job.job_id
    )
    return submitted, job


async def research_result(config: VendorConfig, job: ResearchJob, sent: Mapping[str, Any]) -> VendorOutput:
    """Wait for a job submitted with the params ``sent`` (up to the config's ``timeout_s``, else
    ``_RESEARCH_TIMEOUT_S``) and map its response (``research_output``). A job that runs out of time (WebRouter's
    own timeout, or a wait still running ``_RESULT_GRACE_S`` later) fails with kind ``timeout``: retryable when its
    limit is ``_RETRY_TIMEOUT_UP_TO_S`` or less, else the vendor's, which isn't retried."""
    started = time.monotonic()
    timeout_s = _research_timeout_s(config)
    try:
        async with asyncio.timeout(timeout_s + _RESULT_GRACE_S):
            response = await job.aresult(timeout=timeout_s)
    except TimeoutError:
        raise _research_timed_out(config, job, timeout_s) from None
    except Exception as error:
        if type(error).__name__ != _WEBROUTER_RESEARCH_TIMEOUT:
            raise
        raise _research_timed_out(config, job, timeout_s) from None
    return research_output(config, response, started, sent)


def _research_timed_out(config: VendorConfig, job: ResearchJob, timeout_s: float) -> VendorFailure:
    error_class: ErrorClass = "retryable" if timeout_s <= _RETRY_TIMEOUT_UP_TO_S else "vendor"
    message = f"{config.name} research job {job.job_id} took over {timeout_s:g}s"
    return VendorFailure(error_class, "timeout", message=message)


def research_output(config: VendorConfig, response: Any, started: float, sent: Mapping[str, Any]) -> VendorOutput:
    """WebRouter's research response to a job submitted with the params ``sent``, as a ``VendorOutput``; ``response``
    is its answer, or its structured JSON."""
    text = response.answer
    if not (text and text.strip()) and response.structured is not None:
        text = json.dumps(response.structured, ensure_ascii=False)
    citations = [citation.url for citation in (response.citations or []) if getattr(citation, "url", None)]
    cost_usd, cost_source = _cost(config, response, sent)
    return VendorOutput(
        vendor=config.vendor,
        tool="research",
        response=text,
        citations=citations,
        raw=response.raw,
        cost_usd=cost_usd,
        cost_source=cost_source,
        latency_s=_latency(response, started),
        request_id=response.request_id,
    )
