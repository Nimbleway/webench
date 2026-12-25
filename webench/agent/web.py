"""The agent's one tool, ``web``: a request in plain words goes to WebRouter, and its reply comes back as text.

WebRouter's reply is read by its attributes, never by its type, so this file needs no WebRouter import and works
with whichever build the agent config names.
"""

import asyncio
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from webench.agent.loop import Call, ToolRequest, as_is, described
from webench.agent.prompt import HIT_CHARS, RESULT_CHARS
from webench.agent.served import DIRECT

CALL_LIMIT = "Tool limit reached: answer now with what you have."
BUDGET_USED = "Budget used: answer now with what you have."
FAILED = "The web tool failed on this request ({error}). Try another request."
EMPTY_RESULT = "empty result"
REQUEST_CHARS = 500  # of the request that are recorded
REASON_CHARS = 160  # of the router's reason that are recorded
ERROR_CHARS = 200  # of a failed call's error message that are recorded
TOLD_ERROR_CHARS = 150  # of that error the model is told
# An error worth retrying, by its text, when its fields don't say (``rate_limited``). The published runs read
# ``429|rate|concurren`` anywhere, which also retried "generate" and "separate"; here each stands as its own word.
RATE_LIMITED = re.compile(r"\b429\b|\brate[ _-]?limit|\btoo many requests\b|\bconcurren", re.IGNORECASE)
RATE_LIMIT_STATUS = 429
RATE_LIMIT_KIND = "rate_limit"  # WebRouter's ``kind`` of a backend's own throttle
BACKOFF_S = 20  # times the retry's number: 20 s, then 40 s
BACKOFF_MAX_S = 600  # the most a backoff follows WebRouter's ``retry_after``: its own longest cooldown
ROUTER_RELEASE = re.compile(
    r"\S+ \d+\.\d+\.\d+(?:\+[A-Za-z0-9.-]+)?\b"
)  # "data-driven 0.2.0", leading the router's reason

Run = Callable[[str, float], Awaitable[Any]]
"""``(request, budget left in USD) -> WebRouter's reply``: ``AsyncWebRouter.run`` under that budget."""


def _partial_extract(documents: str, failures: Sequence[Any], redact: Callable[[str], str]) -> str:
    """Keep at least 90% of the space for documents when needed. Only show complete failed URLs."""
    header = "Pages that failed to extract:"
    max_notice = f"{len(failures)} more failed URLs omitted"
    budget = max(RESULT_CHARS // 10, RESULT_CHARS - len(documents) - 2)
    remaining = budget - len(header) - len(max_notice) - 2
    lines = [header]
    omitted = 0
    for failure in failures:
        url = redact(failure.url)
        if len(url) + 1 > remaining:
            omitted += 1
            continue
        lines.append(url)
        remaining -= len(url) + 1
    if omitted:
        noun = "URL" if omitted == 1 else "URLs"
        lines.append(f"{omitted} more failed {noun} omitted")
    summary = "\n".join(lines)
    return documents[: RESULT_CHARS - len(summary) - 2] + "\n\n" + summary


def as_text(response: Any, *, redact: Callable[[str], str] = as_is) -> str:
    """WebRouter's reply as the model reads it. Search: the answer, then numbered hits. Extract: each document's URL
    and content. Research and browse: the answer (or its structured form as JSON) and its sources."""
    if getattr(response, "results", None) is not None:
        hits = "\n\n".join(
            f"[{number}] {hit.title}\n{hit.url}\n{(hit.content or '')[:HIT_CHARS]}"
            for number, hit in enumerate(response.results, 1)
        )
        return ((getattr(response, "answer", None) or "") + "\n\n" + hits).strip()
    if getattr(response, "documents", None) is not None:
        documents = "\n\n".join(f"{document.url}\n\n{document.content or ''}" for document in response.documents)
        failures = getattr(response, "failures", None) or []
        if failures:
            return _partial_extract(documents, failures, redact)
        return documents
    answer = getattr(response, "answer", None) or json.dumps(getattr(response, "structured", None) or "")
    sources = [c.url for c in getattr(response, "citations", None) or [] if getattr(c, "url", None)]
    return answer + ("\n\nSources:\n" + "\n".join(sources) if sources else "")


def router_release(reason: str | None) -> str | None:
    """The router and release a reason starts with, such as ``data-driven 0.2.0``; None when it starts otherwise."""
    found = ROUTER_RELEASE.match(reason or "")
    return found.group(0) if found else None


def _describe(made: Call, response: Any) -> None:
    """Fill ``made`` with what WebRouter says it did: the method that ran, who served it, why, and what it cost."""
    decision = getattr(response, "decision", None)
    reported = getattr(response, "cost_usd", None)
    estimate = getattr(decision, "estimated_cost_usd", None)
    if reported is not None:
        # WebRouter may give an estimate as its cost (a provider that reports none): its own source says which.
        source = getattr(response, "cost_source", None)
        made.fee_usd, made.fee_source = reported, ("estimated" if source == "estimated" else "reported")
    elif estimate is not None:
        made.fee_usd, made.fee_source = estimate, "estimated"
    attempts = getattr(decision, "attempts", None) or []
    merged = getattr(decision, "merged", None) or []
    ran = getattr(decision, "ran", None) or 0
    made.method = merged[ran].split(":")[0] if ran < len(merged) else None
    made.served_by = attempts[-1].id if attempts else getattr(response, "provider", None)
    made.reason = (getattr(decision, "reason", None) or "")[:REASON_CHARS] or None
    made.router = router_release(made.reason)


def rate_limited(error: BaseException) -> bool:
    """Whether ``error`` is a rate limit: by its fields when it has WebRouter's (status 429, or ``kind``
    ``rate_limit``, on it or on any backend's failure it sums up), else by its text."""
    summed = getattr(error, "failures", None)
    members = [error, *(summed.values() if isinstance(summed, Mapping) else ())]
    if any(
        getattr(each, "status_code", None) == RATE_LIMIT_STATUS or getattr(each, "kind", None) == RATE_LIMIT_KIND
        for each in members
    ):
        return True
    return bool(RATE_LIMITED.search(str(error)))


def backoff_s(error: BaseException, retry: int) -> float:
    """How long to wait before retry number ``retry`` (from 0) of a call that failed with ``error``: ``BACKOFF_S``
    times the retry's number, or as long as WebRouter says its backends are cooling down (``retry_after``, up to
    ``BACKOFF_MAX_S``) when that is longer. A retry sooner than that is refused without reaching a provider."""
    step: float = BACKOFF_S * (retry + 1)
    hint = getattr(error, "retry_after", None)
    if isinstance(hint, bool) or not isinstance(hint, int | float) or not math.isfinite(hint):
        return step
    return max(step, min(float(hint), BACKOFF_MAX_S))


class WebTool:
    """The web tool over a ``Run``. Past the call limit, or with no budget left, it tells the model to answer and
    makes no call.

    Two waits of our own can sit inside a call, and each is recorded as its ``wait_s``, so an answer's net latency
    can leave them out: a slot in ``slots`` (a queue shared by the questions answered at once), and the backoff
    before each of up to ``rate_limit_retries`` retries of a rate-limited call. With neither (the defaults) a call
    waits nothing and is never retried. The backoff recorded is the time it took by the clock, not the time asked
    for: a sleep that ends late is still our own wait."""

    served = DIRECT
    side_by_side = False

    def __init__(
        self,
        run: Run,
        *,
        max_calls: int,
        clock: Callable[[], float] = time.monotonic,
        redact: Callable[[str], str] = as_is,
        slots: asyncio.Semaphore | None = None,
        rate_limit_retries: int = 0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.run = run
        self.max_calls = max_calls
        self.clock = clock
        self.redact = redact  # over a failed call's error, before it is cut and told to the model
        self.slots = slots
        self.rate_limit_retries = rate_limit_retries
        self.sleep = sleep

    async def _queued(self, request: str, left_usd: float, made: Call) -> Any:
        """One run of the call, in a slot when there are slots; the time spent waiting for it goes to ``wait_s``."""
        if self.slots is None:
            return await self.run(request, left_usd)
        queued = self.clock()
        async with self.slots:
            made.wait_s += self.clock() - queued
            return await self.run(request, left_usd)

    async def _run(self, request: str, left_usd: float, made: Call) -> Any:
        """The call, retried after a backoff while its error reads as a rate limit and retries are left."""
        for retry in range(self.rate_limit_retries + 1):
            try:
                return await self._queued(request, left_usd, made)
            except Exception as error:
                if retry == self.rate_limit_retries or not rate_limited(error):
                    raise
                pause = backoff_s(error, retry)
            paused = self.clock()
            await self.sleep(pause)
            made.wait_s += self.clock() - paused
        raise AssertionError("unreachable: the last try returns or raises")

    async def call(self, request: ToolRequest, left_usd: float, calls: list[Call]) -> str:
        if len(calls) >= self.max_calls:
            return CALL_LIMIT
        if left_usd <= 0:
            return BUDGET_USED
        made = Call(request=request.request[:REQUEST_CHARS])
        text, ok = "", False
        started = self.clock()
        try:
            response = await self._run(request.request, left_usd, made)
            _describe(made, response)
            text = as_text(response, redact=self.redact)
            ok = bool(text.strip())
            made.error = None if ok else EMPTY_RESULT
        except Exception as error:  # a failed call is told to the model, and the answer goes on
            made.error = described(error, self.redact, ERROR_CHARS)
        made.latency_s = self.clock() - started
        calls.append(made)
        return text[:RESULT_CHARS] if ok else FAILED.format(error=(made.error or "")[:TOLD_ERROR_CHARS])
