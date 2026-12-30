"""The agent loop: the model takes turns, calling the web tool between them, until it answers or hits a limit.

One question is at most ``ATTEMPTS`` attempts, and each attempt runs the whole loop again. The rules are those of the
runs this reproduces, so its numbers can be compared with theirs:

- Before each web call the budget left is the budget, less the model's tokens so far at the config's prices, less
  the fees of the calls so far. A call whose fee isn't known takes nothing from it.
- The loop ends when a turn asks for no call, or after ``max_turns`` turns. The last turn's calls still run.
- The answer is the last turn's text.

Each answer records its latency (the wall-clock time of its last attempt) and its net latency: that less the time
its web calls spent waiting on our own side (a queue of ours, a rate-limit backoff: ``Call.wait_s``), which is what a
single caller would see.
"""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from webench.agent.served import Served

ATTEMPTS = 3
# An error worth another attempt, by its text. As loose as the 0.2.0 run's own loop (`main_agent.py`), which this one
# reproduces: "rate" also matches words like "generate", and that run retried those too.
RETRIED = re.compile(r"429|rate|overloaded", re.IGNORECASE)
RETRY_WAIT_S = 30  # times the attempt's number: 30 s, then 60 s
ERROR_CHARS = 300  # of an attempt's error message that are kept


@dataclass(frozen=True)
class Limits:
    """What one agent config holds its answers to."""

    budget_usd: float
    price_in_per_m: float
    price_out_per_m: float
    max_calls: int
    max_turns: int
    search_fee_usd: float = 0.0  # per built-in web search of the native arm

    def tokens_cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.price_in_per_m + tokens_out * self.price_out_per_m) / 1e6

    def turn_cost_usd(self, reply: "ModelReply") -> float:
        """A turn's tokens at the config's prices, and the vendor's fee for each built-in web search it ran."""
        return self.tokens_cost_usd(reply.tokens_in, reply.tokens_out) + reply.searches * self.search_fee_usd


@dataclass(frozen=True)
class ToolRequest:
    """One tool call a model turn asked for: ``request`` for our own ``web`` tool, ``tool`` and ``arguments`` for a
    server's. ``arguments`` None: what the model wrote isn't a JSON object."""

    id: str
    request: str
    tool: str = ""
    arguments: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ToolResult:
    """What the web tool answered a ``ToolRequest``, by its id."""

    id: str
    text: str


@dataclass(frozen=True)
class ModelReply:
    """One model turn. ``requests`` is empty when the model is done, by its own vendor's rule for that.
    ``searches`` counts the built-in web searches the vendor ran in it (the native arm)."""

    text: str
    requests: Sequence[ToolRequest]
    tokens_in: int
    tokens_out: int
    searches: int = 0


@dataclass
class Turn:
    """One model turn as it is recorded."""

    latency_s: float
    tokens_in: int
    tokens_out: int
    cost_usd: float | None  # tokens, and on the native arm the vendor's search fees; None when not known
    searches: int | None = None  # absent from historical worker lines
    cost_source: Literal["reported", "estimated"] | None = "estimated"  # "reported": the agent CLI's own figure


@dataclass
class Call:
    """One web call as it is recorded: what the model asked for, and what WebRouter says it did. A field WebRouter
    didn't give is None; ``fee_usd`` None is a fee that isn't known. ``wait_s`` is the part of ``latency_s`` spent
    waiting on our own side: for a slot in our queue, and in rate-limit backoff."""

    request: str
    latency_s: float = 0.0
    method: str | None = None
    served_by: str | None = None
    router: str | None = None
    reason: str | None = None
    fee_usd: float | None = None
    fee_source: Literal["reported", "estimated"] | None = None  # as webench.models.CostSource
    error: str | None = None
    wait_s: float = 0.0
    flagged: bool = False  # its fee is a stand-in price, not the provider's list price (the harness proxy's flag)


@dataclass
class Attempt:
    """One run of the loop. After a crash ``error`` says why, the text is empty, and the turns and calls made before
    it are kept: they were paid for. So is what a turn was billed before it failed itself (``TurnFailed``)."""

    text: str = ""
    error: str | None = None
    turns: list[Turn] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    latency_s: float = 0.0  # wall clock, first turn to last call

    def latency_net_s(self) -> float:
        """The latency less the calls' waits on our own side."""
        return self.latency_s - sum(call.wait_s for call in self.calls)


@dataclass
class Answer:
    """What a question got: the last attempt, and the attempts before it, whose spend still counts."""

    ok: bool
    text: str
    error: str | None
    attempts: int
    turns: list[Turn]
    calls: list[Call]
    discarded: list[Attempt]
    latency_s: float = 0.0  # the last attempt's
    latency_net_s: float = 0.0  # the last attempt's, less its calls' waits on our own side


class ModelSession(Protocol):
    """One conversation with a model that has the web tool. The first turn is given None; each later one the results
    of the calls the turn before asked for."""

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply: ...


class TurnFailed(Exception):
    """A model turn that failed after its vendor had billed part of it: a session raises it to hand over what was
    spent. The loop records the spend as a turn, and the attempt then fails with ``error`` as with any other."""

    def __init__(self, error: Exception, tokens_in: int, tokens_out: int, searches: int = 0) -> None:
        super().__init__(str(error))
        self.error = error
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.searches = searches


class Web(Protocol):
    """The model's web tools: answers a request as text, and adds the call it made (if it made one) to ``calls``.
    ``served`` is what the model is told it has. ``side_by_side``: the calls one turn asks for run at once, each
    under the budget left before all of them."""

    @property
    def served(self) -> Served: ...

    @property
    def side_by_side(self) -> bool: ...

    async def call(self, request: ToolRequest, left_usd: float, calls: list[Call]) -> str: ...


def as_is(text: str) -> str:
    """No redaction: the default where a caller has no secrets to hide."""
    return text


def described(error: BaseException, redact: Callable[[str], str], chars: int) -> str:
    """``<Type>: <message>``, redacted and then cut to ``chars``: cut first, half a key could be left, which no
    longer matches what to redact."""
    return f"{type(error).__name__}: {redact(str(error))[:chars]}"


async def attempt(
    session: ModelSession,
    web: Web,
    limits: Limits,
    *,
    clock: Callable[[], float] = time.monotonic,
    redact: Callable[[str], str] = as_is,
) -> Attempt:
    """Run the loop once. Never raises: a crash is the attempt's error, redacted before it is cut (cut first, half
    a key could be left, which no longer matches what to redact)."""
    made = Attempt()
    began = clock()
    try:
        results: list[ToolResult] | None = None
        for _ in range(limits.max_turns):
            started = clock()
            try:
                reply = await session.turn(results)
            except (
                TurnFailed
            ) as failed:  # billed in part before it failed: the spend is a turn, the error the attempt's
                spent = ModelReply("", [], failed.tokens_in, failed.tokens_out, failed.searches)
                made.turns.append(_turn(spent, clock() - started, limits))
                raise failed.error from failed
            made.turns.append(_turn(reply, clock() - started, limits))
            made.text = reply.text
            if not reply.requests:
                break
            results = await _results(web, reply.requests, made, limits)
    except Exception as error:  # the attempt's own failure; whether to try again is the caller's rule
        made.text = ""
        made.error = described(error, redact, ERROR_CHARS)
    made.latency_s = clock() - began
    return made


async def _results(web: Web, requests: Sequence[ToolRequest], made: Attempt, limits: Limits) -> list[ToolResult]:
    if web.side_by_side:
        left = _left(made, limits)
        texts = await asyncio.gather(*(web.call(request, left, made.calls) for request in requests))
    else:
        texts = [await web.call(request, _left(made, limits), made.calls) for request in requests]
    return [ToolResult(request.id, text) for request, text in zip(requests, texts, strict=True)]


def _turn(reply: ModelReply, latency_s: float, limits: Limits) -> Turn:
    """A model turn as it is recorded, at the config's prices."""
    return Turn(latency_s, reply.tokens_in, reply.tokens_out, limits.turn_cost_usd(reply), reply.searches)


def _left(made: Attempt, limits: Limits) -> float:
    """The budget left for the next web call."""
    spent = sum(turn.cost_usd or 0.0 for turn in made.turns) + sum(call.fee_usd or 0.0 for call in made.calls)
    return limits.budget_usd - spent


def _worth_another_attempt(made: Attempt, number: int) -> bool:
    """A rate limit or an overloaded model is worth another attempt, at any attempt. An empty answer with no error is
    worth one more, once. Any other error is final."""
    if made.error is not None:
        return bool(RETRIED.search(made.error))
    return number == 0 and not made.text.strip()


async def answer(
    new_session: Callable[[], ModelSession],
    web: Web,
    limits: Limits,
    *,
    sleep: Callable[[float], Awaitable[None]] | None = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
    redact: Callable[[str], str] = as_is,
) -> Answer:
    """Answer one question, in at most ``ATTEMPTS`` attempts. An attempt whose error reads as a rate limit or an
    overloaded model is tried again after a wait; an empty answer with no error is tried once more, then stands. Any
    other error is final. ``sleep`` None skips the waits."""
    tried: list[Attempt] = []
    for number in range(ATTEMPTS):
        made = await attempt(new_session(), web, limits, clock=clock, redact=redact)
        tried.append(made)
        if not _worth_another_attempt(made, number) or number == ATTEMPTS - 1:
            break
        if made.error is not None and sleep is not None:
            await sleep(RETRY_WAIT_S * (number + 1))
    last = tried[-1]
    return Answer(
        ok=bool(last.text.strip()),
        text=last.text,
        error=last.error,
        attempts=len(tried),
        turns=last.turns,
        calls=last.calls,
        discarded=tried[:-1],
        latency_s=last.latency_s,
        latency_net_s=last.latency_net_s(),
    )
