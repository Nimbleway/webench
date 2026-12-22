"""Fakes for the agent loop: a scripted model, WebRouter-shaped responses, and a clock that only moves when told."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from webench.agent.loop import Limits, ModelReply, ToolRequest, ToolResult

LIMITS = Limits(budget_usd=0.36, price_in_per_m=2.0, price_out_per_m=10.0, max_calls=10, max_turns=14)


def asks(*requests: str, text: str = "", tokens_in: int = 1000, tokens_out: int = 100) -> ModelReply:
    """A turn in which the model calls the web tool once per request."""
    calls = [ToolRequest(id=f"call-{i}", request=request) for i, request in enumerate(requests)]
    return ModelReply(text=text, requests=calls, tokens_in=tokens_in, tokens_out=tokens_out)


def says(text: str, tokens_in: int = 1000, tokens_out: int = 100) -> ModelReply:
    """A turn in which the model answers."""
    return ModelReply(text=text, requests=[], tokens_in=tokens_in, tokens_out=tokens_out)


class FakeSession:
    """Replies in order; the last one repeats. Keeps the tool results each turn was given."""

    def __init__(self, *replies: ModelReply | Exception) -> None:
        self.replies = list(replies)
        self.given: list[list[ToolResult] | None] = []

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply:
        self.given.append(None if results is None else list(results))
        reply = self.replies[min(len(self.given), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def decision(
    merged: Sequence[str] | None = ("search:parallel",),
    *,
    ran: int | None = 0,
    attempts: Sequence[str] = ("search:parallel",),
    reason: str | None = "data-driven 0.2.0: search ranked first",
    estimate: float | None = 0.004,
) -> Any:
    """WebRouter's routing decision, as far as the web tool reads it."""
    return SimpleNamespace(
        merged=None if merged is None else list(merged),
        ran=ran,
        attempts=[SimpleNamespace(id=attempt) for attempt in attempts],
        reason=reason,
        estimated_cost_usd=estimate,
    )


def hit(n: int, content: str = "content") -> Any:
    return SimpleNamespace(title=f"Title {n}", url=f"https://example.com/{n}", content=content)


def search_response(*hits: Any, answer: str | None = None, cost: float | None = 0.005, **over: Any) -> Any:
    fields = {"results": list(hits), "answer": answer, "cost_usd": cost, "provider": "parallel", "decision": decision()}
    return SimpleNamespace(**{**fields, **over})


class FakeRouter:
    """The ``run`` the web tool is given: answers in order (the last repeats) and keeps what it was asked."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses) or [search_response(hit(1))]
        self.asked: list[tuple[str, float]] = []

    async def __call__(self, request: str, left_usd: float) -> Any:
        self.asked.append((request, left_usd))
        response = self.responses[min(len(self.asked), len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response


class FakeClock:
    """A monotonic clock that jumps ``step`` seconds on every read."""

    def __init__(self, step: float = 0.5) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now
