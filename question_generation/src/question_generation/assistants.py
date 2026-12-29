"""Assistants with their vendor's own web search: Claude through the Messages API, GPT through the Responses API."""

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import openai

from question_generation.llm import ATTEMPTS, BACKOFF_S, Spend

SEARCH_FEE_USD = 0.01
"""What either vendor bills for one built-in web search, on top of tokens."""
CLAUDE_TOOLS: Any = [
    {"type": "web_search_20260209", "name": "web_search", "max_uses": 15},
    {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 10},
]
GPT_TOOLS: Any = [{"type": "web_search"}]
CLAUDE_MAX_TOKENS = 8000
GPT_MAX_TOKENS = 16000
"""GPT's reasoning tokens count as output, so its limit is higher."""
PAUSE_TURNS = 5
"""Claude pauses a long search and is sent the turn again to finish it, at most this many times."""
CACHE_WRITE_PRICE, CACHE_READ_PRICE = 1.25, 0.1
"""What Claude charges for a token it writes to its cache or reads from it, as a share of an input token's price."""
TIMEOUT_S = 600


@dataclass(frozen=True)
class Answer:
    """An assistant's answer and how many searches it made."""

    text: str
    searches: int


class UnfinishedAnswer(RuntimeError):
    """The assistant ended without a complete answer: still searching, or cut at its token limit."""


def claude_input(usage: anthropic.types.Usage) -> int:
    """The input tokens to bill: a long search caches its own input, and those tokens are counted apart."""
    written, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
    return round(usage.input_tokens + CACHE_WRITE_PRICE * written + CACHE_READ_PRICE * read)


class Searcher(Protocol):
    """Anything that answers a prompt with a family's model and that model's own web search."""

    async def answer(self, family: str, model: str, prompt: str) -> Answer: ...


class Assistants:
    """The real clients. Every billed call is counted in `spend`, an unfinished one included."""

    def __init__(
        self,
        spend: Spend,
        anthropic_client: anthropic.AsyncAnthropic | None = None,
        openai_client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self.anthropic = anthropic_client or anthropic.AsyncAnthropic(timeout=TIMEOUT_S, max_retries=0)
        self.openai = openai_client or openai.AsyncOpenAI(timeout=TIMEOUT_S, max_retries=0)
        self.spend = spend
        self.calls = {"anthropic": self._claude, "openai": self._gpt}

    async def answer(self, family: str, model: str, prompt: str) -> Answer:
        """The assistant's answer, asked again with backoff after an API error. An unfinished answer isn't repeated."""
        for attempt in range(ATTEMPTS - 1):
            try:
                return await self.calls[family](model, prompt)
            except (anthropic.APIError, openai.APIError):
                await asyncio.sleep(2**attempt * BACKOFF_S)
        return await self.calls[family](model, prompt)

    def _count(self, model: str, tokens_in: int, tokens_out: int, searches: int) -> None:
        self.spend.add(model, tokens_in, tokens_out, "own_search")
        self.spend.usd["own_search"] += searches * SEARCH_FEE_USD

    async def _claude(self, model: str, prompt: str) -> Answer:
        messages: list[Any] = [{"role": "user", "content": prompt}]
        total = 0
        for _ in range(PAUSE_TURNS):
            r = await self.anthropic.messages.create(
                model=model, max_tokens=CLAUDE_MAX_TOKENS, messages=messages, tools=CLAUDE_TOOLS
            )
            searches = r.usage.server_tool_use.web_search_requests if r.usage.server_tool_use else 0
            self._count(model, claude_input(r.usage), r.usage.output_tokens, searches)
            total += searches
            if r.stop_reason == "end_turn":
                return Answer("".join(b.text for b in r.content if b.type == "text"), total)
            if r.stop_reason != "pause_turn":
                raise UnfinishedAnswer(f"{model} stopped with {r.stop_reason}")
            messages = [*messages, {"role": "assistant", "content": r.content}]
        raise UnfinishedAnswer(f"{model} was still searching after {PAUSE_TURNS} calls")

    async def _gpt(self, model: str, prompt: str) -> Answer:
        r = await self.openai.responses.create(
            model=model, input=prompt, tools=GPT_TOOLS, reasoning={"effort": "low"}, max_output_tokens=GPT_MAX_TOKENS
        )
        assert r.usage is not None  # the Responses API always reports usage on a completed call
        # Opening a page and finding text in one are the same item type as a search, but aren't billed.
        searches = sum(i.type == "web_search_call" and i.action.type == "search" for i in r.output)
        self._count(model, r.usage.input_tokens, r.usage.output_tokens, searches)
        if r.status != "completed":
            raise UnfinishedAnswer(f"{model} ended {r.status}")
        return Answer(r.output_text, searches)
