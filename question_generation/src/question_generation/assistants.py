"""Assistants with their vendor's own web search: Claude through the Messages API, GPT through the Responses API."""

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import openai

from question_generation.llm import ATTEMPTS, BACKOFF_S, Spend
from question_generation.writing import WRITERS

SEARCH_FEE_USD = 0.01
"""What either vendor bills for one built-in web search, on top of tokens."""
SMALL_CLAUDE = "claude-haiku-5-5"
CLAUDE_TOOLS: dict[str, Any] = {
    WRITERS["anthropic"]: [
        {"type": "web_search_20260209", "name": "web_search", "max_uses": 15},
        {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 10},
    ],
    SMALL_CLAUDE: [
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 4},
        {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 2, "max_content_tokens": 20_000},
    ],
}
"""Each Claude model's search. The small one has the plain tools: `max_uses` doesn't bound a turn's searches in the
newer ones, which search from code."""
GPT_TOOLS: Any = [{"type": "web_search"}]
CLAUDE_MAX_TOKENS = 8000
GPT_MAX_TOKENS = 16000
"""GPT's reasoning tokens count as output, so its limit is higher."""
TURN_CALLS = 5
"""How many calls one Claude answer may take: a long search is paused, and a call to a missing tool is refused."""
NO_SUCH_TOOL = "There is no such tool here. Go on with web search and web fetch only, or give your answer."
CACHE_WRITE_PRICE, CACHE_READ_PRICE = 1.25, 0.1
"""What a cached input token costs, as a share of a plain one. The server's own search loop caches its results.
A read costs less than this on some models, so the spend is never counted too low."""
TIMEOUT_S = 600


@dataclass(frozen=True)
class Answer:
    """An assistant's answer and how many searches it made."""

    text: str
    searches: int


class UnfinishedAnswer(RuntimeError):
    """The assistant ended without a complete answer: still searching, or cut at its token limit."""


@dataclass(frozen=True)
class Tokens:
    """One call's tokens. `billed` counts a cached one at its share of the price, `prompt` counts it in full."""

    billed: float
    prompt: int
    out: int


def claude_tokens(usage: anthropic.types.Usage) -> Tokens:
    """What a Claude call used, with the input its search loop cached."""
    written, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
    return Tokens(
        billed=usage.input_tokens + CACHE_WRITE_PRICE * written + CACHE_READ_PRICE * read,
        prompt=usage.input_tokens + written + read,
        out=usage.output_tokens,
    )


def refusals(content: list[Any]) -> list[Any]:
    """The message that answers Claude's calls to tools we don't have, or nothing when it made none.

    Every tool we give Claude runs on its vendor's side, so a `tool_use` block, which asks us to run something, can only
    name a tool that isn't there. The turn goes on once each such block has a result; searches it made beside them wait
    for that too.
    """
    calls = [b.id for b in content if b.type == "tool_use"]
    results = [{"type": "tool_result", "tool_use_id": i, "is_error": True, "content": NO_SUCH_TOOL} for i in calls]
    return [{"role": "user", "content": results}] if results else []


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

    def _count(self, model: str, tokens: Tokens, searches: int) -> None:
        stage = f"search by {model}"
        self.spend.add(model, tokens.billed, tokens.out, stage, tokens.prompt)
        self.spend.usd[stage] += searches * SEARCH_FEE_USD

    async def _claude(self, model: str, prompt: str) -> Answer:
        messages: list[Any] = [{"role": "user", "content": prompt}]
        container: Any = anthropic.omit
        total = 0
        for _ in range(TURN_CALLS):
            r = await self.anthropic.messages.create(
                model=model,
                max_tokens=CLAUDE_MAX_TOKENS,
                messages=messages,
                tools=CLAUDE_TOOLS[model],
                container=container,
            )
            searches = r.usage.server_tool_use.web_search_requests if r.usage.server_tool_use else 0
            self._count(model, claude_tokens(r.usage), searches)
            total += searches
            if r.stop_reason == "end_turn":
                return Answer("".join(b.text for b in r.content if b.type == "text"), total)
            if r.stop_reason not in ("pause_turn", "tool_use"):
                raise UnfinishedAnswer(f"{model} stopped with {r.stop_reason}")
            messages = [*messages, {"role": "assistant", "content": r.content}, *refusals(r.content)]
            if r.container:
                container = r.container.id
        raise UnfinishedAnswer(f"{model} was still searching after {TURN_CALLS} calls")

    async def _gpt(self, model: str, prompt: str) -> Answer:
        r = await self.openai.responses.create(
            model=model, input=prompt, tools=GPT_TOOLS, reasoning={"effort": "low"}, max_output_tokens=GPT_MAX_TOKENS
        )
        assert r.usage is not None  # the Responses API always reports usage on a completed call
        # Opening a page and finding text in one are the same item type as a search, but aren't billed.
        searches = sum(i.type == "web_search_call" and i.action.type == "search" for i in r.output)
        used = r.usage.input_tokens  # cached ones too, at the full price: never too low
        self._count(model, Tokens(billed=used, prompt=used, out=r.usage.output_tokens), searches)
        if r.status != "completed":
            raise UnfinishedAnswer(f"{model} ended {r.status}")
        return Answer(r.output_text, searches)
