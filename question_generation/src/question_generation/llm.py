"""The model calls: one `ask` over two families, with retries and spend kept per stage."""

import asyncio
import json
from collections import defaultdict
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Protocol

import anthropic
import openai

from question_generation.records import Json

PRICE_USD_PER_MTOK = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
}
"""(input, output) price per million tokens, from provider_eval/{anthropic,openai}_arms.py; Haiku at list price."""
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICE_USD_PER_MTOK = {"claude-haiku-5-5": (0.50, 2.50)}
"""What a model charges for a call with a longer prompt than that. The others have one price."""
MAX_TOKENS = 1500
OPENAI_TOKEN_FACTOR = 3
"""OpenAI reasoning tokens count as output, so its budget is this many times the visible answer's."""
ATTEMPTS = 4
BACKOFF_S = 3
"""First retry wait; it doubles on each retry."""
API_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
"""The environment variable each family's client reads its key from."""


Call = Callable[[str, str, str, int], Awaitable[str]]
"""(model, prompt, stage, max tokens) to the reply's text, on one family's client."""


class Asker(Protocol):
    """Anything that answers a prompt with a family's model; the build only needs this."""

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = MAX_TOKENS) -> str: ...


class OnceAsker(Protocol):
    """Anything that makes one model call without retrying; `fit` needs this, because it counts its own attempts."""

    async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = MAX_TOKENS) -> str: ...


class Spend:
    """Dollars spent so far, per stage (write, noweb, check)."""

    def __init__(self) -> None:
        self.usd: defaultdict[str, float] = defaultdict(float)

    def add(self, model: str, tokens_in: float, tokens_out: int, stage: str, prompt_tokens: int = 0) -> None:
        """Count one call's tokens at the model's price.

        `prompt_tokens` is the prompt's whole length, needed when `tokens_in` counts cached tokens at a lower share.
        """
        long = LONG_PROMPT_PRICE_USD_PER_MTOK if max(tokens_in, prompt_tokens) > LONG_PROMPT_TOKENS else {}
        price_in, price_out = long.get(model, PRICE_USD_PER_MTOK[model])
        self.usd[stage] += (tokens_in * price_in + tokens_out * price_out) / 1e6

    def total(self) -> float:
        """All stages together."""
        return sum(self.usd.values())


def parse_json(text: str) -> Json:
    """The first JSON object in a model reply, ignoring any text around it."""
    i = text.find("{")
    if i < 0:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    obj: Json = json.JSONDecoder().raw_decode(text[i:])[0]
    return obj


class LLM:
    """The real clients: Claude through the Messages API, GPT through the Responses API at low reasoning effort."""

    def __init__(
        self,
        spend: Spend,
        concurrency: int,
        anthropic_client: anthropic.AsyncAnthropic | None = None,
        openai_client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self.anthropic = anthropic_client or anthropic.AsyncAnthropic()
        self.openai = openai_client or openai.AsyncOpenAI()
        self.spend = spend
        self.sem = asyncio.Semaphore(concurrency)
        self.calls: dict[str, Call] = {
            "anthropic": partial(self._claude, self.anthropic),
            "openai": partial(self._gpt, self.openai),
        }
        """`ask`'s calls: each client also retries a failed request itself, as the build always has."""
        self.single_calls: dict[str, Call] = {
            "anthropic": partial(self._claude, self.anthropic.with_options(max_retries=0)),
            "openai": partial(self._gpt, self.openai.with_options(max_retries=0)),
        }
        """`ask_once`'s calls: the client's own retries are off, so one call is one request."""

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = MAX_TOKENS) -> str:
        """The model's text reply, retried with backoff on any API error."""
        async with self.sem:
            for attempt in range(ATTEMPTS - 1):
                try:
                    return await self.calls[family](model, prompt, stage, max_tokens)
                except Exception:  # rate limits and transient API errors: wait and retry
                    await asyncio.sleep(2**attempt * BACKOFF_S)
            return await self.calls[family](model, prompt, stage, max_tokens)

    async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = MAX_TOKENS) -> str:
        """The model's text reply from one request; an API error is raised, for a caller that retries itself."""
        async with self.sem:
            return await self.single_calls[family](model, prompt, stage, max_tokens)

    async def _claude(
        self, client: anthropic.AsyncAnthropic, model: str, prompt: str, stage: str, max_tokens: int
    ) -> str:
        r = await client.messages.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        self.spend.add(model, r.usage.input_tokens, r.usage.output_tokens, stage)
        return "".join(b.text for b in r.content if isinstance(b, anthropic.types.TextBlock))

    async def _gpt(self, client: openai.AsyncOpenAI, model: str, prompt: str, stage: str, max_tokens: int) -> str:
        r = await client.responses.create(
            model=model, input=prompt, reasoning={"effort": "low"}, max_output_tokens=max_tokens * OPENAI_TOKEN_FACTOR
        )
        assert r.usage is not None  # the Responses API always reports usage on a completed call
        self.spend.add(model, r.usage.input_tokens, r.usage.output_tokens, stage)
        return r.output_text
