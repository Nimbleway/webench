"""The answer writer: the LLM that writes search's graded text from its results.

Any LLM vendor and model, called through litellm as ``"{vendor}/{model}"``. A vendor in ``GATEWAYS`` (Valar) is an
endpoint that speaks another vendor's wire format, so litellm calls it as that vendor at its own URL, with its own key.
litellm is injected (``completion``, ``cost``, ``is_retryable``); the defaults are litellm's own, imported only when
no fake is given.

One attempt per ``write``: a failure is raised as a classified ``VendorFailure``, and the runner retries the
retryable ones with the same attempts and backoff as a vendor call.
"""

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from webench import llm
from webench.config import STATICS
from webench.errors import AnswerWriterPromptUnreadable
from webench.hashing import pinned_file
from webench.models import AnswerWriterConfig, Prompt, Record, Step
from webench.vendors.errors import VendorFailure, described, is_out_of_credit
from webench.vendors.keys import default_key_name


class Completion(Protocol):
    """``litellm.acompletion``'s shape, as this module calls it."""

    async def __call__(
        self, *, model: str, temperature: float | None, max_tokens: int, messages: list[dict[str, str]], **route: Any
    ) -> Any: ...


@dataclass(frozen=True)
class Gateway:
    """An LLM vendor that litellm reaches as another vendor (``wire``) at ``api_base``, with the key in ``key_env``."""

    wire: str
    api_base: str
    key_env: str
    headers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def route(self) -> dict[str, Any]:
        """litellm's routing arguments. The key is read at call time: the CLI exports it just before a run."""
        key = os.environ.get(self.key_env, "")
        return {
            "api_base": self.api_base,
            "api_key": key,
            "extra_headers": {**self.headers, "Authorization": f"Bearer {key}"},  # Valar reads a bearer token
        }


GATEWAYS: Mapping[str, Gateway] = MappingProxyType(
    {
        # Valar serves its models over Anthropic's Messages API. "standard" is its cheaper window, as the judge uses.
        "valar": Gateway(
            "anthropic",
            "https://api.valarhq.ai",
            "VALAR_API_KEY",
            MappingProxyType({"X-Valar-Completion-Window": "standard"}),
        )
    }
)


# litellm's own env names for the vendors whose name isn't its key's.
_LITELLM_KEY_OVERRIDES: Mapping[str, str] = MappingProxyType(
    {"together_ai": "TOGETHERAI_API_KEY", "vertex_ai": "VERTEXAI_API_KEY"}
)


def key_env(vendor: str) -> str:
    """The env var the answer writer's key is in: a gateway's own, else litellm's (``anthropic`` →
    ``ANTHROPIC_API_KEY``)."""
    name = vendor.strip().lower()
    if gateway := GATEWAYS.get(name):
        return gateway.key_env
    return _LITELLM_KEY_OVERRIDES.get(name, default_key_name(name))


def wire_model(config: AnswerWriterConfig) -> str:
    """The model as litellm calls (and prices) it: ``{vendor}/{model}``, or for a gateway ``{wire}/{model}``
    (``valar/claude-x`` → ``anthropic/claude-x``)."""
    return wire_name(config.vendor, config.model)


def wire_name(vendor: str, model: str) -> str:
    """``wire_model`` for a vendor and model given apart."""
    gateway = GATEWAYS.get(vendor)
    return f"{gateway.wire if gateway else vendor}/{model}"


# One completion of up to ``max_tokens`` (8000 for a reasoning model) takes a minute or two; five minutes leaves room
# for a slow gateway while a hung one is retried rather than holding the answer writer's slot.
COMPLETION_TIMEOUT_S = 300


class WrittenAnswer(Record):
    text: str
    step: Step  # step.kind == "answer_writer"


def _text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    return content if isinstance(content, str) else ""


def _finish_reason(response: Any) -> str | None:
    """Why the model stopped, as litellm reports it (``"stop"``, ``"length"``, ...); None when it doesn't say."""
    try:
        reason = response.choices[0].finish_reason
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return reason if isinstance(reason, str) else None


def _tokens(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    return getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


class AnswerWriter:
    def __init__(
        self,
        config: AnswerWriterConfig,
        *,
        statics: Path = STATICS,
        completion: Completion | None = None,
        cost: Callable[[Any], float | None] | None = None,
        is_retryable: Callable[[BaseException], bool] | None = None,
    ) -> None:
        """Reads the prompt file once; PinnedFileChanged when its sha256 isn't ``config.prompt_sha256``."""
        path = statics / config.prompt
        try:
            raw = pinned_file(path, sha256=config.prompt_sha256, pinned_by="the config")
        except OSError as error:
            raise AnswerWriterPromptUnreadable(
                f"the answer writer's prompt file {path} can't be read: {error}"
            ) from error
        self.config = config
        self.model = llm.model_name(config)
        self._wire_model = wire_model(config)
        self._gateway = GATEWAYS.get(config.vendor)
        self.template = raw.decode()
        if completion is None:
            completion = llm.import_litellm_offline().acompletion
        self._completion = completion
        self._cost = cost or llm.completion_cost
        self._is_retryable = is_retryable or llm.is_retryable

    async def write(self, prompt: Prompt, results_text: str) -> WrittenAnswer:
        """One completion. A reply of the server's longer than ``results_chars`` is ``ours``/``config`` before any call:
        cut, the answer would cite pages the writer never read. Else raises ``VendorFailure``: ``retryable`` for
        errors litellm marks retryable and for a blank completion, ``ours``/``empty`` for a blank one cut off by
        ``max_tokens``, ``ours``/``credit`` when out of credit, else ``ours``/``rejected``."""
        if self.config.results_as == "server_reply" and len(results_text) > self.config.results_chars:
            raise VendorFailure(
                "ours",
                "config",
                message=(
                    f"the server's reply is {len(results_text)} characters, more than [answer_writer] results_chars "
                    f"({self.config.results_chars}): raise results_chars"
                ),
            )
        content = self.template.format(question=prompt.asked_text(), results=results_text[: self.config.results_chars])
        started = time.monotonic()
        try:
            async with asyncio.timeout(COMPLETION_TIMEOUT_S):
                response = await self._completion(
                    model=self._wire_model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    messages=[{"role": "user", "content": content}],
                    **(self._gateway.route() if self._gateway else {}),
                )
        except TimeoutError:
            message = f"{self.model} wrote nothing in {COMPLETION_TIMEOUT_S}s"
            raise VendorFailure("retryable", "timeout", message=message) from None
        except Exception as error:
            # from None: litellm's exception can quote the Valar bearer key; it mustn't print as __cause__. The tool
            # redacts the failure's message (``tools.base.classified``).
            raise self._failure(error) from None
        text = _text(response)
        if not text.strip():
            raise self._blank_failure(response)
        return WrittenAnswer(text=text, step=self._step(response, time.monotonic() - started))

    def _blank_failure(self, response: Any) -> VendorFailure:
        """A blank completion: retryable, unless the model stopped on length. Then it spent the whole ``max_tokens``
        budget before any text (a reasoning model's hidden thinking counts against it), and the same request would
        again, so it's ours: the config's ``max_tokens`` is too small for this model."""
        if _finish_reason(response) != "length":
            return VendorFailure("retryable", "empty", message=f"{self.model} returned a blank completion")
        return VendorFailure(
            "ours",
            "empty",
            message=(
                f"{self.model} used up its max_tokens budget ({self.config.max_tokens}) before writing any text; "
                "a reasoning model spends it on hidden thinking first: raise [answer_writer] max_tokens (8000 or more)"
            ),
        )

    def _failure(self, error: Exception) -> VendorFailure:
        message = f"{self.model} failed: {described(error)}"
        if is_out_of_credit(message):
            return VendorFailure("ours", "credit", message=message)
        if self._is_retryable(error):
            return VendorFailure("retryable", "upstream", message=message)
        return VendorFailure("ours", "rejected", message=message)

    def _step(self, response: Any, latency_s: float) -> Step:
        tokens_in, tokens_out = _tokens(response)
        cost = self._cost(response)
        return Step(
            kind="answer_writer",
            latency_s=latency_s,
            cost_usd=cost,
            cost_source="estimated" if cost is not None else None,
            model=self.model,
            prompt_sha256=self.config.prompt_sha256,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
