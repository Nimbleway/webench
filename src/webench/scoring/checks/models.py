"""The model a judge check calls (the side-by-side comparer, the closed-book answerer): one completion, its text and
its cost. litellm is imported only by ``LitellmClient``, so the checks and their tests never load it."""

import os
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Protocol

from webench import llm
from webench.answer_writer import COMPLETION_TIMEOUT_S, GATEWAYS, key_env, wire_name
from webench.errors import ModelKeyMissing
from webench.models import Record

# The start of a model's own name (after the last "/") → the family that trains it. A gateway serves other families'
# models, so its name says nothing: ``valar/claude-x`` is Anthropic's.
_FAMILIES: Mapping[str, str] = MappingProxyType(
    {
        "claude": "anthropic",
        "gpt": "openai",
        "o1": "openai",
        "o3": "openai",
        "o4": "openai",
        "gemini": "google",
        "gemma": "google",
        "llama": "meta",
        "deepseek": "deepseek",
        "glm": "zhipu",
        "qwen": "qwen",
        "mistral": "mistral",
        "kimi": "moonshot",
        "minimax": "minimax",
    }
)


# A family's name start anywhere a model's name starts a part: ``claude-x``, and a cloud's ``us.anthropic.claude-x``.
_FAMILY_START = re.compile(rf"(?:^|[.:_-])({'|'.join(_FAMILIES)})")


class Completion(Record):
    text: str
    cost_usd: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


class ModelClient(Protocol):
    def complete(self, model: str, prompt: str, *, max_tokens: int) -> Completion: ...


def model_family(model: str) -> str:
    """Who trains ``model`` (``vendor/name``): from the first part of the name that starts as a family's models do
    (``_FAMILIES``), else the vendor's name."""
    name = model.rsplit("/", 1)[-1].strip().lower()
    if (found := _FAMILY_START.search(name)) is not None:
        return _FAMILIES[found.group(1)]
    return model_vendor(model)


def model_vendor(model: str) -> str:
    return model.split("/", 1)[0].strip().lower()


def require_model_key(model: str, env: Mapping[str, str]) -> None:
    """ModelKeyMissing unless the env has the key ``model``'s vendor is called with."""
    name = key_env(model_vendor(model))
    if not env.get(name):
        raise ModelKeyMissing(f"{model} needs {name}: set it in .env or ~/.config/webrouter/*.env")


def estimated_cost(model: str, prompt_chars: int, max_tokens: int) -> float | None:
    """One call's price at about four characters a token, every output token used; None when unpriced."""
    return llm.offline_token_price(_wire(model), prompt_chars // 4, max_tokens)


def _wire(model: str) -> str:
    vendor, slash, name = model.partition("/")
    return wire_name(vendor.strip().lower(), name) if slash else model


class LitellmClient:
    """One completion through litellm, as ``{vendor}/{model}``; a gateway vendor (Valar) is reached at its own URL.
    Keys are read from the process environment, which the command exports first."""

    def complete(self, model: str, prompt: str, *, max_tokens: int) -> Completion:
        litellm = llm.import_litellm_offline()

        gateway = GATEWAYS.get(model_vendor(model))
        route: dict[str, Any] = gateway.route() if gateway else {}
        response = litellm.completion(
            model=_wire(model),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            timeout=COMPLETION_TIMEOUT_S,
            **route,
        )
        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError):
            text = ""
        usage = getattr(response, "usage", None)
        return Completion(
            text=text if isinstance(text, str) else "",
            cost_usd=llm.completion_cost(response),
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
        )


def production_models(env: Mapping[str, str]) -> ModelClient:
    """litellm, with the checked environment exported so it calls with the keys that were checked."""
    os.environ.update(env)
    return LitellmClient()
