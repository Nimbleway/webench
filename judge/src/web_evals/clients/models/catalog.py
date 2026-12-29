"""LiteLLM's model list: the one way web-evals imports LiteLLM, and every lookup in its bundled list of models
(price, output limit, prompt caching, reply-schema and thinking-budget support), plus how a Claude model's thinking is
asked for, read from its name (``thinking_control``).

Names are LiteLLM model names (``gpt-4.1``, ``openrouter/z-ai/glm-5``, ``bedrock/<bedrock id>``). A model the list
doesn't know gets the safe answer: no price, no limit, no cache marks, no reply schema, no thinking budget.
"""

from __future__ import annotations

import os
import re
from functools import cache
from importlib import metadata
from types import ModuleType
from typing import Any, Literal, NamedTuple

from packaging.requirements import Requirement

# How a model's thinking is asked for: an effort level with adaptive thinking (``effort``), a token budget
# (``budget``), or not at all (None: the provider's default).
ThinkingControl = Literal["effort", "budget"]


def litellm_problem() -> str | None:
    """Why LiteLLM can't serve a model here: not installed, or a version outside the range of the ``litellm`` extra,
    which pip enforces only when the extra is asked for. None if it can."""
    install = 'pip install "web-evals[litellm]"'
    try:
        found = metadata.version("litellm")
    except metadata.PackageNotFoundError:
        return f"needs LiteLLM: {install}"
    supported = next(r.specifier for r in map(Requirement, metadata.requires("web-evals") or ()) if r.name == "litellm")
    if not supported.contains(found, prereleases=True):
        return f"needs LiteLLM {supported}, not {found}: {install}"
    return None


@cache
def import_litellm() -> ModuleType:
    """LiteLLM, imported on first use, never by ``import web_evals``.

    Its import has side effects a library must not impose on every caller: it loads the current directory's .env
    into os.environ (``LITELLM_MODE=DEV``, its default) and downloads its model price list from GitHub (which waits
    out a timeout on a host without internet). Both are switched off unless the caller set them.
    """
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm as module

    module.suppress_debug_info = True
    return module


def _info(model: str) -> dict[str, Any] | None:
    try:
        return dict(import_litellm().get_model_info(model))
    except Exception:  # noqa: BLE001 — LiteLLM raises a bare Exception for a model it does not list
        return None


class ListedPrice(NamedTuple):
    """US dollars per token, as LiteLLM's list gives them."""

    input: float
    output: float
    cache_read: float
    cache_write: float


@cache
def price(model: str) -> ListedPrice | None:
    """``model``'s price per token; None when unlisted, when the list prices both input and output at 0 (unknown, never
    free), or when LiteLLM is missing or outside the supported range. A missing cache price is the input price."""
    if litellm_problem():
        return None
    info = _info(model) or {}
    given, output = info.get("input_cost_per_token"), info.get("output_cost_per_token")
    if given is None or output is None or (given == 0 and output == 0):
        return None
    return ListedPrice(
        input=float(given),
        output=float(output),
        cache_read=float(info.get("cache_read_input_token_cost") or given),
        cache_write=float(info.get("cache_creation_input_token_cost") or given),
    )


@cache
def output_limit(model: str) -> int | None:
    """The most ``model`` may write per reply (its ``max_output_tokens``, else ``max_tokens``); None when unlisted."""
    info = _info(model) or {}
    limit = info.get("max_output_tokens") or info.get("max_tokens")
    return int(limit) if limit else None


# Providers that read Anthropic-style ``cache_control`` marks. Elsewhere a call goes unmarked: OpenAI and most others
# cache a repeated prefix on their own, and Gemini's context caching is a separate, billed resource.
_CACHE_MARK_PROVIDERS = frozenset({"anthropic", "bedrock", "openrouter"})


@cache
def reads_cache_marks(model: str) -> bool:
    """Whether a call to ``model`` may carry prompt-cache marks: its provider reads them and the list says the model
    caches prompts. An unlisted model gets none, so a mark never fails a call."""
    try:
        provider = import_litellm().get_llm_provider(model)[1]
    except Exception:  # noqa: BLE001 — LiteLLM raises a bare Exception for a model it can't place
        return False
    info = _info(model)
    return info is not None and provider in _CACHE_MARK_PROVIDERS and bool(info.get("supports_prompt_caching"))


@cache
def takes_thinking_budget(model: str) -> bool:
    """Whether the list says ``model`` reasons and LiteLLM sends it a ``thinking`` budget (Anthropic's form: Claude,
    Gemini and the like; not OpenAI's reasoning models, which take only an effort)."""
    try:
        litellm = import_litellm()
        return bool(litellm.supports_reasoning(model=model)) and "thinking" in (
            litellm.get_supported_openai_params(model=model) or []
        )
    except Exception:  # noqa: BLE001 — a model the list doesn't know is asked without one
        return False


# A Claude model id in any host's spelling: ``claude-opus-4-7``, ``claude-sonnet-4-5-20250929-v1:0``,
# ``claude-3-7-sonnet-20250219``, ``claude-opus-4.7`` (OpenRouter), after any prefix (``us.anthropic.``,
# ``anthropic/``, ``bedrock/``). Groups: the generation's major and minor number; a date is not a minor number.
_CLAUDE = re.compile(r"\bclaude-(?:[a-z]+-)?(\d+)(?:[-.](\d{1,2}))?(?!\d)")
# Claude families named without a generation number that think like the newest Claude models.
_EFFORT_FAMILIES = re.compile(r"\b(?:fable|mythos)\b")
# The first Claude generation that thinks by effort (adaptive thinking; it refuses or deprecates a token budget).
_FIRST_EFFORT_GENERATION = (4, 6)
# The first Claude generation that thinks at all (extended thinking, by a token budget).
_FIRST_THINKING_GENERATION = (3, 7)


def claude_generation(model: str) -> tuple[int, int] | None:
    """The ``(major, minor)`` generation of a Claude ``model`` id in any host's spelling (``(4, 7)`` for
    ``us.anthropic.claude-opus-4-7``, ``(3, 7)`` for ``claude-3-7-sonnet``, ``(4, 0)`` for
    ``claude-sonnet-4-20250514``); None for a model that isn't Claude or whose id gives no number."""
    found = _CLAUDE.search(model.lower())
    return None if found is None else (int(found.group(1)), int(found.group(2) or 0))


def is_claude(model: str) -> bool:
    """Whether ``model`` names an Anthropic Claude model (Fable and Mythos included), whatever host serves it."""
    lowered = model.lower()
    return "claude-" in lowered or _EFFORT_FAMILIES.search(lowered) is not None


def claude_thinking_control(model: str) -> ThinkingControl | None:
    """How a Claude ``model`` is asked to think, read from its id: ``effort`` for Claude 4.6 and newer, Fable and
    Mythos (adaptive thinking at an effort level; 4.7 and newer refuse a token budget and any temperature), and for a
    Claude id whose generation can't be read (a newer naming); ``budget`` for Claude 3.7 to 4.5; None for an older
    Claude, which doesn't think, and for any model that isn't Claude."""
    if not is_claude(model):
        return None
    generation = claude_generation(model)
    if _EFFORT_FAMILIES.search(model.lower()) or generation is None or generation >= _FIRST_EFFORT_GENERATION:
        return "effort"
    return "budget" if generation >= _FIRST_THINKING_GENERATION else None


def thinking_control(model: str) -> ThinkingControl | None:
    """How ``model`` (a LiteLLM model name) is asked to think: a Claude model by its generation
    (``claude_thinking_control``), any other by the list (``budget`` where it takes one, else None)."""
    if is_claude(model):
        return claude_thinking_control(model)
    return "budget" if takes_thinking_budget(model) else None


def takes_reply_schema(model: str) -> bool:
    """Whether the list says ``model`` takes a JSON-Schema ``response_format``."""
    try:
        return bool(import_litellm().supports_response_schema(model=model))
    except Exception:  # noqa: BLE001 — a model the list doesn't know is asked without one
        return False
