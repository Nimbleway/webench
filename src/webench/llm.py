"""litellm as webench uses it, for the answer writer and the judge's token costs: model names, token prices, a
completion's cost, the request parameters a model refuses and which failures are worth retrying. litellm is imported
only inside these functions (it's heavy), so the rules and most tests never load it. The answer writer, the
closed-book client and the dry run's checks load it through ``import_litellm_offline``, so requests are checked and
priced from the model map litellm ships, never one fetched at import.
"""

import inspect
import os
import sys
from collections.abc import Callable, Mapping
from types import MappingProxyType, ModuleType
from typing import Any

from webench.models import AnswerWriterConfig

TokenPrice = Callable[[str, int, int], float | None]
"""``(model, tokens in, tokens out) -> USD``, or None when litellm can't price the model."""


LOCAL_COST_MAP = "LITELLM_LOCAL_MODEL_COST_MAP"

# A web-evals model ref's prefix → how litellm names that model (``valar:<m>[@<window>]`` → ``<m>``).
_JUDGE_MODEL_PREFIXES: Mapping[str, Callable[[str], str]] = MappingProxyType(
    {"valar:": lambda model: model.split("@", 1)[0], "bedrock:": lambda model: f"bedrock/{model}"}
)


def model_name(config: AnswerWriterConfig) -> str:
    """The answer writer's model as records name it: ``{vendor}/{model}``, the vendor as chosen (``valar/...``)."""
    return f"{config.vendor}/{config.model}"


def judge_model_name(ref: str) -> str:
    """A web-evals model ref as litellm names it: ``valar:<m>[@<w>]`` → ``<m>``; ``bedrock:<m>`` → ``bedrock/<m>``."""
    prefix = next((prefix for prefix in _JUDGE_MODEL_PREFIXES if ref.startswith(prefix)), None)
    return ref if prefix is None else _JUDGE_MODEL_PREFIXES[prefix](ref.removeprefix(prefix))


def token_price(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """litellm's price for ``model``'s tokens (a web-evals ref is mapped first); None when it has no price."""
    import litellm

    try:
        cost_in, cost_out = litellm.cost_per_token(
            model=judge_model_name(model), prompt_tokens=tokens_in, completion_tokens=tokens_out
        )
    except Exception:  # litellm raises a plain Exception for a model it can't map
        return None
    return float(cost_in) + float(cost_out)


def import_litellm_offline() -> ModuleType:
    """Import litellm with the model map it ships: it otherwise fetches the map when first imported, and a dry run
    makes no network call. The flag is set only around that import (litellm reads it there), so nothing else in this
    process, nor a subprocess it starts, inherits it. Returns the module: import litellm through this, never before."""
    if "litellm" in sys.modules:
        # Not sys.modules["litellm"]: another thread may still be importing it, and the import statement waits for that.
        import litellm

        return litellm
    before = os.environ.get(LOCAL_COST_MAP)
    os.environ[LOCAL_COST_MAP] = "True"
    try:
        import litellm
    finally:
        if before is None:
            del os.environ[LOCAL_COST_MAP]
        else:
            os.environ[LOCAL_COST_MAP] = before
    return litellm


def offline_token_price(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """``token_price``, from the model map litellm ships (no network call): what a dry run prices with."""
    import_litellm_offline()
    return token_price(model, tokens_in, tokens_out)


def refused_params(wire_model: str, *, temperature: float | None, max_tokens: int) -> str | None:
    """Why litellm refuses this request before sending it (a temperature value the model doesn't take, say, or a
    provider it can't route to), or None when it accepts it. It checks from the model map it ships. litellm's message
    is cut before its own advice (``drop_params``), which webench doesn't offer: a dropped parameter would change a
    hashed value unseen."""
    litellm = import_litellm_offline()
    try:
        model, provider, *_ = litellm.get_llm_provider(wire_model)
        litellm.utils.get_optional_params(
            model=model, custom_llm_provider=provider, temperature=temperature, max_tokens=max_tokens
        )
    except litellm.exceptions.BadRequestError as error:
        # ponytail: litellm's internal get_optional_params and its message wording, pinned by uv.lock.
        return str(error).split(" To drop unsupported")[0]
    return None


def completion_cost(response: Any) -> float | None:
    """litellm's cost of one completion; None for an unpriced model, rather than a guess."""
    import litellm

    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception:  # an unpriced model: no cost rather than a guess
        return None


def is_retryable(exc: BaseException) -> bool:
    """Whether litellm marks the failure as passing: a rate limit, a timeout, a dropped connection, a 5xx (500, 502
    and 503 are each a class of their own)."""
    from litellm.exceptions import (
        APIConnectionError,
        BadGatewayError,
        InternalServerError,
        RateLimitError,
        ServiceUnavailableError,
        Timeout,
    )

    retryable = (
        RateLimitError,
        Timeout,
        APIConnectionError,
        InternalServerError,
        BadGatewayError,
        ServiceUnavailableError,
    )
    return isinstance(exc, retryable)


async def close_cached_clients() -> None:
    """Close the HTTP client litellm caches per LLM vendor (it never closes them, so a run's answer-writer connections
    stay open until the process exits). litellm's own ``close_litellm_async_clients`` leaves them open in the version
    pinned here, so each cached handler is closed directly. Does nothing when litellm was never imported."""
    if (litellm := sys.modules.get("litellm")) is None:
        return
    for handler in list(litellm.in_memory_llm_clients_cache.cache_dict.values()):
        if not callable(close := getattr(handler, "close", None)):
            continue
        closing = close()  # an async handler's is awaited; a sync handler's has closed it already
        if inspect.isawaitable(closing):
            await closing
