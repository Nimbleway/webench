"""Token usage per model for every successful model call made while a meter is active."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from web_evals.clients.models.payloads import ConverseUsage


@dataclass(frozen=True)
class ModelUsage:
    """One model's metered calls and tokens, and what its host said served them (``served_as``, sorted)."""

    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    served_as: tuple[str, ...]


class LLMUsageMeter:
    """Tokens per model for every successful Converse call made while the meter is active.
    Thread-safe; it counts tokens, not money."""

    _FIELDS = ("calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_model: dict[str, dict[str, int]] = {}
        self._served: dict[str, set[str]] = {}

    def record(self, model_id: str, usage: ConverseUsage, served: str | None = None) -> None:
        with self._lock:
            if served:
                self._served.setdefault(model_id, set()).add(served)
            row = self._by_model.setdefault(model_id, dict.fromkeys(self._FIELDS, 0))
            row["calls"] += 1
            row["input_tokens"] += usage.input_tokens
            row["output_tokens"] += usage.output_tokens
            row["cache_read_tokens"] += usage.cache_read_tokens
            row["cache_write_tokens"] += usage.cache_write_tokens

    def records(self) -> list[ModelUsage]:
        """One row per model, by model id."""
        with self._lock:
            return [
                ModelUsage(model=m, **v, served_as=tuple(sorted(self._served.get(m, ()))))
                for m, v in sorted(self._by_model.items())
            ]


_ACTIVE_METERS: contextvars.ContextVar[tuple[LLMUsageMeter, ...]] = contextvars.ContextVar(
    "web_evals_llm_usage_meters", default=()
)


@contextmanager
def llm_usage_meter() -> Iterator[LLMUsageMeter]:
    """Meter model usage in this context. Meters nest (an item meter inside a task meter
    both count); worker threads see them when run via ``contextvars.copy_context().run``."""
    meter = LLMUsageMeter()
    token = _ACTIVE_METERS.set((*_ACTIVE_METERS.get(), meter))
    try:
        yield meter
    finally:
        _ACTIVE_METERS.reset(token)


def record_usage(model_id: str, usage: ConverseUsage, served: str | None = None) -> None:
    """Count one billed reply's ``usage`` on every active meter, and what its host said served it (``served``)."""
    for meter in _ACTIVE_METERS.get():
        meter.record(model_id, usage, served)
