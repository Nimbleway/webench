"""What a run can see of the calls inside one answer, while the judge knows nothing of runs: its events (``emit``,
the lines of ``events.jsonl``) and its trace (``traced``, every model call and tool call in full). Both are off unless
the caller turns them on for its context (``events_to``, ``tracing``); worker threads see them when run in a copy of
that context (``contextvars.copy_context().run``), as the judge's are.

Neither ever holds a key: a trace keeps what the model was sent and wrote, never a request's headers.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

EventSink = Callable[[dict[str, Any]], None]

_EVENTS: contextvars.ContextVar[tuple[EventSink, dict[str, Any]] | None] = contextvars.ContextVar(
    "web_evals_events", default=None
)


@contextmanager
def events_to(sink: EventSink | None = None, **fields: Any) -> Iterator[None]:
    """Send the events of this context to ``sink`` (or the one already set), each with ``fields`` added."""
    current = _EVENTS.get()
    target = sink or (current[0] if current else None)
    if target is None:
        yield
        return
    token = _EVENTS.set((target, {**(current[1] if current and not sink else {}), **fields}))
    try:
        yield
    finally:
        _EVENTS.reset(token)


def emit(event: str, **fields: Any) -> None:
    """One event (``answer_start``, ``model_retry`` ...) to this context's sink, if any."""
    current = _EVENTS.get()
    if current is not None:
        sink, context = current
        sink({"event": event, **context, "step": _STEP.get(), **fields})


class Trace:
    """One answer's model and tool calls in the order they finished, each with its step (``step``) and its time
    from the trace's start. Thread-safe."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._systems: set[str] = set()

    def add(self, kind: str, fields: dict[str, Any]) -> None:
        with self._lock:
            # A system prompt is kept the first time it is sent: a tool loop sends the same one every turn.
            system = fields.get("system")
            if system is not None:
                if system in self._systems:
                    fields = {k: v for k, v in fields.items() if k != "system"}
                else:
                    self._systems.add(system)
            self.entries.append(
                {"kind": kind, "step": _STEP.get(), "t": round(time.monotonic() - self._started, 2), **fields}
            )


_TRACE: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("web_evals_trace", default=None)
_STEP: contextvars.ContextVar[str | None] = contextvars.ContextVar("web_evals_step", default=None)


@contextmanager
def tracing() -> Iterator[Trace]:
    """Trace this context's calls into a new ``Trace``."""
    trace = Trace()
    token = _TRACE.set(trace)
    try:
        yield trace
    finally:
        _TRACE.reset(token)


def tracing_on() -> bool:
    """Whether this context is traced: a caller can skip building what only a trace would keep."""
    return _TRACE.get() is not None


def traced(kind: str, **fields: Any) -> None:
    """One call into this context's trace, if any."""
    trace = _TRACE.get()
    if trace is not None:
        trace.add(kind, fields)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Name what this context's calls are for (``verify``, ``judge:coverage``), after any step already named
    (``repeat 2/judge:coverage``)."""
    parent = _STEP.get()
    token = _STEP.set(f"{parent}/{name}" if parent else name)
    try:
        yield
    finally:
        _STEP.reset(token)
