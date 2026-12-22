"""The router wire format, schema 1, as this router reads and answers it: plain JSON objects in and out.

web-router hands a router plugin's ``route()`` the JSON object its ``remote`` router posts to a router service, and
reads the answer as a service's. This module holds the little of that format the router reads: the prompt, the
candidates (``tool``, ``provider``, ``mode``, ``measured``, ``id``), the URLs, the budget, the pinned tool and the
preference. Fields it does not read are ignored, as the format asks, so a later web-router can add some.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal, get_args

from webrouter_data_driven.errors import WireError

ToolName = Literal["search", "extract", "answer", "research", "browse"]
"""The methods web-router routes."""

Prefer = Literal["cheap", "fast", "accurate"]
"""What a call may prefer: the cheapest, the fastest or the most accurate backend first."""

WIRE_SCHEMA = 1
"""The wire format's major version this router speaks."""

WIRE_SCHEMA_KEY = "schema"

MSG_WIRE_SCHEMA = "the request has wire schema {got!r}; this router reads schema {want}"
MSG_WIRE_SHAPE = "the request is not a schema-1 router request: {why}"


@dataclass(frozen=True)
class Candidate:
    """One backend, or one vendor mode of it, the call may run."""

    tool: ToolName
    provider: str
    mode: str | None
    measured: bool
    """``False`` for a keyless tier or a backend with its own options: not what a benchmark measured."""
    id: str
    """``tool:provider``, or ``tool:provider:mode``: the name the decision uses."""


@dataclass(frozen=True)
class Budget:
    """What the call may spend: dollars left and seconds; either may be unset."""

    max_cost_usd: float | None
    time_limit_s: float | None


@dataclass(frozen=True)
class Request:
    """What the router reads of a call."""

    prompt: str
    candidates: tuple[Candidate, ...]
    urls: tuple[str, ...] = ()
    budget: Budget | None = None
    pinned_tool: ToolName | None = None
    prefer: Prefer | None = None


@dataclass(frozen=True)
class Decision:
    """The router's answer: the methods to try in order, and for the one that runs, its backends or candidates."""

    tools: list[ToolName]
    attempts: list[str] | None = None
    providers: dict[ToolName, list[str]] | None = None
    params: dict[ToolName, dict[str, Any]] | None = None
    confidence: float | None = None
    reason: str | None = None
    prefer: Prefer | None = None

    def to_wire(self) -> dict[str, Any]:
        """The JSON object web-router reads: ``"schema": 1`` first, unset fields left out."""
        body = {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}
        return {WIRE_SCHEMA_KEY: WIRE_SCHEMA, **body}


def _candidate(data: Mapping[str, Any]) -> Candidate:
    tool, provider, mode = data["tool"], data["provider"], data.get("mode")
    default = f"{tool}:{provider}" + (f":{mode}" if mode else "")
    return Candidate(tool, provider, mode, data.get("measured", True), data.get("id") or default)


def _budget(data: Mapping[str, Any] | None) -> Budget | None:
    if data is None:
        return None
    return Budget(data.get("max_cost_usd"), data.get("time_limit_s"))


def request_from_wire(data: Mapping[str, Any]) -> Request:
    """The :class:`Request` a schema-1 wire object carries; fields this router does not read are ignored.

    Raises:
        WireError: for another schema, or an object missing what every request carries.
    """
    schema = data.get(WIRE_SCHEMA_KEY) if isinstance(data, Mapping) else None
    if schema != WIRE_SCHEMA or isinstance(schema, bool):
        raise WireError(MSG_WIRE_SCHEMA.format(got=schema, want=WIRE_SCHEMA))
    try:
        candidates: Sequence[Mapping[str, Any]] = data["candidates"]
        prefer = data.get("prefer")
        return Request(
            prompt=str(data["prompt"]),
            candidates=tuple(_candidate(candidate) for candidate in candidates),
            urls=tuple(data.get("urls") or ()),
            budget=_budget(data.get("budget")),
            pinned_tool=data.get("pinned_tool"),
            prefer=prefer if prefer in get_args(Prefer) else None,  # a later version's preference: no opinion on it
        )
    except (KeyError, TypeError) as exc:
        raise WireError(MSG_WIRE_SHAPE.format(why=f"{type(exc).__name__} {exc}")) from exc
