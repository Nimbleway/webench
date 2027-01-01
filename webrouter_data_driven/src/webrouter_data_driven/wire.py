"""The router wire format, schema 1, as this router reads and answers it: plain JSON objects in and out.

web-router hands a router plugin's ``route()`` the JSON object its ``remote`` router posts to a router service, and
reads the answer as a service's. This module holds the little of that format the router reads: the prompt, the
candidates (``tool``, ``provider``, ``mode``, ``measured``, ``id``, ``est_cost_usd``), the URLs, the budget,
the pinned tool, the preference and the call's own goal. Fields it does not read are ignored, as the format asks,
so a later web-router can add some.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Final, Literal, cast, get_args

from webrouter_data_driven.errors import WireError

ToolName = Literal["search", "extract", "answer", "research", "browse"]
"""The methods web-router routes."""

Prefer = Literal["cheap", "fast", "accurate"]
"""What a call may prefer: the cheapest, the fastest or the most accurate backend first."""

OptimizeFor = Literal["balanced", "cost", "speed", "quality"]
"""What a router, or one call, puts first: the name and values to use in new code, each a :data:`Prefer` or none."""

PREFER_OF: Final[Mapping[OptimizeFor, Prefer | None]] = MappingProxyType(
    {"balanced": None, "cost": "cheap", "speed": "fast", "quality": "accurate"}
)

WIRE_SCHEMA = 1
"""The wire format's major version this router speaks."""

WIRE_SCHEMA_KEY = "schema"

MSG_WIRE_SCHEMA = "the request has wire schema {got!r}; this router reads schema {want}"
MSG_WIRE_SHAPE = "the request is not a schema-1 router request: {why}"
MSG_WIRE_FIELD = "{name} is {got!r}, not {want}"


def default_id(tool: str, provider: str, mode: str | None) -> str:
    return f"{tool}:{provider}" + (f":{mode}" if mode else "")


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
    est_cost_usd: float | None = None
    """What web-router's price list says one call costs, in US dollars; ``None`` when it doesn't say."""

    @property
    def backend(self) -> str:
        """``tool:provider``, with the mode when there is one: how a measured row names it (``MethodRow.id``). The same
        for a vendor mode offered as a ``mode`` and one pinned in the chain, whose ``provider`` holds it."""
        return default_id(self.tool, self.provider, self.mode)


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
    optimize_for: OptimizeFor | None = None
    """The goal set on this one call, which wins over the router's own."""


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


def _bad_field(name: str, got: object, want: str) -> WireError:
    return WireError(MSG_WIRE_SHAPE.format(why=MSG_WIRE_FIELD.format(name=name, got=got, want=want)))


def _candidate(data: Mapping[str, Any]) -> Candidate:
    tool, provider, mode = data["tool"], data["provider"], data.get("mode")
    measured = data.get("measured", True)
    if not isinstance(measured, bool):
        raise _bad_field("measured", measured, "a boolean")
    cost = _finite(data, "est_cost_usd", name="est_cost_usd")
    return Candidate(tool, provider, mode, measured, data.get("id") or default_id(tool, provider, mode), cost)


def _budget(data: Mapping[str, Any] | None) -> Budget | None:
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise _bad_field("budget", data, "an object")
    cost, time = (_finite(data, key, name=f"budget.{key}") for key in ("max_cost_usd", "time_limit_s"))
    return Budget(cost, time)


def _finite(data: Mapping[str, Any], key: str, *, name: str) -> float | None:
    """The field ``key``, called ``name`` in an error: unset, or a finite number (a bool is an ``int`` to Python, and no
    number here)."""
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise _bad_field(name, value, "a finite number")
    return value


def _pinned(tool: Any) -> ToolName | None:
    if tool is not None and tool not in get_args(ToolName):
        raise _bad_field("pinned_tool", tool, f"one of {', '.join(get_args(ToolName))}")
    return cast("ToolName | None", tool)


def request_from_wire(data: Mapping[str, Any]) -> Request:
    """The :class:`Request` a schema-1 wire object carries; fields this router does not read are ignored.

    Raises:
        WireError: for another schema, an object missing what every request carries, or a budget, pinned tool or
            ``measured`` flag of the wrong type.
    """
    schema = data.get(WIRE_SCHEMA_KEY) if isinstance(data, Mapping) else None
    if schema != WIRE_SCHEMA or isinstance(schema, bool):
        raise WireError(MSG_WIRE_SCHEMA.format(got=schema, want=WIRE_SCHEMA))
    try:
        candidates: Sequence[Mapping[str, Any]] = data["candidates"]
        prefer, goal = data.get("prefer"), data.get("optimize_for")
        return Request(
            prompt=str(data["prompt"]),
            candidates=tuple(_candidate(candidate) for candidate in candidates),
            urls=tuple(data.get("urls") or ()),
            budget=_budget(data.get("budget")),
            pinned_tool=_pinned(data.get("pinned_tool")),
            prefer=prefer if prefer in get_args(Prefer) else None,  # a later version's preference: no opinion on it
            optimize_for=goal if goal in get_args(OptimizeFor) else None,  # the same for a later version's goal
        )
    except (KeyError, TypeError) as exc:
        raise WireError(MSG_WIRE_SHAPE.format(why=f"{type(exc).__name__} {exc}")) from exc
