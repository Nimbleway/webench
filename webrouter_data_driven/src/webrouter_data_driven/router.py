"""The ``data-driven`` router plugin: a request's method, and its backend and tier, from tables shipped as a release.

It needs no key and calls nothing. Five regular expressions read the prompt (:mod:`.features`), and the shipped
tool table (:mod:`.table`) says which methods the training requests with those values were served by, most common
first. Two rules then refine the first method:

- When it is search or research, the search-or-research model (:mod:`.stage2`) picks between the two.
- When it is extract and the router was built with ``browse=True``, the browse rule (:mod:`.browse_rule`) turns
  a request to find something by using a site into browse.
- When it is extract or browse and the call names no URL it may read, search runs instead, and the
  search-or-research model then picks between the two as it does for any search.

Under a cost budget, a research or browse call whose cheapest measured tier the call can run costs more than half
the budget left runs search instead (extract, for a browse whose URL the call may read). A call whose only backends
have no row keeps its method: web-router's own price list already held them to the budget. Otherwise its tier is the
best measured quality that fits the budget left, which can be more than half of it.

The method that runs then has its backends ranked from what a benchmark measured, the method table
(:mod:`.methods`), with the tier as the call's ``effort`` or a vendor mode. A release with no search rows there
ranks search from its provider table (:mod:`.providers`). :mod:`.lines` orders them: with no budget, the best
quality for its cost (the cheapest tier as good as the best within the measures' confidence intervals); under a
budget, the best quality that fits the budget left. ``optimize_for`` (or the older ``prefer``) walks the cost or
speed line instead. With neither a cost budget nor one of those lines, an arm the method table names as the method's
first choice goes ahead of the rest. Every other backend runs after, in ``auto``'s order. web-router builds it from the
``webrouter.routers`` entry point when a call names ``router="data-driven"``, and speaks to it in the router wire
format (:mod:`.wire`); it declares ``route_tools=[]``, so only web-router's ``plan()`` and ``run()`` ask it.

``browse`` is ranked only by a router built with ``browse=True``: a browser agent is slow and billed, so a caller
opts in. ``answer`` is not a method the table was trained on, so it is never picked.
"""

from __future__ import annotations

import math
from typing import Any, cast, get_args

from webrouter_data_driven.browse_rule import browse_rule
from webrouter_data_driven.constants import (
    DATA_DRIVEN_BIG_CALL_SHARE,
    DATA_DRIVEN_LAST_RESORT,
    DATA_DRIVEN_MODE_TIERED,
    DATA_DRIVEN_NEEDS_URL,
    DATA_DRIVEN_ORDER_BUDGET,
    DATA_DRIVEN_ORDER_FIRST,
    DATA_DRIVEN_ORDERS,
    DATA_DRIVEN_REASON,
    DATA_DRIVEN_REASON_BACKENDS,
    DATA_DRIVEN_REASON_BIG_CALL,
    DATA_DRIVEN_REASON_BROWSE_RULE,
    DATA_DRIVEN_REASON_LAST_RESORT,
    DATA_DRIVEN_REASON_NO_BACKEND,
    DATA_DRIVEN_REASON_NO_URL,
    DATA_DRIVEN_REASON_OVERALL,
    DATA_DRIVEN_REASON_STAGE2,
    DATA_DRIVEN_REASON_TIERS,
    DATA_DRIVEN_ROUTER_NAME,
    DATA_DRIVEN_TIERED,
    MSG_DATA_DRIVEN_BROWSE,
    MSG_OPTIMIZE_FOR,
    MSG_PREFER,
)
from webrouter_data_driven.errors import RouterConfigError
from webrouter_data_driven.lines import budgeted, runnable, search_attempts, tier_rows
from webrouter_data_driven.methods import MethodRow, MethodTable, shipped_methods
from webrouter_data_driven.providers import ProviderTable, shipped_providers
from webrouter_data_driven.stage2 import Stage2, shipped_stage2
from webrouter_data_driven.table import Row, ToolTable, shipped_table
from webrouter_data_driven.wire import (
    PREFER_OF,
    WIRE_SCHEMA,
    Decision,
    OptimizeFor,
    Prefer,
    Request,
    ToolName,
    request_from_wire,
)


def checked_prefer(prefer: object, optimize_for: object) -> Prefer | None:
    """The preference to rank by, from either name: ``optimize_for`` wins, and ``balanced`` is none.

    Raises:
        RouterConfigError: for an unknown value of either, such as ``prefer="cheapest"``.
    """
    known = get_args(Prefer)
    if not (prefer is None or (isinstance(prefer, str) and prefer in known)):
        raise RouterConfigError(MSG_PREFER.format(known=", ".join(map(repr, known)), got=prefer))
    if optimize_for is None:
        return cast("Prefer | None", prefer)
    if isinstance(optimize_for, str) and optimize_for in PREFER_OF:
        return PREFER_OF[cast("OptimizeFor", optimize_for)]
    raise RouterConfigError(MSG_OPTIMIZE_FOR.format(known=", ".join(map(repr, PREFER_OF)), got=optimize_for))


def _first(tool: ToolName, tools: list[ToolName]) -> list[ToolName]:
    return [tool, *(other for other in tools if other != tool)]


class DataDrivenRouter:
    """``router="data-driven"``: asked by ``plan()`` and ``run()`` alone, named ``data-driven``."""

    router_name = DATA_DRIVEN_ROUTER_NAME

    def __init__(
        self, *, browse: bool = False, prefer: Prefer | None = None, optimize_for: OptimizeFor | None = None
    ) -> None:
        """
        Args:
            browse: Whether ``browse`` may be ranked; without it, the row's next method is.
            prefer: The older name of ``optimize_for``: ``cheap``, ``fast`` or ``accurate``.
            optimize_for: How measured backends are ordered: ``cost``, ``speed``, ``quality`` or ``balanced``. It wins
                over ``prefer``. Unset or ``balanced``, a request's own ``prefer`` is used; with neither, the best
                quality for its cost goes first, or under a budget the best quality that fits it. A request that
                carries its own ``optimize_for`` is ordered by that instead.

        Raises:
            RouterConfigError: for a ``browse`` that is not a bool, or an unknown goal or preference.
            ReleaseError: for a shipped release this version cannot read.
        """
        if not isinstance(browse, bool):
            raise RouterConfigError(MSG_DATA_DRIVEN_BROWSE.format(got=browse))
        self.browse, self.prefer = browse, checked_prefer(prefer, optimize_for)
        self.table: ToolTable = shipped_table()
        self.providers: ProviderTable = shipped_providers()
        self.methods: MethodTable = shipped_methods()
        self.stage2: Stage2 | None = shipped_stage2()
        measured = self.methods if self.methods.of("search") else self.providers
        self.extra_modes = {**self.methods.extra_modes, **measured.extra_modes}
        self.measured_costs = self.methods.measured_costs

    @property
    def version(self) -> str:
        """The trained release this router decides with, such as ``0.2.0``."""
        return self.table.version

    def describe(self) -> dict[str, Any]:
        """What web-router reads once when it builds the router: its wire schema, its release, and that it ranks no
        method for ``auto`` or vendor mode by itself; the vendor modes its tables measured, and what they cost where
        web-router's price list has no price."""
        costs = [
            {"method": method, "provider": provider, "mode": mode, "usd": usd}
            for (method, provider, mode), usd in self.measured_costs.items()
        ]
        return {
            "schema": WIRE_SCHEMA,
            "version": self.version,
            "route_tools": [],
            "route_modes": False,
            "extra_modes": {backend: list(modes) for backend, modes in self.extra_modes.items()},
            "measured_costs": costs,
        }

    def route(self, request: dict[str, Any]) -> dict[str, Any]:
        """A schema-1 wire request in, a schema-1 wire decision out (:meth:`decide`)."""
        return self.decide(request_from_wire(request)).to_wire()

    def decide(self, req: Request) -> Decision:
        """The methods of the prompt's row, refined by the rules, then ``search``; and the measured backends and
        tiers of the method that runs, in the preference's order."""
        row = self.table.row(req.prompt)
        tools, reason = self._chosen(row, req)
        share = row.counts.get(tools[0], 0) / sum(row.counts.values())
        prefer = PREFER_OF[req.optimize_for] if req.optimize_for else self.prefer or req.prefer
        runs = req.pinned_tool or next((t for t in tools if any(c.tool == t for c in req.candidates)), None)
        if runs == "search" and req.pinned_tool is None and tools[0] != runs:  # the first method has no backend
            reason = DATA_DRIVEN_REASON_NO_BACKEND.format(reason=reason, tool=tools[0])
        order = DATA_DRIVEN_ORDERS.get(prefer, DATA_DRIVEN_ORDERS[None])
        if prefer in (None, "accurate") and budgeted(req):  # no knee under a budget, as ranked() walks it
            order = DATA_DRIVEN_ORDER_BUDGET
        plain = Decision(tools=tools, confidence=share, reason=reason)
        if runs == "search" and not self.methods.of("search"):
            attempts = search_attempts(req, self.providers.search, prefer)
            if attempts is None:
                return plain
            reason = DATA_DRIVEN_REASON_BACKENDS.format(reason=reason, order=order, measured=self.providers.measured)
            return Decision(tools=tools, attempts=attempts, confidence=share, reason=reason, prefer=prefer)
        first = self.methods.first.get(runs) if runs else None
        rows = tier_rows(req, self.methods.of(runs), prefer, first) if runs in DATA_DRIVEN_TIERED else []
        if not rows:
            return plain
        if rows[0].point.id == first and order == DATA_DRIVEN_ORDERS[None]:  # the other orders ignore the named arm
            order = DATA_DRIVEN_ORDER_FIRST.format(order=order)
        reason = DATA_DRIVEN_REASON_TIERS.format(reason=reason, tool=runs, order=order, measured=self.methods.measured)
        return self._tiered(req, tools, rows, share, reason, prefer)

    def _chosen(self, row: Row, req: Request) -> tuple[list[ToolName], str]:
        """The row's methods with the rules applied, first to last, and the reason for the first."""
        tools = self._ranked(row, req)
        reason = self._reason(row, tools[0])
        if self.browse and tools[0] == "extract" and req.urls and browse_rule(req.prompt, req.urls[0]):
            tools, reason = _first("browse", tools), DATA_DRIVEN_REASON_BROWSE_RULE.format(reason=reason)
        if tools[0] in DATA_DRIVEN_NEEDS_URL and not req.urls:
            was = tools[0]
            tools = _first(DATA_DRIVEN_LAST_RESORT, [tool for tool in tools if tool != was])
            reason = DATA_DRIVEN_REASON_NO_URL.format(reason=reason, tool=DATA_DRIVEN_LAST_RESORT, was=was)
        if self.stage2 is not None and tools[0] in ("search", "research"):
            picked: ToolName = "research" if self.stage2.research(req.prompt) else "search"
            if picked != tools[0]:
                tools, reason = _first(picked, tools), DATA_DRIVEN_REASON_STAGE2.format(reason=reason, tool=picked)
        if not req.urls:  # nothing to read: extract is never a fallback either
            tools = [tool for tool in tools if tool != "extract"]
        cap = req.budget.max_cost_usd if req.budget is not None else None
        rows = self.methods.of(tools[0]) if tools[0] in ("research", "browse") else []
        cheapest = min(
            (r.budget_cost for r in runnable(req, rows)), default=math.inf
        )  # none it can run: none fits either
        shown = {c.provider for c in req.candidates if c.tool == tools[0]}
        unknown = bool(shown) and shown.isdisjoint(row.provider for row in rows)  # no row says what these cost
        if cap is not None and rows and not unknown and cheapest > cap * DATA_DRIVEN_BIG_CALL_SHARE:
            cheaper: ToolName = "extract" if tools[0] == "browse" and req.urls else "search"
            was = tools[0]  # rejected: not left as a fallback, or a call with no usable `cheaper` would start it
            tools = _first(cheaper, [tool for tool in tools if tool != was])
            reason = DATA_DRIVEN_REASON_BIG_CALL.format(reason=reason, tool=cheaper, was=was)
        return tools, reason

    @staticmethod
    def _tiered(
        req: Request, tools: list[ToolName], rows: list[MethodRow], share: float, reason: str, prefer: Prefer | None
    ) -> Decision:
        """The decision for a method with measured rows: search's and browse's tiers are vendor modes, tried as
        candidates; research's and extract's are backends, with the first row's ``effort``, after it the rows
        measured at that same ``effort``."""
        top = rows[0]
        if top.method in DATA_DRIVEN_MODE_TIERED:
            ids = {(c.tool, c.provider, c.mode): c.id for c in req.candidates if c.measured}
            attempts = list(dict.fromkeys(ids[(r.method, r.provider, r.mode)] for r in rows))
            return Decision(tools=tools, attempts=attempts, confidence=share, reason=reason, prefer=prefer)
        providers = list(dict.fromkeys(row.provider for row in rows if row.effort == top.effort))
        params: dict[ToolName, dict[str, Any]] | None = {top.method: {"effort": top.effort}} if top.effort else None
        return Decision(
            tools=tools,
            providers={top.method: providers},
            params=params,
            confidence=share,
            reason=reason,
            prefer=prefer,
        )

    def _ranked(self, row: Row, req: Request) -> list[ToolName]:
        held_back = {"browse": not self.browse}
        ranked = sorted((tool for tool, count in row.counts.items() if count), key=lambda tool: -row.counts[tool])
        tools = [tool for tool in ranked if not held_back.get(tool)]
        return tools if DATA_DRIVEN_LAST_RESORT in tools else [*tools, DATA_DRIVEN_LAST_RESORT]

    def _reason(self, row: Row, tool: ToolName) -> str:
        if not row.values:
            return DATA_DRIVEN_REASON_OVERALL.format(version=self.version, tool=tool)
        features = ", ".join(f"{name}={value}" for name, value in zip(self.table.features, row.values, strict=False))
        if not row.counts.get(tool):
            return DATA_DRIVEN_REASON_LAST_RESORT.format(version=self.version, features=features)
        return DATA_DRIVEN_REASON.format(version=self.version, tool=tool, features=features)
