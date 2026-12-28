"""What each call costs at list price. Nimble's MCP states no cost, so its calls are priced from their arguments
before they are sent; WebRouter states a finished call's cost, and a research or browse job is priced when it
starts. Prices come from WebRouter's own price list (``Estimate``), the one its router budgets with. Other companies'
hosted servers are priced in ``webench.harness.proxy.hosted``."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Protocol

from webench.harness.arms import NIMBLE
from webench.harness.settings import NimblePrices
from webench.models import Record

Estimate = Callable[[str, str, str | None], float | None]
"""USD for (provider, method, mode) from WebRouter's price list; None for a row it doesn't price."""


class Price(Record):
    """A call's price and how it was found. ``flagged``: a stand-in where no price is published. ``usd`` None: not
    known."""

    usd: float | None
    how: str
    flagged: bool = False
    provider: str | None = None
    method: str | None = None
    mode: str | None = None
    job_id: str | None = None
    handle: str | None = None  # a WebRouter job's handle: its pending and finished results both carry it


STATED_COST = "cost_usd"
"""How a call is priced when WebRouter's result states its cost."""
SETTLED_COST = "job cost_usd less its start price"
"""How a job's finished status is priced: the cost WebRouter states, less what the job was charged at its start."""
HOSTED_STATED = "stated by the server"
"""How a call to another company's hosted MCP server is priced when the server states its cost."""
HOSTED_SETTLED = "job's stated cost less its start price"
"""How a call is priced whose result says what an earlier call's job cost at such a server."""
REPORTED_HOWS = frozenset({STATED_COST, SETTLED_COST, HOSTED_STATED, HOSTED_SETTLED})
"""The prices a server stated rather than ones estimated here."""


AGENT_EFFORT_MODES = MappingProxyType(
    {"low": "low", "medium": "medium", "high": "high", "x-high": "max", "xhigh": "max", "max": "max"}
)

FREE = Price(usd=0.0, how="free")

OPEN_JOB_STATES = ("running", "pending", "queued", None)


class ListPricer(Protocol):
    """Prices a call from its arguments, before it is sent, and again from its answer."""

    def price(self, tool: str, args: Mapping[str, Any]) -> Price: ...

    def settled(
        self, price: Price, tool: str, args: Mapping[str, Any], body: Mapping[str, Any], meta: Mapping[str, Any] | None
    ) -> Price:
        """What the answered call cost: ``price``, unless its result (``body``, ``meta``) says otherwise."""
        ...


class NimblePricer:
    """Prices Nimble MCP calls from their arguments, at WebRouter's price list else Nimble's list ``prices``.
    Remembers the effort each agent was created with, so a later run of that agent is priced at it."""

    def __init__(self, estimate: Estimate, prices: NimblePrices) -> None:
        self._estimate = estimate
        self._prices = prices
        self._agent_efforts: dict[str, str] = {}
        self._fixed = {
            "nimble_extract_templates_run": Price(usd=prices.template_run_usd, how="template run"),
            "nimble_extract_templates_run_async": Price(usd=prices.template_run_usd, how="template run"),
            "nimble_agents_create": Price(usd=0.0, how="agent create"),
            "nimble_map": Price(usd=prices.map_usd, how="map (stand-in)", flagged=True),
            "nimble_extract_templates_generate": Price(usd=0.0, how="template generate (stand-in)", flagged=True),
        }
        self._priced: Mapping[str, Callable[[Mapping[str, Any]], Price]] = {
            "nimble_search": self._search,
            "nimble_extract": self._extract,
            "nimble_extract_async": self._extract,
            "nimble_agents_run": self._agent_run,
            "nimble_crawl_run": self._crawl,
        }

    def price(self, tool: str, args: Mapping[str, Any]) -> Price:
        name = args.get("agent_name") or args.get("name")
        if tool == "nimble_agents_create" and name and args.get("effort"):
            self._agent_efforts[str(name)] = str(args["effort"]).lower()
        found = self._priced[tool](args) if tool in self._priced else self._fixed.get(tool, FREE)
        return found.model_copy(update={"provider": NIMBLE})

    def settled(
        self, price: Price, tool: str, args: Mapping[str, Any], body: Mapping[str, Any], meta: Mapping[str, Any] | None
    ) -> Price:
        return price  # Nimble's MCP states no cost

    def _search(self, args: Mapping[str, Any]) -> Price:
        depth = str(args.get("search_depth") or "standard").lower()
        fast_usd = self._estimate(NIMBLE, "search", "fast") or self._prices.search_fast_usd
        if args.get("full_content") or depth == "deep":
            results = _count(args.get("max_results"), self._prices.search_default_results)
            usd = fast_usd + self._prices.search_per_result_usd * results
            return Price(usd=usd, how=f"search deep ({results} results)", method="search")
        if depth == "lite":
            usd = self._estimate(NIMBLE, "search", "lite") or self._prices.search_lite_usd
            return Price(usd=usd, how="search lite", method="search", mode="lite")
        return Price(usd=fast_usd, how="search fast", method="search", mode="fast")

    def _extract(self, args: Mapping[str, Any]) -> Price:
        if args.get("driver"):
            usd = self._estimate(NIMBLE, "extract", "nimble-max") or self._prices.extract_driver_usd
            how = f"extract driver {args['driver']} (stand-in)"
            return Price(usd=usd, how=how, flagged=True, method="extract", mode="nimble-max")
        usd = self._estimate(NIMBLE, "extract", None) or self._prices.extract_usd
        return Price(usd=usd, how="extract", method="extract")

    def _agent_run(self, args: Mapping[str, Any]) -> Price:
        effort = args.get("effort") or self._agent_efforts.get(args.get("agent_name") or args.get("name") or "")
        mode = AGENT_EFFORT_MODES.get(str(effort).lower()) if effort else None
        if mode == "max":
            usd = self._prices.max_run_usd
        elif mode is not None:
            usd = self._estimate(NIMBLE, "research", mode) or self._prices.agent_run_tier_usd
        else:
            mode = "high"
            usd = self._estimate(NIMBLE, "research", mode) or self._prices.agent_run_unknown_usd
        return Price(usd=usd, how=f"agent run {mode}", method="research", mode=mode)

    def _crawl(self, args: Mapping[str, Any]) -> Price:
        pages = _count(args.get("limit"), self._prices.crawl_default_limit)
        return Price(usd=self._prices.crawl_page_usd * pages, how=f"crawl {pages} pages (stand-in)", flagged=True)


def _count(value: object, default: int) -> int:
    """A count the model passed, else ``default`` when it isn't a positive int: the call is priced before it is
    sent, so an argument the upstream may refuse must not fail the pricing."""
    # ponytail: a count the upstream accepts in another form ("20", 20.0) is priced at the default, not at what it
    # runs. Ceiling: such a call is under- or over-priced against the budget. When a log shows one, parse that form.
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else default


def is_status_poll(tool: str) -> bool:
    """A call that polls a job already started (``research_status``, ``nimble_agents_run_status``)."""
    return tool.endswith("_status")


def webrouter_price(tool: str, result: Mapping[str, Any], estimate: Estimate) -> Price:
    """A WebRouter MCP call's price, from its result. A status poll is free whatever cost it states: its job was
    priced when it started."""
    if is_status_poll(tool):
        return Price(usd=0.0, how="status poll")
    cost = result.get("cost_usd")
    if isinstance(cost, int | float):
        method = result.get("tool") or tool
        handle = result.get("handle")
        return Price(
            usd=float(cost),
            how=STATED_COST,
            provider=result.get("provider"),
            method=method,
            handle=handle if isinstance(handle, str) else None,
        )
    job_id = result.get("job_id")
    if isinstance(job_id, str) and job_id and result.get("state") in OPEN_JOB_STATES:
        provider = result.get("provider") or (job_id.split(":", 1)[0] if ":" in job_id else None)
        if provider:
            return _started_job_price(tool, job_id, provider, result, estimate)
    return Price(usd=0.0, how="no cost stated")


def _started_job_price(tool: str, job_id: str, provider: str, result: Mapping[str, Any], estimate: Estimate) -> Price:
    """A research or browse job just started: WebRouter states its cost only when it ends, so it is priced now."""
    decision = result.get("decision") or {}
    params = decision.get("params") or {}
    method = result.get("tool") or tool
    mode = params.get("effort") or params.get("mode")
    job = {"provider": provider, "method": method, "mode": mode, "job_id": job_id, "handle": result.get("handle")}
    listed = estimate(provider, method, mode)
    if listed is not None:
        return Price(usd=listed, how=f"job {method} {mode} list price", **job)
    stated = decision.get("estimated_cost_usd")
    if isinstance(stated, int | float):
        return Price(usd=float(stated), how=f"job {method} router estimate", **job)
    return Price(usd=None, how=f"job {method} unpriced", flagged=True, **job)
