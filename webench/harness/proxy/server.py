"""The proxy as an MCP server: the upstream's tools less the hidden ones, with stripped arguments taken out of
their schemas and calls, every call priced and logged, and a Nimble call that doesn't fit the budget refused before
it is sent. A call is logged before it is sent and again with its result, so one cut off by a kill is still counted."""

import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel.server import Server
from mcp.types import CallToolRequestParams, CallToolResult, ListToolsResult, PaginatedRequestParams, TextContent, Tool
from pydantic import Field, model_validator

from webench.harness.calls import CallRecord
from webench.harness.proxy.hosted import HostedPricer
from webench.harness.proxy.ledger import BudgetUsedUp, Ledger
from webench.harness.proxy.pricing import (
    SETTLED_COST,
    STATED_COST,
    Estimate,
    ListPricer,
    NimblePricer,
    Price,
    is_status_poll,
    webrouter_price,
)
from webench.harness.settings import HostedPrices, NimblePrices
from webench.models import Record

BUDGET_MESSAGE = (
    "This question's web budget (${budget:.4f}) is used up: ${spent:.4f} spent, and this call (${price:.4f}) "
    "does not fit. Answer now with what you have."
)
"""What the agent reads when a call is refused, as WebRouter's own budget tells it."""

ERROR_MAX_CHARS = 500
"""An upstream exception's message in the log and the agent's result; some carry a whole response body."""
SAID_MAX_CHARS = 2000
"""An error result's text in the log: WebRouter lists every provider it tried, and why each failed."""

# ponytail: decided by class name, so it covers httpx's and httpx2's alike without importing either. Ceiling: a
# connect error of another transport (a stdio upstream that died, an SDK's own class) counts as reached: flagged as
# maybe billed, and a Nimble call keeps its price. When such a class shows up in a log, add its name here.
NOT_SENT = frozenset({"ConnectError", "ConnectTimeout", "ConnectionRefusedError"})
"""Exceptions, by class name, raised before a call reached the upstream: never billed."""
MAY_BE_BILLED = "upstream raised, may be billed"
"""How a call is priced, besides its price, when the upstream raised after the call reached it; such a call is
flagged: its cost is not known."""
IN_FLIGHT = "in flight when the proxy stopped, may be billed"
"""A sent call's error and how it is priced, besides its price, until its result is logged; flagged."""

UPSTREAM_READ_TIMEOUT_S = 900.0
"""The longest one upstream request may take: a research or browse call can run for minutes."""

Log = Callable[[CallRecord], Awaitable[None]]


class ProxyRules(Record):
    """What the proxy changes between the agent and the upstream, and how it prices calls."""

    hide: frozenset[str] = frozenset()
    strip: dict[str, frozenset[str]] = Field(default_factory=dict)  # tool -> arguments taken out
    price: Literal["nimble", "hosted", "webrouter"]
    budget_usd: float | None = None  # kept by the proxy for Nimble and hosted servers; WebRouter keeps its own
    nimble_prices: NimblePrices | None = None  # Nimble's list prices, from the run's harness settings
    hosted_prices: HostedPrices | None = None  # another hosted server's, from there too

    @model_validator(mode="after")
    def _has_prices(self) -> "ProxyRules":
        if self.price == "nimble" and self.nimble_prices is None:
            raise ValueError("Nimble pricing needs nimble_prices: pass --nimble-prices")
        if self.price == "hosted" and self.hosted_prices is None:
            raise ValueError("a hosted server's pricing needs hosted_prices: pass --hosted-prices")
        return self


class Upstream(Protocol):
    """The upstream MCP server, as the proxy uses it (``mcp.client.client.Client``)."""

    async def list_tools(self) -> ListToolsResult: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult: ...


async def proxy_server(
    upstream: Upstream,
    rules: ProxyRules,
    estimate: Estimate,
    log: Log,
    clock: Callable[[], float],
    *,
    name: str,
    version: str = "",
    instructions: str | None = None,
    redact: Callable[[str], str],
) -> Server[Any]:
    """An MCP server in front of ``upstream`` under ``rules``. Lists the upstream's tools once; ``log`` gets every
    call's records; ``clock`` (seconds) times each call; ``redact`` takes keys out of an upstream error's text.
    ``name``, ``version`` and ``instructions`` are the upstream's, passed on unchanged."""
    listed = await upstream.list_tools()
    tools = [
        _served(tool, rules.strip.get(tool.name, frozenset())) for tool in listed.tools if tool.name not in rules.hide
    ]
    proxy = PricedUpstream(
        upstream, rules, estimate, log, clock, redact, offered=frozenset(tool.name for tool in tools)
    )

    async def list_tools(_: ServerRequestContext[Any], __: PaginatedRequestParams | None) -> ListToolsResult:
        return ListToolsResult(tools=tools)

    async def call_tool(_: ServerRequestContext[Any], params: CallToolRequestParams) -> CallToolResult:
        return await proxy.call(params.name, dict(params.arguments or {}))

    return Server(name, version=version, instructions=instructions, on_list_tools=list_tools, on_call_tool=call_tool)


def _served(tool: Tool, stripped: frozenset[str]) -> Tool:
    """The tool as the agent sees it: the stripped arguments out of its input schema."""
    schema = dict(tool.input_schema)
    if "properties" in schema:
        schema["properties"] = {arg: spec for arg, spec in schema["properties"].items() if arg not in stripped}
    if "required" in schema:
        schema["required"] = [arg for arg in schema["required"] if arg not in stripped]
    return tool.model_copy(update={"input_schema": schema})


class _Call(Record):
    """A call as the proxy sends it: the agent's arguments less the stripped ones."""

    tool: str
    args: dict[str, Any]
    dropped_args: list[str]


class _Sent(Record):
    """What the upstream gave back: its result, or the exception it raised, and how long it took."""

    call_id: str
    result: CallToolResult | None = None
    error: str | None = None
    reached: bool = True  # False: it raised before the call reached the upstream
    seconds: float


class PricedUpstream:
    """An upstream whose calls are priced and logged: one ledger and one pricer for all of them."""

    def __init__(
        self,
        upstream: Upstream,
        rules: ProxyRules,
        estimate: Estimate,
        log: Log,
        clock: Callable[[], float],
        redact: Callable[[str], str],
        *,
        offered: frozenset[str],
    ) -> None:
        self._upstream = upstream
        self._rules = rules
        self._estimate = estimate
        self._log = log
        self._clock = clock
        self._redact = redact
        self._offered = offered
        self._ledger = Ledger(rules.budget_usd)
        self._pricer = _pricer(rules, estimate)
        self._job_starts: dict[str, Price] = {}  # a job's price when it started, by handle
        self._settled_jobs: set[str] = set()  # handles of jobs whose stated cost has been charged

    async def call(self, tool: str, args: dict[str, Any]) -> CallToolResult:
        if tool not in self._offered:
            await self._log(CallRecord(tool=tool, args=args, error="not offered", spent_usd=self._ledger.spent_usd))
            return _error_result(f"Unknown tool: {tool}")
        stripped = self._rules.strip.get(tool, frozenset())
        call = _Call(
            tool=tool,
            args={arg: value for arg, value in args.items() if arg not in stripped},
            dropped_args=sorted(stripped & set(args)),
        )
        if self._pricer is not None:
            return await self._reserved(call, self._pricer)
        return await self._webrouter(call)

    async def _reserved(self, call: _Call, pricer: ListPricer) -> CallToolResult:
        """Priced from its arguments and reserved before it is sent, then charged at what its result settles.
        Refunded when the upstream answered with an error or the call never reached it; kept when the upstream raised
        after it was sent, as it may be billed."""
        price = pricer.price(call.tool, call.args)
        try:
            self._ledger.reserve(price.usd)
        except BudgetUsedUp as e:
            await self._log(self._record(call, price, usd=0.0, refused=True, would_cost_usd=price.usd))
            return _error_result(BUDGET_MESSAGE.format(budget=e.budget_usd, spent=e.spent_usd, price=e.price_usd))
        sent = await self._send(call, price.model_copy(update={"how": f"{price.how}; {IN_FLIGHT}"}))
        reserved_usd = price.usd
        if sent.result is None and sent.reached:
            price = price.model_copy(update={"how": f"{price.how}; {MAY_BE_BILLED}", "flagged": True})
        billed = sent.reached if sent.result is None else not sent.result.is_error
        if billed and sent.result is not None:
            price = pricer.settled(price, call.tool, call.args, result_body(sent.result), sent.result.meta)
        usd = price.usd if billed else 0.0
        if usd != reserved_usd:
            self._ledger.refund(reserved_usd)
            self._ledger.charge(usd)
        await self._log(self._record(call, price, usd=usd, sent=sent))
        return sent.result or _error_result(str(sent.error))

    async def _webrouter(self, call: _Call) -> CallToolResult:
        """Priced from the cost its result states, after it is sent. One that raised states none: unknown and flagged
        when it reached the upstream, as WebRouter may have been billed for it; $0 when it never did."""
        sent = await self._send(call, Price(usd=None, how=IN_FLIGHT))
        if sent.result is None:
            reached = Price(usd=None, how=MAY_BE_BILLED, flagged=True)
            raised = reached if sent.reached else Price(usd=0.0, how="upstream raised")
            await self._log(self._record(call, raised, usd=raised.usd, sent=sent))
            return _error_result(str(sent.error))
        body = result_body(sent.result)
        settled = self._settled(call.tool, body)
        price = settled or webrouter_price(call.tool, body, self._estimate)
        if settled is None and price.handle is not None:
            if price.how == STATED_COST:  # finished as it started: a later poll of its handle charges nothing
                self._settled_jobs.add(price.handle)
            else:
                self._job_starts[price.handle] = price
        self._ledger.charge(price.usd)
        attempts = (body.get("decision") or {}).get("attempts")
        await self._log(
            self._record(
                call, price, usd=price.usd, sent=sent, attempts=attempts if isinstance(attempts, list) else None
            )
        )
        return sent.result

    def _settled(self, tool: str, body: dict[str, Any]) -> Price | None:
        """A status that states its job's cost: charged once, less what the job was charged when it started, as
        that job's call."""
        cost = body.get("cost_usd")
        handle = body.get("handle")
        if not is_status_poll(tool) or not isinstance(cost, int | float) or not isinstance(handle, str):
            return None
        if handle in self._settled_jobs:
            return Price(usd=0.0, how="status poll, job cost charged", handle=handle)
        self._settled_jobs.add(handle)
        start = self._job_starts.get(handle) or Price(
            usd=0.0, how="no start seen", provider=body.get("provider"), method=tool.removesuffix("_status")
        )
        return Price(
            usd=float(cost) - (start.usd or 0.0),  # an unpriced start was charged nothing
            how=SETTLED_COST,
            provider=start.provider,
            method=start.method,
            mode=start.mode,
            job_id=start.job_id,
            handle=handle,
        )

    async def _send(self, call: _Call, unanswered: Price) -> _Sent:
        """Logs the call as in flight at the ``unanswered`` price, flagged, then sends it."""
        call_id = uuid.uuid4().hex
        flagged = unanswered.model_copy(update={"flagged": True})
        in_flight = self._record(call, flagged, usd=unanswered.usd, error=IN_FLIGHT)
        await self._log(in_flight.model_copy(update={"call_id": call_id, "in_flight": True}))
        started = self._clock()
        try:
            result = await self._upstream.call_tool(call.tool, call.args)
        except Exception as e:  # noqa: BLE001 -- every upstream failure must reach the agent as the call's error
            return _Sent(
                call_id=call_id,
                error=self._redact(f"{type(e).__name__}: {e}")[:ERROR_MAX_CHARS],
                reached=not any(cls.__name__ in NOT_SENT for cls in type(e).__mro__),
                seconds=self._clock() - started,
            )
        return _Sent(call_id=call_id, result=result, seconds=self._clock() - started)

    def _said(self, result: CallToolResult) -> str | None:
        """What an error result says; None for any other."""
        return self._redact(_text(result))[:SAID_MAX_CHARS] if result.is_error else None

    def _record(
        self,
        call: _Call,
        price: Price,
        *,
        usd: float | None,
        sent: _Sent | None = None,
        error: str | None = None,
        refused: bool = False,
        would_cost_usd: float | None = None,
        attempts: list[dict[str, Any]] | None = None,
    ) -> CallRecord:
        return CallRecord(
            tool=call.tool,
            args=call.args,
            price_usd=usd,
            how=price.how,
            flagged=price.flagged,
            provider=price.provider,
            method=price.method,
            mode=price.mode,
            job_id=price.job_id,
            handle=price.handle,
            seconds=sent.seconds if sent else 0.0,
            error=sent.error if sent else error,
            is_error=bool(sent and sent.result and sent.result.is_error),
            said=self._said(sent.result) if sent and sent.result else None,
            refused=refused,
            would_cost_usd=would_cost_usd,
            dropped_args=call.dropped_args,
            spent_usd=self._ledger.spent_usd,
            attempts=attempts,
            call_id=sent.call_id if sent else None,
        )


def _text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def _pricer(rules: ProxyRules, estimate: Estimate) -> ListPricer | None:
    """What prices a call before it is sent; None for WebRouter, whose results state their cost."""
    if rules.price == "nimble" and rules.nimble_prices is not None:
        return NimblePricer(estimate, rules.nimble_prices)
    if rules.price == "hosted" and rules.hosted_prices is not None:
        return HostedPricer(rules.hosted_prices)
    return None


def result_body(result: CallToolResult) -> dict[str, Any]:
    """The JSON object a result states its cost in: its structured content, else its first text block
    that is a JSON object."""
    if isinstance(result.structured_content, dict):
        return result.structured_content
    for block in result.content:
        if not isinstance(block, TextContent):
            continue
        try:
            body = json.loads(block.text)
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict):
            return body
    return {}


def _error_result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
