"""Measured costs for calls whose vendor tells their cost only after the run: one rule per vendor and tool.

Successful jobs are due until their vendor cost is reported or reconciled. A corrected run total also makes
previous allocations due for recalculation.
A rule gets a vendor config's due responses and returns what it measured, by response id; a response it couldn't
measure is left out and stays as it was. Rules read the vendor's account of the calls and never call it again.

- Tavily research: the job's credits, read again by its request id with ``include_usage=true``.
- Firecrawl agent: split credits attributable to this run, less the recorded costs of other Firecrawl calls,
  among successful agent jobs without reported costs. A team balance delta covers all keys. It can stand in for
  run usage only if the run accounts for all of it. Paid retries and failures can make the split an upper bound.

Skyvern's rule (steps and browser time from its run record) arrives with browse.
"""

import math
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, cast
from urllib.parse import quote

from webench.models import MEASURED_COST_SOURCES, Response, Step, Vertical
from webench.rules import Key
from webench.vendors.ports import HttpClient

_HTTP_TIMEOUT_S = 60
TAVILY_CREDIT_USD = 0.008  # Tavily's pay-as-you-go price of one API credit
FIRECRAWL_CREDIT_USD = 0.005  # Firecrawl's price of one credit, as the earlier benchmark priced it
TAVILY_KEY = "TAVILY_API_KEY"
_TAVILY_RESEARCH = "https://api.tavily.com/research/{request_id}?include_usage=true"
_NO_REQUEST_ID = "no request id"
_TAVILY_NO_CREDITS = "Tavily gave no credits"
_FIRECRAWL_NO_CREDIT_USE = (
    "pass --firecrawl-credits-used: credits attributable to this run must be finite and 0 or more"
)


@dataclass(frozen=True)
class Context:
    """What a rule may read: the HTTP client, the environment's keys, and what the caller measured itself."""

    http: HttpClient | None
    env: Mapping[str, str]
    config_kinds: Mapping[str, tuple[str, Vertical]]
    firecrawl_credits_used: float | None = None
    firecrawl_submissions_logged: bool = False


@dataclass(frozen=True)
class Measured:
    """A rule's result, by response id: the measured USD cost of each response it could measure, and why each
    other one wasn't."""

    costs: dict[str, float] = field(default_factory=dict)
    unmeasured: dict[str, str] = field(default_factory=dict)
    notices: tuple[str, ...] = ()
    rejected_total: str | None = None


Rule = Callable[[Sequence[Response], Sequence[Response], Context], Awaitable[Measured]]
"""``(due, the vendor's response history, context) -> Measured``."""


def is_due(response: Response, *, reallocate: bool = False) -> bool:
    """Include successful jobs with unmeasured costs, plus prior allocations when recalculating a total."""
    step = vendor_step(response)
    return (
        response.status == "ok"
        and step is not None
        and (step.cost_source not in MEASURED_COST_SOURCES or (reallocate and step.cost_source == "reconciled"))
    )


def vendor_step(response: Response) -> Step | None:
    return next((step for step in response.steps if step.kind == "vendor"), None)


def reconciled(response: Response, cost_usd: float) -> Response:
    """The response with its vendor step's cost measured, and the cost it replaced kept beside it."""
    steps = [
        step.model_copy(
            update={
                "cost_usd": cost_usd,
                "cost_source": "reconciled",
                "replaced_cost_usd": step.replaced_cost_usd if step.cost_source == "reconciled" else step.cost_usd,
                "replaced_cost_source": step.replaced_cost_source
                if step.cost_source == "reconciled"
                else step.cost_source,
            }
        )
        if step.kind == "vendor"
        else step
        for step in response.steps
    ]
    return response.model_copy(update={"steps": steps})


def credit_count(value: object) -> float | None:
    """``value`` as a count of credits: a finite number, 0 or more. None for anything else (a bool, a string, NaN,
    infinity, an integer too large for a float): a cost made from it would be written as no cost at all."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        count = float(value)
    except OverflowError:
        return None
    return count if math.isfinite(count) and count >= 0 else None


async def tavily_research(due: Sequence[Response], _: Sequence[Response], context: Context) -> Measured:
    """Each job's credits, read again by request id; a job with no id, an error or no usage stays unmeasured."""
    headers = {"Authorization": f"Bearer {context.env[TAVILY_KEY]}"}
    costs: dict[str, float] = {}
    unmeasured: dict[str, str] = {}
    async with _client(context.http) as client:
        for response in due:
            request_id = (step := vendor_step(response)) and step.request_id
            credits = await _tavily_credits(client, request_id, headers) if request_id else _NO_REQUEST_ID
            if isinstance(credits, str):
                unmeasured[response.response_id] = credits
            else:
                costs[response.response_id] = credits * TAVILY_CREDIT_USD
    return Measured(costs, unmeasured)


@asynccontextmanager
async def _client(http: HttpClient | None) -> AsyncIterator[HttpClient]:
    """The given client, or an httpx one closed at the end (imported here only)."""
    if http is not None:
        yield http
        return
    import httpx

    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_S) as client:
        yield cast(Any, client)  # structurally an HttpClient; its stubs are wider


async def _tavily_credits(http: HttpClient, request_id: str, headers: Mapping[str, str]) -> float | str:
    """The credit count or a diagnostic safe to show in the CLI."""
    url = _TAVILY_RESEARCH.format(request_id=quote(request_id, safe=""))
    try:
        reply = await http.get(url, headers=headers)
        if reply.status_code in (401, 403):
            return f"Tavily rejected TAVILY_API_KEY (HTTP {reply.status_code})"
        if reply.status_code != 200:
            return f"Tavily usage lookup returned HTTP {reply.status_code}"
        body = reply.json()
    except Exception:
        return "Tavily usage lookup failed"
    usage = body.get("usage") if isinstance(body, dict) else None
    credits = credit_count(usage.get("credits")) if isinstance(usage, dict) else None
    return credits if credits is not None else _TAVILY_NO_CREDITS


def _shown_credits(value: float) -> str:
    """Keep enough digits to distinguish fractional allocations, and display whole credits as integers."""
    return str(value).removesuffix(".0")


def _search_replay(prior: Response, row: Response) -> Literal["same", "possible", "distinct"]:
    if prior.failed_step != "answer_writer" or row.attempts != 1:
        return "distinct"
    before, after = vendor_step(prior), vendor_step(row)
    if before is None or after is None:
        return "distinct"
    if before.request_id and after.request_id:
        return "same" if before.request_id == after.request_id else "distinct"
    if row.asked_at is not None:
        return "same" if row.asked_at == prior.asked_on() else "distinct"
    # Legacy replays kept the original start or only copied the vendor output. Its price can change later.
    billing = {"cost_source", "cost_usd", "replaced_cost_source", "replaced_cost_usd"}
    if before.model_dump(exclude=billing) != after.model_dump(exclude=billing):
        return "distinct"
    return "same" if row.started_at == prior.asked_on() else "possible"


def _cost_rank(row: Response, last_write: Mapping[str, int]) -> tuple[int, int]:
    """An independent correction supersedes a report, then an estimate, then a missing cost."""
    step = vendor_step(row)
    rank = (
        0 if step is None or step.cost_usd is None else {"reconciled": 3, "reported": 2}.get(step.cost_source or "", 1)
    )
    return rank, last_write[row.response_id]


def _billed_calls(history: Sequence[Response], context: Context) -> tuple[list[Response], bool]:
    """One cost per paid submission, and whether the ledger accounts for every attempt from run creation."""
    starts = {row.response_id for row in history if row.status == "pending" and not row.steps}
    last_write = {row.response_id: i for i, row in enumerate(history)}
    previous: dict[Key, tuple[Response, int]] = {}
    calls: list[Response] = []
    complete = context.firecrawl_submissions_logged
    for i in last_write.values():
        row = history[i]
        key = (row.prompt_id, row.vendor_config_hash)
        earlier = previous.get(key)
        submitted = row.response_id in starts
        if earlier and not submitted and context.config_kinds[row.vendor_config_hash][1] == "search":
            prior, index = earlier
            replay = _search_replay(prior, row)
            if replay != "distinct":
                if _cost_rank(row, last_write) > _cost_rank(calls[index], last_write):
                    calls[index] = row
                previous[key] = (row, index)
                complete = complete and replay == "same"
                continue
        complete = (
            complete
            and submitted
            and row.attempts == 1
            and (row.status == "ok" or row.failed_step == "answer_writer")
            and vendor_step(row) is not None
        )
        if row.status != "pending":
            previous[key] = (row, len(calls))
        calls.append(row)
    return calls, complete


async def firecrawl_agent(due: Sequence[Response], run: Sequence[Response], context: Context) -> Measured:
    """The run's residual credits, split equally across all agent jobs without a reported cost."""
    due_ids = {response.response_id for response in due}
    if (used := credit_count(context.firecrawl_credits_used)) is None:
        return Measured(
            unmeasured=dict.fromkeys(due_ids, _FIRECRAWL_NO_CREDIT_USE),
            rejected_total=_FIRECRAWL_NO_CREDIT_USE if context.firecrawl_credits_used is not None else None,
        )
    calls, complete = _billed_calls(run, context)
    # A superseded agent allocation came from a previous whole-run total. Only its original cost
    # can contribute independent evidence about the corrected total.
    other_charges = [
        (step.replaced_cost_usd, step.replaced_cost_source)
        if context.config_kinds[response.vendor_config_hash] == FIRECRAWL_AGENT and step.cost_source == "reconciled"
        else (step.cost_usd, step.cost_source)
        for response in calls
        if response.response_id not in due_ids
        for step in response.steps
        if step.kind == "vendor"
    ]
    measured = math.fsum(
        cost / FIRECRAWL_CREDIT_USD
        for cost, source in other_charges
        if cost is not None and source in MEASURED_COST_SOURCES
    )
    if used < measured and not math.isclose(used, measured, rel_tol=1e-12):
        reason = "Firecrawl run credits are below the recorded costs"
        return Measured(unmeasured=dict.fromkeys(due_ids, reason), rejected_total=reason)
    if not due:
        if used > measured and not math.isclose(used, measured, rel_tol=1e-12):
            difference = f"{_shown_credits(used - measured)} credits unaccounted for"
            if complete and all(cost is not None and source in MEASURED_COST_SOURCES for cost, source in other_charges):
                return Measured(rejected_total=f"Firecrawl run credits are above the recorded costs: {difference}.")
            return Measured(
                notices=(
                    f"Firecrawl has {difference} by measured calls. "
                    "Unrecorded or unmeasured attempts may explain the difference.",
                )
            )
        return Measured()
    known = math.fsum(cost / FIRECRAWL_CREDIT_USD for cost, _ in other_charges if cost is not None)
    each = max(0.0, used - known) / len(due)
    notices = []
    if used < known and not math.isclose(used, known, rel_tol=1e-12):
        notices.append(
            f"Firecrawl run total {_shown_credits(used)} credits is below the {_shown_credits(known)} credits "
            "recorded for other calls (including estimates). The residual allocation is zero."
        )
    changed = Counter(
        step.cost_usd / FIRECRAWL_CREDIT_USD
        for response in due
        if (step := vendor_step(response)) is not None
        and step.cost_source == "reconciled"
        and step.cost_usd is not None
        and step.cost_usd != each * FIRECRAWL_CREDIT_USD
    )
    for old, count in sorted(changed.items()):
        notices.append(
            f"Firecrawl whole-run allocation changed from {_shown_credits(old)} to {_shown_credits(each)} "
            f"credits per job ({count} prior)."
        )
    return Measured(dict.fromkeys(due_ids, each * FIRECRAWL_CREDIT_USD), notices=tuple(notices))


FIRECRAWL_AGENT: tuple[str, Vertical] = ("firecrawl", "research")

RULES: Mapping[tuple[str, Vertical], Rule] = MappingProxyType(
    {("tavily", "research"): tavily_research, FIRECRAWL_AGENT: firecrawl_agent}
)
"""(vendor, tool) -> its rule. A vendor config with no rule here keeps its estimates."""

RULE_KEYS: Mapping[tuple[str, Vertical], str] = MappingProxyType({("tavily", "research"): TAVILY_KEY})
"""The env key each rule reads, checked before any rule runs."""
