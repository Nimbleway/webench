"""What a call to another company's hosted MCP server costs: what the server states for it, else its list price."""

from collections.abc import Mapping
from typing import Any

from webench.harness.proxy.pricing import HOSTED_SETTLED, HOSTED_STATED, Price
from webench.harness.settings import HostedPrices, ListPrice

NO_PRICE = "no list price"


class HostedPricer:
    """Prices the calls of one question. Remembers what each job was charged, so a job is charged once, at the cost
    it states when it ends."""

    def __init__(self, prices: HostedPrices) -> None:
        self._prices = prices
        self._jobs: dict[str, float] = {}

    def price(self, tool: str, args: Mapping[str, Any]) -> Price:
        """What the call may cost, from its arguments, before it is sent."""
        return self._listed(tool, args, {})

    def settled(
        self, price: Price, tool: str, args: Mapping[str, Any], body: Mapping[str, Any], meta: Mapping[str, Any] | None
    ) -> Price:
        """What the answered call cost. A stated $0 is an account's free allowance, so the list price stands."""
        price = self._listed(tool, args, body)
        if stated := stated_usd(body, meta):
            price = price.model_copy(update={"usd": stated, "how": HOSTED_STATED, "flagged": False})
        row = self._prices.tools.get(tool)
        job = (args.get(row.job) or body.get("id")) if row is not None and row.job is not None else None
        return self._settled_job(job, price) if isinstance(job, str) else price

    def _settled_job(self, job: str, price: Price) -> Price:
        """The call's share of its job: all of it at the start, then nothing until the job states its cost."""
        price = price.model_copy(update={"handle": job})
        charged = self._jobs.get(job)
        if charged is None or price.how == HOSTED_STATED:
            self._jobs[job] = price.usd or 0.0  # an unpriced start was charged nothing
        if charged is None or price.usd is None or price.how != HOSTED_STATED:
            return price
        return price.model_copy(update={"usd": price.usd - charged, "how": HOSTED_SETTLED})

    def _listed(self, tool: str, args: Mapping[str, Any], body: Mapping[str, Any]) -> Price:
        provider = self._prices.provider
        row = self._prices.tools.get(tool)
        if row is None:
            return Price(usd=None, how=NO_PRICE, flagged=True, provider=provider, method=tool)
        if row.job is not None and args.get(row.job):
            return Price(usd=0.0, how="status poll", provider=provider, method=tool)
        mode = str(args[row.by]) if row.by is not None and args.get(row.by) else None
        usd = row.usd if mode is None else row.usd_by.get(mode)
        return Price(
            usd=None if usd is None else usd + row.each_usd * max(0, _items(row, args, body) - row.included),
            how=NO_PRICE if usd is None else "list price",
            flagged=usd is None or mode in row.capped,
            provider=provider,
            method=tool,
            mode=mode,
        )


def _items(row: ListPrice, args: Mapping[str, Any], body: Mapping[str, Any]) -> int:
    for held in (body, args):
        for name in row.count:
            value = held.get(name)
            if isinstance(value, list):
                return len(value)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return 0


def stated_usd(body: Mapping[str, Any], meta: Mapping[str, Any] | None) -> float | None:
    """The dollars the server says the call cost: Exa's ``costDollars`` (a number, or a breakdown with its
    ``total``), Parallel's ``cost_usd`` of each thing used. None when it says nothing."""
    exa = (meta or {}).get("ai.exa/usage")
    for held in (exa, body):
        cost = held.get("costDollars") if isinstance(held, Mapping) else None
        cost = cost.get("total") if isinstance(cost, Mapping) else cost
        if isinstance(cost, int | float):
            return float(cost)
    used = (meta or {}).get("parallel/usage")
    costs = [item.get("cost_usd") for item in used if isinstance(item, Mapping)] if isinstance(used, list) else []
    return sum(cost for cost in costs if isinstance(cost, int | float)) if costs else None
