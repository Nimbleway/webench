"""The dry run: the plan's call counts and estimated cost, with no billed call."""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from webench.config import VendorConfig
from webench.dry_run.ports import CostHistory, KeyChecker, KeyStatus, PriceTable
from webench.models import AnswerWriterConfig, Record
from webench.runner.limits import DEFAULT_PER_VENDOR
from webench.runner.plan import PlannedCalls, VendorCall

EstimateSource = Literal["past runs", "config price", "webrouter prices", "litellm token prices", "none"]
PerCall = Sequence[tuple[EstimateSource, Callable[[], float | None]]]
"""Where one call's cost can come from, best first."""


class DryRunLine(Record):
    vendor_config: str
    key: KeyStatus
    calls: int
    est_cost_usd: float | None
    est_cost_source: EstimateSource
    est_seconds: float | None


class DryRunReport(Record):
    lines: list[DryRunLine]
    total_calls: int
    total_est_cost_usd: float | None
    answer_writer_calls: int
    answer_writer_est_cost_usd: float | None
    answer_writer_est_cost_source: EstimateSource = "none"


def _first_known(per_call: PerCall, calls: int) -> tuple[float | None, EstimateSource]:
    """The first source with a price for one call, times the calls; None when no source has one."""
    for source, estimate in per_call:
        if (each := estimate()) is not None:
            return each * calls, source
    return None, "none"


def _estimated_cost(
    config: VendorConfig, config_hash: str, calls: int, history: CostHistory, prices: PriceTable
) -> tuple[float | None, EstimateSource]:
    """Past runs' mean cost, else the config's own ``price_usd``, else WebRouter's list price, times the calls; None
    when none is known."""
    per_call: PerCall = (
        ("past runs", lambda: history.mean_cost(config_hash)),
        ("config price", lambda: config.price_usd),
        ("webrouter prices", lambda: prices.price(config)),
    )
    return _first_known(per_call, calls)


def _answer_writer_cost(
    calls: int, history: CostHistory, prices: PriceTable, answer_writer: AnswerWriterConfig | None
) -> tuple[float | None, EstimateSource]:
    """Past runs' mean answer writer cost, else its model's token prices, times the calls."""
    per_call: PerCall = (
        ("past runs", history.answer_writer_mean_cost),
        ("litellm token prices", lambda: prices.answer_writer_price(answer_writer) if answer_writer else None),
    )
    return _first_known(per_call, calls) if calls else (None, "none")


def _line(
    calls: list[VendorCall],
    history: CostHistory,
    prices: PriceTable,
    key_checker: KeyChecker,
    concurrency: Mapping[str, int],
) -> DryRunLine:
    """One vendor config's line. A search call that reuses saved results makes no vendor call."""
    config, config_hash = calls[0].config, calls[0].config_hash
    key = key_checker.check(config)
    vendor_calls = sum(call.saved_results is None for call in calls)
    cost, source = _estimated_cost(config, config_hash, vendor_calls, history, prices)
    latency = history.mean_latency(config_hash)
    at_once = max(1, concurrency.get(config.vendor, DEFAULT_PER_VENDOR))
    return DryRunLine(
        vendor_config=config.name,
        key=key,
        calls=vendor_calls,
        est_cost_usd=cost,
        est_cost_source=source,
        est_seconds=latency * vendor_calls / at_once if latency is not None else None,
    )


def dry_run(
    plan: PlannedCalls,
    *,
    history: CostHistory,
    prices: PriceTable,
    key_checker: KeyChecker,
    per_vendor_concurrency: Mapping[str, int] | None = None,
    answer_writer: AnswerWriterConfig | None = None,
) -> DryRunReport:
    """Counts and estimates only: no vendor call, no LLM call, no billed key check.

    A line's ``calls`` are its vendor calls; every search call makes one answer writer call, priced from past
    runs, else (given ``answer_writer``) from its model's token prices.
    ``total_est_cost_usd`` sums the lines' estimates and the answer writer's, skipping unknowns, so it's a lower
    bound when any line is None. A line whose ``key`` is missing counts like any other: the run doesn't start without
    it, so the totals are what the run costs once it can.
    """
    by_config: dict[str, list[VendorCall]] = {}
    for call in plan.calls:
        by_config.setdefault(call.config.name, []).append(call)
    lines = [_line(calls, history, prices, key_checker, per_vendor_concurrency or {}) for calls in by_config.values()]
    answer_writer_calls = sum(len(calls) for calls in by_config.values() if calls[0].config.uses_answer_writer)
    answer_writer_cost, answer_writer_source = _answer_writer_cost(answer_writer_calls, history, prices, answer_writer)
    known = [line.est_cost_usd for line in lines if line.est_cost_usd is not None]
    if answer_writer_cost is not None:
        known.append(answer_writer_cost)
    return DryRunReport(
        lines=lines,
        total_calls=sum(line.calls for line in lines),
        total_est_cost_usd=sum(known) if known else None,
        answer_writer_calls=answer_writer_calls,
        answer_writer_est_cost_usd=answer_writer_cost,
        answer_writer_est_cost_source=answer_writer_source,
    )
