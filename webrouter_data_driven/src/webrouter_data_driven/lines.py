"""The order the data-driven router tries a method's measured candidates in, by what the call prefers.

A *line* holds the points no other point beats on both quality and one cost: price for the cost line, median
latency for the speed line. A point off its line is never tried before one on it: something else is at least as
good and cheaper, or faster.

- ``cheap`` walks the cost line from its cheapest point up.
- ``fast`` walks the speed line from its fastest point up.
- ``accurate``, or no preference, with no budget walks the cost line from its best point down, after the *knee*:
  when cheaper points overlap the best one within their confidence intervals, the cheapest of them goes first. So
  a call with no budget gets the best quality for its cost, not the most expensive tier. This holds for every
  method's tiers (:func:`tier_rows`) as for search's.
- ``accurate``, or no preference, under a budget walks the cost line from its best point that fits down, with no
  knee: the call spends what it was given on quality. Points over the budget left are never tried.

A method whose rows all have arrival times is ordered by :mod:`.in_time` instead, with a budget or without one.

A failed attempt moves to the next point of the same line, never to the other line. After the line, every other
backend runs at its default mode, in ``auto``'s order; one tried in a measured mode is not tried again at its default.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from webrouter_data_driven.in_time import in_time_order
from webrouter_data_driven.providers import Point
from webrouter_data_driven.wire import Prefer, Request, ToolName

if TYPE_CHECKING:
    from webrouter_data_driven.methods import MethodRow


def line(points: Sequence[Point], cost: Callable[[Point], float]) -> list[Point]:
    """The points no other beats on quality and ``cost`` together, cheapest first, so quality rises along it."""
    kept: list[Point] = []
    for point in sorted(points, key=lambda p: (cost(p), -p.quality)):
        if not kept or point.quality > kept[-1].quality:
            kept.append(point)
    return kept


def _overlap(one: Point, other: Point) -> bool:
    return abs(one.quality - other.quality) <= one.ci95 + other.ci95


def ranked(points: Sequence[Point], prefer: Prefer | None, *, best_first: bool = False) -> list[Point]:
    """``points`` on the line ``prefer`` names, in the order to try them; ``best_first`` skips the knee."""
    if prefer == "fast":
        return line(points, lambda p: p.p50_s)
    rising = line(points, lambda p: p.usd_per_1k)
    if prefer == "cheap" or not rising:
        return rising
    if best_first:
        return rising[::-1]
    best = rising[-1]
    knee = next(point for point in rising if _overlap(point, best))  # the cheapest one as good as the best
    return [knee, *(point for point in reversed(rising) if point is not knee)]


def search_attempts(req: Request, points: Sequence[Point], prefer: Prefer | None) -> list[str] | None:
    """The measured search candidates the call was shown, in ``prefer``'s order; ``None`` with fewer than two.

    One measured candidate alone is no ranking: putting it first would only move it ahead of ``auto``'s order, so
    that order stays. A candidate with ``measured`` false, a keyless tier or one with its own options, is not the
    backend a row measured, so it is passed over. So is a point whose median latency is over the budget's time
    limit: the price list holds no latency for a tier at a depth, so the budget's own filter does not see it.
    """
    shown = {c.id for c in req.candidates if c.measured}
    limit = req.budget.time_limit_s if req.budget is not None else None
    fits = [point for point in points if point.id in shown and (limit is None or point.p50_s <= limit)]
    return [point.id for point in ranked(fits, prefer, best_first=budgeted(req))] if len(fits) > 1 else None


def budgeted(req: Request) -> bool:
    """Whether the call has a cost budget left to spend."""
    return req.budget is not None and req.budget.max_cost_usd is not None


def runnable(req: Request, rows: Sequence[MethodRow]) -> list[MethodRow]:
    """The rows the call can run, whatever they cost: shown as a measured candidate at the row's mode, and with a
    median latency within the time limit. The tier fit and the half-budget check both judge these rows."""
    shown = {c.backend for c in req.candidates if c.measured}
    limit = req.budget.time_limit_s if req.budget is not None else None
    return [row for row in rows if row.id in shown and (limit is None or row.point.p50_s <= limit)]


def cheapest_call(req: Request, tool: ToolName, rows: Sequence[MethodRow]) -> float | None:
    """The least a call of ``tool`` costs on a backend it was shown: a measured one at its row's cost (``rows``), when
    the call can run the row, any other at web-router's estimate. ``math.inf`` when none can run, ``None`` when only
    backends nobody priced can."""
    measured = {row.id for row in rows}
    others = [c.est_cost_usd for c in req.candidates if c.tool == tool and not (c.measured and c.backend in measured)]
    costs = [row.budget_cost for row in runnable(req, rows)] + [cost for cost in others if cost is not None]
    return min(costs) if costs else (None if others else math.inf)


def tier_rows(req: Request, rows: Sequence[MethodRow], prefer: Prefer | None) -> list[MethodRow]:
    """The measured rows of one method the call can run, in ``prefer``'s order: with none or ``accurate``, from the
    knee down with no budget (the best quality for its cost), or from the best that fits under one.

    A row runs only when the call was shown its backend, at the row's mode, as a measured candidate; it fits only
    when its :attr:`~.methods.MethodRow.budget_cost` is within the budget left and its median latency within the
    time limit. Rows with arrival times are ordered by :mod:`.in_time` instead, with a budget or without.
    """
    cap = req.budget.max_cost_usd if req.budget is not None else None
    fits = {row.point.id: row for row in runnable(req, rows) if cap is None or row.budget_cost <= cap}
    if fits and all(row.arrivals_s for row in fits.values()):
        return in_time_order(list(fits.values()), prefer, req.budget.time_limit_s if req.budget is not None else None)
    points = [row.point for row in fits.values()]
    return [fits[point.id] for point in ranked(points, prefer, best_first=budgeted(req))]
