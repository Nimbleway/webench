"""The order of a method's tiers when its rows say how long their answers took (:attr:`~.methods.MethodRow.arrivals_s`).

A tier is worth its measured quality times the share of its answers that arrive within the call's time limit, so a
late answer counts as none. Tiers worth nearly as much as the best that fits, within a margin set by what the call
prefers, count as equal, and the cheapest of them runs first, or the fastest for a call that prefers speed. The rest
follow by worth. A cost budget leaves out the tiers over it and changes nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from webrouter_data_driven.constants import DATA_DRIVEN_MARGINS
from webrouter_data_driven.wire import Prefer

if TYPE_CHECKING:
    from webrouter_data_driven.methods import MethodRow


def worth(row: MethodRow, limit_s: float | None) -> float:
    """``row``'s quality points times the share of its answers that came, and within ``limit_s`` when there is one."""
    arrived = [s for s in row.arrivals_s if s is not None and (limit_s is None or s <= limit_s)]
    return row.point.quality * len(arrived) / len(row.arrivals_s)


def in_time_order(rows: Sequence[MethodRow], prefer: Prefer | None, limit_s: float | None) -> list[MethodRow]:
    """``rows``, all with arrival times, in the order to try them."""
    best_first = sorted(rows, key=lambda row: worth(row, limit_s), reverse=True)
    if not best_first:
        return []
    floor = worth(best_first[0], limit_s) - DATA_DRIVEN_MARGINS[prefer]
    equals = [row for row in best_first if worth(row, limit_s) >= floor]
    if prefer == "fast":
        first = min(equals, key=lambda row: (row.point.p50_s, row.cost))
    else:
        first = min(equals, key=lambda row: (row.cost, row.point.p50_s))
    return [first, *(row for row in best_first if row is not first)]
