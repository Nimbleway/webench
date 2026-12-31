"""The data-driven router's method table: every method's backends and tiers a benchmark measured.

Each row is one backend at one tier (``nimble.research@medium``): how it runs in web-router (its provider, and the
``effort`` or vendor mode the tier is), its measured quality from 0 to 1, its mean cost per call in US dollars and
its median latency. A browse row also carries the 90th percentile of its cost per run: browse is billed per step, so
a budget holds it to that, as a mean under-prices long runs. The router reads each row as a
:class:`~.providers.Point` on the same scale as the provider table's, so :mod:`.lines` ranks them the same way. A
row may also say how long each question's answer took: :mod:`.in_time` then ranks its method instead. A
release whose method table has no search rows ranks search from the provider table instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from webrouter_data_driven.constants import (
    DATA_DRIVEN_CI95,
    DATA_DRIVEN_MANIFEST_FILE,
    DATA_DRIVEN_MODE_TIERED,
    DATA_DRIVEN_TIERED,
    MSG_DATA_DRIVEN_ARRIVALS,
    MSG_DATA_DRIVEN_METHOD_ROW,
    MSG_DATA_DRIVEN_METHOD_RUN,
    MSG_DATA_DRIVEN_METHOD_TABLE,
    MSG_DATA_DRIVEN_POINT_ID,
    MSG_DATA_DRIVEN_SOME_ARRIVALS,
    MSG_DATA_DRIVEN_UNREADABLE,
)
from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.providers import Point, is_measure
from webrouter_data_driven.table import read_release
from webrouter_data_driven.wire import ToolName

METHOD_ENTRY = "method_table"
"""The manifest's entry naming the method table's file."""


@dataclass(frozen=True)
class MethodRow:
    """One measured backend and tier of a method."""

    method: ToolName
    provider: str
    effort: str | None
    """The ``effort`` the tier is called with; ``None`` for a tier that is a vendor mode, or a backend's one tier."""
    mode: str | None
    """The vendor mode the tier is; ``None`` for the backend's default."""
    cost: float
    """The measured mean cost per call, in US dollars."""
    point: Point
    """The row on the provider table's scale: quality points, dollars per thousand calls, median seconds."""
    cost_p90: float | None = None
    """The 90th percentile of the measured cost per run, in US dollars: every browse row's; ``None`` for the rest."""
    arrivals_s: tuple[float | None, ...] = ()
    """How many seconds each question's answer took, in rising order, ``None`` for a question never answered; empty for
    a row measured without them. :mod:`.in_time` ranks a method whose rows have them."""

    @property
    def budget_cost(self) -> float:
        """What a budget holds the row to: its 90th-percentile cost when it has one (browse, billed per step), as a
        mean under-prices long runs; else its mean. Ranking reads the mean."""
        return self.cost if self.cost_p90 is None else self.cost_p90

    @property
    def id(self) -> str:
        """The candidate id the row runs as."""
        return f"{self.method}:{self.provider}" + (f":{self.mode}" if self.mode else "")


@dataclass(frozen=True)
class MethodTable:
    """One release's measured rows of every method; empty for a release that ships none."""

    measured: str = ""
    rows: tuple[MethodRow, ...] = ()

    def of(self, method: str) -> list[MethodRow]:
        """The rows that measure ``method``."""
        return [row for row in self.rows if row.method == method]

    @property
    def extra_modes(self) -> dict[str, list[str]]:
        """The vendor modes the rows name, per backend: what the router asks to be shown."""
        asked: dict[str, list[str]] = {}
        for row in self.rows:
            if row.mode:
                asked.setdefault(row.provider, []).append(row.mode)
        return asked

    @property
    def measured_costs(self) -> dict[tuple[str, str, str | None], float]:
        """Each search and browse row's budget cost by ``(method, backend, mode)``, and each research row's by
        ``(method, backend, effort)``, the price list's mode for a research run, for what the price list cannot price:
        browse has no list price, a search row may name a mode it lists none for, and a research backend may bill by
        token (Perplexity) or list no price (You.com) -- unpriced, it never fits a cost cap."""
        rows = (*self.of("search"), *self.of("browse"))
        costs: dict[tuple[str, str, str | None], float] = {(r.method, r.provider, r.mode): r.budget_cost for r in rows}
        return costs | {(row.method, row.provider, row.effort): row.budget_cost for row in self.of("research")}


def _p90_fits(method: object, p90: object, mean: object) -> bool:
    """Whether a row's ``cost_p90`` is right for its method: required for browse, at or above the mean; else absent."""
    if method != "browse":
        return p90 is None
    return is_measure(p90) and is_measure(mean) and float(p90) >= float(mean)  # type: ignore[arg-type]


def _checked_arrivals(row: Mapping[str, Any]) -> tuple[float | None, ...]:
    """The row's arrival times, empty when it names none; refused unless they are complete and in rising order."""
    times = row.get("arrivals_s")
    if times is None:
        return ()
    came = [s for s in times if s is not None] if isinstance(times, list) else []
    usable = (
        isinstance(times, list)
        and bool(times)
        and all(map(is_measure, came))
        and times == [*sorted(came), *[None] * (len(times) - len(came))]
    )
    if not usable:
        why = MSG_DATA_DRIVEN_ARRIVALS.format(arm=row.get("arm"))
        raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=why))
    return tuple(times)


def _optional(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(value))


def checked_row(row: Mapping[str, Any]) -> MethodRow:
    """One row as a :class:`MethodRow`, refused unless every field is there and every measure finite."""
    arm, method, provider = row.get("arm"), row.get("method"), row.get("provider")
    measures = [row.get(name) for name in ("quality", "cost", "latency")]
    usable = (
        isinstance(arm, str)
        and method in DATA_DRIVEN_TIERED
        and isinstance(provider, str)
        and bool(provider)
        and _optional(row.get("effort"))
        and _optional(row.get("mode"))
        and all(map(is_measure, measures))
        and float(measures[0]) <= 1  # type: ignore[arg-type]
        and _p90_fits(method, row.get("cost_p90"), measures[1])
    )
    if not usable:
        raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=MSG_DATA_DRIVEN_METHOD_ROW.format(row=dict(row))))
    quality, cost, latency = (float(number) for number in measures)  # type: ignore[arg-type]
    point = Point(str(arm), quality * 100, DATA_DRIVEN_CI95, cost * 1000, latency)
    p90 = None if row.get("cost_p90") is None else float(row["cost_p90"])
    arrivals_s = _checked_arrivals(row)
    return MethodRow(method, str(provider), row.get("effort"), row.get("mode"), cost, point, p90, arrivals_s)  # type: ignore[arg-type]


def checked_rows(rows: Iterable[Mapping[str, Any]]) -> tuple[MethodRow, ...]:
    """Every row as a :class:`MethodRow`, refused when an arm is named twice or two rows measure one run.

    A run is a method, backend, mode and effort: two rows for one would price and rank it by whichever comes last.
    Search and browse run as candidates by backend and mode alone, and browse is priced so
    (:attr:`MethodTable.measured_costs`), so their effort is left out.
    """
    checked = tuple(checked_row(row) for row in rows)
    arms = [row.point.id for row in checked]
    if repeated := sorted({arm for arm in arms if arms.count(arm) > 1}):
        raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=MSG_DATA_DRIVEN_POINT_ID.format(ids=repeated)))
    runs = [
        row.id + (f" at effort {row.effort!r}" if row.effort and row.method not in DATA_DRIVEN_MODE_TIERED else "")
        for row in checked
    ]
    if twice := sorted({run for run in runs if runs.count(run) > 1}):
        raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=MSG_DATA_DRIVEN_METHOD_RUN.format(runs=twice)))
    for method in DATA_DRIVEN_TIERED:
        if len({bool(row.arrivals_s) for row in checked if row.method == method}) > 1:
            why = MSG_DATA_DRIVEN_SOME_ARRIVALS.format(method=method)
            raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=why))
    return checked


@lru_cache(maxsize=1)
def shipped_methods() -> MethodTable:
    """The method table of the release this package ships, checked once; empty when the release names none."""
    try:
        named = read_release(DATA_DRIVEN_MANIFEST_FILE).get(METHOD_ENTRY)
        if named is None:
            return MethodTable()
        data = read_release(named["file"], sha256=named["sha256"], message=MSG_DATA_DRIVEN_METHOD_TABLE)
        return MethodTable(str(data["measured"]), checked_rows(data["rows"]))
    except ReleaseError:  # already says what is wrong
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        why = MSG_DATA_DRIVEN_UNREADABLE.format(error=type(exc).__name__)
        raise ReleaseError(MSG_DATA_DRIVEN_METHOD_TABLE.format(why=why)) from exc
