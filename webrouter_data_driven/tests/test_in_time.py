"""The order of tiers whose rows say how long their answers took: quality that arrives in time, then price."""

from __future__ import annotations

from typing import Any

import pytest

from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.lines import tier_rows
from webrouter_data_driven.methods import MethodRow, MethodTable, checked_rows
from webrouter_data_driven.router import DataDrivenRouter
from webrouter_data_driven.wire import Budget, Candidate, Prefer, Request


def _row(provider: str, quality: float, cost: float, seconds: list[float | None], **changes: Any) -> dict[str, Any]:
    """A research row whose questions took ``seconds``."""
    came = [second for second in seconds if second is not None]
    row = {"arm": f"{provider}.research@high", "method": "research", "provider": provider, "effort": "high"}
    measured = {"mode": None, "quality": quality, "cost": cost, "latency": came[len(came) // 2], "arrivals_s": seconds}
    return row | measured | changes


BEST = _row("best", 0.90, 0.5, [100])
NEAR = _row("near", 0.885, 0.1, [90])
CHEAP = _row("cheap", 0.86, 0.01, [40])
QUICK = _row("quick", 0.855, 0.3, [20])
WEAK = _row("weak", 0.60, 0.001, [5])
ROWS = checked_rows([BEST, NEAR, CHEAP, QUICK, WEAK])


def _request(prefer: Prefer | None = None, *, usd: float | None = None, seconds: float | None = None) -> Request:
    return Request(
        prompt="compare the vendors",
        candidates=tuple(Candidate("research", row.provider, None, measured=True, id=row.id) for row in ROWS),
        budget=Budget(usd, seconds),
        pinned_tool="research",
        prefer=prefer,
    )


def _order(rows: tuple[MethodRow, ...], prefer: Prefer | None = None, **budget: float | None) -> list[str]:
    return [row.provider for row in tier_rows(_request(prefer, **budget), rows, prefer)]


@pytest.mark.parametrize(
    ("prefer", "first"), [(None, "near"), ("accurate", "best"), ("cheap", "cheap"), ("fast", "quick")]
)
def test_the_margin_of_the_preference_decides_what_counts_as_good_as_the_best(
    prefer: Prefer | None, first: str
) -> None:
    assert _order(ROWS, prefer)[0] == first


def test_the_rest_follow_by_quality() -> None:
    assert _order(ROWS) == ["near", "best", "cheap", "quick", "weak"]


def test_late_answers_count_as_none() -> None:
    """Half of ``often_late``'s answers miss 60 seconds: worth 45 points there, though its median is in time."""
    often_late = checked_rows([_row("best", 0.90, 0.5, [50, 100], latency=50), CHEAP])
    assert _order(often_late)[0] == "best"
    assert _order(often_late, seconds=60)[0] == "cheap"


def test_questions_never_answered_count_as_none_without_a_limit() -> None:
    assert _order(checked_rows([_row("best", 0.95, 0.5, [50, 60, 70, None]), CHEAP]))[0] == "cheap"


def test_an_answer_on_the_limit_is_in_time() -> None:
    on_time = checked_rows([_row("best", 0.90, 0.5, [60]), CHEAP])
    assert _order(on_time, seconds=60)[0] == "best"


def test_one_failure_in_a_hundred_costs_one_part_in_a_hundred() -> None:
    once_failed = _row("near", 0.90, 0.01, [*[10.0] * 99, None])
    assert _order(checked_rows([once_failed, _row("best", 0.88, 0.5, [10])]))[0] == "near"


def test_a_cost_budget_only_limits() -> None:
    assert _order(ROWS, usd=1.0)[0] == _order(ROWS)[0] == "near"
    assert _order(ROWS, usd=0.05) == ["cheap", "weak"]


def test_the_reason_names_the_order() -> None:
    router = DataDrivenRouter()
    router.methods = MethodTable("WebBench", ROWS)
    decision = router.decide(_request(usd=1.0))
    assert decision.providers == {"research": ["near", "best", "cheap", "quick", "weak"]}
    assert "the quality that arrives in time" in (decision.reason or "")


@pytest.mark.parametrize("times", [[], [2.0, 1.0], [None, 1.0], [-1.0], "soon", {}])
def test_arrival_times_this_version_cannot_use_are_refused(times: object) -> None:
    with pytest.raises(ReleaseError, match="arrivals_s"):
        checked_rows([BEST | {"arrivals_s": times}])


def test_arrival_times_on_only_some_rows_of_a_method_are_refused() -> None:
    with pytest.raises(ReleaseError, match="only some of its research rows"):
        checked_rows([BEST, CHEAP | {"arrivals_s": None}])
