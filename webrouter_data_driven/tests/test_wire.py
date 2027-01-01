"""What the router refuses of a wire request, and which candidate a measured tier runs."""

from __future__ import annotations

from typing import Any

import pytest

from webrouter_data_driven import DataDrivenRouter
from webrouter_data_driven.errors import WireError
from webrouter_data_driven.methods import shipped_methods
from webrouter_data_driven.wire import Budget, request_from_wire

PROMPT = "latest funding round for Acme"


def _wire(**extra: Any) -> dict[str, Any]:
    return {"schema": 1, "prompt": PROMPT, "candidates": [], **extra}


@pytest.mark.parametrize("field", ["max_cost_usd", "time_limit_s"])
@pytest.mark.parametrize("value", ["1.0", True, [1], float("nan"), float("inf")])
def test_a_budget_that_is_not_a_finite_number_is_a_wire_error(field: str, value: Any) -> None:
    with pytest.raises(WireError, match=field):
        request_from_wire(_wire(budget={field: value}))


def test_a_budget_that_is_not_an_object_is_a_wire_error() -> None:
    with pytest.raises(WireError, match="budget"):
        request_from_wire(_wire(budget="1.0"))


@pytest.mark.parametrize("value", [None, 0, 1, 0.25])
def test_a_budget_that_is_unset_or_a_number_is_read(value: float | None) -> None:
    budget = request_from_wire(_wire(budget={"max_cost_usd": value, "time_limit_s": value})).budget
    assert budget == Budget(value, value)


@pytest.mark.parametrize("value", ["crawl", "", 1, ["search"]])
def test_a_pinned_tool_that_is_no_method_is_a_wire_error(value: Any) -> None:
    with pytest.raises(WireError, match="pinned_tool"):
        request_from_wire(_wire(pinned_tool=value))


@pytest.mark.parametrize("value", ["false", 0, None])
def test_a_measured_flag_that_is_not_a_boolean_is_a_wire_error(value: Any) -> None:
    candidate = {"tool": "search", "provider": "exa", "measured": value}
    with pytest.raises(WireError, match="measured"):
        request_from_wire(_wire(candidates=[candidate]))


@pytest.mark.parametrize("value", ["0.1", True, float("nan")])
def test_an_estimated_cost_that_is_not_a_finite_number_is_a_wire_error(value: Any) -> None:
    candidate = {"tool": "search", "provider": "exa", "est_cost_usd": value}
    with pytest.raises(WireError, match="est_cost_usd"):
        request_from_wire(_wire(candidates=[candidate]))


@pytest.mark.parametrize("unmeasured_last", [True, False])
def test_an_unmeasured_candidate_never_stands_in_for_the_measured_one(unmeasured_last: bool) -> None:
    row = next(row for row in shipped_methods().rows if row.method == "search")
    backend = {"tool": row.method, "provider": row.provider, "mode": row.mode}
    pair = [{**backend, "id": "measured"}, {**backend, "id": "own-options", "measured": False}]
    decision = DataDrivenRouter().route(_wire(candidates=pair if unmeasured_last else pair[::-1]))
    assert decision["attempts"] == ["measured"]
