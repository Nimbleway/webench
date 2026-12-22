"""The spend meter."""

import math
from decimal import localcontext

import pytest

from webench.spend import SpendMeter


def test_the_meter_reaches_its_cap_and_counts_unknown_costs_apart() -> None:
    meter = SpendMeter(1.0)
    for cost in (0.5, None, 0.25):
        meter.add(cost)
    assert (meter.spent_usd, meter.unknown, meter.reached()) == (0.75, 1, None)
    meter.add(0.25)
    assert "$1.00 of the $1.00 cap; 1 more call has no known cost" in (meter.reached() or "")


def test_no_cap_is_never_reached() -> None:
    meter = SpendMeter(None)
    meter.add(1000.0)
    assert meter.reached() is None


@pytest.mark.parametrize("cap", [None, 1.0])
def test_infinite_cost_is_preserved_and_stops_a_capped_run(cap: float | None) -> None:
    meter = SpendMeter(cap)
    meter.add(math.inf)
    meter.add(0.1)
    assert meter.spent_usd == math.inf
    assert (meter.reached() is not None) == (cap is not None)


def test_meter_does_not_round_to_callers_decimal_precision() -> None:
    with localcontext() as context:
        context.prec = 6
        meter = SpendMeter(0.05000112)
        meter.add(0.05000112)
        assert meter.reached() is not None


@pytest.mark.parametrize(
    ("cap", "cost", "match"), [(0.0, 0.0, "positive"), (-1.0, 0.0, "positive"), (1.0, -0.1, "negative")]
)
def test_a_cap_must_be_positive_and_a_cost_not_negative(cap: float, cost: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SpendMeter(cap).add(cost)


@pytest.mark.parametrize("cap", [math.inf, math.nan])
def test_a_cap_that_is_not_a_finite_number_is_refused(cap: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        SpendMeter(cap)
