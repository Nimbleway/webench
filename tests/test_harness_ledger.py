"""One question's web budget as the proxy keeps it: reserve before a call, refund an unbilled one, charge a cost
known only after the call."""

import pytest

from webench.harness.proxy.ledger import BudgetUsedUp, Ledger


def test_ledger_counts_reserved_and_charged_spend_exactly() -> None:
    ledger = Ledger(0.10)
    assert ledger.spent_usd == 0.0

    ledger.reserve(0.04)
    assert ledger.spent_usd == pytest.approx(0.04)
    ledger.reserve(0.06)
    assert ledger.spent_usd == pytest.approx(0.10)

    ledger.charge(0.05)
    assert ledger.spent_usd == pytest.approx(0.15)
    ledger.charge(0.02)
    assert ledger.spent_usd == pytest.approx(0.17)


def test_ledger_refuses_a_call_that_does_not_fit_and_counts_nothing() -> None:
    ledger = Ledger(0.10)
    ledger.reserve(0.06)

    with pytest.raises(BudgetUsedUp) as refused:
        ledger.reserve(0.0401)
    assert refused.value.budget_usd == pytest.approx(0.10)
    assert refused.value.spent_usd == pytest.approx(0.06)
    assert refused.value.price_usd == pytest.approx(0.0401)
    assert ledger.spent_usd == pytest.approx(0.06)

    ledger.reserve(0.04)
    assert ledger.spent_usd == pytest.approx(0.10)

    with pytest.raises(BudgetUsedUp):
        ledger.reserve(0.001)
    assert ledger.spent_usd == pytest.approx(0.10)
    ledger.reserve(0.0)
    assert ledger.spent_usd == pytest.approx(0.10)

    ledger.charge(0.05)
    ledger.reserve(0.0)
    assert ledger.spent_usd == pytest.approx(0.15)

    unlimited = Ledger(None)
    unlimited.reserve(1000.0)
    unlimited.reserve(2.5)
    assert unlimited.spent_usd == pytest.approx(1002.5)


def test_ledger_refund_gives_a_reservation_back() -> None:
    ledger = Ledger(0.10)
    ledger.reserve(0.10)
    with pytest.raises(BudgetUsedUp):
        ledger.reserve(0.05)

    ledger.refund(0.05)
    assert ledger.spent_usd == pytest.approx(0.05)
    ledger.reserve(0.05)
    assert ledger.spent_usd == pytest.approx(0.10)

    ledger.refund(0.10)
    assert ledger.spent_usd == pytest.approx(0.0)


def test_ledger_counts_reservations_in_flight_together() -> None:
    ledger = Ledger(0.10)
    ledger.reserve(0.07)
    with pytest.raises(BudgetUsedUp) as refused:
        ledger.reserve(0.07)
    assert refused.value.spent_usd == pytest.approx(0.07)
    assert ledger.spent_usd == pytest.approx(0.07)

    together = Ledger(0.10)
    together.reserve(0.05)
    together.reserve(0.05)
    with pytest.raises(BudgetUsedUp):
        together.reserve(0.01)
    assert together.spent_usd == pytest.approx(0.10)
