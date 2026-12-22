"""One question's web budget, kept by the proxy. A priced call is reserved before it is sent, so calls in flight
together can't all pass the check on the same balance; a call that isn't billed gets its reservation back."""

from webench.stats import TOLERANCE


class BudgetUsedUp(Exception):
    """A call that doesn't fit what is left of the budget. Shown to the agent as the call's result."""

    def __init__(self, budget_usd: float, spent_usd: float, price_usd: float) -> None:
        super().__init__(f"${price_usd:.4f} doesn't fit: ${spent_usd:.4f} of ${budget_usd:.4f} spent")
        self.budget_usd = budget_usd
        self.spent_usd = spent_usd
        self.price_usd = price_usd


class Ledger:
    """What a question has spent on the web, against its budget (None: no budget, nothing is refused)."""

    def __init__(self, budget_usd: float | None) -> None:
        self._budget_usd = budget_usd
        self._spent_usd = 0.0

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    def reserve(self, price_usd: float | None) -> None:
        """Counts ``price_usd`` as spent before the call is sent. BudgetUsedUp, counting nothing, when it doesn't
        fit what is left. An unknown price (None) counts nothing, here and in ``refund`` and ``charge``."""
        budget = self._budget_usd
        price_usd = price_usd or 0.0
        if budget is not None and price_usd > 0 and self._spent_usd + price_usd > budget + TOLERANCE:
            raise BudgetUsedUp(budget_usd=budget, spent_usd=self._spent_usd, price_usd=price_usd)
        self._spent_usd += price_usd

    def refund(self, price_usd: float | None) -> None:
        """Gives back a reservation: the call failed or wasn't billed."""
        self._spent_usd -= price_usd or 0.0

    def charge(self, price_usd: float | None) -> None:
        """Counts a cost known only after the call (WebRouter states its own), whether or not it fits."""
        self._spent_usd += price_usd or 0.0
