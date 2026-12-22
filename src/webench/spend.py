"""A run's spend against its cap."""

import math
from decimal import Decimal
from fractions import Fraction


class SpendMeter:
    """Adds up what a run spends and says when it has reached its cap. A call with no known cost is counted apart,
    never as 0: the cap holds only what is known, and the message says how much isn't."""

    def __init__(self, cap_usd: float | None) -> None:
        """``cap_usd`` None is no cap. ValueError unless it is a positive, finite number: a cap of infinity or NaN
        would never stop anything."""
        if cap_usd is not None and not 0 < cap_usd < math.inf:
            raise ValueError(f"a spend cap must be a positive number, got {cap_usd}")
        self.cap_usd = cap_usd
        self._spent = Fraction(0)
        self._infinite = False
        self.unknown = 0

    @property
    def spent_usd(self) -> float:
        return math.inf if self._infinite else float(self._spent)

    def add(self, cost_usd: float | Decimal | Fraction | None) -> None:
        """Count one call's cost; None is a call whose cost isn't known. ValueError for a negative cost."""
        if cost_usd is None:
            self.unknown += 1
            return
        if cost_usd < 0:
            raise ValueError(f"a cost can't be negative, got {cost_usd}")
        if cost_usd == math.inf:
            self._infinite = True
            return
        self._spent += Fraction(str(cost_usd))

    def reached(self) -> str | None:
        """Why nothing more should be started once the known spend is at the cap; None before that."""
        if self.cap_usd is None or (not self._infinite and self._spent < Fraction(str(self.cap_usd))):
            return None
        unknown = f"; {self.unknown} more call{'s have' if self.unknown > 1 else ' has'} no known cost"
        return (
            f"spent ${self.spent_usd:.2f} of the ${self.cap_usd:.2f} cap{unknown if self.unknown else ''}: "
            "nothing more is started"
        )
