"""What a dry run reads: past runs' costs, list prices and key checks. Tests inject fakes."""

from typing import Literal, Protocol

from webench.config import VendorConfig
from webench.models import AnswerWriterConfig

KeyStatus = Literal["found", "missing", "valid", "rejected", "found, not checked"]


class CostHistory(Protocol):
    """What past runs' ok responses cost and took, per call."""

    def mean_cost(self, vendor_config_hash: str) -> float | None: ...

    def mean_latency(self, vendor_config_hash: str) -> float | None: ...

    def answer_writer_mean_cost(self) -> float | None: ...


class PriceTable(Protocol):
    """Prices for one call when no past run has a cost: never a guess, None when unknown."""

    def price(self, config: VendorConfig) -> float | None:
        """WebRouter's list price for one call of ``config``."""
        ...

    def answer_writer_price(self, answer_writer: AnswerWriterConfig) -> float | None:
        """An estimate of one answer writer completion from its model's token prices."""
        ...


class KeyChecker(Protocol):
    """Checks a vendor's key through free endpoints only; never a billed request."""

    def check(self, config: VendorConfig) -> KeyStatus: ...
