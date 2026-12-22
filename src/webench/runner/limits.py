"""How hard the runner may push: concurrency, attempts, backoff and pausing. How long a vendor call may take is the
vendor layer's (``vendors.webrouter``, the direct vendors' HTTP client)."""

from pydantic import Field

from webench.models import Record

ANSWER_WRITER = "answer_writer"  # the answer writer's key in ``Limits.per_vendor``
DEFAULT_PER_VENDOR = 4


class Limits(Record):
    global_concurrency: int = 32
    per_vendor: dict[str, int] = Field(
        default_factory=dict
    )  # vendor -> limit; "answer_writer" for the answer writer; default 4
    max_attempts: int = 3
    backoff_s: tuple[float, ...] = (2, 8, 30)
    # The longest a call waits before its next try, holding its vendor's slot. A vendor that asks for longer (a
    # Retry-After of an hour, once a quota runs out) isn't coming back within this run: the call fails now, to be
    # resumed later.
    max_retry_wait_s: float = 120
    our_error_pause_after: int = 3

    def backoff(self, tries: int) -> float:
        """The wait after the ``tries``-th failed try; the last backoff repeats."""
        return self.backoff_s[min(tries - 1, len(self.backoff_s) - 1)]
