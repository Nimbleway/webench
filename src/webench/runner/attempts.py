"""Trying a step until it succeeds or runs out of attempts, and the status a failure leaves.

The runner is the only place that retries: a tool raises a classified ``VendorFailure`` (``vendors.errors``), and
``attempt`` tries a ``retryable`` one again, up to ``Limits.max_attempts``, at the vendor step and at the answer writer.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from webench.models import ErrorKind
from webench.ports import Sleeper
from webench.runner.limits import Limits
from webench.vendors.errors import ErrorClass, VendorFailure

FailedStatus = Literal["our_error", "vendor_error"]


@dataclass(frozen=True)
class Ok[T]:
    """A step that succeeded, on its ``tries``-th try."""

    value: T
    tries: int


@dataclass(frozen=True)
class Failed:
    """A step that failed for good: not retryable, or still failing after its last try."""

    error: VendorFailure
    tries: int


def final_status_after_cap(kind: ErrorKind) -> FailedStatus:
    """A retryable error still failing after the last try: our_error for rate_limit, else vendor_error."""
    return "our_error" if kind == "rate_limit" else "vendor_error"


_STATUS_BY_CLASS: Mapping[ErrorClass, FailedStatus] = MappingProxyType({"ours": "our_error", "vendor": "vendor_error"})
"""The final status of a failure that isn't retryable; a retryable one's depends on where and how it failed."""


def failed_status(error: VendorFailure, *, at_answer_writer: bool = False) -> FailedStatus:
    """ours → our_error, vendor → vendor_error; a retryable one after the last try by ``final_status_after_cap``.
    At the answer writer, which is our model, every failure is ours, however it was classified: the vendor's
    results were in, so none of it counts against the vendor."""
    if at_answer_writer:
        return "our_error"
    return _STATUS_BY_CLASS.get(error.error_class) or final_status_after_cap(error.kind)


async def attempt[T](
    step: Callable[[], Awaitable[T]], limits: Limits, sleeper: Sleeper, on_try: Callable[[], None] = lambda: None
) -> Ok[T] | Failed:
    """Up to ``limits.max_attempts`` tries; a retryable failure backs off first (or waits the vendor's retry_after,
    when longer). A wait over ``limits.max_retry_wait_s`` isn't made: the failure is final, as after the last try.
    ``on_try`` runs before each try, so a cancelled try is still counted."""
    tries = 0
    while True:
        tries += 1
        on_try()
        tried = await _tried(step, tries)
        if isinstance(tried, Ok) or tried.error.error_class != "retryable" or tries >= limits.max_attempts:
            return tried
        wait_s = max(limits.backoff(tries), tried.error.retry_after or 0)
        if wait_s > limits.max_retry_wait_s:
            return tried
        await sleeper(wait_s)


async def _tried[T](step: Callable[[], Awaitable[T]], tries: int) -> Ok[T] | Failed:
    """One try of ``step``: its value, or the failure it raised."""
    try:
        return Ok(await step(), tries)
    except VendorFailure as failure:
        return Failed(failure, tries)
