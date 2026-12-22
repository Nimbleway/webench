"""The evidence providers' web-call retries: one failed attempt (``CallFailed``) and the loop that retries it
(``with_retries``), shared by WebRouter's searches and the providers' page reads."""

from collections.abc import Callable

from web_evals.clients.common import WEB_BACKOFF_CAP_S, GaveUp, retry, web_status_retryable
from web_evals.errors import EvidenceAuthError, EvidenceCallFailed, EvidenceRefused
from web_evals.observe import emit


class CallFailed(Exception):
    """One failed attempt of a web call: its HTTP ``status`` (None without a response), the provider's ``detail``
    for the auth and refusal messages, ``last``, the reason the run reports if every attempt fails, and
    ``retry_after``, the seconds the provider's ``Retry-After`` asked to wait."""

    def __init__(self, status: int | None, *, detail: str = "", last: str, retry_after: float | None = None) -> None:
        super().__init__(last)
        self.status, self.detail, self.last, self.retry_after = status, detail, last, retry_after


def with_retries[T](call: Callable[[], T], *, name: str, failure: str, attempts: int = 3) -> T:
    """``call()``, tried up to ``attempts`` times (``common.retry``) while it raises ``CallFailed`` with a transient
    status or none.

    401 / 402 raise ``EvidenceAuthError`` (402 = quota / billing exhausted, e.g. trial quota: every later call fails
    too); 403 raises ``EvidenceRefused`` for this call alone (one page or query refused: a tool error the verifier
    works around; a key or quota 403 fails every call, which the fact-check's all-calls-failed guard catches).
    Otherwise ``EvidenceCallFailed``, caused by the last attempt's failure.
    """

    def attempt(_: int) -> T:
        try:
            return call()
        except CallFailed as failed:
            if failed.status in (401, 402):
                raise EvidenceAuthError(
                    f"{name} rejected the request ({failed.status}): {failed.detail[:160]}"
                ) from failed
            if failed.status == 403:
                raise EvidenceRefused(f"{name} refused this request (403): {failed.detail[:160]}") from failed
            raise

    def said(n: int, failed: CallFailed, wait: float) -> None:
        emit("web_retry", name=name, attempt=n, wait_s=round(wait, 1), error=failed.last[:200])

    try:
        return retry(
            attempt,
            catch=CallFailed,
            attempts=attempts,
            retryable=lambda failed: web_status_retryable(failed.status),
            cap_s=WEB_BACKOFF_CAP_S,
            on_retry=said,
        )
    except GaveUp as gave_up:
        assert isinstance(gave_up.error, CallFailed)
        raise EvidenceCallFailed(f"{failure}: {gave_up.error.last}") from gave_up.error
