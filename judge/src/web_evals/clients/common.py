"""What the model clients and the evidence clients share: how an HTTP status is classified (``error_type_for_status``),
the retry loop (``retry``) and its backoff, keys, hosts and sessions."""

import os
import random
import threading
import time
from collections.abc import Callable, Mapping
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from web_evals.errors import ErrorType

_sleep = time.sleep  # patched in tests

# HTTP statuses a web call is retried on.
WEB_TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# A model call is retried on what a web call is, and on 529 (a model host overloaded).
MODEL_TRANSIENT_STATUS = WEB_TRANSIENT_STATUS | {529}
# HTTP statuses that mean the key, the account or the model, which every answer would meet: the run's error.
FATAL_STATUS = frozenset({401, 402, 403, 404})
# The longest a web call's own backoff waits between attempts.
WEB_BACKOFF_CAP_S = 10.0
# The longest a host's Retry-After is waited out before a retry; longer asks are capped, not refused.
RETRY_AFTER_CAP_S = 120.0


def error_type_for_status(status: int | None) -> ErrorType:
    """A model host's HTTP ``status`` as an error type: ``provider_transient`` (``MODEL_TRANSIENT_STATUS``, any other
    5xx, or no status: a dropped connection), ``provider_fatal`` (``FATAL_STATUS``: the key, the account or the model,
    which every answer would meet) or ``provider_rejected`` (any other status: this request refused for what it holds,
    that answer's error only)."""
    if status is None or status in MODEL_TRANSIENT_STATUS or status >= 500:
        return ErrorType.PROVIDER_TRANSIENT
    return ErrorType.PROVIDER_FATAL if status in FATAL_STATUS else ErrorType.PROVIDER_REJECTED


def web_status_retryable(status: int | None) -> bool:
    """Whether a web call that failed with ``status`` is tried again: no status (a dropped connection),
    ``WEB_TRANSIENT_STATUS`` or any other 5xx."""
    return status is None or status in WEB_TRANSIENT_STATUS or status >= 500


def raised_by_host(exc: BaseException, packages: tuple[str, ...]) -> bool:
    """Whether ``exc`` is a host's failure, a network error or an error of the host's SDK (``packages``, by top-level
    module name), rather than a bug of ours, which a client raises as it is and ``retry`` never retries."""
    if isinstance(exc, OSError):  # connection errors and timeouts
        return True
    return any(cls.__module__.partition(".")[0] in packages for cls in type(exc).__mro__)


class GaveUp(Exception):
    """``retry`` stopped: ``error`` was not retryable, or was still failing after the last attempt (``exhausted``)."""

    def __init__(self, error: Exception, *, attempts: int, exhausted: bool) -> None:
        super().__init__(str(error))
        self.error, self.attempts, self.exhausted = error, attempts, exhausted


def retry[T, E: Exception](
    call: Callable[[int], T],
    *,
    catch: type[E],
    attempts: int,
    retryable: Callable[[E], bool],
    cap_s: float,
    on_failure: Callable[[int, E], None] | None = None,
    on_retry: Callable[[int, E, float], None] | None = None,
) -> T:
    """``call(attempt)``, attempt 1 to ``attempts``, until it returns: the one retry loop of the model and web clients.
    Each ``catch`` error goes to ``on_failure``; a ``retryable`` one is tried again after a backoff of at most
    ``cap_s`` (but at least its ``retry_after``), said by ``on_retry`` first. Any other exception is raised as it is.

    Raises:
        GaveUp: an error that isn't retryable, or the last attempt's (the error is its ``__cause__`` too).
    """
    for attempt in range(1, attempts + 1):
        try:
            return call(attempt)
        except catch as error:
            if on_failure:
                on_failure(attempt, error)
            if not retryable(error) or attempt == attempts:
                raise GaveUp(error, attempts=attempt, exhausted=retryable(error)) from error
            wait = backoff_s(attempt, cap_s, getattr(error, "retry_after", None))
            if on_retry:
                on_retry(attempt, error, wait)
            _sleep(wait)
    raise ValueError("attempts must be 1 or more")


def env_key(env: str) -> str | None:
    """A key from the ``env`` variable, stripped; None when unset or blank."""
    return (os.environ.get(env) or "").strip() or None


def env_host(env: str, default: str) -> str:
    """A service's host: the ``env`` variable, else ``default``, without a trailing slash."""
    return (os.environ.get(env) or default).rstrip("/")


def backoff_s(attempt: int, cap: float, retry_after: float | None = None) -> float:
    """Seconds to wait before retry ``attempt + 1``: exponential, capped, with jitter; never less than the host's
    ``retry_after`` (``retry_after_s``), itself capped at ``RETRY_AFTER_CAP_S``."""
    wait = min(cap, 2.0 ** (attempt - 1) * (0.5 + random.random()))
    return max(wait, min(retry_after, RETRY_AFTER_CAP_S)) if retry_after else wait


def retry_after_s(headers: Mapping[str, str] | None) -> float | None:
    """The wait a host asks for in its ``Retry-After`` header (seconds or an HTTP date); None without a usable one."""
    value = next((v for k, v in (headers or {}).items() if k.lower() == "retry-after"), None)
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def retry_after_of(exc: BaseException) -> float | None:
    """The ``Retry-After`` of the response behind an SDK's exception: an HTTP response's headers (httpx, requests,
    the OpenAI SDK), LiteLLM's ``litellm_response_headers``, or botocore's ``ResponseMetadata``; with none, its
    ``original`` exception's (WebRouter wraps the provider SDK's)."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        headers = (response.get("ResponseMetadata") or {}).get("HTTPHeaders")
    else:
        headers = getattr(response, "headers", None) or getattr(exc, "litellm_response_headers", None)
    if headers is not None and (found := retry_after_s(headers)) is not None:
        return found
    original = getattr(exc, "original", None)
    return retry_after_of(original) if isinstance(original, BaseException) and original is not exc else None


class PerThreadSession:
    """A ``requests.Session`` attribute holding one session per thread, so a client can be shared by threads while a
    session never is. Assigning it sets the calling thread's session (tests: a fake)."""

    def __get__(self, obj: Any, objtype: type | None = None) -> requests.Session:
        local = obj.__dict__.setdefault("_thread_sessions", threading.local())
        session: requests.Session | None = getattr(local, "session", None)
        if session is None:
            session = local.session = requests.Session()
        return session

    def __set__(self, obj: Any, session: requests.Session) -> None:
        obj.__dict__.setdefault("_thread_sessions", threading.local()).session = session
