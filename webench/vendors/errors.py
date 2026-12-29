"""Classifying every failed call as ours, retryable or the vendor's. The one place that decides it:
the tools, the answer writer and scoring all call ``classify_failure`` or ``is_out_of_credit``.

``classify_failure`` reads the error's shape (``kind``, ``status_code``, ``retry_after``), the way WebRouter's
``ProviderError`` carries it, without importing WebRouter. The runner retries what it calls ``retryable``.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from pydantic import ValidationError

from webench.errors import WebenchError
from webench.models import ErrorKind
from webench.secrets import redact

ErrorClass = Literal["ours", "retryable", "vendor"]

OUT_OF_CREDIT = re.compile(
    r"HTTP 402|\(402\)|billing_error|credit balance|credits limit|payment required"
    r"|insufficient.?(credits?|funds|balance)",
    re.IGNORECASE,
)
# A refused request that is this request's own fault (its input too long or too large), not the account's: the judge
# reports these as "fatal" (web-evals' ``provider_fatal``), but another request on the same account still works. A bare
# HTTP 400 or ``invalid_request_error`` isn't enough: hosts send account-wide refusals that way too (a key of the wrong
# kind, a ``max_tokens`` over the model's limit), and those fail every request.
ONE_REQUEST_ONLY = re.compile(
    r"HTTP 413\b|\(413\)|ContextWindowExceeded|prompt is too long|input is too long|too many (input )?tokens"
    r"|context.?(length|window)|maximum context|request too large",
    re.IGNORECASE,
)
# An account-wide refusal: a key missing or refused, or a model the host doesn't serve. Checked before
# ONE_REQUEST_ONLY, since some hosts send these as a 400 too.
ACCOUNT_WIDE = re.compile(
    r"HTTP (401|403)\b|authentication_error|permission_error|invalid.?api.?key|api.?key.*(missing|not set|needs)"
    r"|unauthori[sz]ed|forbidden|\bmodel\b.{0,40}\b(not found|does not exist|unknown|not supported)",
    re.IGNORECASE,
)
# How web-evals says that an evidence vendor's key is missing, or that it refused the key or the account (401, 402).
EVIDENCE_REFUSED = re.compile(r"^(\w+) (?:rejected the request \((?:401|402)\)|API key missing)", re.IGNORECASE)
# WebRouter's ``ProviderError.kind`` (or an HTTP status's) → how webench classifies and names it.
PROVIDER_KINDS: Mapping[str, tuple[ErrorClass, ErrorKind]] = MappingProxyType(
    {
        "auth": ("ours", "auth"),
        "bad_request": ("ours", "config"),
        "local": ("ours", "config"),
        "rate_limit": ("retryable", "rate_limit"),
        "timeout": ("retryable", "timeout"),
        "upstream": ("retryable", "upstream"),
        "not_found": ("vendor", "not_found"),
        "target": ("vendor", "target"),
    }
)
# A direct vendor's HTTP status → the ``ProviderError.kind`` WebRouter would have given it; 5xx is ``upstream``.
STATUS_KINDS: Mapping[int, str] = MappingProxyType(
    {
        401: "auth",
        403: "auth",
        429: "rate_limit",
        404: "not_found",
        400: "bad_request",
        422: "bad_request",
        408: "timeout",
    }
)
# A failure with no HTTP status (a direct vendor's connection that hung or dropped, or a wait that ran out), by the
# name of a class it is an instance of → the ``ProviderError.kind`` WebRouter gives its own: retried, like WebRouter's.
# Checked in order: httpx's TimeoutException is a TransportError too.
TRANSPORT_KINDS: tuple[tuple[str, str], ...] = (
    ("TimeoutException", "timeout"),  # httpx: connect, read, write or pool timeout
    ("TimeoutError", "timeout"),  # asyncio's and the builtin
    ("TransportError", "upstream"),  # httpx: connection refused or reset, a broken response
    ("JSONDecodeError", "upstream"),  # a 200 whose body isn't JSON: an empty reply, a gateway's page
)
# WebRouter's own errors for a request it refuses before any vendor call: our params or our setup.
OURS_CONFIG_ERRORS = frozenset(
    {
        "ConfigurationError",
        "InvalidParameterError",
        "MissingParameterError",
        "UnsupportedParameterError",
        "ProviderNotFoundError",
        "ProviderNotInstalledError",
    }
)


@runtime_checkable
class ProviderErrorLike(Protocol):
    """What WebRouter's ``ProviderError`` exposes: ``kind`` is one of auth, rate_limit, bad_request, not_found,
    timeout, target, local, upstream."""

    kind: str | None
    status_code: int | None
    retry_after: float | None


class VendorFailure(WebenchError):
    """A failed vendor or answer-writer call, already classified and redacted."""

    def __init__(
        self,
        error_class: ErrorClass,
        kind: ErrorKind,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        message: str = "",
    ) -> None:
        super().__init__(f"{error_class}/{kind}: {message}")
        self.error_class: ErrorClass = error_class
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after
        self.message = message


class VendorOutputFailure(VendorFailure):
    """What the vendor returned can't be answered from (no results, a blank response), found by a tool's ``response``
    before any answer writer call: the vendor step's failure, never the answer writer's."""


def described(exc: BaseException) -> str:
    """An exception as one line: ``f"{type}: {message}"``, how failures are recorded and matched."""
    return f"{type(exc).__name__}: {exc}"


def is_out_of_credit(text: str) -> bool:
    """Whether an error's text says the account is out of credit or quota: retrying won't bring it back."""
    return OUT_OF_CREDIT.search(text) is not None


def refused_evidence_vendor(reason: str, vendors: Collection[str]) -> str | None:
    """The one of the judge's evidence ``vendors`` that ``reason`` (why judging stopped) says refused its key or
    account, or has no key; None for any other failure, the judge model's own refusal included."""
    refused = EVIDENCE_REFUSED.match(reason)
    return vendor if refused and (vendor := refused[1].lower()) in vendors else None


def fails_one_request_only(text: str) -> bool:
    """Whether an error's text says only this request was refused (say, a prompt too long for the model), so the
    same account can still serve the next one. Never true for billing, a missing or refused key."""
    if is_out_of_credit(text) or ACCOUNT_WIDE.search(text):
        return False
    return ONE_REQUEST_ONLY.search(text) is not None


def _http_status(exc: BaseException) -> int | None:
    """The status of an ``httpx.HTTPStatusError`` (a direct vendor's failure), read by shape."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _provider_kind(status: int) -> str | None:
    return "upstream" if status >= 500 else STATUS_KINDS.get(status)


def _transport_kind(exc: BaseException) -> str | None:
    """``TRANSPORT_KINDS``' kind for an exception without an HTTP status, read by class name (httpx isn't imported)."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    return next((kind for name, kind in TRANSPORT_KINDS if name in names), None)


def classify_failure(exc: BaseException, secrets: Sequence[str] = ()) -> VendorFailure:
    """The first matching rule wins: credit, then the vendor's kind, HTTP status or transport failure (a timeout or
    dropped connection, retried), then our config errors, else the vendor's ``transport``. ``secrets`` are replaced
    by ``***`` in the message."""
    message = redact(str(exc) or type(exc).__name__, secrets)
    if isinstance(exc, VendorFailure):
        return VendorFailure(
            exc.error_class,
            exc.kind,
            status_code=exc.status_code,
            retry_after=exc.retry_after,
            message=redact(exc.message, secrets),
        )

    if isinstance(exc, ProviderErrorLike):
        provider_kind, status, retry_after = exc.kind, exc.status_code, exc.retry_after
    else:
        status = _http_status(exc)
        provider_kind = _provider_kind(status) if status is not None else _transport_kind(exc)
        retry_after = None

    def failure(error_class: ErrorClass, kind: ErrorKind) -> VendorFailure:
        return VendorFailure(error_class, kind, status_code=status, retry_after=retry_after, message=message)

    if status == 402 or is_out_of_credit(message):
        return failure("ours", "credit")
    if (classified := PROVIDER_KINDS.get(provider_kind or "")) is not None:
        return failure(*classified)
    if isinstance(exc, ValidationError) or {cls.__name__ for cls in type(exc).__mro__} & OURS_CONFIG_ERRORS:
        return failure("ours", "config")
    return failure("vendor", "transport")
