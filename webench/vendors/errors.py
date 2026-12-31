"""Classifying every failed call as ours, retryable or the vendor's. The one place that decides it:
the tools, the answer writer and scoring all call ``classify_failure`` or, on an error's text, ``is_out_of_credit``,
``fails_one_request_only`` or ``is_clearly_ours``.

``classify_failure`` reads the error's shape (``kind``, ``status_code``, ``retry_after``), the way WebRouter's
``ProviderError`` carries it, without importing WebRouter. The runner retries what it calls ``retryable``.
"""

import re
from collections.abc import Mapping, Sequence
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
# web-evals' text for an evidence vendor's 401. Its body follows, and may say anything.
EVIDENCE_KEY_REFUSED = r"^\w+ rejected the request \(401\):"
# The two account-wide refusals. Checked before ONE_REQUEST_ONLY, since some hosts send these as a 400 too.
KEY_REFUSED = re.compile(
    EVIDENCE_KEY_REFUSED + r"|HTTP (401|403)\b|authentication_error|permission_error|invalid.?api.?key"
    r"|api.?key.*(missing|not set|needs)|unauthori[sz]ed|forbidden",
    re.IGNORECASE,
)
# A refusal that can only be about us: it says what is wrong with our key, our account or its permission. A bare 403,
# "forbidden", "you don't have permission" (web pages answer that too) or the mere mention of a key or an account may
# refuse one answer only.
OUR_ACCESS_REFUSED = re.compile(
    EVIDENCE_KEY_REFUSED + r"|\b(HTTP 401|401 Client Error)\b|authentication_error|permission_(error|denied)"
    r"|unauthori[sz]ed(?! \w)|\b(invalid|incorrect|missing|expired|no).?(x-)?api.?key\b"
    r"|(?<!\ban )(api.?key|account)\b([^.,]{0,40}? (is|was|has|does))?( been)?[ :]*"
    r"(invalid|incorrect|missing|needs|disabled|deactivated|inactive|suspended|blocked|expired|revoked"
    r"|(not|n['’]t) (valid|set|active|allowed|permitted|enabled|authori[sz]ed)"
    r"|((not|n['’]t) have|lacks|no|insufficient) (\w+ ){0,3}(permission|access))"
    r"|error occurred \((ExpiredToken|UnrecognizedClient)Exception\)",  # botocore's words; an answer has its own
    re.IGNORECASE,
)
# A bare HTTP 429 or "rate limit" isn't here: the host may be busy, and the next request may work.
OUR_LIMIT_REACHED = re.compile(
    r"insufficient.?quota|exceeded your (current )?quota|reached your (\w+ ){0,3}usage limits?\b"
    r"|\b(this|your) organization (has been|is) disabled\b"
    r"|billing hard limit has been reached"
    r"|budget has been exceeded!.{0,200}current cost: \S{1,40}, max budget:",  # LiteLLM may name whose budget
    re.IGNORECASE,
)
MODEL_NOT_SERVED = re.compile(r"\bmodel\b.{0,40}\b(not found|does not exist|unknown|not supported)", re.IGNORECASE)
# A connection refused or reset, or a timeout, isn't here: it may as well be the host's fault.
NETWORK_DOWN = re.compile(
    r"NameResolutionError|nodename nor servname|name or service not known|temporary failure in name resolution"
    r"|getaddrinfo failed|network is (unreachable|down)|no route to host",
    re.IGNORECASE,
)
# JSON inside a string has a backslash before each quote, and "\n" for a line break.
QUOTE = r"\\*[\"']?"
SPACES = r"(\s|\\[nrt])*"
# The label ends at its ":" or "=", and the value may be empty: texts cut off from there to the id's end read the same.
# Cut off behind ids of different lengths they don't: the shorter id leaves more of the text behind it.
LABELLED_ID = (
    rf"(?P<label>((request|trace|correlation|\bray)[ _-]?id|cf-ray){QUOTE}{SPACES}[:=]){SPACES}{QUOTE}"
    r"([\w/+-][\w.:;=/+-]*)?"  # "Root=1-67891233-abcdef01;Sampled=1"
)
# Short numbers are kept: a status, an answer's own size or a model's version tells two errors apart.
BARE_ID = (
    r"\breq[_-][\w.:-]+"
    r"|(?<![a-z0-9.])("
    r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}"  # a UUID
    r"|\d{10,}(\.\d+)?"  # a Unix time, or an id in digits
    r"|[0-9a-f]{12,}"
    r"|(?=[a-z]*\d+[a-z]+\d)[a-z0-9]{16,}"  # letters between digits: "Base64DecodeError" is no id
    r")(?![a-z0-9])"
    r"|(?<=_)(?=[a-z]*\d)[a-z0-9]{12,}"  # "msg_01Hq2LmX9pRt"
)
# A date inside a name is kept: "m-2026-01-31" is a model.
DATE = r"(?<![\w-])\d{4}-\d\d-\d\d(?!\d)"
# Without seconds a time looks like a model's tag ("llama3:12b"). So in front no letter, digit, "_", ".", ":" or "-" may
# touch it, save a date's or time's ("28T", "15-") or an escaped line break; behind, no letter or digit save Z, am, pm.
TIME_OF_DAY = (
    r"(?<![\d.:])\d?\d:\d\d:\d\d([.,]\d+)?(?!\d)"
    r"|((?<![\w.:-])|(?<=\d\d[T_-])|(?<=\\[nrt]))\d?\d:[0-5]\d(Z|[ap]m)?(?![a-z0-9])"
)
MADE_UP_PER_REQUEST = re.compile("|".join((LABELLED_ID, BARE_ID, DATE, TIME_OF_DAY)), re.IGNORECASE)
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


def fails_one_request_only(text: str) -> bool:
    """Whether an error's text says only this request was refused (say, a prompt too long for the model), so the
    same account can still serve the next one. Never true for billing, a missing or refused key."""
    if is_out_of_credit(text) or KEY_REFUSED.search(text) or MODEL_NOT_SERVED.search(text):
        return False
    return ONE_REQUEST_ONLY.search(text) is not None


def is_clearly_ours(text: str) -> bool:
    """Whether an error's text clearly says the failure was on our side: the account is out of credit, over its quota
    or disabled, a key is missing or refused, the account lacks a permission, or our own network is down. False when it
    could be another's fault too."""
    ours = (OUR_ACCESS_REFUSED, OUR_LIMIT_REACHED, NETWORK_DOWN)
    return is_out_of_credit(text) or any(pattern.search(text) for pattern in ours)


def without_made_up_parts(text: str) -> str:
    """An error's text with ``*`` for each id, date and time in it: what a host makes up for every request, so two
    failures by one outage read the same."""
    return MADE_UP_PER_REQUEST.sub(r"\g<label>*", text)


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
