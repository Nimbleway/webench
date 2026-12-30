"""The judge's errors, all ``WebEvalsError``: ``JudgeNotConfigured`` for a setup every answer fails on, ``JudgeError``
for one result, and why a result failed (``ErrorType``)."""

from __future__ import annotations

from enum import StrEnum

# How much of a failure's text is kept: in a result's ``error`` (records, evidence, dimensions, and the model error
# that becomes one), and in one line for the terminal (``describe``). Traces, retry events and the details inside a
# provider's error message have cuts of their own, where they are made.
RESULT_ERROR_CHARS = 500
LINE_CHARS = 160


def result_error(text: object) -> str:
    """A failure's text as a result's ``error`` field keeps it."""
    return str(text)[:RESULT_ERROR_CHARS]


def describe(exc: BaseException) -> str:
    """An exception's message on one line, without control characters: provider text never drives the terminal."""
    printable = "".join(ch for ch in str(exc) if ch.isprintable() or ch.isspace())
    return " ".join(printable.split())[:LINE_CHARS]


class ErrorType(StrEnum):
    """Why the judge could not produce a result; results record the value (``Evidence.error_type``,
    ``Dimension.error_type``)."""

    PROVIDER_TRANSIENT = "provider_transient"
    """A model or web host's blip: throttling, a 5xx, a timeout, a dropped connection. Retried with backoff first."""
    PROVIDER_REJECTED = "provider_rejected"
    """A host refused this request for what it holds (an input too long, an invalid request). Not retried."""
    PROVIDER_FATAL = "provider_fatal"
    """A key missing or refused, a model missing or not accessible: every answer would fail alike. Not retried, and
    never a result's error: ``Judge`` raises it as ``JudgeNotConfigured``."""
    PARSE = "parse"
    """A model's reply was still not the JSON its prompt asks for after one re-ask."""
    BUDGET = "budget"
    """The verifier did not finish within its turn budget."""


class WebEvalsError(Exception):
    """The base of web-evals' own errors; a bad argument (an unknown version, evidence for another answer) is a
    ``ValueError``."""


class UnknownJudgeVersion(WebEvalsError, ValueError):
    """No judge version of that name ships with this package."""


class UnknownRole(WebEvalsError, ValueError):
    """A role the judge doesn't have (it has ``judge`` and ``verifier``)."""


class UnknownEvidenceProvider(WebEvalsError, ValueError):
    """An evidence provider to exclude that the judge version doesn't search with, or excluding all of them."""


class MissingModel(WebEvalsError, ValueError):
    """A role has no model: there is no default, the user names it."""


class LiteLLMUnavailable(WebEvalsError, ValueError):
    """A model that needs LiteLLM (any but Valar's) without a LiteLLM the ``litellm`` extra allows."""


class EvidenceFromAnotherVersion(WebEvalsError, ValueError):
    """Evidence gathered under another judge version, which this one can't score."""


class EvidenceForAnotherAnswer(WebEvalsError, ValueError):
    """Evidence whose key is another answer's: it would score this answer with that one's fact-check."""


class JudgeError(WebEvalsError):
    """The judge could not produce a valid score. Never converted to a score.

    ``error_type`` says why (``ErrorType``). ``score_answer`` records every one but ``provider_fatal`` per dimension
    and re-raises fatal ones so the run fails loudly (a config / credentials problem, not item noise).
    ``tool_calls`` are the web calls a fact-check made before it failed (``<tool>:<input>``): made, so they cost.
    """

    def __init__(self, message: str, *, error_type: ErrorType, attempts: int = 1) -> None:
        super().__init__(message)
        self.error_type = ErrorType(error_type)
        self.attempts = attempts
        self.tool_calls: list[str] = []


class ModelCallError(JudgeError):
    """A model call that failed after retries: ``provider_transient`` (retried with backoff first),
    ``provider_rejected`` (only this answer's error) or ``provider_fatal``."""


class JudgeNotConfigured(WebEvalsError):
    """A key is missing or refused: every answer would fail the same way."""


class PageNotOpened(WebEvalsError):
    """A page read whose provider answered, and said that it could not open the page: with the URL, the provider's
    reason and the page's HTTP status. That says nothing about what the page states."""


class EvidenceAuthError(WebEvalsError, RuntimeError):
    """An evidence provider's key missing or rejected, or its quota or billing exhausted: fatal, never retried."""


class EvidenceRefused(WebEvalsError, RuntimeError):
    """An evidence provider refused this one call (403): a tool error the verifier works around."""


class EvidenceCallFailed(WebEvalsError, RuntimeError):
    """Every attempt of one web call failed; its cause is the last attempt's failure."""
