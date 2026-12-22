"""Building a vendor call's response records: pending, failed or answered."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from webench.models import Prompt, Response, ResponseStatus, Step, asked
from webench.runner.attempts import failed_status
from webench.runner.plan import VendorCall
from webench.tools.base import ResponseDraft
from webench.vendors.errors import VendorFailure


@dataclass(frozen=True)
class StartedCall:
    """A vendor call under way: its record's id and start time, how many tries its vendor step took, and when its
    question was asked when that's earlier (``asked_at``: a search answered from results saved by an earlier call)."""

    call: VendorCall
    response_id: str
    started_at: datetime
    tries: int
    asked_at: datetime | None = None

    @property
    def asked(self) -> Prompt:
        return asked(self.call.prompt, self.asked_at or self.started_at)


def response_record(started: StartedCall, status: ResponseStatus, steps: list[Step], **fields: object) -> Response:
    return Response.model_validate(
        {
            "response_id": started.response_id,
            "prompt_id": started.call.prompt.id,
            "vendor_config": started.call.config.name,
            "vendor_config_hash": started.call.config_hash,
            "started_at": started.started_at,
            "asked_at": started.asked_at,
            "status": status,
            "attempts": max(1, started.tries),  # a reused search made no vendor try, but it is one attempt
            "steps": steps,
            **fields,
        }
    )


def failed_response(
    started: StartedCall,
    error: VendorFailure,
    steps: list[Step],
    redact: Callable[[str], str],
    *,
    at_answer_writer: bool = False,
) -> Response:
    return response_record(
        started,
        failed_status(error, at_answer_writer=at_answer_writer),
        steps,
        error_kind=error.kind,
        failed_step="answer_writer" if at_answer_writer else "vendor",
        error=redact(error.message or error.kind),
    )


def answered_response(started: StartedCall, draft: ResponseDraft, redact: Callable[[str], str]) -> Response:
    """The ``ok`` record of the tool's draft; a ``vendor_error`` when its text is blank."""
    if not draft.text.strip():
        empty = VendorFailure("vendor", "empty", message="the answer is empty")
        return failed_response(started, empty, draft.steps, redact)
    return response_record(started, "ok", draft.steps, text=draft.text, citations=draft.citations)
