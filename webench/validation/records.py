"""An answer line from the worker, as the responses it is stored as.

One line is one question's answer and every attempt behind it. The last attempt is the response that counts. Each
attempt before it is stored first, as a failed response with what it spent, so the folder holds the whole spend and
the rules, which take the last response per question, read only the answer.

In a run whose failed answers stand (``failures_stand``: ``webench validate``), only an answer that failed because of
what was answered is a ``vendor_error``. One that ended on the connection to the model is an ``our_error``.
"""

import uuid
from collections.abc import Callable
from datetime import datetime

from webench.agent.loop import Attempt
from webench.agent.wire import AnswerLine
from webench.models import AgentConfig, Response, Step
from webench.vendors.errors import fails_one_request_only

EMPTY_ANSWER = "the answer is empty"


def _steps(attempt: Attempt | AnswerLine, config: AgentConfig, redact: Callable[[str], str]) -> list[Step]:
    """An attempt's model turns, then its web calls. The worker reports the two lists apart, so their order among
    each other isn't kept."""
    turns = [
        Step(
            kind="model_turn",
            latency_s=turn.latency_s,
            cost_usd=turn.cost_usd,
            cost_source=turn.cost_source if turn.cost_usd is not None else None,
            model=config.model,
            tokens_in=turn.tokens_in,
            tokens_out=turn.tokens_out,
            web_searches=turn.searches if config.arm == "native" else None,
        )
        for turn in attempt.turns
    ]
    calls = [
        Step(
            kind="web_call",
            latency_s=call.latency_s,
            cost_usd=call.fee_usd,
            cost_source=call.fee_source if call.fee_usd is not None else None,
            request=call.request,
            method=call.method,
            served_by=call.served_by,
            router=call.router,
            reason=call.reason,
            error=redact(call.error) if call.error else None,
            wait_s=call.wait_s,
            flagged=call.flagged or None,
        )
        for call in attempt.calls
    ]
    return [*turns, *calls]


def _failed(
    prompt_id: str,
    config: AgentConfig,
    config_hash: str,
    error: str,
    *,
    started_at: datetime,
    attempts: int,
    steps: list[Step],
    ours: bool = False,
) -> Response:
    return Response(
        response_id=str(uuid.uuid4()),
        prompt_id=prompt_id,
        vendor_config=config.name,
        vendor_config_hash=config_hash,
        started_at=started_at,
        status="our_error" if ours else "vendor_error",
        attempts=attempts,
        error=error,
        steps=steps,
    )


def _ended_on_the_connection(answer: AnswerLine) -> bool:
    """Whether a failed answer says nothing of the model: it ended on an error, and not on one that refused this
    request alone. An empty answer has no error."""
    if not answer.error:
        return False
    return not fails_one_request_only(answer.error)


def responses_of(
    answer: AnswerLine,
    config: AgentConfig,
    config_hash: str,
    *,
    started_at: datetime,
    redact: Callable[[str], str],
    failures_stand: bool = False,
) -> list[Response]:
    """The responses of one answer line, the one that counts last. An answer that isn't ok keeps its steps: the money
    was spent. It is a ``vendor_error``, or an ``our_error`` when ``failures_stand`` and it ended on the connection to
    the model. Every error text passes through ``redact``."""
    discarded = [
        _failed(
            answer.prompt_id,
            config,
            config_hash,
            redact(attempt.error or EMPTY_ANSWER),
            started_at=started_at,
            attempts=number,
            steps=_steps(attempt, config, redact),
            ours=failures_stand,  # it never stands, even when the run dies before the answer itself is stored
        )
        for number, attempt in enumerate(answer.discarded, 1)
    ]
    steps = _steps(answer, config, redact)
    if not answer.ok:
        error = redact(answer.error or EMPTY_ANSWER)
        last = _failed(
            answer.prompt_id,
            config,
            config_hash,
            error,
            started_at=started_at,
            attempts=answer.attempts,
            steps=steps,
            ours=failures_stand and _ended_on_the_connection(answer),
        )
        return [*discarded, last]
    answered = Response(
        response_id=str(uuid.uuid4()),
        prompt_id=answer.prompt_id,
        vendor_config=config.name,
        vendor_config_hash=config_hash,
        started_at=started_at,
        status="ok",
        attempts=answer.attempts,
        text=answer.text,
        steps=steps,
    )
    return [*discarded, answered]


def lost_response(
    prompt_id: str, config: AgentConfig, config_hash: str, reason: str, *, started_at: datetime
) -> Response:
    """A question whose answer never came (the worker died, or took too long): ours to fix, so it is asked again on
    the next run and counts against no one."""
    return _failed(prompt_id, config, config_hash, reason, started_at=started_at, attempts=1, steps=[], ours=True)


def late_response(
    prompt_id: str, config: AgentConfig, config_hash: str, reason: str, *, started_at: datetime, limit_s: float
) -> Response:
    """A question whose answer didn't come within ``limit_s``, in a run whose failed answers stand. Its one step took
    that long, at a cost nobody told us."""
    steps = [Step(kind="model_turn", latency_s=limit_s, model=config.model)]
    return _failed(prompt_id, config, config_hash, reason, started_at=started_at, attempts=1, steps=steps)
