"""One finished agent run as the answer line the run folder stores: the CLI's answer and model spend, and the web
calls the proxy logged. A run stopped at its time limit, or one that reached past its MCP server, is a failed
answer whatever it said."""

import json
import re
from collections.abc import Sequence

from webench.agent.loop import Call, Turn
from webench.agent.wire import AnswerLine
from webench.harness.calls import CallRecord
from webench.harness.events import AgentRun, isolation_breaks
from webench.harness.kinds import HARNESSES
from webench.harness.proxy.pricing import REPORTED_HOWS
from webench.harness.settings import ModelPrices
from webench.models import Harness, Record
from webench.scoring.used import served_mode
from webench.validation.records import EMPTY_ANSWER
from webench.vendors.errors import is_out_of_credit

TIMEOUT = "timeout"  # an answer's error starts with it when the run was stopped at its time limit
ISOLATION = "isolation"  # ... when the run reached past its one MCP server
SERVER_FAILED = "server failed"  # ... when the CLI couldn't connect an MCP server: asked again, it may
REFUSED = "refused: over the web budget"  # a web call's error when the proxy refused it for the budget
FINAL_ERRORS = (TIMEOUT, ISOLATION)
"""Failed answers that are final: asking again would favour the arm that misbehaved."""
FLAGGED = "is_error"  # what ``parse_claude_code`` gives for a failed run that no subtype names
WORDS_KEPT = 300  # characters of what such a run said
# Endings that ``_failure`` or the CLI's own result names: those in brackets are the whole error, the others its start.
OWN_ENDING = re.compile(
    rf"{TIMEOUT}|{ISOLATION}|{SERVER_FAILED}|the CLI exited"
    rf"|({EMPTY_ANSWER}|no result|no answer|no turn completed|error_\w+)$",
    re.IGNORECASE,
)
STATUS = r"\b(API Error:( repeated)?|HTTP|status:?|request rejected) \(?"  # what stands before an HTTP status
NUMBER_ENDS = r"(?!\w|[.,]\d)"
# Not ``vendors.errors.ACCOUNT_WIDE``: a request that is refused for its own fault can say some of its words too, such
# as "forbidden" or "not supported".
EVERY_REQUEST_FAILS = re.compile(
    rf"{STATUS}(401|402|403|429|5\d\d){NUMBER_ENDS}"
    r"|authentication_error|invalid.?api.?key|rate_limit_error|temporarily limiting requests|overloaded_error"
    r"|unable to connect to API|can['’]t reach the API|\bconnection error\b"
    r"|\busage limits?\b|\bdisabled organization\b|\borganization (has been|is) disabled\b",
    re.IGNORECASE,
)
THIS_REQUEST_FAILS = re.compile(
    rf"{STATUS}413{NUMBER_ENDS}|\bAPI Error: 400{NUMBER_ENDS}|\brequest[ _]too[ _]large\b"
    r"|\b(prompt|input) (is too long|exceeds the context window)\b|\bran out of room in the model['’]s context window\b"
    r"|\bexceeded the \d+ output token maximum\b"
    r"|\boutput blocked by content filtering policy\b|\brequest rejected as unprocessable\b"
    r"|\b(request|prompt)\b[^.]*\bviolat\w+ our usage policy\b",
    re.IGNORECASE,
)


def was_stopped(error: str | None) -> bool:
    """Whether an answer's ``error`` says its run was stopped at its time limit."""
    return (error or "").startswith(TIMEOUT)


def provider_served_nobody(error: str) -> bool:
    """Whether an answer's ``error`` says that the model's provider would have failed any other answer too, or doesn't
    say whose fault it is. False for the side's own failure: an ending with a name, or a fault of this one request."""
    if OWN_ENDING.match(error):
        return False
    if is_out_of_credit(error) or EVERY_REQUEST_FAILS.search(error):
        return True
    # Words nobody has seen yet stop the trial: that costs one block asked again, where a final 0 can't be taken back.
    return THIS_REQUEST_FAILS.search(error) is None


class ProcessResult(Record):
    """What the agent CLI's process gave: its stdout lines, whether it was stopped at its time limit, its exit code
    (None when it was killed), its wall-clock seconds and when it began."""

    lines: tuple[str, ...]
    timed_out: bool
    exit_code: int | None
    seconds: float
    began: float | None = None  # when it started, on the clock of ``CallRecord.started``


def answer_line(
    prompt_id: str,
    harness: Harness,
    server: str,
    process: ProcessResult,
    calls: Sequence[CallRecord],
    prices: ModelPrices | None,
    *,
    server_started: bool = True,
) -> AnswerLine:
    """The answer line of one run. ``server`` is the MCP server's name as the agent sees it. ``calls`` is the proxy's
    log: a call logged as sent with no result after it counts at its in-flight record. ``prices`` prices a run
    whose CLI reports tokens but no cost (Codex, or a Claude Code run cut off); None: the model cost isn't known (a
    Codex login). ``server_started`` False: the server failed, whatever the CLI said."""
    run = HARNESSES[harness].parse(process.lines)
    turn = _turn(run, prices, process.seconds)
    answered = {record.call_id for record in calls if not record.in_flight}
    calls = [record for record in calls if not (record.in_flight and record.call_id in answered)]
    fees = _netted_fees(calls)
    web_calls = [
        Call(
            request=json.dumps({"tool": record.tool, "arguments": record.args}),
            latency_s=record.seconds,
            method=record.method or record.tool,
            served_by=record.provider,
            fee_usd=fee,
            fee_source="reported" if record.how in REPORTED_HOWS else "estimated",
            flagged=record.flagged,
            effort=record.mode or _answering_mode(record),
            tries=len(record.attempts) if record.attempts else None,
            start_s=None
            if record.started is None or process.began is None
            else max(record.started - process.began, 0.0),
            result_chars=record.result_chars,
            markup_chars=record.markup_chars,
            error=record.error or (REFUSED if record.refused else None) or ("tool error" if record.is_error else None),
        )
        for record, fee in zip(calls, fees, strict=True)
    ]
    error = _failure(run, server, process, server_started)
    return AnswerLine(
        prompt_id,
        ok=error is None,
        text=run.answer if error is None else "",
        error=error,
        turns=[turn],
        calls=web_calls,
        latency_s=process.seconds,
        latency_net_s=process.seconds,
    )


def _answering_mode(record: CallRecord) -> str | None:
    """The mode of the attempt that answered, the last one WebRouter lists: a stated cost comes without one."""
    answering = record.attempts[-1].get("id") if record.attempts else None
    return served_mode(answering) if isinstance(answering, str) else None


def _netted_fees(calls: Sequence[CallRecord]) -> list[float | None]:
    """Each call's fee, with a job's negative settlement (it cost less than its start price) taken off the job's
    start call, so no stored fee is negative and the job's fees still sum to its stated cost. A negative settlement
    follows a start of known price (an unpriced start settles at the whole cost); an unknown fee stays unknown."""
    credits = {
        record.handle: record.price_usd
        for record in calls
        if record.handle is not None and record.price_usd is not None and record.price_usd < 0
    }
    fees: list[float | None] = []
    for record in calls:
        fee = record.price_usd
        if fee is not None and fee < 0:
            fee = 0.0
        elif fee is not None and record.handle is not None:
            fee += credits.pop(record.handle, 0.0)  # the job's first call of known price: its start
        fees.append(fee)
    return fees


def _turn(run: AgentRun, prices: ModelPrices | None, seconds: float) -> Turn:
    """The run's one model turn: at the cost the CLI reported, else its tokens at ``prices``, else of unknown cost."""
    if run.model_cost_usd is not None:
        return Turn(seconds, run.tokens_in, run.tokens_out, run.model_cost_usd, cost_source="reported", turns=run.turns)
    if prices is None or run.tokens_in == run.tokens_out == 0:  # no usage reported: unknown, not free
        return Turn(seconds, run.tokens_in, run.tokens_out, None, cost_source=None, turns=run.turns)
    uncached = run.tokens_in - run.tokens_cached
    cached_in = run.tokens_cached * prices.price_in_per_m * prices.cached_input_share
    usd = (uncached * prices.price_in_per_m + cached_in + run.tokens_out * prices.price_out_per_m) / 1e6
    return Turn(seconds, run.tokens_in, run.tokens_out, usd, cost_source="estimated", turns=run.turns)


def _failure(run: AgentRun, server: str, process: ProcessResult, server_started: bool) -> str | None:
    """Why the run's answer is a failure, the first reason that applies; None when it isn't. A run both stopped at its
    time limit and past its server is an isolation break, so the isolation gate counts it."""
    breaks = isolation_breaks(run, server)
    if process.timed_out:
        stopped = f"stopped at its time limit after {process.seconds:g} seconds"
        return f"{ISOLATION}: " + "; ".join([*breaks, stopped]) if breaks else f"{TIMEOUT}: {stopped}"
    failed = run.failed_servers or ([] if server_started else [server])
    if failed:
        return f"{SERVER_FAILED}: {', '.join(failed)}"
    if breaks:
        return f"{ISOLATION}: " + "; ".join(breaks)
    if run.error == FLAGGED and (words := run.answer.strip()):
        return f"{FLAGGED}: {words[:WORDS_KEPT]}"
    if run.error is not None:
        return run.error
    if process.exit_code != 0:
        return f"the CLI exited with exit code {process.exit_code}"
    if not run.answer.strip():
        return EMPTY_ANSWER
    return None
