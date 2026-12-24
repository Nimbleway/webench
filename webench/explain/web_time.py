"""How long an arm's web calls took on the clock, how much of that was calls waiting for each other, and the most that
running together what was issued together could save. Needs each call's start time."""

import math
from collections.abc import Sequence
from typing import Literal

from webench.explain.models import ExplainAnswer, ExplainCall
from webench.models import Record

BACK_TO_BACK_S = 0.25  # with no issue times: a call that starts this soon after another ended was issued with it
GroupedBy = Literal["issue time", "start time"]


class WebTime(Record):
    """Seconds per answer of one arm and setup, over the answers whose every call has a start and a duration. A refused
    call never ran, so it takes no time."""

    setup: str
    answers: int
    left_out: int  # answers with a call of unknown start or duration
    work_s: float  # the calls' own seconds, added up
    clock_s: float  # seconds during which at least one call ran
    waited_s: float | None  # between the agent issuing a call and its start, added up; None unless every call says
    grouped_by: GroupedBy  # how calls issued together were found
    most_saved_s: float  # if calls issued together had started together and each still took as long


class _Span(Record):
    """One call's times, in seconds from the answer's start."""

    issued: float | None
    start: float
    end: float


def _ran(answer: ExplainAnswer) -> list[ExplainCall]:
    return [call for call in answer.calls if call.status != "refused"]


def is_timed(call: ExplainCall) -> bool:
    return call.status == "refused" or (call.start_s is not None and call.latency_s is not None)


def _spans(answer: ExplainAnswer) -> list[_Span]:
    return [
        _Span(issued=call.issued_s, start=call.start_s, end=call.start_s + call.latency_s)
        for call in _ran(answer)
        if call.start_s is not None and call.latency_s is not None
    ]


def _clock_s(spans: Sequence[_Span]) -> float:
    covered, end = 0.0, -math.inf
    for span in sorted(spans, key=lambda span: span.start):
        covered += max(0.0, span.end - max(span.start, end))
        end = max(end, span.end)
    return covered


def _issued_together(spans: Sequence[_Span]) -> list[list[_Span]]:
    """Calls issued before the first of their group returned: the agent had none of the group's results yet."""
    groups: list[list[_Span]] = []
    for span in sorted(spans, key=lambda span: (span.issued or 0.0, span.start)):
        issued = span.issued or 0.0
        group = groups[-1] if groups else []
        if group and (issued == group[0].issued or issued < min(member.end for member in group)):
            group.append(span)
        else:
            groups.append([span])
    return groups


def _back_to_back(spans: Sequence[_Span]) -> list[list[_Span]]:
    """Calls that overlap or follow each other too closely for the agent to have read a result in between."""
    groups: list[list[_Span]] = []
    for span in sorted(spans, key=lambda span: span.start):
        if groups and span.start - max(member.end for member in groups[-1]) <= BACK_TO_BACK_S:
            groups[-1].append(span)
        else:
            groups.append([span])
    return groups


def _most_saved_s(group: Sequence[_Span]) -> float:
    """How much sooner the group's last call ends when each starts with the first one, or when issued if later."""
    first = min(span.start for span in group)
    together = max(max(first, span.issued or first) + span.end - span.start for span in group)
    return max(0.0, max(span.end for span in group) - together)


def _of_setup(setup: str, answers: Sequence[ExplainAnswer]) -> WebTime | None:
    timed = [_spans(answer) for answer in answers if all(is_timed(call) for call in answer.calls)]
    if not any(timed):
        return None
    issued = all(span.issued is not None for spans in timed for span in spans)
    grouped = [_issued_together(spans) if issued else _back_to_back(spans) for spans in timed]
    n = len(timed)
    return WebTime(
        setup=setup,
        answers=n,
        left_out=len(answers) - n,
        work_s=math.fsum(span.end - span.start for spans in timed for span in spans) / n,
        clock_s=math.fsum(_clock_s(spans) for spans in timed) / n,
        waited_s=math.fsum(span.start - (span.issued or 0.0) for spans in timed for span in spans) / n
        if issued
        else None,
        grouped_by="issue time" if issued else "start time",
        most_saved_s=math.fsum(_most_saved_s(group) for groups in grouped for group in groups) / n,
    )


def web_time(answers: Sequence[ExplainAnswer]) -> list[WebTime]:
    """One arm's answers under one condition, by setup. A setup with no timed call has no row."""
    rows = [
        _of_setup(setup, [answer for answer in answers if answer.setup == setup])
        for setup in dict.fromkeys(answer.setup for answer in answers)
    ]
    return [row for row in rows if row is not None]
