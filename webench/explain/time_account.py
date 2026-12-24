"""Where a time difference comes from. Each second of an answer goes to what was running then, and the seconds when no
web call ran go to the agent itself, so the parts add up to the change in response time."""

from collections.abc import Sequence

from webench.explain.models import ExplainAnswer, ExplainCall, Methodology
from webench.explain.pairs import Pair, difference, question_count
from webench.explain.web_time import is_timed
from webench.models import Record
from webench.stats import PairedDiff

AGENT = "the agent itself"  # the model's own time, and anything else no web call covers


class TimePart(Record):
    """One kind of work's seconds per answer in each arm."""

    kind: str
    later_s: float
    reference_s: float
    change: PairedDiff
    by_setup: dict[str, float]  # the change within each setup


class TimeAccount(Record):
    """A contrast's change in response time, over the pairs whose every call has a start and a duration."""

    pairs: int
    questions: int
    left_out: int
    change_s: float
    parts: list[TimePart]  # largest change first; their changes add up to change_s


def _kind(call: ExplainCall) -> str:
    if call.role == "page":
        return "paging"
    return "polling" if call.role == "poll" else call.method or call.tool


def seconds_by_kind(answer: ExplainAnswer) -> dict[str, float]:
    """The answer's response time by kind of work. A second when several kinds ran is shared equally among them."""
    spans = [
        (call.start_s, call.start_s + call.latency_s, _kind(call))
        for call in answer.calls
        if call.status != "refused" and call.start_s is not None and call.latency_s is not None
    ]
    edges = sorted({edge for start, end, _ in spans for edge in (start, end)})
    seconds: dict[str, float] = {}
    for begin, finish in zip(edges, edges[1:], strict=False):
        running = {kind for start, end, kind in spans if start <= begin and end >= finish}
        for kind in running:
            seconds[kind] = seconds.get(kind, 0.0) + (finish - begin) / len(running)
    seconds[AGENT] = (answer.latency_s or 0.0) - sum(seconds.values())
    return seconds


def _is_timed(answer: ExplainAnswer) -> bool:
    return answer.latency_s is not None and all(is_timed(call) for call in answer.calls)


def time_account(pairs: Sequence[Pair], method: Methodology) -> TimeAccount | None:
    """None when no call of a fully timed pair says when it started."""
    timed = [pair for pair in pairs if _is_timed(pair.later) and _is_timed(pair.reference)]
    if not any(call.start_s is not None for pair in timed for call in (*pair.later.calls, *pair.reference.calls)):
        return None
    split = {id(answer): seconds_by_kind(answer) for pair in timed for answer in (pair.later, pair.reference)}
    setups = list(dict.fromkeys(pair.later.setup for pair in timed))
    parts: list[TimePart] = []
    for kind in dict.fromkeys(kind for seconds in split.values() for kind in seconds):

        def spent(answer: ExplainAnswer, kind: str = kind) -> float:
            return split[id(answer)].get(kind, 0.0)

        change = difference(timed, spent, method)
        if change is None:
            continue
        within = {setup: [pair for pair in timed if pair.later.setup == setup] for setup in setups}
        parts.append(
            TimePart(
                kind=kind,
                later_s=sum(spent(pair.later) for pair in timed) / len(timed),
                reference_s=sum(spent(pair.reference) for pair in timed) / len(timed),
                change=change,
                by_setup={
                    setup: sum(spent(pair.later) - spent(pair.reference) for pair in members) / len(members)
                    for setup, members in within.items()
                },
            )
        )
    return TimeAccount(
        pairs=len(timed),
        questions=question_count(timed),
        left_out=len(pairs) - len(timed),
        change_s=sum((pair.later.latency_s or 0.0) - (pair.reference.latency_s or 0.0) for pair in timed) / len(timed),
        parts=sorted(parts, key=lambda part: (-abs(part.change.mean_diff), part.kind)),
    )
