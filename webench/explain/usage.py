"""What each arm ran: its web calls by tool, provider and effort, its totals, and what its paging, polling, failures
and model turns took. Counts and sums of the traces, nothing inferred."""

import statistics
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from webench.explain.models import CallRole, ExplainAnswer, ExplainCall, ExplainManifest, Methodology
from webench.explain.pairs import RESOURCES, metric_measures, percentile
from webench.models import Record


class Choice(NamedTuple):
    """What a call was: its role, what ran, which provider ran it and at what effort. None: the trace doesn't say."""

    role: CallRole
    what: str
    provider: str | None
    effort: str | None


class UsageRow(Record):
    """An arm's calls of one kind. Per answer means over every answer of the arm, not only those that made one."""

    choice: Choice
    calls: int
    calls_per_answer: float
    answers_using: float  # share of the arm's answers with at least one
    errors: int
    refused: int
    provider_retries: int | None  # None when no call says
    cost_per_answer_usd: float  # calls of known cost
    unknown_cost: int
    median_latency_s: float | None


class Overhead(Record):
    """Calls and seconds that asked for nothing new, per answer, and the model's own turns. Seconds are the calls'
    own; calls made at once overlap, so they can add up to more than the answer took."""

    polls: float
    pages: float
    failed_calls: float  # errors and refusals
    calls_after_a_failure: float  # work calls made right after a failed one: the agent trying again
    poll_s: float
    page_s: float
    failed_s: float
    failed_cost_usd: float
    model_turns: float | None  # None unless every answer has it
    tokens: float | None
    model_cost_per_turn_usd: float | None


class ArmSummary(Record):
    arm: str
    condition: str
    answers: int
    questions: int
    failed: int
    timeouts: int
    totals: dict[str, float]  # by measure, over every answer that has it: means, and latency_p50_s and latency_p90_s
    usage: list[UsageRow]
    overhead: Overhead


class Gap(Record):
    """Something the input doesn't say, and how much of it."""

    arm: str
    condition: str
    what: str
    missing: int
    of: int


def choice(call: ExplainCall) -> Choice:
    return Choice(role=call.role, what=call.method or call.tool, provider=call.provider, effort=call.effort)


def known(values: Iterable[float | None]) -> list[float]:
    return [value for value in values if value is not None]


def _mean(values: Iterable[float | None]) -> float | None:
    present = known(values)
    return statistics.fmean(present) if present else None


def _mean_of_all(values: Sequence[float | None]) -> float | None:
    """The mean when every value is known: a mean over some answers would not compare with one over all."""
    present = known(values)
    return statistics.fmean(present) if present and len(present) == len(values) else None


def _usage(answers: Sequence[ExplainAnswer]) -> list[UsageRow]:
    calls: dict[Choice, list[ExplainCall]] = {}
    users: dict[Choice, int] = {}
    for answer in answers:
        for call in answer.calls:
            calls.setdefault(choice(call), []).append(call)
        for used in {choice(call) for call in answer.calls}:
            users[used] = users.get(used, 0) + 1
    rows = [
        UsageRow(
            choice=kind,
            calls=len(made),
            calls_per_answer=len(made) / len(answers),
            answers_using=users[kind] / len(answers),
            errors=sum(call.status == "error" for call in made),
            refused=sum(call.status == "refused" for call in made),
            provider_retries=sum(call.provider_retries or 0 for call in made)
            if any(call.provider_retries is not None for call in made)
            else None,
            cost_per_answer_usd=sum(call.cost_usd or 0.0 for call in made) / len(answers),
            unknown_cost=sum(call.cost_usd is None for call in made),
            median_latency_s=statistics.median(latencies)
            if (latencies := known(call.latency_s for call in made))
            else None,
        )
        for kind, made in calls.items()
    ]
    return sorted(rows, key=lambda row: (-row.calls, str(row.choice)))


def _calls_after_a_failure(answer: ExplainAnswer) -> int:
    work = [call for call in answer.calls if call.role == "work"]
    return sum(before.status != "ok" for before in work[:-1])


def _overhead(answers: Sequence[ExplainAnswer]) -> Overhead:
    n = len(answers)
    calls = [call for answer in answers for call in answer.calls]
    polls = [call for call in calls if call.role == "poll"]
    pages = [call for call in calls if call.role == "page"]
    failed = [call for call in calls if call.status != "ok"]
    turns = _mean_of_all([answer.model_turns for answer in answers])
    model_cost = _mean_of_all([answer.model_cost_usd for answer in answers])
    return Overhead(
        polls=len(polls) / n,
        pages=len(pages) / n,
        failed_calls=len(failed) / n,
        calls_after_a_failure=sum(_calls_after_a_failure(answer) for answer in answers) / n,
        poll_s=sum(call.latency_s or 0.0 for call in polls) / n,
        page_s=sum(call.latency_s or 0.0 for call in pages) / n,
        failed_s=sum(call.latency_s or 0.0 for call in failed) / n,
        failed_cost_usd=sum(call.cost_usd or 0.0 for call in failed) / n,
        model_turns=turns,
        tokens=_mean_of_all([answer.tokens for answer in answers]),
        model_cost_per_turn_usd=model_cost / turns if model_cost is not None and turns else None,
    )


def _totals(answers: Sequence[ExplainAnswer], manifest: ExplainManifest) -> dict[str, float]:
    method: Methodology = manifest.methodology
    latencies = known(answer.latency_s for answer in answers)
    values = {
        **{name: _mean(map(measure, answers)) for name, measure in metric_measures(manifest).items()},
        **{name: _mean(map(measure, answers)) for name, measure in RESOURCES.items()},
        "latency_p50_s": percentile(latencies, 0.5, method),
        "latency_p90_s": percentile(latencies, 0.9, method),
        "web_calls": statistics.fmean(len(answer.calls) for answer in answers),
    }
    return {name: value for name, value in values.items() if value is not None}


def summaries(answers: Sequence[ExplainAnswer], manifest: ExplainManifest) -> list[ArmSummary]:
    """Each arm under each condition, in the order the manifest and the answers name them."""
    listed: list[ArmSummary] = []
    for condition in dict.fromkeys(answer.condition for answer in answers):
        for arm in manifest.arms:
            made = [answer for answer in answers if answer.arm == arm and answer.condition == condition]
            if made:
                listed.append(
                    ArmSummary(
                        arm=arm,
                        condition=condition,
                        answers=len(made),
                        questions=len({answer.question_id for answer in made}),
                        failed=sum(answer.status == "failed" for answer in made),
                        timeouts=sum(answer.status == "timeout" for answer in made),
                        totals=_totals(made, manifest),
                        usage=_usage(made),
                        overhead=_overhead(made),
                    )
                )
    return listed


def _gaps_of(arm: str, condition: str, made: Sequence[ExplainAnswer], manifest: ExplainManifest) -> list[Gap]:
    work = [call for answer in made for call in answer.calls if call.role == "work" and call.status == "ok"]
    calls = [call for answer in made for call in answer.calls]
    answered = [answer for answer in made if answer.status == "ok"]
    checks: list[tuple[str, int, int]] = [
        ("working calls with no method", sum(call.method is None for call in work), len(work)),
        ("working calls with no provider", sum(call.provider is None for call in work), len(work)),
        ("working calls with no effort level", sum(call.effort is None for call in work), len(work)),
        ("calls with no record of provider retries", sum(call.provider_retries is None for call in calls), len(calls)),
        ("calls of unknown cost", sum(call.cost_usd is None for call in calls), len(calls)),
        ("calls priced by a stand-in", sum(call.stand_in_price for call in calls), len(calls)),
        ("answers of unknown web cost", sum(answer.web_cost_usd is None for answer in made), len(made)),
        ("answers of unknown model cost", sum(answer.model_cost_usd is None for answer in made), len(made)),
        ("answers with no count of model turns", sum(answer.model_turns is None for answer in made), len(made)),
        *(
            (
                f"answers not scored on {metric.label}",
                sum(answer.scores.get(metric.name, 0.0) is None for answer in answered),
                sum(metric.name in answer.scores for answer in answered),
            )
            for metric in manifest.metrics
        ),
    ]
    return [
        Gap(arm=arm, condition=condition, what=what, missing=missing, of=of) for what, missing, of in checks if missing
    ]


def gaps(answers: Sequence[ExplainAnswer], manifest: ExplainManifest) -> list[Gap]:
    """What the traces and scores of each arm don't say."""
    return [
        gap
        for condition in dict.fromkeys(answer.condition for answer in answers)
        for arm in manifest.arms
        for gap in _gaps_of(arm, condition, [a for a in answers if a.arm == arm and a.condition == condition], manifest)
    ]
