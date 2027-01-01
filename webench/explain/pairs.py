"""Pairing answers and measuring them: what each answer counts on every measure, and the difference between two arms
over the answers that pair, with the benchmark's own resampling."""

import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from types import MappingProxyType

from webench import stats
from webench.explain.models import ExplainAnswer, ExplainManifest, Methodology, Metric
from webench.models import Record
from webench.stats import PairedDiff

Measure = Callable[[ExplainAnswer], float | None]
"""What an answer counts on one measure; None leaves it out."""


class Pair(Record):
    """Two arms' answers to one question, asked of the same setup under the same condition."""

    later: ExplainAnswer
    reference: ExplainAnswer

    @property
    def question_id(self) -> str:
        return self.later.question_id


def total_cost(answer: ExplainAnswer) -> float | None:
    """Web plus model cost; None when either is unknown."""
    if answer.web_cost_usd is None or answer.model_cost_usd is None:
        return None
    return answer.web_cost_usd + answer.model_cost_usd


RESOURCES: Mapping[str, Measure] = MappingProxyType(
    {
        "total_cost_usd": total_cost,
        "web_cost_usd": lambda answer: answer.web_cost_usd,
        "model_cost_usd": lambda answer: answer.model_cost_usd,
        "latency_s": lambda answer: answer.latency_s,
    }
)
"""The measures where lower is better, beside the manifest's metrics, where higher is."""


RESOURCE_LABELS = {
    "total_cost_usd": "Total cost",
    "web_cost_usd": "Web cost",
    "model_cost_usd": "Model cost",
    "latency_s": "Response time",
}


def score(answer: ExplainAnswer, metric: Metric) -> float | None:
    if metric.name not in answer.scores:
        return None
    if answer.status != "ok":
        return metric.failed_score
    value = answer.scores[metric.name]
    return 0.0 if value is None and metric.unscored == "zero" else value


def paired(answers: Iterable[ExplainAnswer], later: str, reference: str, condition: str) -> list[Pair]:
    """The two arms' answers that share a setup, question and repeat under ``condition``, in the order given."""
    asked = [answer for answer in answers if answer.condition == condition]
    first = {(a.setup, a.question_id, a.repeat): a for a in asked if a.arm == reference}
    return [
        Pair(later=a, reference=first[key])
        for a in asked
        if a.arm == later and (key := (a.setup, a.question_id, a.repeat)) in first
    ]


def question_count(pairs: Iterable[Pair]) -> int:
    return len({pair.question_id for pair in pairs})


def mean_change(changes: Iterable[tuple[str, float]], method: Methodology) -> PairedDiff | None:
    """The mean of ``changes``, each beside its question, with an interval that draws whole questions; None when
    there are none."""
    by_question: dict[str, list[float]] = {}
    for question_id, change in changes:
        by_question.setdefault(question_id, []).append(change)
    if not by_question:
        return None
    return stats.clustered_bootstrap(by_question, seed=method.seed, resamples=method.resamples)


def difference(pairs: Sequence[Pair], measure: Measure, method: Methodology) -> PairedDiff | None:
    """The mean of later - reference over the pairs that both have the measure; None when no pair has."""
    measured = [(pair.question_id, measure(pair.later), measure(pair.reference)) for pair in pairs]
    return mean_change(
        [(key, later - reference) for key, later, reference in measured if later is not None and reference is not None],
        method,
    )


def percentile(values: Sequence[float], q: float, method: Methodology) -> float | None:
    """The value at quantile ``q``, by the benchmark's own rule (``PercentileRule``)."""
    if not values:
        return None
    ordered = sorted(values)
    if method.percentiles == "count_rank":
        return ordered[min(int(q * len(ordered)), len(ordered) - 1)]
    if q == 0.5:
        return statistics.median(ordered)
    if method.percentiles == "floor_rank":
        return ordered[int(q * (len(ordered) - 1))]
    return stats.nearest_rank(ordered, q)


def conditions(answers: Iterable[ExplainAnswer]) -> list[str]:
    """Every condition, in the order first met."""
    return list(dict.fromkeys(answer.condition for answer in answers))


def metric_measures(manifest: ExplainManifest) -> dict[str, Measure]:
    return {metric.name: partial(score, metric=metric) for metric in manifest.metrics}


class Measured(Record):
    """How a measure is named, and which way is a win."""

    label: str
    higher_is_better: bool


def labels(manifest: ExplainManifest) -> dict[str, Measured]:
    """Every measure of a report: the manifest's metrics, then the resources."""
    return {metric.name: Measured(label=metric.label, higher_is_better=True) for metric in manifest.metrics} | {
        name: Measured(label=label, higher_is_better=False) for name, label in RESOURCE_LABELS.items()
    }
