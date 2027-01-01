"""Two arms on every measure: each one's mean, the difference, and what its interval says."""

import statistics
from collections.abc import Sequence
from typing import Literal

from webench.explain.associations import scored
from webench.explain.models import ExplainManifest, Methodology
from webench.explain.pairs import RESOURCES, Pair, difference, labels, metric_measures, question_count
from webench.models import Record
from webench.stats import PairedDiff

Verdict = Literal["better", "worse", "no clear difference", "too few questions"]


class Comparison(Record):
    """The later arm against the reference on one measure, over the pairs that both have it."""

    measure: str
    label: str
    higher_is_better: bool
    later: float  # mean
    reference: float
    questions: int
    change: PairedDiff
    verdict: Verdict


def verdict(change: PairedDiff, questions: int, *, higher_is_better: bool, method: Methodology) -> Verdict:
    """What the interval says: a difference it doesn't separate from 0 isn't called one."""
    if questions < method.min_pairs:
        return "too few questions"
    low, high = change.ci95 if higher_is_better else (-change.ci95[1], -change.ci95[0])
    if low > 0:
        return "better"
    return "worse" if high < 0 else "no clear difference"


def compare(pairs: Sequence[Pair], name: str, manifest: ExplainManifest) -> Comparison | None:
    """The measure called ``name``; None when no pair has it on both sides."""
    measure = {**metric_measures(manifest), **RESOURCES}[name]
    measured = labels(manifest)[name]
    both = scored(pairs, measure)
    change = difference(both, measure, manifest.methodology)
    if change is None:
        return None
    questions = question_count(both)
    return Comparison(
        measure=name,
        label=measured.label,
        higher_is_better=measured.higher_is_better,
        later=statistics.fmean(measure(pair.later) or 0.0 for pair in both),
        reference=statistics.fmean(measure(pair.reference) or 0.0 for pair in both),
        questions=questions,
        change=change,
        verdict=verdict(change, questions, higher_is_better=measured.higher_is_better, method=manifest.methodology),
    )


def comparisons(pairs: Sequence[Pair], manifest: ExplainManifest) -> list[Comparison]:
    listed = [compare(pairs, name, manifest) for name in labels(manifest)]
    return [one for one in listed if one is not None]
