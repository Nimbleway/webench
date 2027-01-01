"""What asking the same questions again shows: how much an arm's score moves on its own, how much the gap between the
arms truly varies from question to question, and what choosing the better arm for each question could gain."""

import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from itertools import combinations, permutations
from typing import NamedTuple

from webench import stats
from webench.explain.associations import scored
from webench.explain.models import Methodology
from webench.explain.pairs import Measure, Pair
from webench.models import Record
from webench.stats import PairedDiff


class RerunNoise(Record):
    """On the headline score, over the questions both arms answered in two repeats or more. A setup's answers to one
    question are one case; intervals draw whole questions."""

    questions: int
    cases: int
    later_sd: float  # of one answer's score between repeats of the same case: the arm against itself
    reference_sd: float
    gap_variance: float  # of the gap in one repeat, noise included
    true_gap_variance: float  # covariance of the gaps from different repeats, whose noise is independent; may be < 0
    true_gap_variance_ci95: tuple[float, float]
    # what taking the other arm would add to always using this one, where it scored higher: judged in one repeat and
    # counted in another, so luck in the first doesn't count
    gain_over_later: PairedDiff
    gain_over_reference: PairedDiff
    # the same judged and counted in one repeat: inflated by its luck, so more than any choice gains on average
    most_over_later: float
    most_over_reference: float


class _Case(NamedTuple):
    question_id: str
    scores: Mapping[int, tuple[float, float]]  # repeat -> the later arm's and the reference's

    def gaps(self) -> dict[int, float]:
        return {repeat: later - reference for repeat, (later, reference) in self.scores.items()}


class _Products(NamedTuple):
    """Sums over cases of their gaps in two repeats, enough for a covariance."""

    n: int
    first: float
    second: float
    product: float


def _cases(pairs: Sequence[Pair], quality: Measure) -> list[_Case]:
    found: dict[tuple[str, str], dict[int, tuple[float, float]]] = {}
    for pair in scored(pairs, quality):
        both = (quality(pair.later) or 0.0, quality(pair.reference) or 0.0)
        found.setdefault((pair.question_id, pair.later.setup), {})[pair.later.repeat] = both
    return [_Case(question, scores) for (question, _), scores in sorted(found.items()) if len(scores) > 1]


def _sd(cases: Sequence[_Case], side: int) -> float:
    """Pooled over cases: the squared distances from each case's own mean, over their degrees of freedom."""
    runs = [[both[side] for both in case.scores.values()] for case in cases]
    squares = math.fsum(statistics.variance(scores) * (len(scores) - 1) for scores in runs)
    return math.sqrt(squares / sum(len(scores) - 1 for scores in runs))


def _covariance(questions: Sequence[Mapping[tuple[int, int], _Products]]) -> float:
    """Between the gaps of each two repeats, around each repeat's own mean, pooled over the pairs of repeats."""
    total, cases = 0.0, 0
    for repeats in {key for question in questions for key in question}:
        sums = [question[repeats] for question in questions if repeats in question]
        n = sum(one.n for one in sums)
        first, second = math.fsum(one.first for one in sums), math.fsum(one.second for one in sums)
        total += math.fsum(one.product for one in sums) - first * second / n
        cases += n
    return total / cases


def _products(cases: Sequence[_Case]) -> list[Mapping[tuple[int, int], _Products]]:
    """By question, so a resample draws all of a question's cases together."""
    questions: dict[str, dict[tuple[int, int], _Products]] = {}
    for case in cases:
        gaps = case.gaps()
        sums = questions.setdefault(case.question_id, {})
        for one, other in combinations(sorted(gaps), 2):
            n, first, second, product = sums.get((one, other), _Products(0, 0.0, 0.0, 0.0))
            a, b = gaps[one], gaps[other]
            sums[one, other] = _Products(n + 1, first + a, second + b, product + a * b)
    return list(questions.values())


def _gap_variance(cases: Sequence[_Case]) -> float:
    by_repeat: dict[int, list[float]] = {}
    for case in cases:
        for repeat, gap in case.gaps().items():
            by_repeat.setdefault(repeat, []).append(gap)
    return math.fsum(statistics.pvariance(gaps) * len(gaps) for gaps in by_repeat.values()) / sum(
        map(len, by_repeat.values())
    )


def _gain(cases: Sequence[_Case], other_less_this: Callable[[float], float], method: Methodology) -> PairedDiff:
    """Per case, the mean over every ordered two repeats: switch if the other arm won the first, count the second."""
    by_question: dict[str, list[float]] = {}
    for case in cases:
        gains = [other_less_this(gap) for gap in case.gaps().values()]
        counted = [second if first > 0 else 0.0 for first, second in permutations(gains, 2)]
        by_question.setdefault(case.question_id, []).append(statistics.fmean(counted))
    return stats.clustered_bootstrap(by_question, seed=method.seed, resamples=method.resamples)


def rerun_noise(pairs: Sequence[Pair], quality: Measure, method: Methodology) -> RerunNoise | None:
    """None when no question was answered and scored on both sides in two repeats."""
    cases = _cases(pairs, quality)
    if not cases:
        return None
    questions = _products(cases)
    rng = random.Random(method.seed)
    draws = sorted(_covariance(rng.choices(questions, k=len(questions))) for _ in range(method.resamples))
    hindsight = [list(case.gaps().values()) for case in cases]
    return RerunNoise(
        questions=len(questions),
        cases=len(cases),
        later_sd=_sd(cases, 0),
        reference_sd=_sd(cases, 1),
        gap_variance=_gap_variance(cases),
        true_gap_variance=_covariance(questions),
        true_gap_variance_ci95=(draws[int(0.025 * method.resamples)], draws[max(0, int(0.975 * method.resamples) - 1)]),
        gain_over_later=_gain(cases, lambda gap: -gap, method),
        gain_over_reference=_gain(cases, lambda gap: gap, method),
        most_over_later=statistics.fmean(statistics.fmean(max(0.0, -gap) for gap in gaps) for gaps in hindsight),
        most_over_reference=statistics.fmean(statistics.fmean(max(0.0, gap) for gap in gaps) for gaps in hindsight),
    )
