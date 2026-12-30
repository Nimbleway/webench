"""The lines of a calibration: what each compares, in points out of 100, higher is better, and one candidate against
the reference on it. The unit is the question: several answers to one question are averaged first."""

import statistics
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Literal

from webench import rules
from webench.models import Record, Verdict
from webench.scoring.checks.calibrate import Case
from webench.stats import TOLERANCE, bootstrap_range

UNDAMAGED = "undamaged"
RIGHT_WRONG = "right_wrong"
MIN_QUESTIONS = 20
RESAMPLES = 10_000

LineVerdict = Literal["better", "worse", "not shown", "too few questions"]


class Reading(Record):
    """One value of a line: an answer's score on ``dimension`` (overall quality when None), or how far it falls below
    ``original``'s when that is set."""

    answer: str
    question: str
    dimension: str | None = None
    original: str | None = None


class Line(Record):
    """The mean of ``readings`` by question, less that of ``minus`` when the line has one (``right_wrong``)."""

    name: str
    readings: tuple[Reading, ...]
    minus: tuple[Reading, ...] = ()

    @property
    def questions(self) -> int:
        """How many questions it has; with ``minus``, the smaller count of the two."""
        sides = [self.readings, self.minus] if self.minus else [self.readings]
        return min(len({reading.question for reading in side}) for side in sides)


def lines_of(cases: Sequence[Case]) -> dict[str, Line]:
    """The lines these cases have, by name: the kinds of error as the cases first name them, then the other two."""
    kinds: dict[str, list[Reading]] = defaultdict(list)
    for case in cases:
        if case.error is not None:
            kinds[case.error].append(
                Reading(answer=case.id, question=case.question, dimension=case.dimension, original=case.original)
            )
    originals = {case.original for case in cases}
    undamaged = _overall(case for case in cases if case.label == "right" or case.id in originals)
    right = _overall(case for case in cases if case.label == "right")
    wrong = _overall(case for case in cases if case.label == "wrong")
    lines = [Line(name=kind, readings=tuple(readings)) for kind, readings in kinds.items()]
    if undamaged:
        lines.append(Line(name=UNDAMAGED, readings=undamaged))
    if right and wrong:
        lines.append(Line(name=RIGHT_WRONG, readings=right, minus=wrong))
    return {line.name: line for line in lines}


def _overall(cases: Iterable[Case]) -> tuple[Reading, ...]:
    return tuple(Reading(answer=case.id, question=case.question) for case in cases)


def _points(verdict: Verdict | None, dimension: str | None) -> float | None:
    if verdict is None:
        return None
    if dimension is None:
        quality = rules.response_quality(verdict)
        return None if quality is None else quality * 100
    score = rules.scored_dimensions(verdict).get(dimension)
    return None if score is None else score * 10


def _value(reading: Reading, verdicts: Mapping[str, Verdict]) -> float | None:
    score = _points(verdicts.get(reading.answer), reading.dimension)
    if reading.original is None or score is None:
        return score
    before = _points(verdicts.get(reading.original), reading.dimension)
    return None if before is None else before - score


def needed_scores(cases: Sequence[Case], lines: Iterable[Line]) -> dict[str, set[str | None]]:
    """What the lines read of each case, by its id, in order: dimensions, and None for overall quality."""
    needed: dict[str, set[str | None]] = {case.id: set() for case in cases}
    for line in lines:
        for reading in (*line.readings, *line.minus):
            needed[reading.answer].add(reading.dimension)
            if reading.original is not None:
                needed[reading.original].add(reading.dimension)
    return needed


def lacks_a_score(verdict: Verdict, needed: Collection[str | None]) -> bool:
    return any(_points(verdict, dimension) is None for dimension in needed)


class LineResult(Record):
    """A candidate against the reference on one line, over the answers both scored: the two means, their difference
    and its range. No numbers when no answer has both. ``questions`` counts as ``Line.questions``."""

    questions: int
    reference: float | None = None
    candidate: float | None = None
    difference: float | None = None
    low: float | None = None
    high: float | None = None
    verdict: LineVerdict


class _Question(Record):
    reference: float
    candidate: float

    @property
    def difference(self) -> float:
        return self.candidate - self.reference


def _by_question(
    readings: Sequence[Reading],
    reference: Mapping[str, Verdict],
    candidate: Mapping[str, Verdict],
    stand_in: Callable[[float], float] | None,
) -> dict[str, _Question]:
    """``stand_in`` gives a value the candidate lacks from the reference's; None leaves that answer out."""
    shared: dict[str, list[_Question]] = defaultdict(list)
    for reading in readings:
        ours, theirs = _value(reading, reference), _value(reading, candidate)
        if theirs is None and ours is not None and stand_in is not None:
            theirs = stand_in(ours)
        if ours is not None and theirs is not None:
            shared[reading.question].append(_Question(reference=ours, candidate=theirs))
    return {
        question: _Question(
            reference=statistics.fmean(value.reference for value in values),
            candidate=statistics.fmean(value.candidate for value in values),
        )
        for question, values in shared.items()
    }


def _mean_gap(plus: Sequence[float], minus: Sequence[float]) -> float:
    return statistics.fmean(plus) - (statistics.fmean(minus) if minus else 0.0)


class _Gain(Record):
    """What the candidate gains on one question, among the readings and among ``minus``: None where it has none."""

    plus: float | None
    minus: float | None


def _gains(plus: Mapping[str, _Question], minus: Mapping[str, _Question]) -> list[_Gain]:
    return [
        _Gain(
            plus=plus[question].difference if question in plus else None,
            minus=minus[question].difference if question in minus else None,
        )
        for question in dict.fromkeys((*plus, *minus))
    ]


def _lowest(reference: float) -> float:
    """No points, or for a copy no fall; the reference's own value when that is a rise."""
    return min(0.0, reference)


def _highest(_reference: float) -> float:
    return 100.0


def compare(
    line: Line,
    reference: Mapping[str, Verdict],
    candidate: Mapping[str, Verdict],
    *,
    tail: float,
    seed: int,
    missing_count_against: bool = False,
) -> LineResult:
    """``tail`` is the share of the bootstrap left out at each end of the range. ``missing_count_against`` gives the
    candidate the worst value where only it lacks one, instead of leaving the answer out."""
    plus = _by_question(line.readings, reference, candidate, _lowest if missing_count_against else None)
    minus = _by_question(line.minus, reference, candidate, _highest if missing_count_against else None)
    questions = min(len(plus), len(minus)) if line.minus else len(plus)
    if not questions:
        return LineResult(questions=0, verdict="too few questions")
    ours = _mean_gap([each.reference for each in plus.values()], [each.reference for each in minus.values()])
    theirs = _mean_gap([each.candidate for each in plus.values()], [each.candidate for each in minus.values()])

    def mean_gain(drawn: Sequence[_Gain]) -> float | None:
        ups = [gain.plus for gain in drawn if gain.plus is not None]
        downs = [gain.minus for gain in drawn if gain.minus is not None]
        return _mean_gap(ups, downs) if ups and (downs or not line.minus) else None

    low, high = bootstrap_range(_gains(plus, minus), mean_gain, tail=tail, seed=seed, resamples=RESAMPLES)
    return LineResult(
        questions=questions,
        reference=ours,
        candidate=theirs,
        difference=theirs - ours,
        low=low,
        high=high,
        verdict=_verdict(questions, low, high),
    )


def _verdict(questions: int, low: float, high: float) -> LineVerdict:
    if questions < MIN_QUESTIONS:
        return "too few questions"
    if low > TOLERANCE:
        return "better"
    return "worse" if high < -TOLERANCE else "not shown"
