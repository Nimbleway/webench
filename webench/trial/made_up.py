"""Made-up trials: questions drawn from the earlier answers of two sides, which are moved so that neither is better."""

import math
import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean, median
from typing import NamedTuple, get_args

from webench.change.rule import ChangeRule
from webench.change.verdict import has_no_ratio, lacks, named_measures, only_condition
from webench.errors import NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput
from webench.explain.pairs import RESOURCES, paired
from webench.explain.pairs import Measure as AnswerMeasure
from webench.trial.experiment import Experiment, Measure

MUCH_LARGER = 5.0  # times the median question: a few of these can make up most of a total


class Gap(NamedTuple):
    """Changed against today on one measure, of one pair of answers or summed over a question's."""

    tested: float  # changed - today, or ln(changed / today) of a time or cost that the typical answer decides
    total: float  # changed - today
    unit: float  # what a true gain of 1 adds to ``total``: 1 to a score, an answer's value to a time or cost


Gaps = Mapping[str, Sequence[Gap]]
"""By measure, one for each drawn question."""


class _Pair(NamedTuple):
    changed: float
    today: float


class _Further(NamedTuple):
    """A pair that wasn't asked for before: as large as one pair, its sides as far apart as those of another."""

    size_of: int
    gap_of: int


class _Asked(NamedTuple):
    """The pairs of one drawn question."""

    own: Sequence[int]
    further: Sequence[_Further]


@dataclass(frozen=True)
class _Measured:
    """One measure of every pair, moved so that neither side is better."""

    as_asked: list[Gap]
    swapped: list[Gap]  # with the two sides in each other's place
    sizes: list[float]  # 1 for a score: its gap isn't larger for being that of a long question
    of_size_1: list[_Pair]


def much_larger(sizes: Sequence[float]) -> float:
    """The size above which a few of these questions can decide a total."""
    return MUCH_LARGER * median([size for size in sizes if size] or [0.0])


def _gap(name: str, pair: _Pair, rule: ChangeRule) -> Gap:
    new, old = pair
    if rule.on_typical(name):
        return Gap(tested=math.log(new / old), total=new - old, unit=new)
    return Gap(tested=new - old, total=new - old, unit=old if name in RESOURCES else 1.0)


def _centred(name: str, pairs: Sequence[_Pair], rule: ChangeRule, *, by: Collection[int]) -> list[_Pair]:
    """``pairs`` with the changed side moved until both sides of the ones at ``by`` are equal, times and costs by a
    factor and scores by a step: equal in total, or in their mean logarithm where the typical answer decides."""
    changed, today = [pairs[n].changed for n in by], [pairs[n].today for n in by]
    if rule.on_typical(name):
        factor = math.exp(fmean(map(math.log, today)) - fmean(map(math.log, changed)))
        return [_Pair(new * factor, old) for new, old in pairs]
    total, wanted = math.fsum(changed), math.fsum(today)
    if name in RESOURCES:
        return [_Pair(new * wanted / total, old) for new, old in pairs] if total else list(pairs)
    return [_Pair(new + (wanted - total) / len(by), old) for new, old in pairs]


def _measured(name: str, pairs: Sequence[_Pair], rule: ChangeRule, *, by: Collection[int]) -> _Measured:
    own = _centred(name, pairs, rule, by=by)
    sizes = [fmean(pair) if name in RESOURCES else 1.0 for pair in own]
    of_size_1 = [_Pair(new / (size or 1.0), old / (size or 1.0)) for (new, old), size in zip(own, sizes, strict=True)]
    return _Measured(
        as_asked=[_gap(name, pair, rule) for pair in own],
        swapped=[_gap(name, _Pair(old, new), rule) for new, old in own],
        sizes=sizes,
        # equal among themselves again: gaps that add up to 0 seldom do without the sizes of their questions
        of_size_1=_centred(name, of_size_1, rule, by=range(len(pairs))),
    )


@dataclass(frozen=True)
class Earlier:
    """The usable pairs of earlier answers."""

    rule: ChangeRule
    questions: list[list[int]]  # each question's pairs, as positions in every list of ``measures``
    deciding: frozenset[int]  # the questions, by position, that can decide a total nearly alone
    measures: Mapping[str, _Measured]

    def _asked(self, question: int, pairs: int, rng: random.Random) -> _Asked:
        """A question that can decide a total alone gets another's gap each time: its own would decide all trials."""
        before = own = self.questions[question]
        if question in self.deciding:
            own = []
        elif len(before) >= pairs:
            own = rng.sample(before, pairs)
        further = []
        for _ in range(pairs - len(own)):
            other = rng.randrange(len(self.questions) - 1)
            another = self.questions[other + (other >= question)]
            further.append(_Further(size_of=rng.choice(before), gap_of=rng.choice(another)))
        return _Asked(own=own, further=further)

    def drawn(self, *, questions: int, pairs: int, swapped: bool, rng: random.Random) -> Gaps:
        """One change's made-up answers: the gaps of ``questions`` drawn questions, each summed over ``pairs`` pairs."""
        every = [self._asked(one, pairs, rng) for one in rng.choices(range(len(self.questions)), k=questions)]

        def further(name: str, measured: _Measured, pair: _Further) -> Gap:
            size, (new, old) = measured.sizes[pair.size_of], measured.of_size_1[pair.gap_of]
            return _gap(name, _Pair(size * old, size * new) if swapped else _Pair(size * new, size * old), self.rule)

        made = {}
        for name, measured in self.measures.items():
            own = measured.swapped if swapped else measured.as_asked
            of_every = [[own[n] for n in one.own] + [further(name, measured, n) for n in one.further] for one in every]
            made[name] = [
                Gap(
                    tested=sum(gap.tested for gap in gaps),
                    total=sum(gap.total for gap in gaps),
                    unit=sum(gap.unit for gap in gaps),
                )
                for gaps in of_every
            ]
        return made


def _values(answer: ExplainAnswer, measures: Mapping[str, AnswerMeasure], rule: ChangeRule) -> dict[str, float] | None:
    """None when any measure of the answer isn't known, or is 0 where the rule decides on ratios."""
    values = {
        name: value
        for name, measure in measures.items()
        if (value := measure(answer)) is not None
        and not lacks(answer, name, measure)
        and not has_no_ratio(answer, name, measure, rule)
    }
    return values if len(values) == len(measures) else None


def _totals_decided_by(
    questions: Sequence[Sequence[int]], pairs: Mapping[str, Sequence[_Pair]], rule: ChangeRule
) -> frozenset[int]:
    """The questions much larger than most in a time or cost that the total decides."""
    found: set[int] = set()
    for name in RESOURCES.keys() & pairs.keys():
        if not rule.on_typical(name):
            sizes = [fmean(sum(pairs[name][n]) for n in one) for one in questions]
            bar = much_larger(sizes)
            found.update(n for n, size in enumerate(sizes) if size > bar)
    return frozenset(found)


def read_earlier(given: ExplainInput, experiment: Experiment, rule: ChangeRule) -> Earlier:
    """The first contrast's pairs that answered for the trial's assistant and models, or, when these gave no answer
    before, all of its pairs. NoVerdict when they have no two questions to draw from."""
    if not given.manifest.contrasts:
        raise NoVerdict("the earlier answers have no two sides to compare")
    contrast = given.manifest.contrasts[0]
    setups = {f"{experiment.harness}/{model}" for model in experiment.models}
    answers = [answer for answer in given.answers if answer.setup in setups] or given.answers
    measures = named_measures(given.manifest, measures=(*get_args(Measure), *rule.measures), floors=rule.floors)
    questions: dict[str, list[int]] = {}
    pairs: dict[str, list[_Pair]] = {name: [] for name in measures}
    count = 0
    asked = paired(answers, contrast.later, contrast.reference, only_condition(answers))
    for pair in sorted(asked, key=lambda one: (one.question_id, one.later.setup, one.later.repeat)):
        changed, today = _values(pair.later, measures, rule), _values(pair.reference, measures, rule)
        if changed is not None and today is not None:
            questions.setdefault(pair.question_id, []).append(count)
            count += 1
            for name in measures:
                pairs[name].append(_Pair(changed[name], today[name]))
    if len(questions) < 2:
        raise NoVerdict(
            f"{len(questions)} earlier questions have a quality, time and cost to compare on both sides, and 2 are "
            "needed: name other earlier folders"
        )
    by_position = list(questions.values())
    deciding = _totals_decided_by(by_position, pairs, rule)
    others = [n for position, one in enumerate(by_position) if position not in deciding for n in one]
    return Earlier(
        rule=rule,
        questions=by_position,
        deciding=deciding,
        measures={name: _measured(name, of_measure, rule, by=others) for name, of_measure in pairs.items()},
    )
