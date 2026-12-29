"""The look at a trial with a ``stop`` after its first questions: is there any hope left for one of its changes?"""

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from statistics import fmean

from webench.change.rule import ChangeRule
from webench.change.verdict import has_no_ratio, lacks, named_measures, only_condition, tested_gaps
from webench.explain.models import ExplainManifest
from webench.explain.pairs import RESOURCES, Pair, paired
from webench.explain.pairs import Measure as AnswerMeasure
from webench.models import Record
from webench.stats import TOLERANCE
from webench.trial.answers import read_answers
from webench.trial.experiment import Experiment, Measure, Stop

KNOWN_SHARE = 0.5  # of the questions. A gain in a figure that fewer of them have can't be told


class Look(Record):
    """What the first questions of a trial with a ``stop`` say about going on."""

    questions: int
    gained: dict[str, dict[Measure, float | None]]  # by change, in the measures of ``unless``; None: can't be told
    left_out: dict[str, dict[Measure, int]]  # as above, the questions with an answer whose figure isn't known
    enough: dict[str, list[Measure]]  # by change, the measures that keep the trial going

    @property
    def goes_on(self) -> bool:
        return any(self.enough.values())


def _known(name: Measure, pairs: Sequence[Pair], measure: AnswerMeasure, rule: ChangeRule) -> list[Pair]:
    """The pairs of the questions of which every answer's figure is known."""
    unknown = {
        answer.question_id
        for pair in pairs
        for answer in (pair.later, pair.reference)
        if lacks(answer, name, measure) or has_no_ratio(answer, name, measure, rule)
    }
    return [pair for pair in pairs if pair.later.question_id not in unknown]


def _questions(pairs: Sequence[Pair]) -> int:
    return len({pair.later.question_id for pair in pairs})


def _gain(name: Measure, asked: Sequence[Pair], measure: AnswerMeasure, rule: ChangeRule) -> float | None:
    pairs = _known(name, asked, measure, rule)
    if not pairs or _questions(pairs) < KNOWN_SHARE * _questions(asked):
        return None
    gaps = [gap for of_question in tested_gaps(name, pairs, measure, rule).values() for gap in of_question]
    if rule.on_typical(name):
        return math.expm1(fmean(gaps))
    if name not in RESOURCES:
        return fmean(gaps)
    today = math.fsum(measure(pair.reference) or 0.0 for pair in pairs)
    return math.fsum(gaps) / today if today else None


def gains(
    pairs: Sequence[Pair], manifest: ExplainManifest, stop: Stop, rule: ChangeRule
) -> dict[Measure, float | None]:
    """What a change gained over ``pairs`` in each measure of ``stop``, as ``unless`` is written: of the typical answer
    or of the total, whichever ``rule`` decides on. A question with an answer whose figure isn't known is left out; None
    when fewer than half of them stay."""
    measures = named_measures(manifest, measures=stop.unless, floors=())
    return {name: _gain(name, pairs, measures[name], rule) for name in stop.unless}


def _left_out(pairs: Sequence[Pair], manifest: ExplainManifest, stop: Stop, rule: ChangeRule) -> dict[Measure, int]:
    measures = named_measures(manifest, measures=stop.unless, floors=())
    return {name: _questions(pairs) - _questions(_known(name, pairs, measures[name], rule)) for name in stop.unless}


def enough_in(gained: Mapping[Measure, float | None], stop: Stop) -> list[Measure]:
    """The measures in which the gain is at least what ``stop`` asks, or can't be told."""

    def is_enough(gain: float | None, name: Measure, asked: float) -> bool:
        if gain is None:
            return True
        return gain <= asked + TOLERANCE if name in RESOURCES else gain >= asked - TOLERANCE

    return [name for name, asked in stop.unless.items() if is_enough(gained[name], name, asked)]


def first_look(
    passes: Sequence[Path],
    experiment: Experiment,
    rule: ChangeRule,
    first: Collection[str],
    *,
    scorer_version: str | None = None,
) -> Look:
    """``first`` are the ids of the first set, all asked and judged. Writes nothing."""
    stop = experiment.stop
    assert stop is not None  # without one there is no first set
    given = read_answers(passes, experiment, scorer_version, prompt_ids=first).given
    condition = only_condition(given.answers)
    of_change = {
        change.name: paired(given.answers, change.name, experiment.today.name, condition)
        for change in experiment.changes
    }
    gained = {name: gains(pairs, given.manifest, stop, rule) for name, pairs in of_change.items()}
    return Look(
        questions=len(first),
        gained=gained,
        left_out={name: _left_out(pairs, given.manifest, stop, rule) for name, pairs in of_change.items()},
        enough={name: enough_in(of_one, stop) for name, of_one in gained.items()},
    )
