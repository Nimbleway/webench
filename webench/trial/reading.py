"""What a finished trial says: each change's word, its quality, cost and time beside today's, and what the winner
gained on questions that didn't choose it."""

import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from statistics import fmean

from webench.change.rule import ChangeRule
from webench.change.verdict import (
    ContrastVerdict,
    Gaps,
    has_no_ratio,
    is_unpriced,
    judge_change,
    lacks,
    measured_gaps,
    only_condition,
    tested_gaps,
)
from webench.compare import Scored
from webench.errors import NoVerdict
from webench.explain.models import ExplainAnswer
from webench.explain.pairs import RESOURCES, Measure, Pair, metric_measures, paired, question_count, total_cost
from webench.explain.run_folders import QUALITY
from webench.models import Record
from webench.stats import PairedDiff, grouped_bootstrap
from webench.trial.answers import TrialAnswers, read_answers
from webench.trial.experiment import Change, Experiment
from webench.trial.look import Look, enough_in, first_look, gains
from webench.validation.changes import Change as ShareChange
from webench.validation.changes import cost_change, time_change

FOLDS = 5
SLOWEST = 3
COST, MODEL_COST = "total_cost_usd", "model_cost_usd"


class Lines(Record):
    """One change beside today's version, on every question."""

    name: str
    quality_today: float
    quality_changed: float
    quality: PairedDiff
    cost: ShareChange | None
    time: ShareChange | None


class Winner(Record):
    """The best change, chosen on four fifths of the questions and measured on the other fifth, five times, so that
    every question counts once and none helps to choose what it measures."""

    chosen: dict[str, int]  # by change: how many of the five it won
    lines: Lines


class SideAnswers(Record):
    answers: int
    failed: int
    timed_out: int


class SlowAnswer(Record):
    question: str
    model: str
    pass_number: int
    seconds: float


class SetLines(Record):
    """Every change beside today's version on one of the two sets of questions of a trial with a ``stop``."""

    questions: int
    lines: list[Lines]


class TrialReport(Record):
    experiment: Experiment
    rule: ChangeRule
    verdicts: list[ContrastVerdict]
    lines: list[Lines]
    winner: Winner | None  # None with a single change, or with too few questions or known costs to choose by
    sides: dict[str, SideAnswers]
    slowest: dict[str, list[SlowAnswer]]  # by side: a few of these can hide or make a difference in the total
    # by side: web calls of unknown price, and answers whose cost isn't known for another reason. With any, cost decides
    # nothing
    unpriced: dict[str, int]
    too_good: list[str]  # gains whose whole range lies beyond the best possible one: look for a mistake
    look: Look | None = None  # with a ``stop``: what the first questions said. Without ``sets`` the trial ended there
    sets: list[SetLines] = []  # with a ``stop``: the first questions, then the others. They decide nothing
    leads: list[str] = []  # changes that all questions say to keep and the other questions alone don't


def _lines(name: str, pairs: Sequence[Pair], answers: TrialAnswers, *, seed: int, resamples: int) -> Lines:
    quality = metric_measures(answers.given.manifest)[QUALITY.name]
    asked = dict.fromkeys(f"{pair.later.setup} {pair.later.repeat}" for pair in pairs)
    configs = [(f"changed {one}", f"today {one}") for one in asked]
    scored = Scored(
        prompts=answers.prompts,
        finals={
            (answer.question_id, f"{side} {answer.setup} {answer.repeat}"): answers.responses[
                answer.repeat, answer.trace
            ]
            for pair in pairs
            for side, answer in (("changed", pair.later), ("today", pair.reference))
        },
        verdicts={},
    )
    return Lines(
        name=name,
        quality_today=fmean(value for pair in pairs if (value := quality(pair.reference)) is not None),
        quality_changed=fmean(value for pair in pairs if (value := quality(pair.later)) is not None),
        quality=grouped_bootstrap(measured_gaps(pairs, quality), seed=seed, resamples=resamples),
        cost=cost_change(configs, scored, seed=seed, resamples=resamples),
        time=time_change(configs, scored, seed=seed, resamples=resamples),
    )


def _parts(pairs: Sequence[Pair], seed: int) -> dict[str, int]:
    """Each question's part, every kind of question spread evenly over the parts."""
    kinds = {pair.question_id: pair.later.question_type or "" for pair in pairs}
    questions = sorted(kinds)
    random.Random(seed).shuffle(questions)
    return {question: n % FOLDS for n, question in enumerate(sorted(questions, key=kinds.__getitem__))}


def _best(gaps: Mapping[str, Gaps], measure: str, questions: Collection[str]) -> str | None:
    """The change with the best mean gain in ``measure`` on ``questions``; of equal ones the first. None when no change
    has a gap there."""
    gains = {
        name: fmean(found)
        for name, of_change in gaps.items()
        if (found := [gap for question in questions for gap in of_change.get(question, ())])
    }
    return (min if measure in RESOURCES else max)(gains, key=gains.__getitem__, default=None)


def _cost_to_choose_by(answer: ExplainAnswer, rule: ChangeRule) -> float | None:
    """What isn't known counts as $0 in a total. It has no ratio, so by the typical answer the cost is None."""
    if rule.on_typical(COST):
        return None if lacks(answer, COST, total_cost) else total_cost(answer)
    return (answer.web_cost_usd or 0.0) + (answer.model_cost_usd or 0.0)


def _winner(
    pairs: Mapping[str, Sequence[Pair]], answers: TrialAnswers, measure: str, rule: ChangeRule, *, seed: int
) -> Winner | None:
    """None when unknown costs leave nothing to choose by."""
    measures: dict[str, Measure] = {
        **metric_measures(answers.given.manifest),
        **RESOURCES,
        COST: partial(_cost_to_choose_by, rule=rule),
    }
    gaps = {name: tested_gaps(measure, of_change, measures[measure], rule) for name, of_change in pairs.items()}
    unknown = sum(map(len, pairs.values())) - sum(len(ones) for one in gaps.values() for ones in one.values())
    if unknown and measure != COST:
        raise NoVerdict(f"{unknown} pairs of answers have no known {measure} to choose the winner by")
    parts = _parts(next(iter(pairs.values())), seed)
    chosen = []
    for left_out in range(FOLDS):
        best = _best(gaps, measure, [one for one, part in parts.items() if part != left_out])
        if best is None:
            return None
        chosen.append(best)
    of_chosen = [
        pair for name, of_change in pairs.items() for pair in of_change if chosen[parts[pair.question_id]] == name
    ]
    lines = _lines("winner", of_chosen, answers, seed=seed, resamples=rule.resamples)
    return Winner(chosen=Counter(chosen), lines=lines)


def _too_good(change: Change, lines: Lines) -> list[str]:
    ranges = {"quality": lines.quality.ci95}
    if lines.time is not None:
        ranges["latency_s"] = lines.time.total.ci95
    if lines.cost is not None:
        ranges[COST] = lines.cost.total.ci95
    found = []
    for measure, best in change.best_gain.items():
        low, high = ranges.get(measure, (best, best))
        if high < best if measure in RESOURCES else low > best:
            found.append(
                f"{change.name}: the whole range of {measure}, {low:+.3g} to {high:+.3g}, lies beyond the best "
                f"possible gain of {best:+.3g}: look for a mistake"
            )
    return found


def _side_answers(answers: Sequence[ExplainAnswer]) -> SideAnswers:
    ended = Counter(answer.status for answer in answers)
    return SideAnswers(answers=len(answers), failed=ended["failed"], timed_out=ended["timeout"])


def _slowest(answers: Sequence[ExplainAnswer], experiment: Experiment) -> list[SlowAnswer]:
    timed = [
        SlowAnswer(
            question=answer.question_id,
            model=answer.setup.removeprefix(f"{experiment.harness}/"),
            pass_number=answer.repeat,
            seconds=answer.latency_s,
        )
        for answer in answers
        if answer.latency_s is not None
    ]
    return sorted(timed, key=lambda one: (-one.seconds, one.question, one.model, one.pass_number))[:SLOWEST]


def _unpriced(answer: ExplainAnswer, rule: ChangeRule) -> int:
    """Its web calls of unknown price, and 1 for the answer when its cost isn't known for another reason."""
    calls = sum(map(is_unpriced, answer.calls))
    free = not calls and has_no_ratio(answer, COST, total_cost, rule)
    return calls + (free or lacks(answer, MODEL_COST, RESOURCES[MODEL_COST]))


def _both_sets(pairs: Mapping[str, Sequence[Pair]], first: Collection[str]) -> list[dict[str, list[Pair]]]:
    """Every change's pairs on the ``first`` questions, then on the others."""
    return [
        {
            name: [pair for pair in of_change if (pair.question_id in first) is in_first]
            for name, of_change in pairs.items()
        }
        for in_first in (True, False)
    ]


def _leads(
    others: Mapping[str, Sequence[Pair]],
    verdicts: Sequence[ContrastVerdict],
    answers: TrialAnswers,
    experiment: Experiment,
    rule: ChangeRule,
) -> list[str]:
    """The changes to keep by all questions that didn't gain on the ``others`` alone what ``stop`` asks."""
    if (stop := experiment.stop) is None:
        return []
    return [
        name
        for (name, pairs), verdict in zip(others.items(), verdicts, strict=True)
        if verdict.word == "KEEP" and not enough_in(gains(pairs, answers.given.manifest, stop, rule), stop)
    ]


def read_trial(
    passes: Sequence[Path],
    experiment: Experiment,
    rule: ChangeRule,
    *,
    scorer_version: str | None = None,
    first: Collection[str] = (),
    look: Look | None = None,
) -> TrialReport:
    """Reads the trial's run folders, one for each time every question was asked, whose configs are named after their
    side. Writes nothing. NoVerdict when an answer is missing or unjudged. ``first``: the first set's questions, of a
    trial with a ``stop``. ``look``: why it ended after them. Only they are read then, and no change is kept or
    dropped."""
    ended_early = look is not None
    answers = read_answers(passes, experiment, scorer_version, prompt_ids=first if ended_early else None)
    given, today = answers.given, experiment.today.name
    by_side = {
        side: [answer for answer in given.answers if answer.arm == side]
        for side in (today, *(change.name for change in experiment.changes))
    }
    unpriced = {
        side: count
        for side, of_side in by_side.items()
        if (count := sum(_unpriced(answer, rule) for answer in of_side))
    }
    measures = tuple(name for name in rule.measures if not (unpriced and name == COST))
    if not measures:
        counts = ", ".join(f"{side} {count}" for side, count in unpriced.items())
        raise NoVerdict(f"cost alone decides, and web calls or whole answers have no known cost: {counts}")
    questions = look.questions if look is not None else rule.min_questions
    verdicts = judge_change(
        given, rule.model_copy(update={"contrasts": (), "measures": measures, "min_questions": questions})
    )
    condition, seed = only_condition(given.answers), experiment.seed
    pairs = {change.name: paired(given.answers, change.name, today, condition) for change in experiment.changes}
    lines_of = partial(_lines, answers=answers, seed=seed, resamples=rule.resamples)
    lines = [lines_of(name, of_change) for name, of_change in pairs.items()]
    by_set = _both_sets(pairs, first) if first and not ended_early else []
    leads = _leads(by_set[-1], verdicts, answers, experiment, rule) if by_set else []
    undecided = pairs.keys() if ended_early else leads
    winner = None
    if len(pairs) > 1:
        choose_by = experiment.choose_by or rule.measures[0]
        winner = _winner(pairs, answers, choose_by, rule, seed=seed)
    return TrialReport(
        experiment=experiment,
        rule=rule,
        verdicts=[
            verdict.model_copy(update={"word": "NOT SHOWN"}) if name in undecided else verdict
            for name, verdict in zip(pairs, verdicts, strict=True)
        ],
        lines=lines,
        winner=winner,
        sides={side: _side_answers(of_side) for side, of_side in by_side.items()},
        slowest={side: _slowest(of_side, experiment) for side, of_side in by_side.items()},
        unpriced=unpriced,
        too_good=[
            sentence
            for change, line in zip(experiment.changes, lines, strict=True)
            for sentence in _too_good(change, line)
        ],
        look=look or (first_look(passes, experiment, rule, first, scorer_version=scorer_version) if first else None),
        sets=[
            SetLines(
                questions=question_count(next(iter(of_set.values()))),
                lines=[lines_of(name, of_change) for name, of_change in of_set.items()],
            )
            for of_set in by_set
        ],
        leads=leads,
    )
