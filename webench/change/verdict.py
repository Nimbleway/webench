"""The verdict on a change: today's arm and the changed one on the same questions, by a rule written before. Answers to
one question stay together in every test, whoever gave them and however often it was asked."""

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from webench import stats
from webench.change.rule import MIN_BEYOND, ChangeRule
from webench.errors import InvalidChangeRule, NoVerdict
from webench.explain.models import Contrast, ExplainAnswer, ExplainCall, ExplainInput
from webench.explain.pairs import (
    RESOURCES,
    Measure,
    Measured,
    Pair,
    conditions,
    labels,
    metric_measures,
    paired,
    question_count,
)
from webench.explain.run_folders import BUILT_IN_SEARCH
from webench.models import Record
from webench.stats import PairedDiff

Word = Literal["KEEP", "DROP", "NOT SHOWN"]
Shown = Literal["better", "worse", "not shown"]
NEAR = 0.2  # a chance within a fifth of its bar is called close: chance alone could have put it on the other side
COSTS = frozenset({"total_cost_usd", "web_cost_usd", "model_cost_usd"})
WEB_COSTS = COSTS - {"model_cost_usd"}
Gaps = Mapping[str, Sequence[float]]
"""Later - reference for every pair of answers, by question."""


class MeasureVerdict(Record):
    """One measure of the rule, over all pairs."""

    measure: str
    label: str
    reference_mean: float
    later_mean: float
    reference_median: float  # the typical answer. It decides nothing
    later_median: float
    reference_highest: float
    later_highest: float  # one very slow or dear answer on this side alone makes a false "better" or "worse" likelier
    change: PairedDiff
    p: float  # by swapping the sides of whole questions, corrected for every comparison of the rule
    shown: Shown
    close: bool


class FloorVerdict(Record):
    """Whether a metric surely lost no more than its floor."""

    metric: str
    label: str
    floor: float
    change: float
    chance_below: float  # the share of redraws of the questions that lose more than the floor
    holds: bool
    # it doesn't hold, and the metric surely fell. Never when the metric is a measure too: the bar that all measures
    # share says then whether it is worse
    worse: bool
    close: bool


class ContrastVerdict(Record):
    contrast: str
    word: Word
    questions: int
    pairs: int
    measures: list[MeasureVerdict]
    floors: list[FloorVerdict]
    unfinished: dict[str, dict[str, int]]  # by arm: answers that failed or ran out of time. They count, as they ended
    doubtful_prices: dict[str, dict[str, int]]  # by arm: calls whose price counts and may not be the real one
    also_differs: list[str]  # more than one thing between the arms: the word is about all of them together

    @property
    def close(self) -> list[str]:
        """What stands so near its bar that chance alone could have put it on the other side."""
        measures = [one.label for one in self.measures if one.close]
        return measures + [f"the floor of {floor.label}" for floor in self.floors if floor.close]


def _compared(given: ExplainInput, rule: ChangeRule) -> list[Contrast]:
    contrasts = {contrast.name: contrast for contrast in given.manifest.contrasts}
    metrics = metric_measures(given.manifest)
    for kind, named, known in (
        ("contrasts", rule.contrasts, contrasts.keys()),
        ("measures", rule.measures, metrics.keys() | RESOURCES.keys()),
        ("floors", rule.floors, metrics.keys()),
    ):
        if unknown := sorted(set(named) - known):
            raise InvalidChangeRule(f"{kind}: the answers have no {', '.join(unknown)}; they have {', '.join(known)}")
    return [contrasts[name] for name in rule.contrasts or contrasts]


def _unpriced(call: ExplainCall) -> bool:
    """A call that may have cost something nobody knows. A model's own searches are in its price."""
    if call.status == "refused" or call.tool == BUILT_IN_SEARCH:
        return False
    return call.cost_usd is None or not math.isfinite(call.cost_usd) or call.zero_cost == "unknown"


def _lacks(answer: ExplainAnswer, name: str, measure: Measure) -> bool:
    if (value := measure(answer)) is not None and not math.isfinite(value):
        return True
    if name not in RESOURCES:
        return answer.status == "ok" and name in answer.scores and answer.scores[name] is None
    # an answer that failed without a trace of what it did and spent
    left_nothing = answer.status != "ok" and not answer.calls and RESOURCES["total_cost_usd"](answer) == 0
    return (
        value is None or (name in COSTS and left_nothing) or (name in WEB_COSTS and any(map(_unpriced, answer.calls)))
    )


def _doubtful_prices(answers: Sequence[ExplainAnswer]) -> dict[str, int]:
    calls = [call for answer in answers for call in answer.calls if call.status == "ok" and call.role == "work"]
    counts = {
        "at $0, not said to be free": sum(call.cost_usd == 0 and call.zero_cost is None for call in calls),
        "at a stand-in price": sum(call.stand_in_price for call in calls),
    }
    return {what: n for what, n in counts.items() if n}


def _listed(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{arm} {n}" for arm, n in counts.items() if n)


def _unfit(
    contrast: Contrast, pairs: Sequence[Pair], given: ExplainInput, rule: ChangeRule, measures: Mapping[str, Measure]
) -> list[str]:
    """Why these answers can carry no verdict. An answer without a price or score is no reason to leave it out: the
    answers that lack one are seldom the ordinary ones."""
    found = []
    counts = Counter(answer.arm for answer in given.answers)
    alone = {arm: counts[arm] - len(pairs) for arm in (contrast.later, contrast.reference)}
    if any(alone.values()):
        found.append(f"answers the other side has none for: {_listed(alone)}")
    for name, measure in measures.items():
        lacking = Counter(a.arm for pair in pairs for a in (pair.later, pair.reference) if _lacks(a, name, measure))
        one_sided = sum((measure(pair.later) is None) != (measure(pair.reference) is None) for pair in pairs)
        if lacking:
            found.append(f"answers without a known {name}: {_listed(lacking)}")
        elif one_sided:
            found.append(f"pairs with {name} on one side only: {one_sided}")
        elif (n := len(_gaps(pairs, measure))) < rule.min_questions:
            found.append(f"{n} questions with {name}, and the rule needs {rule.min_questions}")
    return found


def _gaps(pairs: Sequence[Pair], measure: Measure) -> dict[str, list[float]]:
    gaps: dict[str, list[float]] = {}
    for pair in pairs:
        later, reference = measure(pair.later), measure(pair.reference)
        if later is not None and reference is not None:
            gaps.setdefault(pair.question_id, []).append(later - reference)
    return gaps


def _is_close(chance: float, bar: float) -> bool:
    return (1 - NEAR) * bar <= chance <= bar / (1 - NEAR)


def _floor(metric: str, label: str, gaps: Gaps, rule: ChangeRule, seed: int) -> FloorVerdict:
    floor = rule.floors[metric]
    below = stats.redrawn_below(gaps, floor, seed=seed, resamples=rule.resamples)
    didnt_fall = 1 - stats.redrawn_below(gaps, 0.0, seed=seed, resamples=rule.resamples)
    may_drop = below > rule.floor_chance and metric not in rule.measures
    return FloorVerdict(
        metric=metric,
        label=label,
        floor=floor,
        change=statistics.fmean(gap for of_question in gaps.values() for gap in of_question),
        chance_below=below,
        holds=below <= rule.floor_chance,
        worse=may_drop and didnt_fall <= rule.floor_chance,
        close=_is_close(below, rule.floor_chance) or (may_drop and _is_close(didnt_fall, rule.floor_chance)),
    )


def _word(measures: Sequence[MeasureVerdict], floors: Sequence[FloorVerdict]) -> Word:
    """Better in one and surely worse in another is a DROP too: whoever accepts such a trade leaves that measure out
    of the rule before the run."""
    if any(one.shown == "worse" for one in measures) or any(floor.worse for floor in floors):
        return "DROP"
    if any(one.shown == "better" for one in measures) and all(floor.holds for floor in floors):
        return "KEEP"
    return "NOT SHOWN"


def _measured(
    name: str, measured: Measured, pairs: Sequence[Pair], measure: Measure, p: float, rule: ChangeRule, seed: int
) -> MeasureVerdict:
    later = [value for pair in pairs if (value := measure(pair.later)) is not None]
    reference = [value for pair in pairs if (value := measure(pair.reference)) is not None]
    change = stats.clustered_bootstrap(_gaps(pairs, measure), seed=seed, resamples=rule.resamples)
    better = (change.mean_diff > 0) == measured.higher_is_better
    return MeasureVerdict(
        measure=name,
        label=measured.label,
        reference_mean=statistics.fmean(reference),
        later_mean=statistics.fmean(later),
        reference_median=statistics.median(reference),
        later_median=statistics.median(later),
        reference_highest=max(reference),
        later_highest=max(later),
        change=change,
        p=p,
        shown="not shown" if p >= rule.alpha else "better" if better else "worse",
        close=_is_close(p, rule.alpha),
    )


def _check_draws(rule: ChangeRule, tests: int) -> None:
    if rule.swaps * rule.alpha / tests < MIN_BEYOND:
        needed = math.ceil(MIN_BEYOND * tests / rule.alpha)
        raise InvalidChangeRule(f"swaps has to be at least {needed:,} for {tests} comparisons at {rule.alpha:g}")


def _check_floors(rule: ChangeRule, pairs: Sequence[Pair], measures: Mapping[str, Measure]) -> None:
    """A floor in another unit than its metric, such as 2 points for a score from 0 to 1, would always hold."""
    for name, floor in rule.floors.items():
        answers = [answer for pair in pairs for answer in (pair.later, pair.reference)]
        highest = max(value for answer in answers if (value := measures[name](answer)) is not None)
        if -floor >= highest:
            raise InvalidChangeRule(f"{name} may lose {-floor:g}, and no answer has more than {highest:g} to lose")


def judge_change(given: ExplainInput, rule: ChangeRule) -> list[ContrastVerdict]:
    """A verdict on each contrast the rule names. NoVerdict, without a figure, when any of them can't carry one: all
    share one bar, so none is read alone."""
    contrasts, seed, known = _compared(given, rule), given.manifest.methodology.seed, labels(given.manifest)
    if not (asked := conditions(given.answers)):
        raise NoVerdict("there are no answers")
    if len(asked) > 1:
        raise NoVerdict(f"the answers were given under several conditions ({', '.join(asked)}): give one at a time")
    every = {**metric_measures(given.manifest), **RESOURCES}
    measures = {name: every[name] for name in (*rule.measures, *rule.floors)}
    pairs = {one.name: paired(given.answers, one.later, one.reference, asked[0]) for one in contrasts}
    unfit = [f"{one.name}: {why}" for one in contrasts for why in _unfit(one, pairs[one.name], given, rule, measures)]
    if unfit:
        raise NoVerdict("; ".join(unfit))
    for one in contrasts:
        _check_floors(rule, pairs[one.name], measures)
    tests = [(one.name, name) for one in contrasts for name in rule.measures]
    _check_draws(rule, len(tests))
    by_chance = [stats.swap_p(_gaps(pairs[one], measures[name]), seed=seed, swaps=rule.swaps) for one, name in tests]
    ps = dict(zip(tests, stats.corrected(by_chance, rule.correction), strict=True))
    verdicts = []
    for one in contrasts:
        compared = pairs[one.name]
        tested = [
            _measured(name, known[name], compared, measures[name], ps[one.name, name], rule, seed)
            for name in rule.measures
        ]
        floors = [_floor(name, known[name].label, _gaps(compared, measures[name]), rule, seed) for name in rule.floors]
        sides = {one.later: [pair.later for pair in compared], one.reference: [pair.reference for pair in compared]}
        verdicts.append(
            ContrastVerdict(
                contrast=one.name,
                word=_word(tested, floors),
                questions=question_count(compared),
                pairs=len(compared),
                measures=tested,
                floors=floors,
                unfinished={arm: Counter(a.status for a in side if a.status != "ok") for arm, side in sides.items()},
                doubtful_prices={arm: _doubtful_prices(side) for arm, side in sides.items()},
                also_differs=one.also_differs,
            )
        )
    return verdicts
